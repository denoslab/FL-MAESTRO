# src/experiment/runner.py
"""Experiment runner: executes strategies across scenarios and seeds.

Handles client setup, data partitioning, FL server creation, and metric collection.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.agent.schemas import TopologyType, ClientStatus
from src.fl.client import FLClient
from src.fl.models import SimpleCNN
from src.fl.data_partition import partition_dirichlet, load_cifar10
from src.fl.server import FLServer
from src.baselines.base import Strategy
from src.experiment.scenarios import ScenarioConfig, generate_client_resources
from src.experiment.metrics import ExperimentMetrics, RoundMetrics

logger = logging.getLogger(__name__)


def _set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_clients(
    config: ScenarioConfig,
    partitions: list[tuple],
    seed: int,
) -> list[FLClient]:
    """Create FLClient instances with scenario-appropriate resources."""
    resources = generate_client_resources(config, seed)

    # Anti-correlate: assign Group A (worst resources) to most specialized clients
    if config.anti_correlate_resources:
        label_diversity = []
        for i, (data, labels) in enumerate(partitions):
            n_unique = len(set(labels.tolist() if hasattr(labels, 'tolist') else labels))
            label_diversity.append((i, n_unique))
        # Sort ascending by diversity — most specialized first
        label_diversity.sort(key=lambda x: x[1])
        # Resources are generated in group order: A(0..39%), B(40..79%), C(80..100%)
        # Map: most specialized client → first resource slot (Group A), etc.
        resource_order = [idx for idx, _ in label_diversity]
        reordered = [None] * len(resources)
        for new_pos, orig_client_idx in enumerate(resource_order):
            reordered[orig_client_idx] = resources[new_pos]
        resources = reordered

    clients = []
    for i in range(config.num_clients):
        res = resources[i]
        data, labels = partitions[i]
        client = FLClient(
            client_id=i,
            battery=res["battery"],
            compute_capability=res["compute_capability"],
            bandwidth=res["bandwidth"],
            data_size=0,  # set_data() will override
            can_aggregate=res["can_aggregate"],
        )
        client.set_data(
            torch.tensor(data, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        clients.append(client)

    return clients


def _apply_churn(clients: dict[int, FLClient], churn_rate: float, rng: random.Random):
    """Simulate client churn: random clients depart or return."""
    if churn_rate <= 0:
        return

    active_ids = [cid for cid, c in clients.items() if c.status != ClientStatus.DEPARTED]
    departed_ids = [cid for cid, c in clients.items() if c.status == ClientStatus.DEPARTED]

    # Some active clients depart
    num_depart = max(1, int(len(active_ids) * churn_rate))
    for cid in rng.sample(active_ids, min(num_depart, len(active_ids))):
        clients[cid].battery = 0.0
        clients[cid].status = ClientStatus.DEPARTED

    # Some departed clients return
    if departed_ids:
        num_return = max(1, int(len(departed_ids) * churn_rate))
        for cid in rng.sample(departed_ids, min(num_return, len(departed_ids))):
            clients[cid].battery = rng.uniform(0.3, 0.8)
            clients[cid].status = ClientStatus.RETURNING


class EarlyStoppingTracker:
    """Patience-over-best-so-far early stopping state machine.

    Tracks the all-time best test accuracy observed and increments a counter
    on each round that fails to strictly improve upon it (by at least
    min_delta). update() returns True once the counter reaches patience,
    signaling that the caller should break out of its training loop.

    When enabled=False, best-so-far tracking still happens but update()
    always returns False — callers running in "no early stopping" mode
    still get best_acc / best_round populated for analysis.
    """

    def __init__(self, patience: int, min_delta: float, enabled: bool = True):
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = patience
        self.min_delta = min_delta
        self.enabled = enabled
        self.best_acc: float = float("-inf")
        self.best_round: int = -1
        self.counter: int = 0
        self.early_stopped: bool = False
        self.stopped_at_round: int | None = None

    def update(self, round_idx: int, accuracy: float) -> bool:
        """Record one round's test accuracy and return True iff the caller should stop.

        Improvement is strict: acc > best_acc + min_delta. On improvement,
        best_acc / best_round are updated and counter resets to 0. On
        non-improvement, counter increments by 1. Stopping fires when
        enabled=True and counter has reached patience.
        """
        if accuracy > self.best_acc + self.min_delta:
            self.best_acc = accuracy
            self.best_round = round_idx
            self.counter = 0
        else:
            self.counter += 1

        if self.enabled and self.counter >= self.patience:
            self.early_stopped = True
            self.stopped_at_round = round_idx
            return True
        return False


def run_experiment(
    strategy: Strategy,
    config: ScenarioConfig,
    seed: int,
    output_dir: str | None = None,
) -> ExperimentMetrics:
    """Run one experiment: strategy x scenario x seed.

    Args:
        strategy: The Strategy to evaluate.
        config: Scenario configuration.
        seed: Random seed.
        output_dir: Optional directory to save per-round results.

    Returns:
        ExperimentMetrics with all collected data.
    """
    _set_seed(seed)
    logger.info(f"Running {strategy.name} on {config.name} (seed={seed})")

    # Load data and partition
    train_data, train_labels, test_data, test_labels = load_cifar10()
    partitions = partition_dirichlet(
        train_data, train_labels,
        num_clients=config.num_clients,
        alpha=config.dirichlet_alpha,
        seed=seed,
    )

    # Create clients and server
    clients = _create_clients(config, partitions, seed)
    model = SimpleCNN()
    server = FLServer(
        model=model,
        clients=clients,
        test_data=torch.tensor(test_data, dtype=torch.float32),
        test_labels=torch.tensor(test_labels, dtype=torch.long),
        battery_depletion=config.battery_depletion,
        communication_budget=config.communication_budget,
    )

    metrics = ExperimentMetrics(
        strategy_name=strategy.name,
        scenario_name=config.name,
        seed=seed,
    )

    tracker = EarlyStoppingTracker(
        patience=config.patience,
        min_delta=config.min_delta,
        enabled=config.early_stopping_enabled,
    )

    rng = random.Random(seed)
    start_time = time.time()

    for round_idx in range(config.num_rounds):
        # Apply churn if configured
        if config.churn_rate > 0:
            _apply_churn(server.clients, config.churn_rate, rng)

        # Get state and decide
        state = server.get_state()
        decision = strategy.decide(state)

        # Execute round. Pass proximal_mu so strategies that request a
        # proximal term actually exercise it; agents and baselines default to
        # 0.0 on the decision, which is pass-through to vanilla SGD.
        round_result = server.run_round(decision, proximal_mu=decision.proximal_mu)

        # Collect orchestration metrics if available
        analysis_rounds = 0
        consensus = True
        num_messages = 0
        if hasattr(strategy, 'last_orchestration_outcome') and strategy.last_orchestration_outcome:
            outcome = strategy.last_orchestration_outcome
            analysis_rounds = outcome.analysis_rounds
            consensus = outcome.consensus_reached
            num_messages = len(outcome.messages)
            # Feature B: retain the full outcome for metric aggregation
            # (surfaces avg_negotiation_rounds in the summary).
            metrics.record_orchestration(outcome)

        round_metrics = RoundMetrics(
            round=round_idx,
            accuracy=round_result["accuracy"],
            loss=round_result["loss"],
            comm_cost=round_result["comm_cost"],
            energy_cost=round_result.get("energy_cost", 0.0),
            num_active=round_result.get("num_active", len(decision.active_clients)),
            topology=round_result.get("topology", decision.topology.value),
            active_clients=decision.active_clients,
            failed_clients=round_result.get("failed_clients", []),
            wasted_energy=round_result.get("wasted_energy", 0.0),
            analysis_rounds=analysis_rounds,
            consensus_reached=consensus,
            num_analysis_messages=num_messages,
        )
        metrics.add_round(round_metrics)

        # Log progress every 10 rounds
        if (round_idx + 1) % 10 == 0 or round_idx == 0:
            elapsed = time.time() - start_time
            logger.info(
                f"  Round {round_idx + 1}/{config.num_rounds}: "
                f"acc={round_result['accuracy']:.4f}, loss={round_result['loss']:.4f}, "
                f"topo={round_result.get('topology', '?')}, "
                f"elapsed={elapsed:.1f}s"
            )

        if tracker.update(round_idx, round_result["accuracy"]):
            logger.info(
                f"  Early stopping triggered at round {round_idx + 1}: "
                f"best_acc={tracker.best_acc:.4f} at round {tracker.best_round + 1}, "
                f"no strict improvement (min_delta={tracker.min_delta}) for "
                f"{tracker.patience} consecutive rounds"
            )
            break

    elapsed = time.time() - start_time

    metrics.early_stopped = tracker.early_stopped
    metrics.stopped_at_round = tracker.stopped_at_round
    # Bridge the tracker's internal `best_acc` to the metrics' external
    # `best_accuracy` field. The abbreviated name is an internal state
    # convention inside the tracker; the long name is the serialized
    # field read by comparison tools and paper tables.
    # best_round == -1 means no rounds ran (num_rounds=0 edge case). Emit
    # None for both fields rather than -1/-inf so downstream analysis sees
    # an unambiguous "no data".
    if tracker.best_round >= 0:
        metrics.best_accuracy = tracker.best_acc
        metrics.best_round = tracker.best_round

    logger.info(
        f"Finished {strategy.name} on {config.name} (seed={seed}): "
        f"final_acc={metrics.final_accuracy:.4f}, elapsed={elapsed:.1f}s"
    )

    # Save results if output_dir provided
    if output_dir:
        _save_results(metrics, output_dir)

    return metrics


def _save_results(metrics: ExperimentMetrics, output_dir: str):
    """Save experiment results to JSON files."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    fname = f"{metrics.strategy_name}_{metrics.scenario_name}_seed{metrics.seed}"

    # Summary
    with open(path / f"{fname}_summary.json", "w") as f:
        json.dump(metrics.summary(), f, indent=2)

    # Per-round data
    with open(path / f"{fname}_rounds.json", "w") as f:
        json.dump(metrics.per_round_data(), f, indent=2)


def run_all_experiments(
    strategies: list[Strategy],
    scenarios: list[ScenarioConfig],
    output_dir: str = "results",
    seeds: list[int] | None = None,
) -> list[ExperimentMetrics]:
    """Run all strategy x scenario x seed combinations.

    Args:
        strategies: List of strategies to evaluate.
        scenarios: List of scenarios to test.
        output_dir: Directory for results.
        seeds: Override seeds (default: use scenario's seeds).

    Returns:
        List of ExperimentMetrics for all runs.
    """
    all_results = []
    total = sum(len(seeds or s.seeds) for s in scenarios) * len(strategies)
    done = 0

    for scenario in scenarios:
        run_seeds = seeds or scenario.seeds
        for strategy in strategies:
            for seed in run_seeds:
                done += 1
                logger.info(f"\n{'='*60}")
                logger.info(f"Experiment {done}/{total}: {strategy.name} x {scenario.name} x seed={seed}")
                logger.info(f"{'='*60}")

                result = run_experiment(strategy, scenario, seed, output_dir)
                all_results.append(result)

    return all_results
