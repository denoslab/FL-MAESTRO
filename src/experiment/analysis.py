# src/experiment/analysis.py
"""Analysis and plotting for experiment results.

Generates tables and figures for the GlobeCom paper:
- Convergence curves
- Main results table
- Ablation comparison
- Topology distribution
- Debate analytics
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.experiment.metrics import ExperimentMetrics

logger = logging.getLogger(__name__)

# Defer matplotlib import to avoid issues in headless environments
_plt = None


def _get_plt():
    global _plt
    if _plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _plt = plt
    return _plt


def aggregate_over_seeds(
    results: list[ExperimentMetrics],
    strategy_name: str,
    scenario_name: str,
) -> dict[str, Any]:
    """Aggregate metrics over seeds for one strategy x scenario."""
    matching = [
        r for r in results
        if r.strategy_name == strategy_name and r.scenario_name == scenario_name
    ]
    if not matching:
        return {}

    accs = [r.final_accuracy for r in matching]
    comm = [r.total_comm_cost for r in matching]
    energy = [r.total_energy_cost for r in matching]
    fairness = [r.participation_fairness for r in matching]
    analysis_rnds = [r.avg_analysis_rounds for r in matching]
    consensus = [r.consensus_rate for r in matching]

    # Rounds to target (handle None)
    rtt = [r.rounds_to_target(0.5) for r in matching]
    rtt_valid = [x for x in rtt if x is not None]

    return {
        "strategy": strategy_name,
        "scenario": scenario_name,
        "num_seeds": len(matching),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "comm_mean": float(np.mean(comm)),
        "comm_std": float(np.std(comm)),
        "energy_mean": float(np.mean(energy)),
        "energy_std": float(np.std(energy)),
        "fairness_mean": float(np.mean(fairness)),
        "rounds_to_target_mean": float(np.mean(rtt_valid)) if rtt_valid else None,
        "rounds_to_target_std": float(np.std(rtt_valid)) if rtt_valid else None,
        "analysis_rounds_mean": float(np.mean(analysis_rnds)),
        "consensus_rate_mean": float(np.mean(consensus)),
    }


def print_results_table(
    results: list[ExperimentMetrics],
    scenario_name: str,
):
    """Print a formatted results table for one scenario."""
    strategies = sorted(set(r.strategy_name for r in results if r.scenario_name == scenario_name))

    header = f"{'Strategy':<25} {'Accuracy':>12} {'Comm (MB)':>12} {'Energy':>10} {'RTT':>8} {'Fairness':>10}"
    print(f"\n{'=' * 80}")
    print(f"Scenario: {scenario_name}")
    print(f"{'=' * 80}")
    print(header)
    print("-" * 80)

    for strat in strategies:
        agg = aggregate_over_seeds(results, strat, scenario_name)
        if not agg:
            continue
        rtt_str = f"{agg['rounds_to_target_mean']:.0f}" if agg['rounds_to_target_mean'] else "N/A"
        print(
            f"{strat:<25} "
            f"{agg['accuracy_mean']:.4f}±{agg['accuracy_std']:.4f} "
            f"{agg['comm_mean']/1e6:>8.1f}±{agg['comm_std']/1e6:.1f} "
            f"{agg['energy_mean']:>8.2f} "
            f"{rtt_str:>8} "
            f"{agg['fairness_mean']:>10.4f}"
        )


def plot_convergence(
    results: list[ExperimentMetrics],
    scenario_name: str,
    output_path: str | None = None,
):
    """Plot convergence curves (accuracy vs round) for all strategies in a scenario."""
    plt = _get_plt()

    strategies = sorted(set(r.strategy_name for r in results if r.scenario_name == scenario_name))
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for strat in strategies:
        matching = [r for r in results if r.strategy_name == strat and r.scenario_name == scenario_name]
        if not matching:
            continue

        # Average over seeds
        max_rounds = max(len(r.rounds) for r in matching)
        acc_matrix = np.zeros((len(matching), max_rounds))
        for i, r in enumerate(matching):
            for j, rm in enumerate(r.rounds):
                acc_matrix[i, j] = rm.accuracy

        mean_acc = np.mean(acc_matrix, axis=0)
        std_acc = np.std(acc_matrix, axis=0)
        rounds = np.arange(max_rounds)

        ax.plot(rounds, mean_acc, label=strat)
        ax.fill_between(rounds, mean_acc - std_acc, mean_acc + std_acc, alpha=0.15)

    ax.set_xlabel("Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(f"Convergence — {scenario_name}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved convergence plot to {output_path}")
    plt.close()


def plot_ablation(
    results: list[ExperimentMetrics],
    scenario_name: str,
    output_path: str | None = None,
):
    """Plot ablation comparison: Single vs Independent vs Coupled."""
    plt = _get_plt()

    ablation_names = ["JointFL-Single", "JointFL-Independent", "JointFL-Coupled"]
    present = [n for n in ablation_names if any(
        r.strategy_name == n and r.scenario_name == scenario_name for r in results
    )]

    if len(present) < 2:
        logger.warning(f"Not enough ablation variants for {scenario_name}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Bar data
    accs, comms, energies = [], [], []
    for strat in present:
        agg = aggregate_over_seeds(results, strat, scenario_name)
        accs.append((agg["accuracy_mean"], agg["accuracy_std"]))
        comms.append((agg["comm_mean"] / 1e6, agg["comm_std"] / 1e6))
        energies.append((agg["energy_mean"], agg["energy_std"]))

    x = np.arange(len(present))
    short_names = [n.replace("JointFL-", "") for n in present]

    # Accuracy
    axes[0].bar(x, [a[0] for a in accs], yerr=[a[1] for a in accs], capsize=4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylabel("Final Accuracy")
    axes[0].set_title("Accuracy")

    # Communication
    axes[1].bar(x, [c[0] for c in comms], yerr=[c[1] for c in comms], capsize=4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].set_ylabel("Comm Cost (MB)")
    axes[1].set_title("Communication")

    # Energy
    axes[2].bar(x, [e[0] for e in energies], yerr=[e[1] for e in energies], capsize=4)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_names)
    axes[2].set_ylabel("Energy Cost")
    axes[2].set_title("Energy")

    fig.suptitle(f"Ablation Study — {scenario_name}", fontsize=12)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved ablation plot to {output_path}")
    plt.close()


def plot_topology_distribution(
    results: list[ExperimentMetrics],
    scenario_name: str,
    output_path: str | None = None,
):
    """Plot topology usage distribution across strategies."""
    plt = _get_plt()

    strategies = sorted(set(r.strategy_name for r in results if r.scenario_name == scenario_name))
    topo_names = ["star", "hierarchical", "ring", "peer_to_peer"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(strategies))
    width = 0.2

    for i, topo in enumerate(topo_names):
        counts = []
        for strat in strategies:
            matching = [r for r in results if r.strategy_name == strat and r.scenario_name == scenario_name]
            total = sum(r.topology_distribution.get(topo, 0) for r in matching)
            total_rounds = sum(len(r.rounds) for r in matching)
            counts.append(total / max(total_rounds, 1))
        ax.bar(x + i * width, counts, width, label=topo)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(strategies, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Fraction of Rounds")
    ax.set_title(f"Topology Distribution — {scenario_name}")
    ax.legend()

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_all_results(results: list[ExperimentMetrics], output_dir: str):
    """Save aggregate results to JSON."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    scenarios = sorted(set(r.scenario_name for r in results))
    strategies = sorted(set(r.strategy_name for r in results))

    all_agg = []
    for scenario in scenarios:
        for strategy in strategies:
            agg = aggregate_over_seeds(results, strategy, scenario)
            if agg:
                all_agg.append(agg)

    with open(path / "aggregate_results.json", "w") as f:
        json.dump(all_agg, f, indent=2, default=str)

    logger.info(f"Saved aggregate results to {path / 'aggregate_results.json'}")
