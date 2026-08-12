# src/experiment/metrics.py
"""Metrics collection for FL experiments.

Tracks per-round and aggregate metrics including orchestration-specific analytics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RoundMetrics:
    """Metrics for a single FL round."""
    round: int
    accuracy: float
    loss: float
    comm_cost: float
    energy_cost: float
    num_active: int
    topology: str
    active_clients: list[int] = field(default_factory=list)
    failed_clients: list[int] = field(default_factory=list)
    wasted_energy: float = 0.0

    # Orchestration metrics (only for JointFL strategies)
    analysis_rounds: int = 0
    consensus_reached: bool = True
    num_analysis_messages: int = 0


@dataclass
class ExperimentMetrics:
    """Aggregate metrics for one experiment run (one strategy x one scenario x one seed)."""
    strategy_name: str
    scenario_name: str
    seed: int
    rounds: list[RoundMetrics] = field(default_factory=list)

    # Early-stopping state (populated by run_experiment when the round loop exits)
    early_stopped: bool = False
    stopped_at_round: int | None = None
    best_accuracy: float | None = None
    best_round: int | None = None

    # Feature B: raw OrchestrationOutcome objects recorded per FL round.
    # Used to surface agent-level analytics (e.g. negotiation_rounds) that
    # aren't already flattened onto RoundMetrics. Populated by
    # record_orchestration() from the runner; stays empty for baselines.
    _orchestration_outcomes: list[Any] = field(default_factory=list)

    def add_round(self, metrics: RoundMetrics):
        self.rounds.append(metrics)

    def record_orchestration(self, outcome: Any) -> None:
        """Record an OrchestrationOutcome for later aggregation.

        Kept untyped (Any) to avoid a circular import of schemas into metrics;
        callers pass an OrchestrationOutcome and we only read duck-typed
        attributes (negotiation_rounds) in summary().
        """
        self._orchestration_outcomes.append(outcome)

    # --- Primary metrics ---

    @property
    def final_accuracy(self) -> float:
        return self.rounds[-1].accuracy if self.rounds else 0.0

    @property
    def final_loss(self) -> float:
        return self.rounds[-1].loss if self.rounds else float('inf')

    @property
    def total_comm_cost(self) -> float:
        return sum(r.comm_cost for r in self.rounds)

    @property
    def total_energy_cost(self) -> float:
        return sum(r.energy_cost for r in self.rounds)

    @property
    def total_wasted_energy(self) -> float:
        return sum(r.wasted_energy for r in self.rounds)

    @property
    def total_failed_clients(self) -> int:
        return sum(len(r.failed_clients) for r in self.rounds)

    @property
    def failure_rate(self) -> float:
        """Fraction of (round, client) pairs that failed.

        Denominator counts every (round, client) pair the strategy attempted
        to train in that round — successes (num_active) plus failures
        (len(failed_clients)). Returns 0.0 if no rounds have been recorded.
        """
        total_pairs = sum(r.num_active + len(r.failed_clients) for r in self.rounds)
        if total_pairs == 0:
            return 0.0
        return self.total_failed_clients / total_pairs

    def rounds_to_target(self, target: float) -> int | None:
        """Number of rounds to reach target accuracy. None if never reached."""
        for r in self.rounds:
            if r.accuracy >= target:
                return r.round + 1
        return None

    @property
    def accuracy_per_comm_byte(self) -> float:
        """Efficiency: accuracy gained per communication byte."""
        total_comm = self.total_comm_cost
        if total_comm == 0:
            return 0.0
        return self.final_accuracy / total_comm

    @property
    def accuracy_per_energy(self) -> float:
        """IoT efficiency: accuracy gained per energy unit."""
        total_energy = self.total_energy_cost
        if total_energy == 0:
            return 0.0
        return self.final_accuracy / total_energy

    # --- Secondary metrics ---

    @property
    def participation_fairness(self) -> float:
        """Jain's fairness index over client participation counts."""
        if not self.rounds:
            return 0.0
        counts: dict[int, int] = {}
        for r in self.rounds:
            for cid in r.active_clients:
                counts[cid] = counts.get(cid, 0) + 1
        if not counts:
            return 0.0
        values = list(counts.values())
        n = len(values)
        sum_x = sum(values)
        sum_x2 = sum(x * x for x in values)
        if sum_x2 == 0:
            return 0.0
        return (sum_x ** 2) / (n * sum_x2)

    # --- Orchestration metrics ---

    @property
    def avg_analysis_rounds(self) -> float:
        rounds = [r.analysis_rounds for r in self.rounds if r.analysis_rounds > 0]
        return sum(rounds) / len(rounds) if rounds else 0.0

    @property
    def consensus_rate(self) -> float:
        analysis_rounds = [r for r in self.rounds if r.analysis_rounds > 0]
        if not analysis_rounds:
            return 1.0
        return sum(1 for r in analysis_rounds if r.consensus_reached) / len(analysis_rounds)

    @property
    def total_analysis_messages(self) -> int:
        return sum(r.num_analysis_messages for r in self.rounds)

    # --- Topology distribution ---

    @property
    def topology_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {}
        for r in self.rounds:
            dist[r.topology] = dist.get(r.topology, 0) + 1
        return dist

    # --- Export ---

    def summary(self) -> dict[str, Any]:
        """Summary dict for logging/export."""
        return {
            "strategy": self.strategy_name,
            "scenario": self.scenario_name,
            "seed": self.seed,
            "num_rounds": len(self.rounds),
            "final_accuracy": round(self.final_accuracy, 4),
            "final_loss": round(self.final_loss, 4),
            "total_comm_bytes": self.total_comm_cost,
            "total_energy": round(self.total_energy_cost, 4),
            "total_wasted_energy": round(self.total_wasted_energy, 4),
            "total_failed_clients": self.total_failed_clients,
            "failure_rate": round(self.failure_rate, 4),
            "rounds_to_target": self.rounds_to_target(0.5),
            "accuracy_per_comm": self.accuracy_per_comm_byte,
            "accuracy_per_energy": self.accuracy_per_energy,
            "participation_fairness": round(self.participation_fairness, 4),
            "topology_distribution": self.topology_distribution,
            "avg_analysis_rounds": round(self.avg_analysis_rounds, 2),
            "avg_negotiation_rounds": (
                sum(getattr(o, "negotiation_rounds", 0) for o in self._orchestration_outcomes)
                / len(self._orchestration_outcomes)
            ) if self._orchestration_outcomes else 0.0,
            "consensus_rate": round(self.consensus_rate, 4),
            "early_stopped": self.early_stopped,
            "stopped_at_round": self.stopped_at_round,
            "best_accuracy": round(self.best_accuracy, 4) if self.best_accuracy is not None else None,
            "best_round": self.best_round,
            "total_analysis_messages": self.total_analysis_messages,
        }

    def per_round_data(self) -> list[dict[str, Any]]:
        """Per-round data for plotting."""
        return [
            {
                "round": r.round,
                "accuracy": r.accuracy,
                "loss": r.loss,
                "comm_cost": r.comm_cost,
                "energy_cost": r.energy_cost,
                "num_active": r.num_active,
                "topology": r.topology,
                "analysis_rounds": r.analysis_rounds,
                "consensus": r.consensus_reached,
            }
            for r in self.rounds
        ]
