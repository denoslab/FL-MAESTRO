"""Tests for Feature B metric surfacing in ExperimentMetrics."""
import pytest
from src.experiment.metrics import ExperimentMetrics
from src.agent.schemas import (
    OrchestrationOutcome, JointFLDecision, TopologyType, TopologyConfig,
)


def _mk_decision():
    return JointFLDecision(
        active_clients=[],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={},
    )


def test_experiment_metrics_tracks_negotiation_rounds():
    m = ExperimentMetrics(strategy_name="JointFL-Coupled++", scenario_name="hard", seed=42)
    # Simulate 3 FL rounds where negotiation fired twice.
    for neg_rounds in [0, 1, 1]:
        outcome = OrchestrationOutcome(
            decision=_mk_decision(),
            analysis_rounds=2,
            negotiation_rounds=neg_rounds,
        )
        m.record_orchestration(outcome)
    summary = m.summary()
    # The average should be 2/3.
    assert summary["avg_negotiation_rounds"] == pytest.approx(2 / 3)


def test_experiment_metrics_avg_negotiation_rounds_default_zero():
    m = ExperimentMetrics(strategy_name="FedAvg", scenario_name="hard", seed=42)
    summary = m.summary()
    assert summary.get("avg_negotiation_rounds", 0.0) == 0.0
