# tests/test_metrics.py
"""Tests for metrics collection."""
import pytest
from src.experiment.metrics import ExperimentMetrics, RoundMetrics


def _make_metrics(num_rounds=5):
    m = ExperimentMetrics(strategy_name="TestStrat", scenario_name="test", seed=42)
    for i in range(num_rounds):
        m.add_round(RoundMetrics(
            round=i,
            accuracy=0.1 * (i + 1),
            loss=2.0 - 0.2 * i,
            comm_cost=1e6,
            energy_cost=0.1 * (i + 1),
            num_active=5,
            topology="star",
            active_clients=[0, 1, 2, 3, 4] if i % 2 == 0 else [5, 6, 7, 8, 9],
        ))
    return m


def test_final_accuracy():
    m = _make_metrics()
    assert m.final_accuracy == 0.5


def test_total_comm_cost():
    m = _make_metrics()
    assert m.total_comm_cost == 5e6


def test_rounds_to_target():
    m = _make_metrics()
    assert m.rounds_to_target(0.3) == 3  # round 2 has acc=0.3


def test_rounds_to_target_not_reached():
    m = _make_metrics()
    assert m.rounds_to_target(0.9) is None


def test_participation_fairness():
    m = _make_metrics()
    fairness = m.participation_fairness
    # 10 clients, half selected 3 times, half 2 times → close to 1.0
    assert 0.5 < fairness <= 1.0


def test_topology_distribution():
    m = _make_metrics()
    assert m.topology_distribution == {"star": 5}


def test_summary():
    m = _make_metrics()
    s = m.summary()
    assert s["strategy"] == "TestStrat"
    assert s["final_accuracy"] == 0.5
    assert "total_comm_bytes" in s


def test_total_energy_is_sum():
    m = _make_metrics()
    # energy values: 0.1, 0.2, 0.3, 0.4, 0.5
    expected = 0.1 + 0.2 + 0.3 + 0.4 + 0.5  # 1.5
    assert abs(m.total_energy_cost - expected) < 1e-6


def test_per_round_data():
    m = _make_metrics()
    data = m.per_round_data()
    assert len(data) == 5
    assert data[0]["round"] == 0


def test_round_metrics_tracks_failed_clients_and_wasted_energy():
    from src.experiment.metrics import RoundMetrics
    r = RoundMetrics(
        round=0, accuracy=0.5, loss=1.0,
        comm_cost=1e6, energy_cost=0.05, num_active=10,
        topology="star",
        failed_clients=[3, 7],
        wasted_energy=0.02,
    )
    assert r.failed_clients == [3, 7]
    assert r.wasted_energy == 0.02


def test_experiment_metrics_total_wasted_energy():
    from src.experiment.metrics import RoundMetrics, ExperimentMetrics
    exp = ExperimentMetrics(strategy_name="FedAvg", scenario_name="medium", seed=42)
    exp.add_round(RoundMetrics(
        round=0, accuracy=0.5, loss=1.0, comm_cost=1e6, energy_cost=0.05,
        num_active=10, topology="star", wasted_energy=0.02, failed_clients=[3],
    ))
    exp.add_round(RoundMetrics(
        round=1, accuracy=0.55, loss=0.9, comm_cost=1e6, energy_cost=0.05,
        num_active=10, topology="star", wasted_energy=0.01, failed_clients=[],
    ))
    assert exp.total_wasted_energy == pytest.approx(0.03)
    assert exp.total_failed_clients == 1  # only round 0 had 1 failure


def test_experiment_metrics_failure_rate():
    from src.experiment.metrics import RoundMetrics, ExperimentMetrics
    exp = ExperimentMetrics(strategy_name="FedAvg", scenario_name="medium", seed=42)
    exp.add_round(RoundMetrics(
        round=0, accuracy=0.5, loss=1.0, comm_cost=1e6, energy_cost=0.05,
        num_active=10, topology="star", failed_clients=[3, 7],
    ))
    exp.add_round(RoundMetrics(
        round=1, accuracy=0.55, loss=0.9, comm_cost=1e6, energy_cost=0.05,
        num_active=10, topology="star", failed_clients=[],
    ))
    # Total (active+failed) pairs: (10+2) + (10+0) = 22. Failures: 2.
    assert exp.failure_rate == pytest.approx(2 / 22)


def test_experiment_metrics_summary_includes_new_fields():
    from src.experiment.metrics import RoundMetrics, ExperimentMetrics
    exp = ExperimentMetrics(strategy_name="JointFL-Coupled", scenario_name="hard", seed=42)
    exp.add_round(RoundMetrics(
        round=0, accuracy=0.5, loss=1.0, comm_cost=1e6, energy_cost=0.05,
        num_active=30, topology="star", wasted_energy=0.0, failed_clients=[],
    ))
    summary = exp.summary()
    assert "total_wasted_energy" in summary
    assert "total_failed_clients" in summary
    assert "failure_rate" in summary
    assert summary["total_wasted_energy"] == 0.0
    assert summary["total_failed_clients"] == 0
    assert summary["failure_rate"] == 0.0


def test_experiment_metrics_summary_includes_early_stopping_fields():
    """After Task 2, summary() must emit the four early-stopping fields."""
    from src.experiment.metrics import RoundMetrics, ExperimentMetrics
    exp = ExperimentMetrics(strategy_name="JointFL-Coupled", scenario_name="hard", seed=42)
    exp.add_round(RoundMetrics(
        round=0, accuracy=0.5, loss=1.0, comm_cost=1e6, energy_cost=0.05,
        num_active=30, topology="star", wasted_energy=0.0, failed_clients=[],
    ))

    # Populate the early-stopping fields directly (Task 4 wires the tracker).
    exp.early_stopped = True
    exp.stopped_at_round = 23
    exp.best_accuracy = 0.634
    exp.best_round = 17

    summary = exp.summary()
    assert summary["early_stopped"] is True
    assert summary["stopped_at_round"] == 23
    assert summary["best_accuracy"] == 0.634
    assert summary["best_round"] == 17
