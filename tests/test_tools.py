# tests/test_tools.py
"""Tests for agent FunctionTool wrappers."""
import pytest
from src.agent.tools import (
    estimate_communication_cost,
    estimate_client_energy,
    check_battery_feasibility,
)


def test_estimate_comm_cost_star():
    result = estimate_communication_cost("star", 10, 1.0)
    assert "bytes" in result
    assert "star" in result


def test_estimate_comm_cost_invalid_topology():
    result = estimate_communication_cost("invalid", 5)
    assert "Error" in result


def test_estimate_comm_cost_tolerates_none_defaults():
    result = estimate_communication_cost("star", 10, None, None)
    assert "80000000" in result


def test_estimate_client_energy():
    result = estimate_client_energy(5, 1.0, 10.0, 1.0)
    assert "battery fraction" in result
    assert "0.0314" in result



def test_check_battery_feasible():
    result = check_battery_feasibility(0.8, 5, 1.0, 10.0, 1.0)
    assert "FEASIBLE" in result
    assert "0.769" in result


def test_check_battery_infeasible():
    result = check_battery_feasibility(0.001, 20, 0.5, 1.0, 1.0)
    assert "INFEASIBLE" in result


def test_evaluate_aggregation_scheme_uniform():
    from src.agent.tools import evaluate_aggregation_scheme
    out = evaluate_aggregation_scheme(
        client_ids=[0, 1, 2],
        client_losses=[1.0, 2.0, 0.5],
        client_sizes=[100, 200, 300],
        scheme="uniform",
    )
    assert out["weights"][0] == pytest.approx(1/3)
    assert out["weights"][1] == pytest.approx(1/3)
    assert out["weights"][2] == pytest.approx(1/3)
    assert sum(out["weights"].values()) == pytest.approx(1.0)


def test_evaluate_aggregation_scheme_data_size():
    from src.agent.tools import evaluate_aggregation_scheme
    out = evaluate_aggregation_scheme(
        client_ids=[0, 1, 2],
        client_losses=[1.0, 2.0, 0.5],
        client_sizes=[100, 200, 300],
        scheme="data_size",
    )
    assert out["weights"][0] == pytest.approx(100/600)
    assert out["weights"][1] == pytest.approx(200/600)
    assert out["weights"][2] == pytest.approx(300/600)


def test_evaluate_aggregation_scheme_loss_weighted():
    from src.agent.tools import evaluate_aggregation_scheme
    out = evaluate_aggregation_scheme(
        client_ids=[0, 1, 2],
        client_losses=[1.0, 2.0, 1.0],
        client_sizes=[100, 200, 300],
        scheme="loss_weighted",
    )
    total = 1.0 + 2.0 + 1.0
    assert out["weights"][0] == pytest.approx(1.0 / total)
    assert out["weights"][1] == pytest.approx(2.0 / total)
    assert out["weights"][2] == pytest.approx(1.0 / total)


def test_evaluate_aggregation_scheme_empty_client_list():
    from src.agent.tools import evaluate_aggregation_scheme
    out = evaluate_aggregation_scheme(
        client_ids=[],
        client_losses=[],
        client_sizes=[],
        scheme="data_size",
    )
    assert out["weights"] == {}
    assert out["scheme"] == "data_size"


def test_evaluate_aggregation_scheme_zero_total_falls_back_to_uniform():
    """If all data_sizes are zero, fall back to uniform rather than divide by zero."""
    from src.agent.tools import evaluate_aggregation_scheme
    out = evaluate_aggregation_scheme(
        client_ids=[0, 1],
        client_losses=[1.0, 2.0],
        client_sizes=[0, 0],
        scheme="data_size",
    )
    assert out["weights"][0] == pytest.approx(0.5)
    assert out["weights"][1] == pytest.approx(0.5)


def test_evaluate_aggregation_scheme_rejects_mismatched_list_lengths():
    """Mismatched input lengths must raise ValueError rather than silently
    truncating via zip, which would otherwise drop clients and produce weights
    that do not sum to 1 across the full client set."""
    from src.agent.tools import evaluate_aggregation_scheme
    with pytest.raises(ValueError):
        evaluate_aggregation_scheme(
            client_ids=[0, 1, 2],
            client_losses=[1.0, 2.0],   # short by one
            client_sizes=[100, 200, 300],
            scheme="data_size",
        )
    with pytest.raises(ValueError):
        evaluate_aggregation_scheme(
            client_ids=[0, 1],
            client_losses=[1.0, 2.0],
            client_sizes=[100, 200, 300],  # long by one
            scheme="loss_weighted",
        )
