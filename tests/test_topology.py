# tests/test_topology.py
import pytest
import torch
from src.fl.topology import aggregate_star, aggregate_hierarchical, aggregate_ring, aggregate_peer_to_peer, aggregate
from src.agent.schemas import TopologyType


def _make_state_dicts(n, dim=10):
    """Create n state dicts with random 'weight' tensors."""
    return {i: {"weight": torch.randn(dim)} for i in range(n)}


def test_star_aggregation_averages():
    updates = _make_state_dicts(3, dim=4)
    data_sizes = {0: 100, 1: 100, 2: 100}
    result = aggregate_star(updates, data_sizes)
    expected = (updates[0]["weight"] + updates[1]["weight"] + updates[2]["weight"]) / 3
    assert torch.allclose(result["weight"], expected, atol=1e-5)


def test_star_weighted_by_data_size():
    updates = {0: {"w": torch.tensor([1.0])}, 1: {"w": torch.tensor([3.0])}}
    data_sizes = {0: 100, 1: 300}
    result = aggregate_star(updates, data_sizes)
    expected = (1.0 * 100 + 3.0 * 300) / 400
    assert torch.allclose(result["w"], torch.tensor([expected]), atol=1e-5)


def test_hierarchical_produces_result():
    updates = _make_state_dicts(4, dim=4)
    data_sizes = {0: 100, 1: 100, 2: 100, 3: 100}
    agg_map = {0: [1], 2: [3]}
    result = aggregate_hierarchical(updates, data_sizes, agg_map)
    assert "weight" in result


def test_ring_produces_result():
    updates = _make_state_dicts(3, dim=4)
    data_sizes = {0: 100, 1: 100, 2: 100}
    result = aggregate_ring(updates, data_sizes, order=[0, 1, 2])
    assert "weight" in result


def test_dispatch_aggregate():
    updates = _make_state_dicts(3, dim=4)
    data_sizes = {0: 100, 1: 100, 2: 100}
    result = aggregate(TopologyType.STAR, updates, data_sizes)
    assert "weight" in result


def test_weighted_average_uses_custom_weights_when_provided():
    import torch
    from src.fl.topology import _weighted_average
    state_dicts = {
        0: {"w": torch.tensor([0.0])},
        1: {"w": torch.tensor([10.0])},
    }
    data_sizes = {0: 100, 1: 100}  # equal data
    # With custom weights favoring client 1, result should skew toward 10
    custom = {0: 0.1, 1: 0.9}
    result = _weighted_average(state_dicts, data_sizes, client_ids=[0, 1], custom_weights=custom)
    assert result["w"].item() == pytest.approx(9.0, abs=1e-5)


def test_weighted_average_falls_back_to_data_size_when_no_custom_weights():
    import torch
    from src.fl.topology import _weighted_average
    state_dicts = {
        0: {"w": torch.tensor([0.0])},
        1: {"w": torch.tensor([10.0])},
    }
    data_sizes = {0: 100, 1: 100}
    result = _weighted_average(state_dicts, data_sizes, client_ids=[0, 1])
    assert result["w"].item() == pytest.approx(5.0, abs=1e-5)


def test_aggregate_star_forwards_aggregation_weights():
    import torch
    from src.fl.topology import aggregate
    from src.agent.schemas import TopologyType
    updates = {
        0: {"w": torch.tensor([0.0])},
        1: {"w": torch.tensor([10.0])},
    }
    data_sizes = {0: 100, 1: 100}
    custom = {0: 0.25, 1: 0.75}
    result = aggregate(
        TopologyType.STAR, updates, data_sizes,
        aggregation_weights=custom,
    )
    assert result["w"].item() == pytest.approx(7.5, abs=1e-5)


def test_weighted_average_falls_back_to_uniform_when_custom_weights_sum_nonpositive():
    """Defensive branch: if an agent emits all-zero custom weights, we fall
    back to uniform weighting rather than crashing with a division error."""
    from src.fl.topology import _weighted_average
    state_dicts = {
        0: {"w": torch.tensor([0.0])},
        1: {"w": torch.tensor([10.0])},
    }
    data_sizes = {0: 100, 1: 300}  # unequal data — proves we did NOT fall back to data_size
    custom = {0: 0.0, 1: 0.0}
    result = _weighted_average(state_dicts, data_sizes, client_ids=[0, 1], custom_weights=custom)
    # Uniform fallback: (0.0 + 10.0) / 2 = 5.0
    assert result["w"].item() == pytest.approx(5.0, abs=1e-5)


def test_aggregate_ring_ignores_aggregation_weights():
    """Ring aggregation intentionally ignores aggregation_weights because a
    per-client global weight does not map cleanly onto per-pair mixing ratios.
    Supplying custom weights must produce the same result as the data-size path."""
    updates = {
        0: {"w": torch.tensor([0.0])},
        1: {"w": torch.tensor([10.0])},
        2: {"w": torch.tensor([20.0])},
    }
    data_sizes = {0: 100, 1: 200, 2: 300}
    order = [0, 1, 2]
    baseline = aggregate(TopologyType.RING, updates, data_sizes, ring_order=order)
    with_weights = aggregate(
        TopologyType.RING, updates, data_sizes, ring_order=order,
        aggregation_weights={0: 0.8, 1: 0.1, 2: 0.1},
    )
    assert with_weights["w"].item() == pytest.approx(baseline["w"].item(), abs=1e-5)
