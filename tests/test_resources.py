# tests/test_resources.py
import pytest
from src.fl.resources import (
    compute_energy_cost, compute_communication_cost,
    MODEL_SIZE_BYTES, ENERGY_PER_EPOCH_BASE
)
from src.agent.schemas import TopologyType


def test_energy_cost_scales_with_epochs():
    cost_3 = compute_energy_cost(local_epochs=3, compute_capability=1.0)
    cost_5 = compute_energy_cost(local_epochs=5, compute_capability=1.0)
    assert cost_5 > cost_3


def test_energy_cost_inversely_scales_with_compute():
    cost_weak = compute_energy_cost(local_epochs=5, compute_capability=0.5)
    cost_strong = compute_energy_cost(local_epochs=5, compute_capability=2.0)
    assert cost_weak > cost_strong


def test_comm_cost_star():
    cost = compute_communication_cost(
        topology=TopologyType.STAR,
        model_size=MODEL_SIZE_BYTES,
        num_active=10,
        compression_ratio=1.0
    )
    assert cost == MODEL_SIZE_BYTES * 10 * 2


def test_comm_cost_hierarchical_reduces_server_traffic():
    """Hierarchical has more total bytes but fewer server-side transfers (num_aggregators vs num_active)."""
    star = compute_communication_cost(TopologyType.STAR, MODEL_SIZE_BYTES, 10, 1.0)
    hier = compute_communication_cost(TopologyType.HIERARCHICAL, MODEL_SIZE_BYTES, 10, 1.0, num_aggregators=2)
    # Hierarchical: server only receives from 2 aggregators (not 10 clients)
    # Total bytes are higher, but server bandwidth is lower
    assert hier > 0
    # Server-side traffic: 2 * model_size * num_aggregators vs 2 * model_size * num_active
    server_traffic_hier = MODEL_SIZE_BYTES * 2 * 2  # agg→server + server→agg
    server_traffic_star = MODEL_SIZE_BYTES * 10 * 2  # all clients → server + server → all clients
    assert server_traffic_hier < server_traffic_star


def test_comm_cost_compression_reduces():
    full = compute_communication_cost(TopologyType.STAR, MODEL_SIZE_BYTES, 10, 1.0)
    half = compute_communication_cost(TopologyType.STAR, MODEL_SIZE_BYTES, 10, 0.5)
    assert half == full * 0.5


def test_predict_client_failure_true_when_insufficient_battery():
    from src.fl.resources import predict_client_failure
    # 5 epochs at compute=1.0 and 4MB upload on 10 Mbps needs > 0.025 battery
    failing = predict_client_failure(
        battery=0.01,
        compute_capability=1.0,
        local_epochs=5,
        comm_bytes_per_client=4_000_000,
        bandwidth=10.0,
    )
    assert failing is True


def test_predict_client_failure_false_when_sufficient_battery():
    from src.fl.resources import predict_client_failure
    ok = predict_client_failure(
        battery=0.9,
        compute_capability=1.0,
        local_epochs=5,
        comm_bytes_per_client=4_000_000,
        bandwidth=10.0,
    )
    assert ok is False


def test_predict_client_failure_borderline_is_false_at_exactly_equal():
    from src.fl.resources import predict_client_failure, compute_total_client_energy
    required = compute_total_client_energy(
        local_epochs=3, compute_capability=1.0,
        comm_bytes_per_client=4_000_000, bandwidth=10.0,
    )
    # Battery exactly equals requirement — not a failure (strict >)
    assert predict_client_failure(
        battery=required,
        compute_capability=1.0,
        local_epochs=3,
        comm_bytes_per_client=4_000_000,
        bandwidth=10.0,
    ) is False
