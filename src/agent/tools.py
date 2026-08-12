# src/agent/tools.py
"""FunctionTool wrappers for specialist agents.

These functions are designed to be wrapped by CAMEL-AI FunctionTool.
Each has explicit type hints and docstrings so CAMEL can auto-generate
the OpenAI tool schema.
"""
from __future__ import annotations

from src.fl.resources import (
    compute_communication_cost as _compute_comm_cost,
    compute_total_client_energy as _compute_total_energy,
    MODEL_SIZE_BYTES,
)
from src.agent.schemas import TopologyType


def _safe_float(value: float | None, default: float) -> float:
    """Parse floats from tool inputs while tolerating nulls."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: int | None, default: int) -> int:
    """Parse ints from tool inputs while tolerating nulls."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def estimate_communication_cost(
    topology: str,
    num_clients: int,
    compression_ratio: float = 1.0,
    num_aggregators: int = 1,
) -> str:
    """Estimate total communication cost (bytes) for one FL round.

    Args:
        topology: One of 'star', 'hierarchical', 'ring', 'peer_to_peer'.
        num_clients: Number of selected clients.
        compression_ratio: Model compression ratio (0-1, where 1 = no compression).
        num_aggregators: Number of aggregator nodes (only for hierarchical).

    Returns:
        String description of the estimated communication cost in bytes.
    """
    try:
        topo = TopologyType(topology)
    except ValueError:
        return f"Error: unknown topology '{topology}'. Use star/hierarchical/ring/peer_to_peer."

    clients = max(0, _safe_int(num_clients, 0))
    compression = min(1.0, max(0.01, _safe_float(compression_ratio, 1.0)))
    aggregators = max(1, _safe_int(num_aggregators, 1))

    cost = _compute_comm_cost(topo, MODEL_SIZE_BYTES, clients, compression, aggregators)
    cost_mb = cost / 1e6
    return f"Communication cost for {topology} with {clients} clients (compression={compression}): {cost:.0f} bytes ({cost_mb:.1f} MB)"


def estimate_client_energy(
    local_epochs: int,
    compute_capability: float,
    bandwidth_mbps: float,
    compression_ratio: float = 1.0,
) -> str:
    """Estimate total energy cost for one client in one FL round.

    Args:
        local_epochs: Number of local training epochs (1-20).
        compute_capability: Client's compute capability (higher = faster).
        bandwidth_mbps: Client's bandwidth in Mbps.
        compression_ratio: Model compression ratio (0-1).

    Returns:
        String description of estimated energy as fraction of full battery.
    """
    epochs = max(1, _safe_int(local_epochs, 1))
    compute = max(0.1, _safe_float(compute_capability, 1.0))
    bandwidth = max(0.1, _safe_float(bandwidth_mbps, 10.0))
    compression = min(1.0, max(0.01, _safe_float(compression_ratio, 1.0)))
    comm_bytes = MODEL_SIZE_BYTES * compression * 2
    energy = _compute_total_energy(epochs, compute, comm_bytes, bandwidth)
    return f"Energy for {epochs} epochs (compute={compute}, bw={bandwidth} Mbps, compress={compression}): {energy:.4f} battery fraction"


def check_battery_feasibility(
    battery: float,
    local_epochs: int,
    compute_capability: float,
    bandwidth_mbps: float,
    compression_ratio: float = 1.0,
) -> str:
    """Check if a client has enough battery for the proposed workload.

    Args:
        battery: Current battery level (0-1).
        local_epochs: Proposed number of local epochs.
        compute_capability: Client's compute capability.
        bandwidth_mbps: Client's bandwidth in Mbps.
        compression_ratio: Model compression ratio (0-1).

    Returns:
        String indicating feasibility and remaining battery after round.
    """
    battery_level = _safe_float(battery, 0.0)
    epochs = max(1, _safe_int(local_epochs, 1))
    compute = max(0.1, _safe_float(compute_capability, 1.0))
    bandwidth = max(0.1, _safe_float(bandwidth_mbps, 10.0))
    compression = min(1.0, max(0.01, _safe_float(compression_ratio, 1.0)))

    comm_bytes = MODEL_SIZE_BYTES * compression * 2
    energy = _compute_total_energy(epochs, compute, comm_bytes, bandwidth)
    remaining = battery_level - energy
    if remaining >= 0:
        return f"FEASIBLE: battery {battery_level:.3f} - energy {energy:.4f} = {remaining:.3f} remaining"
    else:
        return f"INFEASIBLE: battery {battery_level:.3f} < energy {energy:.4f} (deficit: {-remaining:.4f})"


def evaluate_aggregation_scheme(
    client_ids: list[int],
    client_losses: list[float],
    client_sizes: list[int],
    scheme: str,
) -> dict:
    """Return per-client normalized aggregation weights under the requested scheme.

    Supported schemes:
    - "uniform": 1/N weight per client (treats all equally)
    - "data_size": proportional to client.data_size (standard FedAvg default)
    - "loss_weighted": proportional to local_eval_loss (higher loss = more weight)

    Unknown schemes fall back to uniform.

    Used by the AggregationAgent to compare candidate weighting strategies
    before committing to one in its ConstraintAnalysis output.
    """
    if not (len(client_ids) == len(client_losses) == len(client_sizes)):
        raise ValueError(
            f"client_ids, client_losses, and client_sizes must have equal length "
            f"(got {len(client_ids)}, {len(client_losses)}, {len(client_sizes)})"
        )

    n = len(client_ids)
    if n == 0:
        return {"weights": {}, "scheme": scheme}

    if scheme == "uniform":
        raw = {cid: 1.0 / n for cid in client_ids}
    elif scheme == "data_size":
        total_size = sum(client_sizes)
        if total_size <= 0:
            raw = {cid: 1.0 / n for cid in client_ids}
        else:
            raw = {
                cid: size / total_size
                for cid, size in zip(client_ids, client_sizes)
            }
    elif scheme == "loss_weighted":
        total_loss = sum(max(0.0, l) for l in client_losses)
        if total_loss <= 0:
            raw = {cid: 1.0 / n for cid in client_ids}
        else:
            raw = {
                cid: max(0.0, l) / total_loss
                for cid, l in zip(client_ids, client_losses)
            }
    else:
        raw = {cid: 1.0 / n for cid in client_ids}

    return {"weights": raw, "scheme": scheme}


def safe_epoch_budget(
    client_id: int,
    predicted_failures_by_threshold: dict[int, list[int]],
) -> int | None:
    """Return the highest epoch budget k at which the given client is predicted safe.

    Feature A helper. Given the multi-threshold failure dict from
    FLState.predicted_failures_by_threshold, returns the largest k (from the
    dict keys) such that client_id is NOT in predicted_failures_by_threshold[k].
    Returns None if the client fails at every available threshold.

    Args:
        client_id: the client ID to check.
        predicted_failures_by_threshold: dict keyed by epoch budget; values are
            lists of client IDs predicted to fail at that budget. Typically
            {2: [...], 3: [...], 5: [...]} as populated by the FL server.

    Returns:
        Highest k from the dict where client_id is safe, or None if unsafe
        at every threshold. Returns None if the dict is empty.
    """
    if not predicted_failures_by_threshold:
        return None
    safe_ks = [k for k, fails in predicted_failures_by_threshold.items() if client_id not in fails]
    return max(safe_ks) if safe_ks else None
