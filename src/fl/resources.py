# src/fl/resources.py
"""Energy and communication cost functions for FL simulation."""
from src.agent.schemas import TopologyType

MODEL_SIZE_BYTES = 4_000_000  # ~4MB CNN model (CIFAR-10 SimpleCNN)
ENERGY_PER_EPOCH_BASE = 0.005  # base energy per epoch (fraction of full battery)
ENERGY_PER_BYTE_TX = 1e-10     # energy per byte transmitted


def compute_energy_cost(
    local_epochs: int,
    compute_capability: float,
    model_size: int = MODEL_SIZE_BYTES,
) -> float:
    """Energy cost of local training. Returns fraction of battery consumed."""
    return local_epochs * ENERGY_PER_EPOCH_BASE / compute_capability


def compute_communication_cost(
    topology: TopologyType,
    model_size: int,
    num_active: int,
    compression_ratio: float,
    num_aggregators: int = 1,
) -> float:
    """Total bytes transmitted for one round under given topology."""
    effective_size = model_size * compression_ratio

    if topology == TopologyType.STAR:
        return effective_size * num_active * 2

    elif topology == TopologyType.HIERARCHICAL:
        client_to_agg = effective_size * num_active
        agg_to_server = effective_size * num_aggregators
        server_to_agg = effective_size * num_aggregators
        agg_to_client = effective_size * num_active
        return client_to_agg + agg_to_server + server_to_agg + agg_to_client

    elif topology == TopologyType.RING:
        return effective_size * num_active * 2

    elif topology == TopologyType.PEER_TO_PEER:
        k = min(3, num_active - 1) if num_active > 1 else 0
        return effective_size * num_active * k

    return effective_size * num_active * 2  # fallback


def compute_communication_energy(
    comm_bytes: float,
    bandwidth: float,
) -> float:
    """Energy cost of transmitting comm_bytes at given bandwidth (Mbps)."""
    bandwidth_bytes_per_sec = bandwidth * 1e6 / 8
    time_seconds = comm_bytes / bandwidth_bytes_per_sec if bandwidth_bytes_per_sec > 0 else float('inf')
    return time_seconds * 0.001


def compute_total_client_energy(
    local_epochs: int,
    compute_capability: float,
    comm_bytes_per_client: float,
    bandwidth: float,
) -> float:
    """Total energy for one client in one round (compute + communication)."""
    compute = compute_energy_cost(local_epochs, compute_capability)
    comm = compute_communication_energy(comm_bytes_per_client, bandwidth)
    return compute + comm


def predict_client_failure(
    battery: float,
    compute_capability: float,
    local_epochs: int,
    comm_bytes_per_client: float,
    bandwidth: float,
) -> bool:
    """Return True if the client cannot safely complete the given workload.

    Wraps compute_total_client_energy with a strict comparison against battery.
    Used by the ResourceAgent to pre-filter risky clients from active_clients,
    and by the FLServer to simulate mid-round failures for naive baselines.
    """
    energy_needed = compute_total_client_energy(
        local_epochs, compute_capability, comm_bytes_per_client, bandwidth
    )
    return energy_needed > battery
