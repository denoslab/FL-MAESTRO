# src/fl/topology.py
"""Topology-specific aggregation for FL."""
from __future__ import annotations
import torch
from src.agent.schemas import TopologyType


def _weighted_average(
    state_dicts: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    client_ids: list[int] | None = None,
    custom_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Weighted average of state dicts.

    If `custom_weights` is provided and covers every client_id, use those
    weights (normalized to sum to 1). Otherwise fall back to data-size
    weighting (standard FedAvg behavior).
    """
    if client_ids is None:
        client_ids = list(state_dicts.keys())

    if custom_weights is not None and all(cid in custom_weights for cid in client_ids):
        weight_sum = sum(custom_weights[cid] for cid in client_ids)
        if weight_sum <= 0:
            weights = {cid: 1.0 / len(client_ids) for cid in client_ids}
        else:
            weights = {cid: custom_weights[cid] / weight_sum for cid in client_ids}
    else:
        total = sum(data_sizes[cid] for cid in client_ids)
        if total == 0:
            total = 1
        weights = {cid: data_sizes[cid] / total for cid in client_ids}

    result = {}
    first = state_dicts[client_ids[0]]
    for key in first:
        result[key] = sum(
            state_dicts[cid][key].float() * weights[cid]
            for cid in client_ids
        )
    return result


def aggregate_star(
    updates: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    aggregation_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Star topology: all clients -> server. Weighted FedAvg."""
    return _weighted_average(updates, data_sizes, custom_weights=aggregation_weights)


def aggregate_hierarchical(
    updates: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    aggregator_map: dict[int, list[int]],
    aggregation_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Hierarchical: clients -> local aggregators -> server.
    aggregator_map: {aggregator_id: [child_ids]}

    `aggregation_weights` affect ONLY the inner pass (client -> aggregator
    within each group). The outer pass (aggregator -> server) always uses
    aggregator-group data sizes, because the aggregator updates no longer
    correspond to individual clients the LLM can reason about.
    """
    agg_updates = {}
    agg_sizes = {}
    for agg_id, child_ids in aggregator_map.items():
        group = [agg_id] + child_ids
        present = [cid for cid in group if cid in updates]
        if present:
            agg_updates[agg_id] = _weighted_average(
                updates, data_sizes, present,
                custom_weights=aggregation_weights,
            )
            agg_sizes[agg_id] = sum(data_sizes.get(cid, 0) for cid in present)

    if not agg_updates:
        return aggregate_star(updates, data_sizes, aggregation_weights)
    return _weighted_average(agg_updates, agg_sizes)


def aggregate_ring(
    updates: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    order: list[int],
    aggregation_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Ring: sequential averaging along ring order.

    Ring aggregation walks the ring and blends each client's update into a
    running accumulator using a per-pair mixing ratio. The `aggregation_weights`
    parameter is accepted for API symmetry with the other aggregate_* functions
    but is INTENTIONALLY IGNORED: a per-client global weight does not map
    cleanly onto a per-pair mixing ratio, because the running accumulator
    already contains a mix of all prior clients. Ring always uses data-size
    mixing to keep the result well-defined.
    """
    _ = aggregation_weights  # intentionally unused
    if not order:
        return aggregate_star(updates, data_sizes, None)
    running = {k: v.clone() for k, v in updates[order[0]].items()}
    for i in range(1, len(order)):
        cid = order[i]
        prev = order[i - 1]
        if cid not in updates:
            continue
        w = data_sizes[cid] / (data_sizes[cid] + data_sizes.get(prev, 1))
        for key in running:
            running[key] = (1 - w) * running[key] + w * updates[cid][key].float()
    return running


def aggregate_peer_to_peer(
    updates: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    aggregation_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Peer-to-peer / gossip: data-size-weighted average of all updates
    (or custom-weighted if aggregation_weights is provided)."""
    return _weighted_average(updates, data_sizes, custom_weights=aggregation_weights)


def aggregate(
    topology: TopologyType,
    updates: dict[int, dict[str, torch.Tensor]],
    data_sizes: dict[int, int],
    aggregator_map: dict[int, list[int]] | None = None,
    ring_order: list[int] | None = None,
    aggregation_weights: dict[int, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Dispatch aggregation to topology-specific function."""
    if topology == TopologyType.STAR:
        return aggregate_star(updates, data_sizes, aggregation_weights)
    elif topology == TopologyType.HIERARCHICAL:
        return aggregate_hierarchical(updates, data_sizes, aggregator_map or {}, aggregation_weights)
    elif topology == TopologyType.RING:
        return aggregate_ring(updates, data_sizes, ring_order or list(updates.keys()), aggregation_weights)
    elif topology == TopologyType.PEER_TO_PEER:
        return aggregate_peer_to_peer(updates, data_sizes, aggregation_weights)
    return aggregate_star(updates, data_sizes, aggregation_weights)
