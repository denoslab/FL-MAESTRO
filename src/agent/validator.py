# src/agent/validator.py
"""Programmatic validation of JointFLDecision against FLState."""
from __future__ import annotations
from dataclasses import dataclass, field

from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, ClientStatus, ResourceAllocation
)
from src.fl.resources import (
    compute_communication_cost, compute_total_client_energy, MODEL_SIZE_BYTES
)


@dataclass
class ValidationResult:
    """Result of validating a JointFLDecision."""
    is_valid: bool
    violations: list[str] = field(default_factory=list)


def validate_decision(decision: JointFLDecision, state: FLState) -> ValidationResult:
    """Validate a joint decision against the current FL state.

    Checks:
    1. At least one active client
    2. Active clients exist and are not departed
    3. Active clients have enough battery for the proposed workload
    4. Hierarchical topology has valid aggregator assignments
    5. Resource allocations exist for every active client
    6. Communication budget is not exceeded
    7. If aggregation_weights is provided: keys are a subset of active_clients,
       values are non-negative, and values sum to 1.0 within 1e-6 tolerance
    """
    violations: list[str] = []
    client_map = {c.id: c for c in state.client_profiles}

    # 1. At least one client selected
    if not decision.active_clients:
        violations.append("No clients selected")
        return ValidationResult(is_valid=False, violations=violations)

    # 2. Selected clients exist and are not departed
    for cid in decision.active_clients:
        if cid not in client_map:
            violations.append(f"Client {cid} does not exist")
        elif client_map[cid].status == ClientStatus.DEPARTED:
            violations.append(f"Client {cid} has departed")

    # 3. Battery feasibility
    for cid in decision.active_clients:
        if cid not in client_map:
            continue
        client = client_map[cid]
        alloc = decision.resource_allocation.get(cid, ResourceAllocation())
        comm_per_client = MODEL_SIZE_BYTES * alloc.compression_ratio * 2
        energy_needed = compute_total_client_energy(
            alloc.local_epochs, client.compute_capability,
            comm_per_client, client.bandwidth,
        )
        if energy_needed > client.battery:
            violations.append(
                f"Client {cid} battery {client.battery:.3f} < energy needed {energy_needed:.3f}"
            )

    # 4. Hierarchical requires aggregator
    if decision.topology == TopologyType.HIERARCHICAL:
        agg_map = decision.topology_config.aggregator_assignments
        if not agg_map:
            violations.append("Hierarchical topology requires aggregator_assignments")
        else:
            # Verify aggregators are in selected set
            for agg_id in agg_map:
                if agg_id not in decision.active_clients:
                    violations.append(f"Aggregator {agg_id} not in selected clients")
                elif agg_id in client_map and not client_map[agg_id].can_aggregate:
                    violations.append(f"Client {agg_id} cannot act as aggregator")

    # 5. Resource allocations for all selected clients
    for cid in decision.active_clients:
        if cid not in decision.resource_allocation:
            violations.append(f"No resource allocation for selected client {cid}")

    # 6. Communication budget
    avg_compression = sum(
        decision.resource_allocation.get(cid, ResourceAllocation()).compression_ratio
        for cid in decision.active_clients
    ) / max(len(decision.active_clients), 1)

    num_agg = len(decision.topology_config.aggregator_assignments) if decision.topology_config.aggregator_assignments else 1
    comm_cost = compute_communication_cost(
        decision.topology, MODEL_SIZE_BYTES, len(decision.active_clients),
        avg_compression, num_aggregators=num_agg,
    )
    if comm_cost > state.budget_state.communication_budget_remaining:
        violations.append(
            f"Communication cost {comm_cost:.0f} exceeds budget {state.budget_state.communication_budget_remaining:.0f}"
        )

    # 7. Aggregation weights validation (if provided)
    if decision.aggregation_weights is not None:
        weight_keys = set(decision.aggregation_weights.keys())
        active_set = set(decision.active_clients)
        extra = weight_keys - active_set
        if extra:
            violations.append(f"aggregation_weights contains non-active clients: {sorted(extra)}")
        if any(w < 0 for w in decision.aggregation_weights.values()):
            violations.append("aggregation_weights contains negative values")
        total = sum(decision.aggregation_weights.values())
        if abs(total - 1.0) > 1e-6:
            violations.append(f"aggregation_weights sum {total:.6f} != 1.0")

    return ValidationResult(is_valid=len(violations) == 0, violations=violations)


def fix_decision(decision: JointFLDecision, state: FLState) -> JointFLDecision:
    """Attempt to fix common validation issues in a decision.

    Fixes applied:
    - Remove departed or non-existent clients
    - Add default resource allocations for clients missing them
    - Cap epochs to keep battery feasible
    - Add aggregator assignments for hierarchical if missing
    - Renormalize aggregation_weights (strip non-active keys, clamp negatives,
      renormalize to sum=1, or fall back to None if the total is zero)
    """
    client_map = {c.id: c for c in state.client_profiles}

    # Fix 1: Remove invalid clients
    valid_clients = [
        cid for cid in decision.active_clients
        if cid in client_map and client_map[cid].status != ClientStatus.DEPARTED
    ]

    if not valid_clients:
        # Fall back to any available client
        available = [
            c.id for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED and c.battery > 0.01
        ]
        valid_clients = available[:1] if available else []

    # Fix 2: Ensure resource allocations
    resources = dict(decision.resource_allocation)
    for cid in valid_clients:
        if cid not in resources:
            resources[cid] = ResourceAllocation()

    # Fix 3: Cap epochs for battery feasibility
    for cid in valid_clients:
        client = client_map.get(cid)
        if client is None:
            continue
        alloc = resources[cid]
        comm_per_client = MODEL_SIZE_BYTES * alloc.compression_ratio * 2
        energy = compute_total_client_energy(
            alloc.local_epochs, client.compute_capability,
            comm_per_client, client.bandwidth,
        )
        while energy > client.battery and alloc.local_epochs > 1:
            alloc = ResourceAllocation(
                local_epochs=alloc.local_epochs - 1,
                bandwidth_limit=alloc.bandwidth_limit,
                compression_ratio=alloc.compression_ratio,
            )
            energy = compute_total_client_energy(
                alloc.local_epochs, client.compute_capability,
                comm_per_client, client.bandwidth,
            )
        resources[cid] = alloc

    # Fix 4: Hierarchical aggregator assignments
    topology = decision.topology
    topo_config = decision.topology_config
    if topology == TopologyType.HIERARCHICAL:
        agg_map = topo_config.aggregator_assignments
        needs_rebuild = not agg_map
        if agg_map:
            for agg_id, children in agg_map.items():
                if agg_id not in valid_clients:
                    needs_rebuild = True
                    break
                if agg_id not in client_map or not client_map[agg_id].can_aggregate:
                    needs_rebuild = True
                    break
                if any(child not in valid_clients or child == agg_id for child in children):
                    needs_rebuild = True
                    break

        if needs_rebuild:
            # Find aggregator-capable clients or pick highest-compute
            agg_candidates = [
                cid for cid in valid_clients
                if cid in client_map and client_map[cid].can_aggregate
            ]
            if not agg_candidates:
                # Fall back to star topology
                topology = TopologyType.STAR
                from src.agent.schemas import TopologyConfig
                topo_config = TopologyConfig(type=TopologyType.STAR)
            else:
                from src.agent.schemas import TopologyConfig
                agg_id = agg_candidates[0]
                children = [cid for cid in valid_clients if cid != agg_id]
                topo_config = TopologyConfig(
                    type=TopologyType.HIERARCHICAL,
                    aggregator_assignments={agg_id: children},
                )

    # Remove resources for clients no longer selected
    resources = {cid: alloc for cid, alloc in resources.items() if cid in valid_clients}

    # Fix 6: Renormalize aggregation_weights if present
    agg_weights = decision.aggregation_weights
    if agg_weights is not None:
        # Strip non-active clients, clamp negatives
        agg_weights = {
            cid: max(0.0, w)
            for cid, w in agg_weights.items()
            if cid in valid_clients
        }
        total = sum(agg_weights.values())
        if total > 0:
            agg_weights = {cid: w / total for cid, w in agg_weights.items()}
        else:
            agg_weights = None

    return JointFLDecision(
        active_clients=valid_clients,
        topology=topology,
        topology_config=topo_config,
        resource_allocation=resources,
        aggregation_scheme=decision.aggregation_scheme,
        aggregation_weights=agg_weights,
        reasoning=decision.reasoning + " [auto-fixed]",
    )
