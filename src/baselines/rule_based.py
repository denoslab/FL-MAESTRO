# src/baselines/rule_based.py
"""Baseline 7: Rule-Based Joint — topology heuristic + battery-tiered epochs.

Selection is removed; the rules now only drive topology and per-client
resource allocation.
"""
from src.baselines.base import Strategy
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientStatus,
)


class RuleBasedJoint(Strategy):
    def __init__(self, local_epochs: int = 5):
        self.local_epochs = local_epochs

    def _pick_topology(self, state: FLState) -> TopologyType:
        active = [c for c in state.client_profiles if c.status != ClientStatus.DEPARTED]
        if not active:
            return TopologyType.STAR

        can_aggs = [c for c in active if c.can_aggregate]
        avg_bw = sum(c.bandwidth for c in active) / len(active)

        if can_aggs and avg_bw < 5.0:
            return TopologyType.HIERARCHICAL
        if avg_bw < 3.0:
            return TopologyType.RING
        return TopologyType.STAR

    def decide(self, state: FLState) -> JointFLDecision:
        active_profiles = [
            c for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]
        topology = self._pick_topology(state)

        topo_config = TopologyConfig(type=topology)
        if topology == TopologyType.HIERARCHICAL:
            aggs = [c.id for c in active_profiles if c.can_aggregate]
            if aggs:
                agg_id = aggs[0]
                children = [c.id for c in active_profiles if c.id != agg_id]
                topo_config = TopologyConfig(
                    type=TopologyType.HIERARCHICAL,
                    aggregator_assignments={agg_id: children},
                )
            else:
                topology = TopologyType.STAR
                topo_config = TopologyConfig(type=TopologyType.STAR)

        # Rule-based per-client epochs: low battery -> fewer epochs
        resources = {}
        for c in active_profiles:
            if c.battery < 0.3:
                epochs = 2
            elif c.battery < 0.6:
                epochs = 4
            else:
                epochs = self.local_epochs
            resources[c.id] = ResourceAllocation(local_epochs=epochs)

        active = [c.id for c in active_profiles]
        return JointFLDecision(
            active_clients=active,
            topology=topology,
            topology_config=topo_config,
            resource_allocation=resources,
            reasoning=f"RuleBasedJoint: all active clients, {topology.value}, battery-tiered epochs",
        )

    @property
    def name(self) -> str:
        return "RuleBasedJoint"
