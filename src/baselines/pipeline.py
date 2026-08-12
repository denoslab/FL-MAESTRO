# src/baselines/pipeline.py
"""Baseline 6: Pipeline-Independent — include all clients; topology and
resources decided in separate independent layers without any coupling.

The distinction vs FedAvg: PipelineIndependent chooses topology via a
client-count heuristic (HIERARCHICAL above 20 clients, STAR below) and
per-client epochs via a rough battery heuristic (battery * 10, clamped to
[1, 10]). Each layer decides independently — the topology layer does not
know per-client battery, and the resource layer does not know topology.
This models a naive system stitched from independent pre-pivot components
and serves as an ablation showing that uncoupled decisions leave value on
the table relative to the coupled agent system.
"""
from src.baselines.base import Strategy
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientStatus,
)


class PipelineIndependent(Strategy):
    def __init__(self, hierarchical_threshold: int = 20):
        self.hierarchical_threshold = hierarchical_threshold

    def _pick_topology(self, num_active: int, has_aggregators: bool) -> TopologyType:
        if num_active >= self.hierarchical_threshold and has_aggregators:
            return TopologyType.HIERARCHICAL
        return TopologyType.STAR

    def decide(self, state: FLState) -> JointFLDecision:
        active_profiles = [
            c for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]
        active = [c.id for c in active_profiles]

        has_aggregators = any(c.can_aggregate for c in active_profiles)
        topology = self._pick_topology(len(active), has_aggregators)

        topo_config = TopologyConfig(type=topology)
        if topology == TopologyType.HIERARCHICAL:
            aggs = [c.id for c in active_profiles if c.can_aggregate]
            if aggs:
                agg_id = aggs[0]
                children = [cid for cid in active if cid != agg_id]
                topo_config = TopologyConfig(
                    type=TopologyType.HIERARCHICAL,
                    aggregator_assignments={agg_id: children},
                )

        # Resource layer: independent battery-based adaptation (no awareness
        # of topology or bandwidth — that's the "independent" part).
        resources = {}
        for c in active_profiles:
            epochs = max(1, min(10, int(c.battery * 10)))
            resources[c.id] = ResourceAllocation(local_epochs=epochs)

        return JointFLDecision(
            active_clients=active,
            topology=topology,
            topology_config=topo_config,
            resource_allocation=resources,
            reasoning=f"PipelineIndependent: all active clients, {topology.value}, independent per-client epochs",
        )

    @property
    def name(self) -> str:
        return "PipelineIndependent"
