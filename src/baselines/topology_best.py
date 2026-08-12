# src/baselines/topology_best.py
"""Baseline 4: Topology-Best-Fixed — include all clients, fixed topology per scenario."""
from src.baselines.base import Strategy
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientStatus,
)


class TopologyBestFixed(Strategy):
    def __init__(self, topology: TopologyType = TopologyType.HIERARCHICAL, local_epochs: int = 5):
        self.topology = topology
        self.local_epochs = local_epochs

    def decide(self, state: FLState) -> JointFLDecision:
        active = [
            c.id for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]

        # Determine the effective topology and its config. For HIERARCHICAL
        # we need at least one can_aggregate client; otherwise fall back to
        # STAR to keep the decision self-consistent (a HIERARCHICAL config
        # with no aggregator_assignments would flow straight into
        # aggregate_hierarchical and degrade to aggregate_star implicitly,
        # which is correct behavior but not observable to the validator or
        # the runner's metrics).
        effective_topology = self.topology
        if self.topology == TopologyType.HIERARCHICAL:
            aggs = [
                c.id for c in state.client_profiles
                if c.can_aggregate and c.status != ClientStatus.DEPARTED
            ]
            if aggs:
                agg_id = aggs[0]
                children = [cid for cid in active if cid != agg_id]
                topo_config = TopologyConfig(
                    type=TopologyType.HIERARCHICAL,
                    aggregator_assignments={agg_id: children},
                )
            else:
                effective_topology = TopologyType.STAR
                topo_config = TopologyConfig(type=TopologyType.STAR)
        else:
            topo_config = TopologyConfig(type=self.topology)

        return JointFLDecision(
            active_clients=active,
            topology=effective_topology,
            topology_config=topo_config,
            resource_allocation={
                cid: ResourceAllocation(local_epochs=self.local_epochs)
                for cid in active
            },
            reasoning=f"TopologyBestFixed: all active clients, fixed {effective_topology.value}",
        )

    @property
    def name(self) -> str:
        return "TopologyBestFixed"
