# src/baselines/fedavg.py
"""Baseline 1: FedAvg — include all non-departed clients, star topology, equal resources.

This baseline does NOT predict mid-round failures. Under scenarios with
battery_failure_pressure > 0, clients with borderline battery will fail
mid-round and their energy will be wasted. That waste is what distinguishes
the agent's win condition from this baseline.
"""
from src.baselines.base import Strategy
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientStatus,
)


class FedAvg(Strategy):
    def __init__(self, local_epochs: int = 5):
        self.local_epochs = local_epochs

    def decide(self, state: FLState) -> JointFLDecision:
        active = [
            c.id for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]
        return JointFLDecision(
            active_clients=active,
            topology=TopologyType.STAR,
            topology_config=TopologyConfig(type=TopologyType.STAR),
            resource_allocation={
                cid: ResourceAllocation(local_epochs=self.local_epochs)
                for cid in active
            },
            reasoning="FedAvg: all active clients, star topology, equal resources",
        )

    @property
    def name(self) -> str:
        return "FedAvg"
