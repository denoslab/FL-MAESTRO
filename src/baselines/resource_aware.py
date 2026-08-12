# src/baselines/resource_aware.py
"""Baseline 5: Resource-Aware — include all clients, adaptive epochs and
compression based on battery and bandwidth.

This is the 'strong' baseline. It adapts per-client resources via a rough
battery heuristic (epochs = battery * 10) but does NOT call
predict_client_failure, so under high battery_failure_pressure some
borderline clients will still fail mid-round. The gap between this baseline
and the agent demonstrates the value of explicit failure prediction.
"""
from src.baselines.base import Strategy
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientStatus,
)


class ResourceAware(Strategy):
    def decide(self, state: FLState) -> JointFLDecision:
        active_profiles = [
            c for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]

        resources = {}
        for c in active_profiles:
            # Heuristic adaptation: battery * 10 epochs (so 0.2 battery -> 2 epochs)
            epochs = max(1, min(20, int(c.battery * 10)))
            # Compression scaled by bandwidth, clamped into (0.1, 1.0]
            compression = max(0.1, min(1.0, c.bandwidth / 10.0))
            resources[c.id] = ResourceAllocation(
                local_epochs=epochs,
                bandwidth_limit=c.bandwidth,
                compression_ratio=compression,
            )

        active = [c.id for c in active_profiles]
        return JointFLDecision(
            active_clients=active,
            topology=TopologyType.STAR,
            topology_config=TopologyConfig(type=TopologyType.STAR),
            resource_allocation=resources,
            reasoning="ResourceAware: all active clients, star, adaptive epochs+compression per battery+bandwidth",
        )

    @property
    def name(self) -> str:
        return "ResourceAware"
