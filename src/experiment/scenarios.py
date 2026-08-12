# src/experiment/scenarios.py
"""Experiment scenario configurations.

6 scenarios testing different FL environments as defined in the design spec.
Each scenario specifies client count, resource distributions, data heterogeneity,
and round budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import random
import math


@dataclass
class ScenarioConfig:
    """Configuration for one experiment scenario."""
    name: str
    num_clients: int
    num_rounds: int

    # Data heterogeneity
    dirichlet_alpha: float  # lower = more non-IID

    # Resource distributions
    battery_range: tuple[float, float] = (0.3, 1.0)
    compute_range: tuple[float, float] = (0.5, 2.0)
    bandwidth_range: tuple[float, float] = (1.0, 20.0)
    data_size_range: tuple[int, int] = (200, 800)

    # Fraction of clients forced to borderline battery [0.12, 0.20]
    battery_failure_pressure: float = 0.0

    # Resource profile type
    resource_profile: str = "mixed"  # "equal", "mixed", "constrained", "hospital"

    # Dynamic behavior
    battery_depletion: bool = True
    churn_rate: float = 0.0  # fraction of clients that join/leave per round

    # Aggregator
    aggregator_fraction: float = 0.1  # fraction of clients that can aggregate

    # Target accuracy
    target_accuracy: float = 0.6

    # Communication budget (bytes total for all rounds; inf = unconstrained)
    communication_budget: float = float('inf')

    # Anti-correlate resources with data specialization
    anti_correlate_resources: bool = False

    # Seeds for reproducibility
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])

    # Early stopping (patience over best-so-far test accuracy)
    patience: int = 3
    min_delta: float = 0.001
    early_stopping_enabled: bool = True

    def describe(self) -> str:
        return (
            f"{self.name}: {self.num_clients} clients, {self.num_rounds} rounds, "
            f"alpha={self.dirichlet_alpha}, profile={self.resource_profile}"
        )


def generate_client_resources(
    config: ScenarioConfig,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate client resource profiles for a scenario.

    Returns list of dicts with: battery, compute_capability, bandwidth, data_size, can_aggregate.
    """
    rng = random.Random(seed)

    clients = []
    for i in range(config.num_clients):
        if config.resource_profile == "equal":
            battery = 0.8
            compute = 1.0
            bandwidth = 10.0
            data_size = 500
        elif config.resource_profile == "constrained":
            battery = rng.uniform(0.1, 0.5)
            compute = rng.uniform(0.3, 1.0)
            bandwidth = rng.choice([1.0, 2.0, 3.0, 5.0])  # low bandwidth IoT
            data_size = rng.randint(100, 400)
        elif config.resource_profile == "hospital":
            battery = 1.0  # plugged in
            compute = rng.uniform(1.5, 3.0)
            bandwidth = rng.uniform(50.0, 100.0)  # hospital network
            data_size = rng.randint(500, 2000)
        elif config.resource_profile == "coupled":
            # 3 groups: A=constrained (40%), B=capable (40%), C=medium (20%)
            n = config.num_clients
            if i < int(n * 0.4):
                # Group A: low battery, low bandwidth, high compute
                battery = rng.uniform(0.15, 0.35)
                compute = rng.uniform(1.5, 2.5)
                bandwidth = rng.uniform(1.0, 3.0)
                data_size = rng.randint(150, 350)
            elif i < int(n * 0.8):
                # Group B: high battery, high bandwidth, low compute
                battery = rng.uniform(0.7, 0.9)
                compute = rng.uniform(0.3, 0.8)
                bandwidth = rng.uniform(15.0, 20.0)
                data_size = rng.randint(600, 800)
            else:
                # Group C: medium everything
                battery = rng.uniform(0.4, 0.6)
                compute = rng.uniform(1.0, 1.5)
                bandwidth = rng.uniform(8.0, 12.0)
                data_size = rng.randint(400, 500)
        else:  # "mixed"
            battery = rng.uniform(*config.battery_range)
            # Log-normal compute (models device heterogeneity)
            compute = min(3.0, max(0.3, math.exp(rng.gauss(0.0, 0.5))))
            # Bimodal bandwidth (WiFi vs cellular/IoT)
            if rng.random() < 0.6:
                bandwidth = rng.uniform(5.0, 20.0)  # WiFi
            else:
                bandwidth = rng.uniform(1.0, 5.0)  # cellular/IoT
            data_size = rng.randint(*config.data_size_range)

        can_aggregate = (i < int(config.num_clients * config.aggregator_fraction))

        clients.append({
            "battery": round(battery, 3),
            "compute_capability": round(compute, 2),
            "bandwidth": round(bandwidth, 1),
            "data_size": data_size,
            "can_aggregate": can_aggregate,
        })

    # Apply battery failure pressure: force a fraction of clients into
    # borderline battery range (enough for 1-2 epochs but not 5).
    if config.battery_failure_pressure > 0:
        n_low = int(config.battery_failure_pressure * config.num_clients)
        low_rng = random.Random(seed + 1000)
        indices = list(range(config.num_clients))
        low_rng.shuffle(indices)
        for idx in indices[:n_low]:
            clients[idx]["battery"] = round(low_rng.uniform(0.12, 0.20), 3)

    return clients


# ============================================================
# IID / non-IID sanity checks
# ============================================================

SCENARIO_HOMOGENEOUS = ScenarioConfig(
    name="homogeneous",
    num_clients=30,
    num_rounds=100,
    dirichlet_alpha=1.0,  # near-IID
    resource_profile="equal",
    battery_depletion=False,
    target_accuracy=0.65,
)

SCENARIO_HETEROGENEOUS = ScenarioConfig(
    name="heterogeneous",
    num_clients=30,
    num_rounds=100,
    dirichlet_alpha=0.5,
    resource_profile="mixed",
    battery_depletion=False,
    target_accuracy=0.55,
)

# ============================================================
# 3 Pressure-Gradient Scenarios (primary experiment set)
# ============================================================

SCENARIO_EASY = ScenarioConfig(
    name="easy",
    num_clients=30,
    num_rounds=50,
    dirichlet_alpha=1.0,
    resource_profile="equal",
    battery_depletion=False,
    aggregator_fraction=0.1,
    target_accuracy=0.65,
    battery_failure_pressure=0.0,
)

SCENARIO_MEDIUM = ScenarioConfig(
    name="medium",
    num_clients=30,
    num_rounds=50,
    dirichlet_alpha=0.5,
    resource_profile="mixed",
    battery_range=(0.5, 0.9),
    battery_depletion=True,
    aggregator_fraction=0.2,
    target_accuracy=0.50,
    battery_failure_pressure=0.2,
)

SCENARIO_HARD = ScenarioConfig(
    name="hard",
    num_clients=30,
    num_rounds=50,
    dirichlet_alpha=0.3,
    resource_profile="mixed",
    battery_range=(0.5, 0.9),
    battery_depletion=True,
    aggregator_fraction=0.2,
    target_accuracy=0.45,
    battery_failure_pressure=0.4,
)

SCENARIO_EXTREME = ScenarioConfig(
    name="extreme",
    num_clients=30,
    num_rounds=50,
    dirichlet_alpha=0.1,
    resource_profile="mixed",
    battery_range=(0.5, 0.9),
    battery_depletion=True,
    aggregator_fraction=0.2,
    target_accuracy=0.40,
    battery_failure_pressure=0.6,
)

PRESSURE_SCENARIOS = [SCENARIO_EASY, SCENARIO_MEDIUM, SCENARIO_HARD]

ALL_SCENARIOS = [
    SCENARIO_HOMOGENEOUS,
    SCENARIO_HETEROGENEOUS,
    SCENARIO_EASY,
    SCENARIO_MEDIUM,
    SCENARIO_HARD,
    SCENARIO_EXTREME,
]

SCENARIO_MAP = {s.name: s for s in ALL_SCENARIOS}


def get_scenario(name: str) -> ScenarioConfig:
    """Get a scenario by name. Raises KeyError if not found."""
    return SCENARIO_MAP[name]
