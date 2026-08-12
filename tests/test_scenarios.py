# tests/test_scenarios.py
"""Tests for scenario configs and client resource generation."""
from src.experiment.scenarios import (
    SCENARIO_HOMOGENEOUS, SCENARIO_HETEROGENEOUS,
    SCENARIO_EASY, SCENARIO_MEDIUM, SCENARIO_HARD,
    ALL_SCENARIOS, get_scenario, generate_client_resources,
    ScenarioConfig,
)


def test_all_scenarios_exist():
    assert len(ALL_SCENARIOS) == 6  # homogeneous, heterogeneous, easy, medium, hard, extreme


def test_get_scenario_by_name():
    s = get_scenario("heterogeneous")
    assert s.name == "heterogeneous"
    assert s.num_clients == 30
    assert s.battery_depletion is False


def test_generate_equal_resources():
    resources = generate_client_resources(SCENARIO_HOMOGENEOUS, seed=42)
    assert len(resources) == 30
    # Equal profile: all should have same battery
    assert all(r["battery"] == 0.8 for r in resources)


def test_generate_mixed_resources():
    resources = generate_client_resources(SCENARIO_HETEROGENEOUS, seed=42)
    assert len(resources) == 30
    # Mixed: should have variation
    batteries = [r["battery"] for r in resources]
    assert max(batteries) > min(batteries)


def test_aggregator_fraction():
    resources = generate_client_resources(SCENARIO_HETEROGENEOUS, seed=42)
    num_agg = sum(1 for r in resources if r["can_aggregate"])
    expected = int(30 * 0.1)  # 10% of 30
    assert num_agg == expected


def test_easy_scenario():
    s = get_scenario("easy")
    assert s.num_clients == 30
    assert s.dirichlet_alpha == 1.0
    assert s.battery_depletion is False
    assert s.resource_profile == "equal"


def test_medium_scenario():
    s = get_scenario("medium")
    assert s.num_clients == 30
    assert s.dirichlet_alpha == 0.5
    assert s.battery_depletion is True
    assert s.aggregator_fraction == 0.2


def test_hard_scenario():
    s = get_scenario("hard")
    assert s.num_clients == 30
    assert s.dirichlet_alpha == 0.3
    assert s.battery_depletion is True
    assert s.battery_range == (0.5, 0.9)


def test_generate_hard_resources():
    resources = generate_client_resources(SCENARIO_HARD, seed=42)
    assert len(resources) == 30
    # battery_failure_pressure=0.4 forces some low-battery clients;
    # non-forced clients draw from battery_range (0.5, 0.9)
    assert len(resources) == 30


def test_coupled_profile_creates_three_groups():
    """Coupled profile creates 3 groups with anti-correlated resources."""
    config = ScenarioConfig(
        name="test_coupled", num_clients=50, num_rounds=50,
        dirichlet_alpha=0.15, resource_profile="coupled",
        battery_range=(0.15, 0.9),
    )
    resources = generate_client_resources(config, seed=42)
    assert len(resources) == 50

    group_a = resources[:20]  # first 40%
    group_b = resources[20:40]  # next 40%

    avg_batt_a = sum(r["battery"] for r in group_a) / len(group_a)
    avg_batt_b = sum(r["battery"] for r in group_b) / len(group_b)
    avg_bw_a = sum(r["bandwidth"] for r in group_a) / len(group_a)
    avg_bw_b = sum(r["bandwidth"] for r in group_b) / len(group_b)

    assert avg_batt_a < avg_batt_b
    assert avg_bw_a < avg_bw_b


def test_anti_correlated_assignment():
    """Anti-correlation assigns worst resources to most specialized clients."""
    import numpy as np
    from src.fl.data_partition import partition_dirichlet
    from src.experiment.runner import _create_clients

    config = ScenarioConfig(
        name="test_anticorr", num_clients=10, num_rounds=50,
        dirichlet_alpha=0.15, resource_profile="coupled",
        anti_correlate_resources=True,
    )
    data = np.random.randn(500, 3, 32, 32).astype(np.float32)
    labels = np.array([i % 10 for i in range(500)])
    partitions = partition_dirichlet(data, labels, num_clients=10, alpha=0.15, seed=42)

    clients = _create_clients(config, partitions, seed=42)

    label_counts = []
    for i, (d, l) in enumerate(partitions):
        unique = len(set(l.tolist() if hasattr(l, 'tolist') else l))
        label_counts.append((i, unique, clients[i].battery))

    label_counts.sort(key=lambda x: x[1])
    most_specialized = label_counts[:4]
    least_specialized = label_counts[4:8]

    avg_batt_specialized = sum(x[2] for x in most_specialized) / len(most_specialized)
    avg_batt_diverse = sum(x[2] for x in least_specialized) / len(least_specialized)

    assert avg_batt_specialized < avg_batt_diverse


def test_battery_failure_pressure_forces_low_battery_clients():
    from src.experiment.scenarios import ScenarioConfig, generate_client_resources
    cfg = ScenarioConfig(
        name="test",
        num_clients=10,
        num_rounds=50,
        dirichlet_alpha=0.5,
        resource_profile="equal",
        battery_failure_pressure=0.4,
    )
    clients = generate_client_resources(cfg, seed=42)
    low_battery = [c for c in clients if c["battery"] < 0.22]
    # With 10 clients and pressure=0.4, at least 4 should be in [0.12, 0.20]
    assert len(low_battery) >= 4


def test_battery_failure_pressure_zero_has_no_low_battery_clients():
    from src.experiment.scenarios import ScenarioConfig, generate_client_resources
    cfg = ScenarioConfig(
        name="test",
        num_clients=10,
        num_rounds=50,
        dirichlet_alpha=0.5,
        resource_profile="equal",
        battery_failure_pressure=0.0,
    )
    clients = generate_client_resources(cfg, seed=42)
    # resource_profile="equal" gives battery=0.8 for all clients
    low = [c for c in clients if c["battery"] < 0.5]
    assert len(low) == 0


def test_scenario_config_has_no_num_select_field():
    from src.experiment.scenarios import ScenarioConfig
    cfg = ScenarioConfig(
        name="test", num_clients=10, num_rounds=50,
        dirichlet_alpha=0.5,
    )
    assert not hasattr(cfg, "num_select")


def test_medium_scenario_has_moderate_battery_failure_pressure():
    from src.experiment.scenarios import get_scenario
    medium = get_scenario("medium")
    assert medium.battery_failure_pressure == 0.2


def test_hard_scenario_has_high_battery_failure_pressure():
    from src.experiment.scenarios import get_scenario
    hard = get_scenario("hard")
    assert hard.battery_failure_pressure == 0.4


def test_easy_scenario_has_zero_battery_failure_pressure():
    from src.experiment.scenarios import get_scenario
    easy = get_scenario("easy")
    assert easy.battery_failure_pressure == 0.0


def test_scenario_extreme_exists_with_expected_difficulty():
    """The extreme scenario is alpha=0.1 non-IID with 60% battery pressure."""
    from src.experiment.scenarios import get_scenario

    extreme = get_scenario("extreme")
    assert extreme.name == "extreme"
    assert extreme.num_clients == 30
    assert extreme.dirichlet_alpha == 0.1, (
        f"extreme should be alpha=0.1 (standard FL benchmark non-IID, "
        f"harder than hard=0.3), got {extreme.dirichlet_alpha}"
    )
    assert extreme.battery_failure_pressure == 0.6, (
        f"extreme should have pressure=0.6 (more than hard=0.4), "
        f"got {extreme.battery_failure_pressure}"
    )
    assert extreme.battery_range == (0.5, 0.9)
    assert extreme.resource_profile == "mixed"
    assert extreme.battery_depletion is True
