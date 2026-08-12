# tests/test_validator.py
"""Tests for decision validator."""
import pytest
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientProfile, ClientStatus,
    GlobalModelState, BudgetState,
)
from src.agent.validator import validate_decision, fix_decision, ValidationResult


def _make_state(num_clients=5, battery=0.8, budget=1e9):
    """Helper to build a minimal FLState."""
    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=battery,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={j: 50 for j in range(10)},
            distance_to_server=1.0, can_aggregate=(i == 0),
        )
        for i in range(num_clients)
    ]
    return FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(current_loss=2.0, convergence_trend=0.0, rounds_completed=0),
        budget_state=BudgetState(communication_budget_remaining=budget, energy_budget_remaining=1e6),
        history={},
    )


def _make_decision(clients=None, topology=TopologyType.STAR, epochs=5):
    """Helper to build a valid JointFLDecision."""
    if clients is None:
        clients = [0, 1, 2]
    resources = {cid: ResourceAllocation(local_epochs=epochs) for cid in clients}
    return JointFLDecision(
        active_clients=clients, topology=topology,
        topology_config=TopologyConfig(type=topology),
        resource_allocation=resources, reasoning="test",
    )


def test_valid_decision():
    state = _make_state()
    decision = _make_decision()
    result = validate_decision(decision, state)
    assert result.is_valid
    assert result.violations == []


def test_no_clients_selected():
    state = _make_state()
    decision = _make_decision(clients=[])
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert "No clients selected" in result.violations


def test_nonexistent_client():
    state = _make_state(num_clients=3)
    decision = _make_decision(clients=[0, 1, 99])
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("99" in v for v in result.violations)


def test_departed_client():
    state = _make_state()
    state.client_profiles[2] = ClientProfile(
        id=2, status=ClientStatus.DEPARTED, battery=0.0,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 500}, distance_to_server=1.0,
    )
    decision = _make_decision(clients=[0, 1, 2])
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("departed" in v.lower() for v in result.violations)


def test_battery_insufficient():
    state = _make_state(battery=0.001)  # very low battery
    decision = _make_decision(epochs=20)  # many epochs
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("battery" in v.lower() for v in result.violations)


def test_hierarchical_needs_aggregator():
    state = _make_state()
    decision = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.HIERARCHICAL,
        topology_config=TopologyConfig(type=TopologyType.HIERARCHICAL),  # no agg map
        resource_allocation={i: ResourceAllocation() for i in [0, 1, 2]},
        reasoning="test",
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("aggregator" in v.lower() for v in result.violations)


def test_missing_resource_allocation():
    state = _make_state()
    decision = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={0: ResourceAllocation()},  # missing 1 and 2
        reasoning="test",
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("client 1" in v.lower() or "client 2" in v.lower() for v in result.violations)


def test_comm_budget_exceeded():
    state = _make_state(budget=100.0)  # tiny budget
    decision = _make_decision(clients=[0, 1, 2, 3, 4])
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("budget" in v.lower() for v in result.violations)


def test_fix_removes_departed():
    state = _make_state()
    state.client_profiles[2] = ClientProfile(
        id=2, status=ClientStatus.DEPARTED, battery=0.0,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 500}, distance_to_server=1.0,
    )
    decision = _make_decision(clients=[0, 1, 2])
    fixed = fix_decision(decision, state)
    assert 2 not in fixed.active_clients
    assert 0 in fixed.active_clients
    result = validate_decision(fixed, state)
    assert result.is_valid


def test_hierarchical_rejects_non_aggregator():
    """BUG-1: When last selected client is nonexistent, leaked `cid` variable
    causes the aggregator capability check to be skipped."""
    state = _make_state()
    # Client 1 has can_aggregate=False (only client 0 is True)
    # Put nonexistent client 99 LAST so the leaked `cid` from the earlier
    # for-loop is 99 (not in client_map), exposing the scoping bug.
    decision = JointFLDecision(
        active_clients=[0, 1, 99],
        topology=TopologyType.HIERARCHICAL,
        topology_config=TopologyConfig(
            type=TopologyType.HIERARCHICAL,
            aggregator_assignments={1: [0, 99]},  # client 1 can't aggregate!
        ),
        resource_allocation={i: ResourceAllocation() for i in [0, 1, 99]},
        reasoning="test",
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("cannot act as aggregator" in v for v in result.violations)


def test_fix_adds_missing_resources():
    state = _make_state()
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={},  # no resources
        reasoning="test",
    )
    fixed = fix_decision(decision, state)
    assert 0 in fixed.resource_allocation
    assert 1 in fixed.resource_allocation


def test_fix_rebuilds_invalid_hierarchical_aggregator_map():
    state = _make_state()
    decision = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.HIERARCHICAL,
        topology_config=TopologyConfig(
            type=TopologyType.HIERARCHICAL,
            aggregator_assignments={1: [0, 2]},  # client 1 cannot aggregate
        ),
        resource_allocation={i: ResourceAllocation() for i in [0, 1, 2]},
        reasoning="test",
    )
    fixed = fix_decision(decision, state)
    assert fixed.topology == TopologyType.HIERARCHICAL
    assert fixed.topology_config.aggregator_assignments == {0: [1, 2]}
    result = validate_decision(fixed, state)
    assert result.is_valid



def test_fix_decision_does_not_reduce_clients_for_comm_budget():
    """Fix 5 removed: comm budget pressure no longer reduces the active client set."""
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation,
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    from src.agent.validator import fix_decision

    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
        for i in range(5)
    ]
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1.0,  # absurdly tight
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    decision = JointFLDecision(
        active_clients=[0, 1, 2, 3, 4],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(5)},
    )
    fixed = fix_decision(decision, state)
    # Fix 5 is gone — comm budget pressure does not drop clients
    assert len(fixed.active_clients) == 5


def test_validate_decision_accepts_valid_aggregation_weights():
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation,
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    from src.agent.validator import validate_decision

    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
        for i in range(3)
    ]
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12,
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    decision = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(3)},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.5, 1: 0.3, 2: 0.2},
    )
    result = validate_decision(decision, state)
    assert result.is_valid


def test_validate_decision_rejects_aggregation_weights_that_dont_sum_to_one():
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation,
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    from src.agent.validator import validate_decision

    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
        for i in range(2)
    ]
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12,
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(2)},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.4, 1: 0.4},  # sums to 0.8
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("sum" in v.lower() or "weight" in v.lower() for v in result.violations)


def test_fix_decision_renormalizes_aggregation_weights():
    """Auto-fix should strip non-active keys, clamp negatives, and renormalize
    so the sum equals 1.0. If the sum becomes zero, drop to None."""
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation,
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    from src.agent.validator import fix_decision

    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
        for i in range(2)
    ]
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12,
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(2)},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.4, 1: 0.4, 99: 0.2},  # 99 is not active; sums to 1.0 with junk, 0.8 without
    )
    fixed = fix_decision(decision, state)
    assert 99 not in (fixed.aggregation_weights or {})
    # After stripping 99, remaining weights sum to 0.8 → renormalized to 1.0
    total = sum(fixed.aggregation_weights.values())
    assert abs(total - 1.0) < 1e-6
    # Preserved scheme
    assert fixed.aggregation_scheme == "explicit"


def test_validate_decision_rejects_negative_aggregation_weight():
    """Negative weights must produce a distinct violation message."""
    state = _make_state(num_clients=3)
    decision = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(3)},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.6, 1: 0.5, 2: -0.1},  # sums to 1.0 but has a negative
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("negative" in v.lower() for v in result.violations)


def test_validate_decision_rejects_weights_with_non_active_keys():
    """Extra keys referencing clients outside active_clients must be rejected."""
    state = _make_state(num_clients=3)
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={i: ResourceAllocation() for i in range(2)},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.5, 1: 0.3, 2: 0.2},  # client 2 is not active
    )
    result = validate_decision(decision, state)
    assert not result.is_valid
    assert any("non-active" in v.lower() or "non active" in v.lower() for v in result.violations)
