# tests/test_schemas.py
import pytest
from src.agent.schemas import (
    ClientProfile, GlobalModelState, BudgetState,
    FLState, TopologyConfig, ResourceAllocation,
    JointFLDecision, TopologyType, ClientStatus,
    ConstraintAnalysis, AgentRole, AnalysisMessage, OrchestrationOutcome
)


def test_client_profile_creation():
    cp = ClientProfile(
        id=0, status=ClientStatus.ACTIVE, battery=0.8,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 100, 1: 400}, distance_to_server=50.0,
        last_local_loss=0.5, rounds_participated=3,
        last_update_size_bytes=1_000_000, can_aggregate=True
    )
    assert cp.id == 0
    assert cp.status == ClientStatus.ACTIVE


def test_joint_decision_creation():
    d = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={
            0: ResourceAllocation(local_epochs=5, bandwidth_limit=10.0, compression_ratio=1.0),
            1: ResourceAllocation(local_epochs=5, bandwidth_limit=10.0, compression_ratio=1.0),
            2: ResourceAllocation(local_epochs=3, bandwidth_limit=5.0, compression_ratio=0.5),
        },
        reasoning="Test decision"
    )
    assert len(d.active_clients) == 3
    assert d.topology == TopologyType.STAR


def test_fl_state_creation():
    cp = ClientProfile(
        id=0, status=ClientStatus.ACTIVE, battery=0.5,
        compute_capability=0.5, bandwidth=2.0, data_size=200,
        label_distribution={0: 200}, distance_to_server=100.0,
        last_local_loss=0.9, rounds_participated=0,
        last_update_size_bytes=0, can_aggregate=False
    )
    state = FLState(
        round=0,
        client_profiles=[cp],
        global_model_state=GlobalModelState(current_loss=2.3, convergence_trend=0.0, rounds_completed=0),
        budget_state=BudgetState(communication_budget_remaining=1e9, energy_budget_remaining=1e6),
        history={"previous_selections": [], "previous_topologies": [], "previous_costs": [], "previous_accuracy_gains": []}
    )
    assert state.round == 0
    assert len(state.client_profiles) == 1


def test_constraint_analysis_creation():
    a = ConstraintAnalysis(
        agent_role=AgentRole.TOPOLOGY,
        proposed_topology=TopologyType.HIERARCHICAL,
        rationale="Many low-bandwidth clients, hierarchical reduces upload cost",
        constraints_identified=["ring exceeds comm budget at 524MB"],
        recommendations=["use compression if selecting >12 clients"],
        tool_results={"star": "165MB", "hierarchical": "110MB"},
    )
    assert a.agent_role == AgentRole.TOPOLOGY
    assert a.proposed_topology == TopologyType.HIERARCHICAL
    assert len(a.constraints_identified) == 1
    assert len(a.tool_results) == 2


def test_analysis_message_creation():
    analysis = ConstraintAnalysis(
        agent_role=AgentRole.AGGREGATION,
        proposed_clients=[0, 2, 5],
        rationale="These clients have diverse label distributions",
        constraints_identified=["Without clients [1,4,9], labels [3,7] are uncovered"],
    )
    msg = AnalysisMessage(sender=AgentRole.AGGREGATION, round=1, analysis=analysis)
    assert msg.sender == AgentRole.AGGREGATION
    assert len(msg.analysis.constraints_identified) == 1


def test_orchestration_outcome_creation():
    decision = JointFLDecision(
        active_clients=[0, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={
            0: ResourceAllocation(local_epochs=5),
            2: ResourceAllocation(local_epochs=3),
        },
        reasoning="Constraint intersection resolved after 2 rounds"
    )
    outcome = OrchestrationOutcome(
        decision=decision,
        analysis_rounds=2,
        consensus_reached=True
    )
    assert outcome.analysis_rounds == 2
    assert outcome.consensus_reached is True


def test_global_model_state_has_accuracy():
    state = GlobalModelState(current_loss=1.0, current_accuracy=0.55, convergence_trend=0.01, rounds_completed=5)
    assert state.current_accuracy == 0.55


def test_client_profile_has_eval_loss():
    profile = ClientProfile(
        id=0, status=ClientStatus.ACTIVE, battery=0.5,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 250, 1: 250}, distance_to_server=0.0,
    )
    assert profile.local_eval_loss is None  # default
    profile2 = ClientProfile(
        id=1, status=ClientStatus.ACTIVE, battery=0.5,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 250, 1: 250}, distance_to_server=0.0,
        local_eval_loss=2.34,
    )
    assert profile2.local_eval_loss == 2.34


def test_joint_decision_has_aggregation_scheme_default():
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )
    d = JointFLDecision(
        active_clients=[0],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={0: ResourceAllocation()},
    )
    assert d.aggregation_scheme == "data_size"
    assert d.aggregation_weights is None


def test_joint_decision_accepts_explicit_aggregation_weights():
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )
    d = JointFLDecision(
        active_clients=[0, 1, 2],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={0: ResourceAllocation(), 1: ResourceAllocation(), 2: ResourceAllocation()},
        aggregation_scheme="explicit",
        aggregation_weights={0: 0.5, 1: 0.3, 2: 0.2},
    )
    assert d.aggregation_scheme == "explicit"
    assert d.aggregation_weights == {0: 0.5, 1: 0.3, 2: 0.2}


def test_fl_state_has_predicted_failures_empty_by_default():
    from src.agent.schemas import (
        FLState, GlobalModelState, BudgetState
    )
    s = FLState(
        round=0,
        client_profiles=[],
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e9,
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    assert s.predicted_failures == []


def test_agent_role_includes_aggregation():
    from src.agent.schemas import AgentRole
    assert AgentRole.AGGREGATION.value == "aggregation"


def test_constraint_analysis_has_aggregation_fields():
    from src.agent.schemas import ConstraintAnalysis, AgentRole
    a = ConstraintAnalysis(agent_role=AgentRole.AGGREGATION)
    assert a.proposed_aggregation_scheme is None
    assert a.proposed_aggregation_weights is None


def test_constraint_analysis_rejects_invalid_aggregation_scheme():
    """proposed_aggregation_scheme is a Literal — invalid values must be rejected
    at construction time so the error points at the agent output, not downstream."""
    from pydantic import ValidationError
    from src.agent.schemas import ConstraintAnalysis, AgentRole
    with pytest.raises(ValidationError):
        ConstraintAnalysis(
            agent_role=AgentRole.AGGREGATION,
            proposed_aggregation_scheme="foobar",
        )


def test_joint_decision_rejects_invalid_aggregation_scheme():
    from pydantic import ValidationError
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )
    with pytest.raises(ValidationError):
        JointFLDecision(
            active_clients=[0],
            topology=TopologyType.STAR,
            topology_config=TopologyConfig(type=TopologyType.STAR),
            resource_allocation={0: ResourceAllocation()},
            aggregation_scheme="foobar",
        )


def test_joint_decision_uses_active_clients_field_name():
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )
    d = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={0: ResourceAllocation(), 1: ResourceAllocation()},
    )
    assert d.active_clients == [0, 1]
    assert not hasattr(d, "selected_clients")
