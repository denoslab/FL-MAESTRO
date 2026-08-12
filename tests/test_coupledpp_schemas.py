"""Tests for coupledpp schema extensions (Feature A + B field additions)."""
import pytest
from pydantic import ValidationError

from src.agent.schemas import (
    FLState, GlobalModelState, BudgetState, ConstraintAnalysis, AgentRole,
    OrchestrationOutcome, JointFLDecision, TopologyType, TopologyConfig,
)


def _empty_state(**overrides):
    base = dict(
        round=0,
        client_profiles=[],
        global_model_state=GlobalModelState(
            current_loss=2.0, convergence_trend=0.0, rounds_completed=0
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e9, energy_budget_remaining=1e6
        ),
        history={},
    )
    base.update(overrides)
    return FLState(**base)


def test_fl_state_predicted_failures_by_threshold_defaults_empty():
    state = _empty_state()
    assert state.predicted_failures_by_threshold == {}


def test_fl_state_predicted_failures_by_threshold_accepts_dict():
    state = _empty_state(predicted_failures_by_threshold={2: [], 3: [5], 5: [5, 6]})
    assert state.predicted_failures_by_threshold[3] == [5]
    assert state.predicted_failures_by_threshold[5] == [5, 6]


def test_fl_state_backwards_compat_predicted_failures_still_works():
    state = _empty_state(predicted_failures=[1, 2, 3])
    assert state.predicted_failures == [1, 2, 3]
    # New field defaults to empty when not set
    assert state.predicted_failures_by_threshold == {}


def test_constraint_analysis_confidence_defaults_to_one():
    ca = ConstraintAnalysis(agent_role=AgentRole.TOPOLOGY)
    assert ca.confidence == 1.0


def test_constraint_analysis_expected_accuracy_delta_defaults_to_none():
    ca = ConstraintAnalysis(agent_role=AgentRole.RESOURCE)
    assert ca.expected_accuracy_delta is None


def test_constraint_analysis_confidence_accepts_range_0_to_1():
    ca = ConstraintAnalysis(agent_role=AgentRole.TOPOLOGY, confidence=0.6)
    assert ca.confidence == 0.6


def test_constraint_analysis_confidence_rejects_above_one():
    with pytest.raises(ValidationError):
        ConstraintAnalysis(agent_role=AgentRole.TOPOLOGY, confidence=1.5)


def test_constraint_analysis_confidence_rejects_below_zero():
    with pytest.raises(ValidationError):
        ConstraintAnalysis(agent_role=AgentRole.TOPOLOGY, confidence=-0.1)


def test_constraint_analysis_expected_accuracy_delta_accepts_signed_float():
    ca_pos = ConstraintAnalysis(agent_role=AgentRole.AGGREGATION, expected_accuracy_delta=0.015)
    ca_neg = ConstraintAnalysis(agent_role=AgentRole.AGGREGATION, expected_accuracy_delta=-0.008)
    assert ca_pos.expected_accuracy_delta == 0.015
    assert ca_neg.expected_accuracy_delta == -0.008


def test_constraint_analysis_expected_accuracy_delta_rejects_out_of_range():
    with pytest.raises(ValidationError):
        ConstraintAnalysis(agent_role=AgentRole.AGGREGATION, expected_accuracy_delta=1.5)
    with pytest.raises(ValidationError):
        ConstraintAnalysis(agent_role=AgentRole.AGGREGATION, expected_accuracy_delta=-1.5)


def test_orchestration_outcome_negotiation_rounds_defaults_zero():
    decision = JointFLDecision(
        active_clients=[],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={},
    )
    outcome = OrchestrationOutcome(decision=decision, analysis_rounds=2)
    assert outcome.negotiation_rounds == 0


def test_orchestration_outcome_accepts_negotiation_rounds():
    decision = JointFLDecision(
        active_clients=[],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={},
    )
    outcome = OrchestrationOutcome(decision=decision, analysis_rounds=2, negotiation_rounds=1)
    assert outcome.negotiation_rounds == 1
