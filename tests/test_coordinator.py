# tests/test_coordinator.py
"""Tests for orchestration coordinator static methods and parsing logic."""
import pytest
from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, ClientProfile, ClientStatus,
    GlobalModelState, BudgetState, AgentRole, ConstraintAnalysis,
)


def _make_state(num_clients=5, battery=0.8):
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
        budget_state=BudgetState(communication_budget_remaining=1e9, energy_budget_remaining=1e6),
        history={},
    )


def test_parse_final_decision_static():
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    raw = '{"active_clients": [0, 1], "topology": "star", "topology_config": {"type": "star"}, "resource_allocation": {}, "reasoning": "test"}'
    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.topology == TopologyType.STAR
    assert 0 in decision.active_clients


def test_merge_analyses_static():
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    analyses = {
        AgentRole.TOPOLOGY: ConstraintAnalysis(
            agent_role=AgentRole.TOPOLOGY,
            proposed_topology="star",
            constraints_identified=["ring exceeds budget"],
        ),
        AgentRole.AGGREGATION: ConstraintAnalysis(
            agent_role=AgentRole.AGGREGATION,
            proposed_clients=[0, 1],
        ),
        AgentRole.RESOURCE: ConstraintAnalysis(agent_role=AgentRole.RESOURCE),
    }
    decision = OrchestrationCoordinator._merge_analyses(analyses, state)
    assert 0 in decision.active_clients
    assert decision.topology == TopologyType.STAR


def test_parse_final_decision_nested_aggregator_map():
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    raw = """{
      "active_clients": [0, 1, 2],
      "topology": "hierarchical",
      "topology_config": {
        "type": "hierarchical",
        "aggregator_assignments": {"aggregators": {"0": [1, 2]}}
      },
      "resource_allocation": {},
      "reasoning": "test"
    }"""
    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.topology == TopologyType.HIERARCHICAL
    assert decision.topology_config.aggregator_assignments == {0: [1, 2]}


def test_parse_final_decision_null_topology_config():
    # Gemma4-e4b emits '"topology_config": null' literally — dict.get("k", {})
    # would return None and crash on the downstream .get call. The parser
    # must coerce to {}.
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    raw = '{"active_clients": [0, 1], "topology": "star", "topology_config": null, "resource_allocation": {}, "reasoning": "test"}'
    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.topology == TopologyType.STAR
    assert decision.topology_config.aggregator_assignments is None


def test_parse_final_decision_null_resource_allocation():
    # Same failure mode for resource_allocation: null value must become an
    # empty dict, not crash .items().
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    raw = '{"active_clients": [0, 1], "topology": "star", "topology_config": {"type": "star"}, "resource_allocation": null, "reasoning": "test"}'
    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.topology == TopologyType.STAR
    assert decision.resource_allocation == {}


def test_parse_final_decision_null_entry_inside_resource_allocation():
    # LLM may emit per-client null in resource_allocation, e.g.
    # {"0": {...}, "5": null}. Skip the null entry; don't crash.
    from src.agent.coordinator import OrchestrationCoordinator
    state = _make_state()
    raw = (
        '{"active_clients": [0, 1], "topology": "star", '
        '"topology_config": {"type": "star"}, '
        '"resource_allocation": {"0": {"local_epochs": 5, "compression_ratio": 1.0, "bandwidth_limit": 10.0}, "5": null}, '
        '"reasoning": "test"}'
    )
    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert 0 in decision.resource_allocation
    assert 5 not in decision.resource_allocation


def test_merge_analyses_propagates_aggregation_agent_scheme_proposal():
    """The new merge fallback must read proposed_aggregation_scheme from the
    AggregationAgent's ConstraintAnalysis. Old merge ignored it (and would
    rely on the JointFLDecision default 'data_size'), so setting a
    non-default scheme forces the test to require the new code."""
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState,
        AgentRole, ConstraintAnalysis, TopologyType
    )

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
            communication_budget_remaining=1e12,
            energy_budget_remaining=1e6,
        ),
        history={},
    )
    analyses = {
        AgentRole.TOPOLOGY: ConstraintAnalysis(
            agent_role=AgentRole.TOPOLOGY,
            proposed_topology=TopologyType.STAR,
        ),
        AgentRole.AGGREGATION: ConstraintAnalysis(
            agent_role=AgentRole.AGGREGATION,
            proposed_aggregation_scheme="loss_weighted",
        ),
        AgentRole.RESOURCE: ConstraintAnalysis(
            agent_role=AgentRole.RESOURCE,
        ),
    }

    decision = OrchestrationCoordinator._merge_analyses(analyses, state)
    assert set(decision.active_clients) == {0, 1, 2, 3, 4}
    # Old merge would default to "data_size"; new merge reads the proposal
    assert decision.aggregation_scheme == "loss_weighted"


def test_merge_analyses_excludes_predicted_failures():
    """Active clients = non-departed minus predicted_failures."""
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState,
        AgentRole, ConstraintAnalysis, TopologyType
    )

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
            communication_budget_remaining=1e12,
            energy_budget_remaining=1e6,
        ),
        history={},
        predicted_failures=[2, 4],
    )
    analyses = {
        AgentRole.TOPOLOGY: ConstraintAnalysis(
            agent_role=AgentRole.TOPOLOGY,
            proposed_topology=TopologyType.STAR,
        ),
        AgentRole.AGGREGATION: ConstraintAnalysis(
            agent_role=AgentRole.AGGREGATION,
        ),
        AgentRole.RESOURCE: ConstraintAnalysis(
            agent_role=AgentRole.RESOURCE,
        ),
    }

    decision = OrchestrationCoordinator._merge_analyses(analyses, state)
    assert set(decision.active_clients) == {0, 1, 3}  # 2 and 4 excluded


def test_parse_final_decision_reads_aggregation_fields():
    """Coordinator JSON parser must populate aggregation_scheme and
    aggregation_weights from the LLM response."""
    import json
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState, AgentRole
    )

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

    raw = json.dumps({
        "active_clients": [0, 1],
        "topology": "star",
        "topology_config": {"type": "star", "aggregator_assignments": None},
        "resource_allocation": {
            "0": {"local_epochs": 5, "compression_ratio": 1.0, "bandwidth_limit": 10.0},
            "1": {"local_epochs": 5, "compression_ratio": 1.0, "bandwidth_limit": 10.0},
        },
        "aggregation_scheme": "loss_weighted",
        "aggregation_weights": {"0": 0.7, "1": 0.3},
        "reasoning": "test",
    })

    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.aggregation_scheme == "loss_weighted"
    assert decision.aggregation_weights == {0: 0.7, 1: 0.3}
    assert set(decision.active_clients) == {0, 1}


def test_parse_final_decision_respects_explicit_empty_active_clients():
    """An explicit empty active_clients list must NOT fall through to
    selected_clients. This guards against the `or` operator treating [] as
    falsy and silently substituting a different field."""
    import json
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )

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

    raw = json.dumps({
        "active_clients": [],
        "selected_clients": [0, 1],  # should be IGNORED because active_clients is explicit []
        "topology": "star",
        "topology_config": {"type": "star", "aggregator_assignments": None},
        "resource_allocation": {},
        "aggregation_scheme": "uniform",
        "reasoning": "all clients predicted to fail",
    })

    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    # Explicit empty list must be preserved, not overridden by selected_clients
    assert decision.active_clients == []


def test_parse_final_decision_normalizes_unknown_aggregation_scheme():
    """Unknown scheme strings from the LLM must be normalized to 'data_size'
    rather than crash Pydantic at JointFLDecision construction time."""
    import json
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )

    profiles = [
        ClientProfile(
            id=0, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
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

    raw = json.dumps({
        "active_clients": [0],
        "topology": "star",
        "topology_config": {"type": "star", "aggregator_assignments": None},
        "resource_allocation": {"0": {"local_epochs": 5, "compression_ratio": 1.0, "bandwidth_limit": 10.0}},
        "aggregation_scheme": "fedavg",  # not in the Literal set
        "reasoning": "test",
    })

    decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
    assert decision.aggregation_scheme == "data_size"


def test_jointfl_single_prompt_mentions_active_clients_not_selection():
    """JointFLSingle combined prompt must use the new vocabulary:
    active_clients, aggregation_scheme, predicted_failures. The old
    'CLIENT SELECTION' rule must be gone."""
    from src.agent.coordinator import JOINTFL_SINGLE_PROMPT
    assert "active_clients" in JOINTFL_SINGLE_PROMPT
    assert "aggregation_scheme" in JOINTFL_SINGLE_PROMPT
    assert (
        "predicted_failures" in JOINTFL_SINGLE_PROMPT.lower()
        or "battery" in JOINTFL_SINGLE_PROMPT.lower()
    )
    assert "CLIENT SELECTION" not in JOINTFL_SINGLE_PROMPT
    # And ensure the old selected_clients JSON key is gone from the schema
    assert "selected_clients" not in JOINTFL_SINGLE_PROMPT


def test_format_analysis_summary_includes_per_client_resources():
    """_format_analysis_summary must surface per-client epoch and compression
    values (not just a count) so the Coordinator LLM can act on Rule 3."""
    from src.agent.coordinator import OrchestrationCoordinator
    from src.agent.schemas import (
        AgentRole, ConstraintAnalysis, ResourceAllocation, AnalysisMessage,
    )

    analysis = ConstraintAnalysis(
        agent_role=AgentRole.RESOURCE,
        proposed_resources={
            1: ResourceAllocation(local_epochs=8, compression_ratio=0.5, bandwidth_limit=10.0),
            2: ResourceAllocation(local_epochs=3, compression_ratio=0.25, bandwidth_limit=5.0),
        },
        rationale="Applied Formula 1",
    )
    message = AnalysisMessage(
        sender=AgentRole.RESOURCE,
        round=0,
        analysis=analysis,
        is_final=False,
    )
    coordinator = OrchestrationCoordinator.__new__(OrchestrationCoordinator)
    summary = coordinator._format_analysis_summary(
        analyses={AgentRole.RESOURCE: analysis},
        messages=[message],
    )
    # Per-round loop should show per-client epochs and compression
    assert "epochs=8" in summary, f"Expected 'epochs=8' in summary, got: {summary}"
    assert "compress=0.5" in summary, f"Expected 'compress=0.5' in summary, got: {summary}"
    assert "epochs=3" in summary, f"Expected 'epochs=3' in summary, got: {summary}"
    assert "compress=0.25" in summary, f"Expected 'compress=0.25' in summary, got: {summary}"
    # Final Analyses section should also mention resources
    assert "Final Analyses" in summary, f"Expected 'Final Analyses' in summary, got: {summary}"
    # Confirm resources appear in the Final Analyses section too
    final_idx = summary.index("Final Analyses")
    final_section = summary[final_idx:]
    assert "epochs=8" in final_section, (
        f"Expected 'epochs=8' in Final Analyses section, got: {final_section}"
    )
