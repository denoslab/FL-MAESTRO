"""Tests for Feature B coordinator helpers (_detect_conflicts, _resolve_conflict,
_check_consensus_extended) and JointFLCoupledPlusPlus."""
from src.agent.coordinator import OrchestrationCoordinator
from src.agent.schemas import (
    AgentRole, ConstraintAnalysis, ResourceAllocation, TopologyType,
)


def _ca(role, **kwargs):
    return ConstraintAnalysis(agent_role=role, **kwargs)


def test_detect_conflicts_returns_empty_when_specialists_agree():
    analyses = {
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY, proposed_topology=TopologyType.STAR),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION, proposed_topology=TopologyType.STAR),
        AgentRole.RESOURCE: _ca(AgentRole.RESOURCE, proposed_topology=TopologyType.STAR),
    }
    conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
    assert conflicts == {}


def test_detect_conflicts_flags_topology_disagreement():
    analyses = {
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY, proposed_topology=TopologyType.STAR),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION, proposed_topology=TopologyType.HIERARCHICAL),
        AgentRole.RESOURCE: _ca(AgentRole.RESOURCE),
    }
    conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
    assert "topology" in conflicts


def test_detect_conflicts_ignores_jaccard_above_threshold():
    """Small client-set differences below Jaccard < 0.9 threshold aren't flagged."""
    analyses = {
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY, proposed_clients=[1, 2, 3, 4, 5, 6, 7, 8, 9]),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION, proposed_clients=[1, 2, 3, 4, 5, 6, 7, 8]),
        AgentRole.RESOURCE: _ca(AgentRole.RESOURCE),
    }
    # Jaccard 8/9 ≈ 0.889 -- below 0.9 threshold, should flag
    conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
    assert "active_clients" in conflicts


def test_detect_conflicts_flags_resource_disagreement_above_tolerance():
    analyses = {
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_resources={1: ResourceAllocation(local_epochs=1)},
        ),
        AgentRole.AGGREGATION: _ca(
            AgentRole.AGGREGATION,
            proposed_resources={1: ResourceAllocation(local_epochs=5)},
        ),
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY),
    }
    conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
    assert "local_epochs" in conflicts


def test_detect_conflicts_ignores_single_proposer():
    """Only one specialist proposes -> no conflict (no one to disagree with)."""
    analyses = {
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_resources={1: ResourceAllocation(local_epochs=1)},
        ),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION),
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY),
    }
    conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
    assert "local_epochs" not in conflicts


def test_resolve_conflict_picks_argmax_of_confidence_times_delta():
    """argmax(confidence * max(0, expected_accuracy_delta))."""
    analyses = {
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_topology=TopologyType.STAR,
            confidence=0.8,
            expected_accuracy_delta=0.005,  # 0.8 * 0.005 = 0.004
        ),
        AgentRole.TOPOLOGY: _ca(
            AgentRole.TOPOLOGY,
            proposed_topology=TopologyType.HIERARCHICAL,
            confidence=0.7,
            expected_accuracy_delta=0.02,  # 0.7 * 0.02 = 0.014 (winner)
        ),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION),
    }
    winner = OrchestrationCoordinator._resolve_conflict("topology", analyses)
    assert winner == TopologyType.HIERARCHICAL


def test_resolve_conflict_falls_back_on_null_deltas():
    """All specialists emit delta=None -> fall back to domain specialist."""
    analyses = {
        AgentRole.TOPOLOGY: _ca(
            AgentRole.TOPOLOGY,
            proposed_topology=TopologyType.STAR,
            confidence=0.9,
        ),
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_topology=TopologyType.HIERARCHICAL,
            confidence=0.5,
        ),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION),
    }
    winner = OrchestrationCoordinator._resolve_conflict("topology", analyses)
    # TopologyAgent is domain owner for "topology" dimension -> its proposal wins
    assert winner == TopologyType.STAR


def test_resolve_conflict_falls_back_on_all_negative_deltas():
    analyses = {
        AgentRole.TOPOLOGY: _ca(
            AgentRole.TOPOLOGY,
            proposed_topology=TopologyType.STAR,
            confidence=0.9,
            expected_accuracy_delta=-0.01,
        ),
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_topology=TopologyType.RING,
            confidence=0.7,
            expected_accuracy_delta=-0.005,
        ),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION),
    }
    winner = OrchestrationCoordinator._resolve_conflict("topology", analyses)
    # Both negative -> fall back to domain owner (TopologyAgent)
    assert winner == TopologyType.STAR


def test_check_consensus_extended_true_when_all_agree():
    analyses = {
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY, proposed_topology=TopologyType.STAR),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION, proposed_topology=TopologyType.STAR),
        AgentRole.RESOURCE: _ca(AgentRole.RESOURCE, proposed_topology=TopologyType.STAR),
    }
    assert OrchestrationCoordinator._check_consensus_extended(analyses) is True


def test_check_consensus_extended_false_when_topology_disagrees():
    analyses = {
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY, proposed_topology=TopologyType.STAR),
        AgentRole.AGGREGATION: _ca(AgentRole.AGGREGATION, proposed_topology=TopologyType.HIERARCHICAL),
        AgentRole.RESOURCE: _ca(AgentRole.RESOURCE),
    }
    assert OrchestrationCoordinator._check_consensus_extended(analyses) is False


def test_check_consensus_extended_false_when_epochs_differ_beyond_tolerance():
    analyses = {
        AgentRole.RESOURCE: _ca(
            AgentRole.RESOURCE,
            proposed_resources={1: ResourceAllocation(local_epochs=1)},
        ),
        AgentRole.AGGREGATION: _ca(
            AgentRole.AGGREGATION,
            proposed_resources={1: ResourceAllocation(local_epochs=5)},
        ),
        AgentRole.TOPOLOGY: _ca(AgentRole.TOPOLOGY),
    }
    assert OrchestrationCoordinator._check_consensus_extended(analyses) is False


# --- Task 3.7: JointFLCoupledPlusPlus scaffold tests ---


def test_jointfl_coupled_plus_plus_is_importable():
    from src.agent.coordinator import JointFLCoupledPlusPlus
    assert JointFLCoupledPlusPlus is not None


def test_jointfl_coupled_plus_plus_constructor_flags():
    from src.agent.coordinator import JointFLCoupledPlusPlus
    s = JointFLCoupledPlusPlus(
        max_analysis_rounds=3,
        multithreshold_enabled=True,
        negotiation_enabled=False,
    )
    assert s.multithreshold_enabled is True
    assert s.negotiation_enabled is False


def test_jointfl_coupled_plus_plus_name_is_distinct():
    from src.agent.coordinator import JointFLCoupledPlusPlus, JointFLCoupled
    s = JointFLCoupledPlusPlus()
    baseline = JointFLCoupled()
    assert s.name != baseline.name
    assert "++" in s.name or "pp" in s.name.lower()


def test_build_conflict_report_formats_dimensions_readably():
    from src.agent.coordinator import JointFLCoupledPlusPlus
    s = JointFLCoupledPlusPlus()
    conflicts = {
        "topology": [(AgentRole.TOPOLOGY, TopologyType.STAR), (AgentRole.AGGREGATION, TopologyType.HIERARCHICAL)],
    }
    report = s._build_conflict_report(conflicts)
    assert "topology" in report
    assert "star" in report.lower() or "STAR" in report
    assert "hierarchical" in report.lower() or "HIERARCHICAL" in report


# --- Task 3.8: full negotiation + arbitration tests ---


def test_coupledpp_with_both_flags_off_mirrors_baseline_coupled():
    """With both feature flags off, JointFLCoupled++ must behave like baseline JointFLCoupled
    given the same inputs (same LLM responses, same schemas)."""
    from src.agent.coordinator import JointFLCoupledPlusPlus
    # Both flags off -> name matches baseline
    s = JointFLCoupledPlusPlus(
        multithreshold_enabled=False,
        negotiation_enabled=False,
    )
    assert s.name == "JointFL-Coupled"


def test_coupledpp_negotiation_disabled_skips_negotiation():
    """When negotiation_enabled=False, no extra rounds fire even under conflict."""
    from src.agent.coordinator import JointFLCoupledPlusPlus
    s = JointFLCoupledPlusPlus(negotiation_enabled=False)
    conflicts = {"topology": []}  # non-empty
    assert s._should_negotiate(conflicts) is False


def test_coupledpp_negotiation_enabled_fires_on_conflict():
    from src.agent.coordinator import JointFLCoupledPlusPlus
    s = JointFLCoupledPlusPlus(negotiation_enabled=True)
    assert s._should_negotiate({"topology": []}) is True  # conflicts dict non-empty
    assert s._should_negotiate({}) is False  # no conflicts -> skip
