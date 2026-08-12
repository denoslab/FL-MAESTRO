# src/agent/coordinator.py
"""Orchestration coordinator: manages multi-agent coupled constraint reasoning.

Uses 3 specialist CAMEL-AI ChatAgents in a structured constraint analysis protocol:
  Round 0: Each agent analyzes independently using domain tools
  Round 1-N: Each agent sees others' constraints, adjusts recommendations
  Final: Coordinator resolves constraint intersection into a joint decision

Also provides JointFLCoupled (Strategy subclass) for integration with FL server.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

from src.agent.schemas import (
    FLState, JointFLDecision, TopologyType, TopologyConfig,
    ResourceAllocation, AgentRole, ConstraintAnalysis,
    AnalysisMessage, OrchestrationOutcome, ClientStatus,
)
from src.agent.prompts import COORDINATOR_PROMPT, format_fl_state_for_prompt
from src.agent.specialists import (
    TopologyAgent, AggregationAgent, ResourceAgent,
    DEFAULT_MODEL_PLATFORM, DEFAULT_MODEL_TYPE,
    create_model_backend, ModelBackendConfig, _normalize_topology,
    _install_retry_on_model,
    AGENT_STEP_TIMEOUT_SECONDS,
)
from src.agent.validator import validate_decision, fix_decision
from src.baselines.base import Strategy

logger = logging.getLogger(__name__)


class OrchestrationCoordinator:
    """Orchestrates multi-agent coupled constraint reasoning.

    Args:
        max_rounds: Maximum analysis rounds (default 3).
        model_platform: LLM platform for all agents.
        model_type: LLM model type for all agents.
    """

    def __init__(
        self,
        max_rounds: int = 3,
        model_platform=None,
        model_type=None,
        backend_config: ModelBackendConfig | None = None,
    ):
        self.max_rounds = max_rounds

        coordinator_prompt = COORDINATOR_PROMPT

        if backend_config:
            # New path: use backend config
            self.topology_agent = TopologyAgent(backend_config=backend_config)
            self.aggregation_agent = AggregationAgent(backend_config=backend_config)
            self.resource_agent = ResourceAgent(backend_config=backend_config)
            self.agents = [self.topology_agent, self.aggregation_agent, self.resource_agent]
            self.coordinator_agent = ChatAgent(
                system_message=coordinator_prompt,
                model=create_model_backend(backend_config),
                step_timeout=AGENT_STEP_TIMEOUT_SECONDS,
            )
        else:
            # Legacy path: use model_platform/model_type
            _platform = model_platform or DEFAULT_MODEL_PLATFORM
            _type = model_type or DEFAULT_MODEL_TYPE

            def _make_model():
                model = ModelFactory.create(model_platform=_platform, model_type=_type)
                _install_retry_on_model(model)
                return model

            self.topology_agent = TopologyAgent(model=_make_model())
            self.aggregation_agent = AggregationAgent(model=_make_model())
            self.resource_agent = ResourceAgent(model=_make_model())
            self.agents = [self.topology_agent, self.aggregation_agent, self.resource_agent]
            self.coordinator_agent = ChatAgent(
                system_message=coordinator_prompt,
                model=_make_model(),
                step_timeout=AGENT_STEP_TIMEOUT_SECONDS,
            )

    def run_orchestration(self, state: FLState) -> OrchestrationOutcome:
        """Run multi-round constraint analysis and return the outcome.

        Args:
            state: Current FL state.

        Returns:
            OrchestrationOutcome with the final decision and analysis transcript.
        """
        # Reset agents between FL rounds
        for agent in self.agents:
            agent.reset()
        self.coordinator_agent.reset()

        all_messages: list[AnalysisMessage] = []
        analyses: dict[AgentRole, ConstraintAnalysis] = {}

        for analysis_round in range(self.max_rounds):
            round_analyses = {}

            for agent in self.agents:
                analysis = agent.analyze(
                    state=state,
                    other_analyses=[a for r, a in analyses.items() if r != agent.role] if analyses else None,
                    analysis_round=analysis_round,
                )
                round_analyses[agent.role] = analysis

                is_final = (analysis_round == self.max_rounds - 1)
                msg = AnalysisMessage(
                    sender=agent.role,
                    round=analysis_round,
                    analysis=analysis,
                    is_final=is_final,
                )
                all_messages.append(msg)

            analyses = round_analyses

            # Check for early consensus
            if analysis_round > 0 and self._check_consensus(analyses):
                logger.info(f"Consensus reached at analysis round {analysis_round}")
                break

        # Resolve constraints into final decision
        decision = self._resolve_constraints(state, analyses, all_messages)

        # Validate and fix if needed
        validation = validate_decision(decision, state)
        if not validation.is_valid:
            logger.warning(f"Decision invalid: {validation.violations}. Attempting fix.")
            decision = fix_decision(decision, state)

        consensus = self._check_consensus(analyses)
        return OrchestrationOutcome(
            decision=decision,
            analysis_rounds=len(set(m.round for m in all_messages)),
            messages=all_messages,
            consensus_reached=consensus,
        )

    def _check_consensus(self, analyses: dict[AgentRole, ConstraintAnalysis]) -> bool:
        """Check if agents have reached consensus on topology."""
        topologies = set()
        for a in analyses.values():
            if a.proposed_topology:
                topologies.add(a.proposed_topology)
        # Consensus if all agree on topology (or only one proposed)
        return len(topologies) <= 1

    # Mapping from conflict-dimension name to the domain-owner specialist.
    # Used as the fall-back when no weighted winner exists.
    _DIMENSION_OWNER = {
        "topology": AgentRole.TOPOLOGY,
        "active_clients": AgentRole.RESOURCE,
        "local_epochs": AgentRole.RESOURCE,
        "aggregation_scheme": AgentRole.AGGREGATION,
    }

    @staticmethod
    def _resolve_conflict(
        dimension: str,
        analyses: dict[AgentRole, ConstraintAnalysis],
    ):
        """Pick the winning value for a contested dimension.

        Weight each proposal by confidence * max(0, expected_accuracy_delta).
        Return the proposer's value with the highest weight. If all weights
        are zero (null delta, zero delta, or negative delta everywhere),
        fall back to the domain-owner specialist's proposal. If the domain
        owner didn't propose, fall back to any specialist's proposal in
        AgentRole iteration order.
        """
        # Map dimension name to (accessor fn on ConstraintAnalysis that returns the proposal).
        accessors = {
            "topology": lambda a: a.proposed_topology,
            "active_clients": lambda a: a.proposed_clients,
            "local_epochs": lambda a: a.proposed_resources,
            "aggregation_scheme": lambda a: a.proposed_aggregation_scheme,
        }
        get_value = accessors[dimension]

        # Collect proposers
        proposers = [(r, a, get_value(a)) for r, a in analyses.items() if get_value(a) is not None]
        if not proposers:
            return None

        # Weighted argmax
        best_weight = 0.0
        best_value = None
        for role, analysis, value in proposers:
            delta = analysis.expected_accuracy_delta or 0.0
            weight = analysis.confidence * max(0.0, delta)
            if weight > best_weight:
                best_weight = weight
                best_value = value

        if best_value is not None:
            return best_value

        # Fallback: domain owner's proposal
        owner = OrchestrationCoordinator._DIMENSION_OWNER.get(dimension)
        if owner is not None:
            for role, _, value in proposers:
                if role == owner:
                    return value
        # Last resort: first proposer
        return proposers[0][2]

    @staticmethod
    def _detect_conflicts(
        analyses: dict[AgentRole, ConstraintAnalysis],
    ) -> dict[str, list[tuple[AgentRole, object]]]:
        """Identify dimensions where specialists disagree.

        Returns a dict keyed by dimension name; values are the list of
        (agent_role, proposed_value) tuples in conflict. Empty dict means
        all specialists agree (or at most one proposed for each dimension).

        Dimensions checked:
        - topology: conflict iff >1 distinct proposed_topology
        - active_clients: conflict iff Jaccard similarity < 0.9 between any two proposers
        - local_epochs: conflict iff any per-client |epochs_i - epochs_j| > 1
        - aggregation_scheme: conflict iff >1 distinct proposed_aggregation_scheme
        """
        conflicts: dict[str, list[tuple[AgentRole, object]]] = {}

        # Topology
        topo_proposers = [(r, a.proposed_topology) for r, a in analyses.items() if a.proposed_topology]
        distinct_topos = {t for _, t in topo_proposers}
        if len(distinct_topos) > 1:
            conflicts["topology"] = topo_proposers

        # Active clients (Jaccard)
        client_proposers = [(r, set(a.proposed_clients)) for r, a in analyses.items() if a.proposed_clients]
        if len(client_proposers) >= 2:
            jaccard_below_threshold = False
            for i in range(len(client_proposers)):
                for j in range(i + 1, len(client_proposers)):
                    set_i, set_j = client_proposers[i][1], client_proposers[j][1]
                    union = set_i | set_j
                    if not union:
                        continue
                    jaccard = len(set_i & set_j) / len(union)
                    if jaccard < 0.9:
                        jaccard_below_threshold = True
                        break
                if jaccard_below_threshold:
                    break
            if jaccard_below_threshold:
                conflicts["active_clients"] = [(r, sorted(s)) for r, s in client_proposers]

        # Local epochs (per-client L1 > 1)
        epoch_proposers = [(r, a.proposed_resources) for r, a in analyses.items() if a.proposed_resources]
        if len(epoch_proposers) >= 2:
            any_conflict = False
            for i in range(len(epoch_proposers)):
                for j in range(i + 1, len(epoch_proposers)):
                    res_i, res_j = epoch_proposers[i][1], epoch_proposers[j][1]
                    shared_cids = set(res_i.keys()) & set(res_j.keys())
                    for cid in shared_cids:
                        if abs(res_i[cid].local_epochs - res_j[cid].local_epochs) > 1:
                            any_conflict = True
                            break
                    if any_conflict:
                        break
                if any_conflict:
                    break
            if any_conflict:
                conflicts["local_epochs"] = [(r, v) for r, v in epoch_proposers]

        # Aggregation scheme
        scheme_proposers = [
            (r, a.proposed_aggregation_scheme)
            for r, a in analyses.items()
            if a.proposed_aggregation_scheme
        ]
        distinct_schemes = {s for _, s in scheme_proposers}
        if len(distinct_schemes) > 1:
            conflicts["aggregation_scheme"] = scheme_proposers

        return conflicts

    @staticmethod
    def _check_consensus_extended(
        analyses: dict[AgentRole, ConstraintAnalysis],
    ) -> bool:
        """True iff specialists converge on all contested dimensions.

        Replacement for the topology-only _check_consensus. Consensus holds
        iff _detect_conflicts returns empty — i.e. no disagreement on
        topology, active_clients (Jaccard >= 0.9), local_epochs (per-client
        L1 <= 1), or aggregation_scheme.
        """
        return len(OrchestrationCoordinator._detect_conflicts(analyses)) == 0

    def _resolve_constraints(
        self,
        state: FLState,
        analyses: dict[AgentRole, ConstraintAnalysis],
        messages: list[AnalysisMessage],
    ) -> JointFLDecision:
        """Use coordinator agent to resolve constraint intersection into a final decision.

        Thin wrapper around _synthesize_decision that preserves the historical
        (state, analyses, messages) signature used by run_orchestration.
        """
        return self._synthesize_decision(state, analyses, messages)

    def _synthesize_decision(
        self,
        state: FLState,
        analyses: dict[AgentRole, ConstraintAnalysis],
        messages: list[AnalysisMessage] | None = None,
    ) -> JointFLDecision:
        """Call the coordinator agent to synthesize a final JointFLDecision
        from the specialists' analyses. Extracted so JointFLCoupledPlusPlus
        can invoke the synthesis step without re-running the orchestration loop.

        If messages is None, a minimal single-round transcript is derived from
        analyses so _format_analysis_summary can still render a Per-Round section.
        """
        if messages is None:
            messages = [
                AnalysisMessage(sender=role, round=0, analysis=a, is_final=True)
                for role, a in analyses.items()
            ]

        state_str = format_fl_state_for_prompt(state.model_dump())
        analysis_summary = self._format_analysis_summary(analyses, messages)

        prompt = (
            f"Resolve these specialist constraint analyses into a final FL decision.\n\n"
            f"FL State:\n{state_str}\n\n"
            f"Constraint Analyses:\n{analysis_summary}\n\n"
            f"Provide the final JSON decision that satisfies all hard constraints."
        )

        response = self.coordinator_agent.step(prompt)
        raw = response.msgs[-1].content if response.msgs else ""

        return OrchestrationCoordinator._parse_final_decision(raw, state, analyses)

    def _format_analysis_summary(
        self,
        analyses: dict[AgentRole, ConstraintAnalysis],
        messages: list[AnalysisMessage],
    ) -> str:
        """Format the analysis transcript for the coordinator."""
        lines = []

        # Group by round
        rounds = {}
        for msg in messages:
            rounds.setdefault(msg.round, []).append(msg)

        for rnd, msgs in sorted(rounds.items()):
            lines.append(f"\n=== Analysis Round {rnd} ===")
            for msg in msgs:
                a = msg.analysis
                lines.append(f"\n[{a.agent_role.value.upper()} SPECIALIST]")
                if a.proposed_topology:
                    lines.append(f"  Topology: {a.proposed_topology}")
                if a.proposed_clients:
                    lines.append(f"  Clients: {a.proposed_clients}")
                if a.proposed_resources:
                    resources_summary = {
                        cid: f"epochs={alloc.local_epochs}, compress={alloc.compression_ratio}"
                        for cid, alloc in a.proposed_resources.items()
                    }
                    lines.append(f"  Resources: {resources_summary}")
                lines.append(f"  Rationale: {a.rationale[:200]}")
                if a.constraints_identified:
                    lines.append(f"  Constraints: {a.constraints_identified}")
                if a.recommendations:
                    lines.append(f"  Recommendations: {a.recommendations}")

        # Final analyses
        lines.append("\n=== Final Analyses ===")
        for role, a in analyses.items():
            parts = [f"topology={a.proposed_topology}", f"clients={a.proposed_clients}"]
            if a.proposed_resources:
                resources_summary = {
                    cid: f"epochs={alloc.local_epochs}, compress={alloc.compression_ratio}"
                    for cid, alloc in a.proposed_resources.items()
                }
                parts.append(f"resources={resources_summary}")
            lines.append(f"{role.value}: " + ", ".join(parts))

        return "\n".join(lines)

    @staticmethod
    def _parse_final_decision(
        raw: str,
        state: FLState,
        analyses: dict[AgentRole, ConstraintAnalysis],
    ) -> JointFLDecision:
        """Parse coordinator's response into a JointFLDecision."""
        text = raw.strip()

        # Extract JSON from ``` / ```json code fence if present. Use .find()
        # with a -1 sentinel so an unterminated fence (common with
        # open-weight models like Gemma4-e4b) doesn't raise ValueError.
        if "```json" in text:
            start = text.find("```json") + 7
            end = text.find("```", start)
            if end >= 0:
                text = text[start:end].strip()
            else:
                text = text[start:].strip()
        elif "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            if end >= 0:
                text = text[start:end].strip()
            else:
                text = text[start:].strip()

        try:
            brace_start = text.find("{")
            brace_end = text.rfind("}") + 1
            if brace_start >= 0 and brace_end > brace_start:
                data = json.loads(text[brace_start:brace_end])
            else:
                raise json.JSONDecodeError("No JSON", text, 0)
        except json.JSONDecodeError:
            logger.warning("Failed to parse coordinator response, falling back to analysis merge")
            return OrchestrationCoordinator._merge_analyses(analyses, state)

        # Build decision from parsed JSON
        try:
            topology = _normalize_topology(data.get("topology")) or TopologyType.STAR

            # `.get("key", {})` only uses the default when the key is ABSENT.
            # Open-weight models (Gemma4-e4b) occasionally emit the key with
            # an explicit null, which the default-dict form would pass through
            # as None and then crash at the downstream .get / .items call.
            # Coerce explicitly to dict.
            topo_config_data = data.get("topology_config") or {}
            if not isinstance(topo_config_data, dict):
                topo_config_data = {}
            agg_map = OrchestrationCoordinator._parse_aggregator_assignments(
                topo_config_data.get("aggregator_assignments")
            )
            topo_config = TopologyConfig(type=topology, aggregator_assignments=agg_map)

            # Use `is not None` so an explicit empty list from the LLM (e.g.
            # "active_clients": [] meaning all clients predicted to fail) is
            # respected rather than silently falling back to selected_clients.
            raw_active = data.get("active_clients")
            if raw_active is None:
                raw_active = data.get("selected_clients")
            active = OrchestrationCoordinator._parse_client_ids(raw_active)

            resources = {}
            raw_resources = data.get("resource_allocation") or {}
            if not isinstance(raw_resources, dict):
                raw_resources = {}
            for cid_str, alloc in raw_resources.items():
                if not isinstance(alloc, dict):
                    # Skip entries like {"5": null} — can't build a
                    # ResourceAllocation from them; server will apply defaults.
                    continue
                cid = int(cid_str)
                resources[cid] = ResourceAllocation(
                    local_epochs=max(1, min(20, int(alloc.get("local_epochs", 5)))),
                    compression_ratio=max(0.01, min(1.0, float(alloc.get("compression_ratio", 1.0)))),
                    bandwidth_limit=max(0.1, float(alloc.get("bandwidth_limit", 10.0))),
                )

            # Normalize aggregation_scheme: unknown values become "data_size"
            # (keeps the coordinator and _parse_analysis paths symmetric).
            ALLOWED_SCHEMES = {"uniform", "data_size", "loss_weighted", "explicit"}
            raw_scheme = data.get("aggregation_scheme", "data_size")
            agg_scheme = raw_scheme if raw_scheme in ALLOWED_SCHEMES else "data_size"
            raw_weights = data.get("aggregation_weights")
            agg_weights: dict[int, float] | None = None
            if isinstance(raw_weights, dict):
                agg_weights = {}
                for k, v in raw_weights.items():
                    try:
                        agg_weights[int(k)] = float(v)
                    except (TypeError, ValueError):
                        continue
                if not agg_weights:
                    agg_weights = None

            return JointFLDecision(
                active_clients=active,
                topology=topology,
                topology_config=topo_config,
                resource_allocation=resources,
                aggregation_scheme=agg_scheme,
                aggregation_weights=agg_weights,
                reasoning=data.get("reasoning", "Coordinator constraint resolution"),
            )
        except (ValueError, KeyError, TypeError) as e:
            logger.warning(f"Error building decision from coordinator output: {e}")
            return OrchestrationCoordinator._merge_analyses(analyses, state)

    @staticmethod
    def _parse_client_ids(raw: Any) -> list[int]:
        """Parse selected client IDs from coordinator JSON."""
        if not isinstance(raw, list):
            return []

        selected = []
        for value in raw:
            try:
                selected.append(int(value))
            except (TypeError, ValueError):
                continue
        return selected

    @staticmethod
    def _parse_aggregator_assignments(raw: Any) -> dict[int, list[int]] | None:
        """Parse aggregator assignment maps from coordinator JSON."""
        if not isinstance(raw, dict):
            return None

        # Some models wrap the actual map in {"aggregators": {...}}.
        if "aggregators" in raw and isinstance(raw["aggregators"], dict):
            raw = raw["aggregators"]

        agg_map: dict[int, list[int]] = {}
        for key, value in raw.items():
            try:
                agg_id = int(key)
            except (TypeError, ValueError):
                continue

            if not isinstance(value, list):
                continue

            children = []
            for child in value:
                try:
                    children.append(int(child))
                except (TypeError, ValueError):
                    continue
            agg_map[agg_id] = children

        return agg_map or None

    @staticmethod
    def _merge_analyses(
        analyses: dict[AgentRole, ConstraintAnalysis],
        state: FLState,
    ) -> JointFLDecision:
        """Fallback: mechanically merge analyses when coordinator parsing fails.

        Active clients = all non-departed clients minus predicted_failures.
        Aggregation scheme = AggregationAgent's proposal or 'data_size' default.
        Topology = TopologyAgent's proposal or STAR default.
        """
        topo_analysis = analyses.get(AgentRole.TOPOLOGY)
        topology = (
            topo_analysis.proposed_topology
            if topo_analysis and topo_analysis.proposed_topology
            else TopologyType.STAR
        )

        non_departed = [
            c.id for c in state.client_profiles
            if c.status != ClientStatus.DEPARTED
        ]
        excluded = set(state.predicted_failures)
        active = [cid for cid in non_departed if cid not in excluded]

        agg_analysis = analyses.get(AgentRole.AGGREGATION)
        agg_scheme = (
            agg_analysis.proposed_aggregation_scheme
            if agg_analysis and agg_analysis.proposed_aggregation_scheme
            else "data_size"
        )
        agg_weights = (
            agg_analysis.proposed_aggregation_weights
            if agg_analysis
            else None
        )

        res_analysis = analyses.get(AgentRole.RESOURCE)
        resources = (
            dict(res_analysis.proposed_resources)
            if res_analysis and res_analysis.proposed_resources
            else {}
        )
        for cid in active:
            if cid not in resources:
                resources[cid] = ResourceAllocation()
        resources = {cid: alloc for cid, alloc in resources.items() if cid in active}

        return JointFLDecision(
            active_clients=active,
            topology=topology,
            topology_config=TopologyConfig(type=topology),
            resource_allocation=resources,
            aggregation_scheme=agg_scheme,
            aggregation_weights=agg_weights,
            reasoning="Merged from specialist analyses (fallback)",
        )


class JointFLCoupled(Strategy):
    """Strategy that uses multi-agent coupled constraint reasoning for FL decisions.

    This is the main JointFL system — 3 specialist agents produce tool-grounded
    analyses, and a coordinator resolves the constraint intersection.
    """

    def __init__(
        self,
        max_analysis_rounds: int = 3,
        model_platform=None,
        model_type=None,
        backend_config: ModelBackendConfig | None = None,
    ):
        self.coordinator = OrchestrationCoordinator(
            max_rounds=max_analysis_rounds,
            model_platform=model_platform,
            model_type=model_type,
            backend_config=backend_config,
        )
        self._last_outcome: OrchestrationOutcome | None = None

    def decide(self, state: FLState) -> JointFLDecision:
        """Run multi-agent orchestration and return the joint decision."""
        outcome = self.coordinator.run_orchestration(state)
        self._last_outcome = outcome
        return outcome.decision

    @property
    def last_orchestration_outcome(self) -> OrchestrationOutcome | None:
        """Access the last orchestration outcome for metrics/analysis."""
        return self._last_outcome

    @property
    def name(self) -> str:
        return "JointFL-Coupled"


class JointFLCoupledPlusPlus(JointFLCoupled):
    """JointFL-Coupled++ = coupled constraint reasoning + Feature A + Feature B.

    Two composable enhancements over JointFLCoupled:
    - Feature A (multithreshold_enabled): agents consume
      FLState.predicted_failures_by_threshold rendered by format_fl_state_for_prompt.
      No code change required here beyond the flag; the FL server populates the
      field and the prompts reference it.
    - Feature B (negotiation_enabled): after the standard 2 analysis rounds,
      if _detect_conflicts returns non-empty, run ONE additional negotiation
      round where specialists see a conflict report and re-emit their
      ConstraintAnalysis with updated confidence / expected_accuracy_delta.
      Post-parse, _resolve_conflict is applied as a deterministic safety valve
      to any dimension still contested after the coordinator's LLM synthesis.
    """

    def __init__(
        self,
        max_analysis_rounds: int = 3,
        multithreshold_enabled: bool = True,
        negotiation_enabled: bool = True,
        backend_config: ModelBackendConfig | None = None,
    ):
        super().__init__(
            max_analysis_rounds=max_analysis_rounds,
            backend_config=backend_config,
        )
        self.multithreshold_enabled = multithreshold_enabled
        self.negotiation_enabled = negotiation_enabled

    @property
    def name(self) -> str:
        if self.multithreshold_enabled and self.negotiation_enabled:
            return "JointFL-Coupled++"
        if self.multithreshold_enabled:
            return "JointFL-Coupled+A"
        if self.negotiation_enabled:
            return "JointFL-Coupled+B"
        return "JointFL-Coupled"  # equivalent to baseline when both flags off

    def _build_conflict_report(
        self,
        conflicts: dict[str, list[tuple[AgentRole, object]]],
    ) -> str:
        lines = ["The following dimensions had conflicting proposals in the prior round:"]
        for dim, proposers in conflicts.items():
            lines.append(f"\n  Dimension: {dim}")
            for role, value in proposers:
                lines.append(f"    - {role.value}: {value}")
        return "\n".join(lines)

    def _should_negotiate(self, conflicts: dict[str, list]) -> bool:
        return self.negotiation_enabled and len(conflicts) > 0

    def decide(self, state: FLState) -> JointFLDecision:
        """Run coupled orchestration + optional negotiation round + post-parse arbitration."""
        coord: OrchestrationCoordinator = self.coordinator

        # --- Run standard rounds (mirrors OrchestrationCoordinator.run_orchestration) ---
        for agent in coord.agents:
            agent.reset()
        coord.coordinator_agent.reset()

        analyses: dict[AgentRole, ConstraintAnalysis] = {}
        messages: list[AnalysisMessage] = []
        analysis_rounds_run = 0
        negotiation_rounds_fired = 0

        for analysis_round in range(coord.max_rounds):
            round_analyses = {}
            for agent in coord.agents:
                other = [a for r, a in analyses.items() if r != agent.role] if analyses else None
                ca = agent.analyze(state=state, other_analyses=other, analysis_round=analysis_round)
                round_analyses[agent.role] = ca
                messages.append(AnalysisMessage(sender=agent.role, round=analysis_round, analysis=ca))
            analyses = round_analyses
            analysis_rounds_run = analysis_round + 1

            if analysis_round > 0:
                if OrchestrationCoordinator._check_consensus_extended(analyses):
                    break

        # --- Feature B: conditional negotiation round ---
        conflicts = OrchestrationCoordinator._detect_conflicts(analyses)
        if self._should_negotiate(conflicts):
            report = self._build_conflict_report(conflicts)
            round_analyses = {}
            for agent in coord.agents:
                other = [a for r, a in analyses.items() if r != agent.role]
                ca = agent.analyze(
                    state=state,
                    other_analyses=other,
                    analysis_round=analysis_rounds_run,
                    conflict_report=report,
                )
                round_analyses[agent.role] = ca
                messages.append(AnalysisMessage(
                    sender=agent.role, round=analysis_rounds_run, analysis=ca,
                ))
            analyses = round_analyses
            negotiation_rounds_fired = 1
            # Re-detect conflicts for arbitration
            conflicts = OrchestrationCoordinator._detect_conflicts(analyses)

        # --- Coordinator synthesis (unchanged path) ---
        decision = coord._synthesize_decision(state, analyses, messages)

        # --- Feature B: post-parse arbitration for any remaining conflict ---
        if conflicts:
            decision = self._apply_weighted_arbitration(decision, conflicts, analyses)

        # Validate and fix if needed (mirrors run_orchestration behavior).
        validation = validate_decision(decision, state)
        if not validation.is_valid:
            logger.warning(
                f"JointFL-Coupled++ decision invalid: {validation.violations}. Attempting fix."
            )
            decision = fix_decision(decision, state)

        # Stash the orchestration outcome for the runner to collect metrics.
        self._last_outcome = OrchestrationOutcome(
            decision=decision,
            analysis_rounds=analysis_rounds_run,
            messages=messages,
            consensus_reached=len(conflicts) == 0,
            negotiation_rounds=negotiation_rounds_fired,
        )
        return decision

    def _apply_weighted_arbitration(
        self,
        decision: JointFLDecision,
        conflicts: dict[str, list],
        analyses: dict[AgentRole, ConstraintAnalysis],
    ) -> JointFLDecision:
        """For each contested dimension, swap in _resolve_conflict's winner if it
        differs from the coordinator-LLM's chosen value."""
        updated = decision.model_copy(deep=True)
        for dim in conflicts:
            winner = OrchestrationCoordinator._resolve_conflict(dim, analyses)
            if winner is None:
                continue
            if dim == "topology" and winner != updated.topology:
                updated.topology = winner
                updated.topology_config.type = winner
            elif dim == "aggregation_scheme" and winner != updated.aggregation_scheme:
                updated.aggregation_scheme = winner
            # active_clients and local_epochs intentionally NOT swapped here —
            # the coordinator LLM has richer context (validator, feasibility)
            # than the weighted rule. Flagged but not overridden.
        return updated


JOINTFL_SINGLE_PROMPT = """\
You are a federated learning orchestrator. Every round, make THREE joint
decisions:

PRIMARY OBJECTIVE: Maximize model accuracy improvement this round.
SECONDARY OBJECTIVE: Minimize wasted energy and communication cost subject
to the primary objective.

Decisions:
1. TOPOLOGY: star | hierarchical | ring | peer_to_peer. STAR is the safe
   default for convergence stability.
2. RESOURCE ALLOCATION: per-client local_epochs, compression_ratio,
   bandwidth_limit.
3. AGGREGATION SCHEME: uniform | data_size | loss_weighted | explicit.

PARTICIPATION RULE (strict):
- Start with all non-departed clients in `active_clients`.
- A client may be removed ONLY if its ID is in `state.predicted_failures`.
  You may alternatively leave it in with local_epochs=1-2 and
  compression_ratio 0.25-0.5.
- Do NOT proactively exclude borderline clients. The server probed every
  client at 5 epochs and put at-risk ones in `predicted_failures`; anything
  outside that list is safe for 5+ epochs.

EPOCH FORMULA (use as default, adjust per client only with a concrete reason):
    local_epochs = clamp(int(battery * 10), 1, 12)
So battery=0.8 -> 8 epochs, 0.5 -> 5, 0.3 -> 3. Do NOT default to 5.
battery>=0.7 clients should get >=7 epochs. More local training per client
per round is the primary accuracy lever.

COMPRESSION FORMULA:
    compression_ratio = clamp(bandwidth / 10.0, 0.1, 1.0)
Low-bandwidth (cellular/IoT) clients auto-compress; WiFi clients stay
uncompressed.

Respond with JSON:
{
  "active_clients": [list of int],
  "topology": "star" | "hierarchical" | "ring" | "peer_to_peer",
  "topology_config": {"type": "...", "aggregator_assignments": null or {"<agg_id>": [children]}},
  "resource_allocation": {"<client_id>": {"local_epochs": int, "compression_ratio": float, "bandwidth_limit": float}},
  "aggregation_scheme": "uniform" | "data_size" | "loss_weighted" | "explicit",
  "aggregation_weights": null or {"<client_id>": float, ...},
  "reasoning": "state: topology choice, client count kept vs excluded, epoch formula used, aggregation scheme"
}
"""


class JointFLSingle(Strategy):
    """Ablation: Single generalist agent (no specialist decomposition).

    Uses one ChatAgent with a combined prompt to make all three decisions.
    """

    def __init__(self, model_platform=None, model_type=None, backend_config=None):
        if backend_config:
            model = create_model_backend(backend_config)
        else:
            model = ModelFactory.create(
                model_platform=model_platform or DEFAULT_MODEL_PLATFORM,
                model_type=model_type or DEFAULT_MODEL_TYPE,
            )
            _install_retry_on_model(model)
        self.agent = ChatAgent(
            system_message=self._system_prompt(),
            model=model,
            step_timeout=AGENT_STEP_TIMEOUT_SECONDS,
        )

    def _system_prompt(self) -> str:
        return JOINTFL_SINGLE_PROMPT

    def decide(self, state: FLState) -> JointFLDecision:
        self.agent.reset()
        state_str = format_fl_state_for_prompt(state.model_dump())
        prompt = f"Make the joint FL decision for this round.\n\n{state_str}"
        response = self.agent.step(prompt)
        raw = response.msgs[-1].content if response.msgs else ""

        # Reuse coordinator's parsing logic (static method, no instantiation needed)
        decision = OrchestrationCoordinator._parse_final_decision(raw, state, {})
        validation = validate_decision(decision, state)
        if not validation.is_valid:
            decision = fix_decision(decision, state)
        return decision

    @property
    def name(self) -> str:
        return "JointFL-Single"


class JointFLIndependent(Strategy):
    """Ablation: 3 specialists but NO coupling (independent analyses merged).

    Each agent analyzes once without seeing others' analyses.
    Analyses are merged mechanically.
    """

    def __init__(self, model_platform=None, model_type=None, backend_config=None):
        if backend_config:
            self.topology_agent = TopologyAgent(backend_config=backend_config)
            self.aggregation_agent = AggregationAgent(backend_config=backend_config)
            self.resource_agent = ResourceAgent(backend_config=backend_config)
        else:
            _platform = model_platform or DEFAULT_MODEL_PLATFORM
            _type = model_type or DEFAULT_MODEL_TYPE

            def _make_model():
                model = ModelFactory.create(
                    model_platform=_platform, model_type=_type
                )
                _install_retry_on_model(model)
                return model

            self.topology_agent = TopologyAgent(model=_make_model())
            self.aggregation_agent = AggregationAgent(model=_make_model())
            self.resource_agent = ResourceAgent(model=_make_model())

    def decide(self, state: FLState) -> JointFLDecision:
        # Each agent analyzes independently (no coupling)
        self.topology_agent.reset()
        self.aggregation_agent.reset()
        self.resource_agent.reset()

        topo_analysis = self.topology_agent.analyze(state, analysis_round=0)
        agg_analysis = self.aggregation_agent.analyze(state, analysis_round=0)
        res_analysis = self.resource_agent.analyze(state, analysis_round=0)

        analyses = {
            AgentRole.TOPOLOGY: topo_analysis,
            AgentRole.AGGREGATION: agg_analysis,
            AgentRole.RESOURCE: res_analysis,
        }

        # Merge mechanically (no coupled reasoning, static method)
        decision = OrchestrationCoordinator._merge_analyses(analyses, state)
        decision = JointFLDecision(
            **{**decision.model_dump(), "reasoning": "Independent analyses merged (no coupling)"}
        )

        validation = validate_decision(decision, state)
        if not validation.is_valid:
            decision = fix_decision(decision, state)
        return decision

    @property
    def name(self) -> str:
        return "JointFL-Independent"
