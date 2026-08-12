# src/agent/specialists.py
"""Specialist agents for multi-agent coupled constraint reasoning.

Three CAMEL-AI ChatAgents with domain-specific system prompts and tools:
- TopologyAgent: network topology specialist
- AggregationAgent: aggregation scheme / data specialist
- ResourceAgent: resource allocation specialist

Each agent produces a tool-grounded ConstraintAnalysis (not a debate proposal).
"""
from __future__ import annotations

import functools
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import FunctionTool

from src.agent.schemas import (
    FLState, AgentRole, ConstraintAnalysis, TopologyType, ResourceAllocation,
)
from src.agent.prompts import (
    TOPOLOGY_AGENT_PROMPT,
    AGGREGATION_AGENT_PROMPT,
    RESOURCE_AGENT_PROMPT,
    format_fl_state_for_prompt,
)
from src.agent.tools import (
    estimate_communication_cost,
    estimate_client_energy,
    check_battery_feasibility,
    evaluate_aggregation_scheme,
)

logger = logging.getLogger(__name__)
# Per-step wallclock budget for a single ChatAgent.step() call. A specialist
# may loop through many tool calls (e.g. Qwen-MoE checking battery feasibility
# for 30 clients serially) before returning the final JSON analysis; at
# ~10-15s per round-trip on a LAN-local 122B MoE, that can approach 8-10 min
# total. 1800s gives comfortable headroom without masking a real hang.
AGENT_STEP_TIMEOUT_SECONDS = 1800.0

# Model backend configuration
@dataclass
class ModelBackendConfig:
    """Configuration for LLM backend (OpenAI API, local vLLM, or remote Ollama)."""
    platform_name: str = "openai"          # "openai", "vllm", or "ollama"
    model_type: str = "gpt-4.1-mini"       # OpenAI model / HF model ID / Ollama tag
    api_base_url: str | None = None        # Backend base URL (e.g. http://host:11434/v1)


# Keep backwards compat defaults
DEFAULT_MODEL_PLATFORM = ModelPlatformType.OPENAI
DEFAULT_MODEL_TYPE = ModelType.GPT_4_1_MINI

_PLATFORM_MAP = {
    "openai": ModelPlatformType.OPENAI,
    "vllm": ModelPlatformType.VLLM,
    "ollama": ModelPlatformType.OLLAMA,
}

# Longer HTTP timeout for local/remote backends that may cold-load models.
# Ollama's first request after a 5-min idle can take 27-60s; add inference
# time on top. 180s matches CAMEL's OllamaModel default.
_LOCAL_BACKEND_TIMEOUT_SECONDS = 180.0


# --- Retry wrapper for transient OpenAI 400 "could not parse JSON body" errors ---
#
# OpenAI occasionally returns a 400 BadRequestError with message "We could not
# parse the JSON body of your request" that is NOT caused by a client-side
# payload bug. It is triggered by network/proxy corruption of the HTTP body
# in transit or by OpenAI edge-layer flakiness mislabelled as 400. LightRAG
# documented the same failure mode in HKUDS/LightRAG#2794 and fixed it with a
# targeted retry.
#
# This helper monkey-patches a CAMEL model instance's sync request methods to
# retry up to 3 times on this specific 400 variant, with 1/2/4 second backoff.
# All other exceptions (including non-transient 400s like content_policy_violation)
# fall through immediately.

_RETRY_ERROR_SUBSTRING = "could not parse the json body of your request"
_RETRY_MAX_ATTEMPTS = 3
_RETRY_BACKOFFS = (1.0, 2.0, 4.0)  # index 0 = wait after attempt 1 fails, etc.
# Longer backoff for cold-load / network transients (e.g. Ollama first-request
# 27-60s cold load, or a momentary dropped connection to a LAN-local server).
_RETRY_BACKOFFS_NETWORK = (5.0, 15.0, 30.0)

# Sync CAMEL model methods that may raise the transient 400.  We wrap all of
# them (not just the one our current code uses) so the fix stays durable if
# response_format or streaming are added later.
#
# Async methods (_arequest_*) are intentionally excluded — a sync retry loop
# cannot catch exceptions raised inside an awaited coroutine.  If the project
# ever uses async CAMEL calls, add a parallel _install_async_retry_on_model
# with an `async def` wrapper and `await __original(...)` inside the loop.
_RETRY_METHOD_NAMES = (
    "_request_chat_completion",
    "_request_parse",
    "_request_stream_parse",
)


def _is_retriable_openai_400(exc: BaseException) -> bool:
    """Return True if ``exc`` is a transient OpenAI 400 worth retrying.

    Matches only the specific "could not parse JSON body" 400 variant. Other
    BadRequestErrors (content policy, invalid model, malformed tool schema)
    return False and will not be retried.
    """
    try:
        from openai import BadRequestError
    except ImportError:
        return False
    if not isinstance(exc, BadRequestError):
        return False
    return _RETRY_ERROR_SUBSTRING in str(exc).lower()


def _is_retriable_network_transient(exc: BaseException) -> bool:
    """Return True if ``exc`` is a transient network/server error worth retrying.

    Covers the failure modes that local/remote self-hosted backends (Ollama on
    the LAN, vLLM, etc.) surface through the OpenAI-compat shim: cold-load
    timeouts, momentary connection drops, 5xx from a just-restarted server,
    and the occasional rate-limit the Ollama /v1 endpoint returns under load.
    Idempotent chat completions are safe to retry on these.
    """
    try:
        from openai import (
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
            RateLimitError,
        )
    except ImportError:
        return False
    return isinstance(
        exc,
        (APITimeoutError, APIConnectionError, InternalServerError, RateLimitError),
    )


def _install_retry_on_model(model) -> None:
    """Monkey-patch a CAMEL model instance to retry transient OpenAI 400s
    across its sync request methods (chat_completion / parse / stream_parse).

    Async methods (_arequest_*) are intentionally NOT wrapped — the retry
    loop is synchronous, and the BadRequestError from an awaited coroutine
    would not be caught by a sync try/except. If the project ever uses async
    CAMEL methods, add a parallel _install_async_retry_on_model with an
    ``async def`` wrapper and ``await __original(...)`` inside the loop.

    Only methods that actually exist on the instance are patched. Non-OpenAI
    backends (vLLM, Anthropic, etc.) may define none of them; in that case
    the helper is a pure no-op.

    Safe to call multiple times on the same instance (idempotent via the
    ``_retry_installed`` attribute marker).
    """
    if getattr(model, "_retry_installed", False):
        return

    any_patched = False
    for method_name in _RETRY_METHOD_NAMES:
        if not hasattr(model, method_name):
            continue
        original = getattr(model, method_name)

        @functools.wraps(original)
        def wrapped(*args, __original=original, **kwargs):
            for attempt in range(_RETRY_MAX_ATTEMPTS):
                try:
                    return __original(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - re-raises if not retriable
                    is_last_attempt = attempt == _RETRY_MAX_ATTEMPTS - 1
                    if _is_retriable_openai_400(exc):
                        backoff = _RETRY_BACKOFFS[attempt]
                        kind = "OpenAI 400 JSON-body"
                    elif _is_retriable_network_transient(exc):
                        backoff = _RETRY_BACKOFFS_NETWORK[attempt]
                        kind = "network/server transient"
                    else:
                        raise
                    if is_last_attempt:
                        raise
                    logger.warning(
                        "Transient %s on attempt %d/%d, retrying after %ss: %s",
                        kind,
                        attempt + 1,
                        _RETRY_MAX_ATTEMPTS,
                        backoff,
                        exc,
                    )
                    time.sleep(backoff)
            return None  # unreachable

        setattr(model, method_name, wrapped)
        any_patched = True

    if any_patched:
        model._retry_installed = True


def create_model_backend(config: ModelBackendConfig | None = None):
    """Create a CAMEL model backend from config.

    Args:
        config: Backend config. None = default OpenAI GPT-4.1-mini.

    Returns:
        CAMEL model instance with transient retry installed.
    """
    if config is None:
        config = ModelBackendConfig()

    platform = _PLATFORM_MAP.get(config.platform_name, ModelPlatformType.OPENAI)

    kwargs = {
        "model_platform": platform,
        "model_type": config.model_type,
    }

    if config.api_base_url:
        kwargs["url"] = config.api_base_url
        kwargs["api_key"] = "not-needed"
        # Local/remote self-hosted backends may cold-load models or sit behind
        # a LAN connection that's higher-latency than OpenAI's SLA'd endpoint.
        # Bump the per-request HTTP timeout so cold-load doesn't trip spurious
        # APITimeoutErrors. The retry wrapper handles genuine transient failures.
        kwargs["timeout"] = _LOCAL_BACKEND_TIMEOUT_SECONDS

    model = ModelFactory.create(**kwargs)
    _install_retry_on_model(model)
    return model


def _create_model(model_platform=None, model_type=None):
    """Create a CAMEL model backend (legacy interface).

    Transient-400 retry is installed on the returned model.
    """
    model = ModelFactory.create(
        model_platform=model_platform or DEFAULT_MODEL_PLATFORM,
        model_type=model_type or DEFAULT_MODEL_TYPE,
    )
    _install_retry_on_model(model)
    return model


def _parse_analysis(raw: str, role: AgentRole) -> ConstraintAnalysis:
    """Parse LLM response into ConstraintAnalysis, handling malformed JSON."""
    text = raw.strip()

    # Find JSON block (may be wrapped in ```json ... ```). Use .find() with a
    # -1 sentinel instead of .index() so an unterminated code fence doesn't
    # raise ValueError — open-weight models occasionally emit ```json {...}
    # without a closing ```. Fall back to the whole text if the fence is
    # malformed; the JSON parser / brace-matcher below handles the rest.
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
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to find any JSON object in the text
        brace_start = text.find("{")
        brace_end = text.rfind("}") + 1
        if brace_start >= 0 and brace_end > brace_start:
            try:
                data = json.loads(text[brace_start:brace_end])
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse JSON from {role.value} agent: {text[:200]}")
                return ConstraintAnalysis(agent_role=role, rationale=text[:500])
        else:
            logger.warning(f"No JSON found in {role.value} agent response")
            return ConstraintAnalysis(agent_role=role, rationale=text[:500])

    # Guard: the LLM occasionally wraps the analysis in a JSON array
    # (e.g. `[{...}]` — valid JSON but not a dict). Unwrap a single-object
    # list; otherwise fall back to rationale-only so .get() calls below don't
    # AttributeError.
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        logger.warning(
            f"Non-dict JSON from {role.value} agent (got {type(data).__name__}): {text[:200]}"
        )
        return ConstraintAnalysis(agent_role=role, rationale=text[:500])

    # Build ConstraintAnalysis from parsed data.
    # Normalize proposed_aggregation_scheme: unknown values become None so the
    # Literal-typed field on ConstraintAnalysis does not raise ValidationError
    # on malformed LLM output (mirrors the coordinator's _parse_final_decision).
    _ALLOWED_SCHEMES = {"uniform", "data_size", "loss_weighted", "explicit"}
    raw_agg_scheme = data.get("proposed_aggregation_scheme")
    proposed_agg_scheme = raw_agg_scheme if raw_agg_scheme in _ALLOWED_SCHEMES else None
    raw_agg_weights = data.get("proposed_aggregation_weights")
    proposed_agg_weights: dict[int, float] | None = None
    if isinstance(raw_agg_weights, dict):
        proposed_agg_weights = {}
        for k, v in raw_agg_weights.items():
            try:
                proposed_agg_weights[int(k)] = float(v)
            except (TypeError, ValueError):
                continue
        if not proposed_agg_weights:
            proposed_agg_weights = None

    analysis = ConstraintAnalysis(
        agent_role=role,
        proposed_topology=_normalize_topology(data.get("proposed_topology")),
        proposed_clients=_parse_client_ids(data.get("proposed_clients")),
        proposed_resources=_parse_resources(data.get("proposed_resources")),
        proposed_aggregation_scheme=proposed_agg_scheme,
        proposed_aggregation_weights=proposed_agg_weights,
        rationale=data.get("rationale", ""),
        constraints_identified=_parse_string_list(data.get("constraints_identified")),
        recommendations=_parse_string_list(data.get("recommendations")),
        tool_results=data.get("tool_results", {}) if isinstance(data.get("tool_results"), dict) else {},
    )
    return analysis


def _normalize_topology(raw: Any) -> TopologyType | None:
    """Normalize topology values from LLM output."""
    if raw is None:
        return None
    if isinstance(raw, TopologyType):
        return raw

    text = str(raw).strip().lower()
    if text in {"", "none", "null", "n/a", "na"}:
        return None

    aliases = {
        "peer-to-peer": "peer_to_peer",
        "peer to peer": "peer_to_peer",
        "p2p": "peer_to_peer",
    }
    normalized = aliases.get(text, text)

    try:
        return TopologyType(normalized)
    except ValueError:
        logger.warning(f"Unrecognized topology from LLM output: {raw!r}")
        return None


def _parse_client_ids(raw: Any) -> list[int] | None:
    """Parse client ID lists from LLM output."""
    if not isinstance(raw, list):
        return None

    result = []
    for value in raw:
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            continue
    return result if result else None


def _parse_string_list(raw: Any) -> list[str]:
    """Parse a list of strings from LLM output."""
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw]


def _parse_resources(raw: dict | None) -> dict[int, ResourceAllocation] | None:
    """Parse resource allocation dict from LLM output."""
    if not raw:
        return None
    result = {}
    for cid_str, alloc_data in raw.items():
        # Guard against per-client null entries like {"5": null} — open-weight
        # models (and occasionally GPT under extreme pressure) emit these.
        # Mirrors the fix in coordinator._parse_final_decision.
        if not isinstance(alloc_data, dict):
            continue
        try:
            cid = int(cid_str)
            result[cid] = ResourceAllocation(
                local_epochs=max(1, min(20, int(alloc_data.get("local_epochs", 5)))),
                compression_ratio=max(0.01, min(1.0, float(alloc_data.get("compression_ratio", 1.0)))),
                bandwidth_limit=max(0.1, float(alloc_data.get("bandwidth_limit", 10.0))),
            )
        except (ValueError, TypeError):
            continue
    return result if result else None


class SpecialistAgent:
    """Base class for specialist constraint analysis agents."""

    def __init__(
        self,
        role: AgentRole,
        system_prompt: str,
        tools: list[FunctionTool],
        model=None,
        backend_config: ModelBackendConfig | None = None,
    ):
        self.role = role
        _model = model or create_model_backend(backend_config)
        self.agent = ChatAgent(
            system_message=system_prompt,
            model=_model,
            tools=tools,
            step_timeout=AGENT_STEP_TIMEOUT_SECONDS,
        )

    def analyze(
        self,
        state: FLState,
        other_analyses: list[ConstraintAnalysis] | None = None,
        analysis_round: int = 0,
        conflict_report: str | None = None,
    ) -> ConstraintAnalysis:
        """Produce a constraint analysis.

        Args:
            state: current FL state
            other_analyses: peer specialists' previous analyses (round > 0)
            analysis_round: 0 = initial, 1/2 = coupled rounds, negotiation round
              also uses this path.
            conflict_report: Feature B — when non-None, this round is a
              conditional negotiation round; the report describes dimensions
              where the prior round disagreed. The specialist may update their
              proposal or raise confidence.
        """
        state_dict = state.model_dump()
        state_str = format_fl_state_for_prompt(state_dict)

        if analysis_round == 0:
            prompt = f"Analyze this FL state and produce your constraint analysis.\n\n{state_str}"
        elif conflict_report is not None:
            other_str = self._format_other_analyses(other_analyses or [])
            prompt = (
                "NEGOTIATION ROUND (Feature B).\n"
                "You previously analyzed this state. Other specialists disagreed with you on the following dimensions:\n\n"
                f"{conflict_report}\n\n"
                "Please revise your analysis. Either (a) update your proposal toward a middle-ground that accommodates the other specialists' constraints, "
                "or (b) keep your original proposal and raise your confidence, explaining clearly in rationale why your original is correct.\n\n"
                f"Current FL State:\n{state_str}\n\n"
                f"Other specialists' most recent analyses:\n{other_str}"
            )
        else:
            other_str = self._format_other_analyses(other_analyses or [])
            prompt = (
                f"ANALYSIS ROUND {analysis_round}. Review other specialists' constraint analyses and update yours.\n\n"
                f"FL State:\n{state_str}\n\n"
                f"Other specialists' analyses:\n{other_str}\n\n"
                f"Update your analysis considering their constraints and recommendations. "
                f"Adjust your proposal if their constraints affect your domain."
            )

        response = self.agent.step(prompt)
        raw_text = response.msgs[-1].content if response.msgs else ""
        return _parse_analysis(raw_text, self.role)

    def _format_other_analyses(self, analyses: list[ConstraintAnalysis]) -> str:
        """Format other agents' constraint analyses for the prompt."""
        lines = []
        for a in analyses:
            lines.append(f"\n--- {a.agent_role.value.upper()} SPECIALIST ---")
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
            lines.append(f"  Rationale: {a.rationale}")
            if a.constraints_identified:
                lines.append(f"  Constraints: {a.constraints_identified}")
            if a.recommendations:
                lines.append(f"  Recommendations: {a.recommendations}")
            if a.tool_results:
                lines.append(f"  Tool Results: {a.tool_results}")
        return "\n".join(lines)

    def reset(self):
        """Clear agent memory between FL rounds."""
        self.agent.reset()


class TopologyAgent(SpecialistAgent):
    """Network topology specialist."""

    def __init__(self, model=None, backend_config=None):
        tools = [
            FunctionTool(estimate_communication_cost),
        ]
        super().__init__(
            role=AgentRole.TOPOLOGY,
            system_prompt=TOPOLOGY_AGENT_PROMPT,
            tools=tools,
            model=model,
            backend_config=backend_config,
        )


class AggregationAgent(SpecialistAgent):
    """Aggregation scheme specialist — evaluates aggregation weighting strategies."""

    def __init__(self, model=None, backend_config=None):
        tools = [FunctionTool(evaluate_aggregation_scheme)]
        super().__init__(
            role=AgentRole.AGGREGATION,
            system_prompt=AGGREGATION_AGENT_PROMPT,
            tools=tools,
            model=model,
            backend_config=backend_config,
        )


class ResourceAgent(SpecialistAgent):
    """Resource allocation specialist."""

    def __init__(self, model=None, backend_config=None):
        tools = [
            FunctionTool(estimate_client_energy),
            FunctionTool(check_battery_feasibility),
        ]
        super().__init__(
            role=AgentRole.RESOURCE,
            system_prompt=RESOURCE_AGENT_PROMPT,
            tools=tools,
            model=model,
            backend_config=backend_config,
        )
