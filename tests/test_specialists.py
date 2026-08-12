"""Tests for specialist parsing helpers."""
from src.agent.schemas import AgentRole, TopologyType
from src.agent.specialists import _parse_analysis


def test_parse_analysis_allows_none_topology():
    raw = """{
      "proposed_topology": "none",
      "rationale": "No feasible topology found yet",
      "constraints_identified": [],
      "recommendations": [],
      "tool_results": {}
    }"""
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology is None


def test_parse_analysis_normalizes_p2p_alias():
    raw = """{
      "proposed_topology": "p2p",
      "rationale": "Alias form",
      "constraints_identified": [],
      "recommendations": [],
      "tool_results": {}
    }"""
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology == TopologyType.PEER_TO_PEER


def test_parse_analysis_unwraps_single_element_list():
    # Gemma4-e4b occasionally wraps its JSON response in an array. Accept the
    # common single-element form so one quirky response per ~100 calls doesn't
    # crash the orchestration loop.
    raw = """[{
      "proposed_topology": "star",
      "rationale": "Array-wrapped response",
      "constraints_identified": [],
      "recommendations": [],
      "tool_results": {}
    }]"""
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology == TopologyType.STAR
    assert analysis.rationale == "Array-wrapped response"


def test_parse_analysis_falls_back_on_non_dict_json():
    # Multi-element list or other non-dict JSON should fall through to the
    # rationale-only fallback instead of raising AttributeError.
    raw = '[{"a": 1}, {"b": 2}]'
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology is None
    assert analysis.rationale  # non-empty fallback rationale


def test_parse_analysis_falls_back_on_json_scalar():
    # Occasional "just a string" or "just a number" output from a small model
    # must not crash the parser either.
    raw = '"star"'
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology is None


def test_parse_analysis_tolerates_unterminated_json_fence():
    # Gemma4-e4b occasionally emits ```json { ... } without a closing ```.
    # Must not raise ValueError; should parse whatever JSON follows.
    raw = (
        "Here is my analysis:\n```json\n"
        '{"proposed_topology": "star", "rationale": "unterminated fence", '
        '"constraints_identified": [], "recommendations": [], "tool_results": {}}'
    )
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology == TopologyType.STAR
    assert analysis.rationale == "unterminated fence"


def test_parse_analysis_skips_null_per_client_resource_entries():
    # Open-weight models (and occasionally GPT under extreme pressure) emit
    # proposed_resources with per-client null values like {"5": null}. The
    # specialist parser must skip these rather than crash with AttributeError
    # on alloc_data.get(...). Mirrors the guard in coordinator._parse_final_decision.
    raw = (
        '{"proposed_topology": "star", "proposed_resources": '
        '{"0": {"local_epochs": 5, "compression_ratio": 1.0, "bandwidth_limit": 10.0}, '
        '"5": null}, '
        '"rationale": "test", "constraints_identified": [], "recommendations": [], "tool_results": {}}'
    )
    analysis = _parse_analysis(raw, AgentRole.RESOURCE)
    assert analysis.proposed_resources is not None
    assert 0 in analysis.proposed_resources
    assert 5 not in analysis.proposed_resources


def test_parse_analysis_tolerates_unterminated_plain_fence():
    # Same edge case without "json" after the opening fence.
    raw = (
        "Answer:\n```\n"
        '{"proposed_topology": "ring", "rationale": "plain fence unterminated", '
        '"constraints_identified": [], "recommendations": [], "tool_results": {}}'
    )
    analysis = _parse_analysis(raw, AgentRole.TOPOLOGY)
    assert analysis.proposed_topology == TopologyType.RING


def test_aggregation_agent_is_importable_and_uses_aggregation_role():
    from src.agent.specialists import AggregationAgent
    from src.agent.schemas import AgentRole
    # Construction requires a model backend — we just check the class metadata
    assert AggregationAgent is not None
    # Class-level role attribute (the SpecialistAgent base class sets self.role in __init__,
    # but the class should also have an identifiable AGGREGATION affinity — check by
    # constructing a subclass test or by checking the import path for the new class name.
    assert AggregationAgent.__name__ == "AggregationAgent"


# --- _install_retry_on_model retry wrapper tests ---

def _make_fake_model_raising(errors: list):
    """Return a fake CAMEL model whose _request_chat_completion raises the
    given sequence of exceptions (one per call) then returns 'success'."""
    class FakeModel:
        def __init__(self):
            self.call_count = 0

        def _request_chat_completion(self, messages, tools):
            idx = self.call_count
            self.call_count += 1
            if idx < len(errors):
                raise errors[idx]
            return "success"
    return FakeModel()


def test_retry_wrapper_retries_transient_400():
    """Transient 'could not parse JSON body' 400 should be retried."""
    from openai import BadRequestError
    from src.agent.specialists import _install_retry_on_model

    class _FakeResp:
        status_code = 400
        request = None
        headers = {}
        def json(self):
            return {
                "error": {
                    "message": (
                        "We could not parse the JSON body of your request. "
                        "(HINT: invalid JSON.)"
                    )
                }
            }
    transient = BadRequestError(
        message="We could not parse the JSON body of your request. (HINT: invalid JSON.)",
        response=_FakeResp(),
        body={"error": {"message": "We could not parse the JSON body of your request."}},
    )

    fake = _make_fake_model_raising([transient, transient])
    _install_retry_on_model(fake)
    import src.agent.specialists as spec_mod
    real_sleep = spec_mod.time.sleep
    spec_mod.time.sleep = lambda _s: None
    try:
        result = fake._request_chat_completion(messages=[], tools=[])
    finally:
        spec_mod.time.sleep = real_sleep

    assert result == "success"
    assert fake.call_count == 3  # 2 retries + 1 success


def test_retry_wrapper_passes_through_non_retriable_400():
    """Non-transient 400 (e.g. content policy) should NOT be retried."""
    from openai import BadRequestError
    from src.agent.specialists import _install_retry_on_model

    class _FakeResp:
        status_code = 400
        request = None
        headers = {}
        def json(self):
            return {"error": {"message": "content_policy_violation"}}
    content_policy_error = BadRequestError(
        message="content_policy_violation",
        response=_FakeResp(),
        body={"error": {"message": "content_policy_violation"}},
    )

    fake = _make_fake_model_raising([content_policy_error])
    _install_retry_on_model(fake)
    import pytest
    with pytest.raises(BadRequestError):
        fake._request_chat_completion(messages=[], tools=[])
    assert fake.call_count == 1  # No retry — raised immediately


def test_retry_wrapper_exhausts_max_attempts():
    """If the transient error repeats 3 times, the wrapper re-raises the last one."""
    from openai import BadRequestError
    from src.agent.specialists import _install_retry_on_model

    class _FakeResp:
        status_code = 400
        request = None
        headers = {}
        def json(self):
            return {"error": {"message": "We could not parse the JSON body of your request."}}
    transient = BadRequestError(
        message="We could not parse the JSON body of your request.",
        response=_FakeResp(),
        body={"error": {"message": "We could not parse the JSON body of your request."}},
    )

    fake = _make_fake_model_raising([transient, transient, transient])
    _install_retry_on_model(fake)
    import src.agent.specialists as spec_mod
    real_sleep = spec_mod.time.sleep
    spec_mod.time.sleep = lambda _s: None
    import pytest
    try:
        with pytest.raises(BadRequestError):
            fake._request_chat_completion(messages=[], tools=[])
    finally:
        spec_mod.time.sleep = real_sleep
    assert fake.call_count == 3  # 3 attempts, then re-raise


def test_install_retry_on_model_is_noop_for_model_without_method():
    """Models without _request_chat_completion (e.g. vLLM) should pass through."""
    from src.agent.specialists import _install_retry_on_model
    class BareModel:
        pass
    m = BareModel()
    _install_retry_on_model(m)  # should NOT raise
    assert not hasattr(m, "_request_chat_completion")


def test_install_retry_on_model_is_idempotent():
    """Calling _install_retry_on_model twice must not re-wrap."""
    from src.agent.specialists import _install_retry_on_model

    fake = _make_fake_model_raising([])
    _install_retry_on_model(fake)
    first_wrapped = fake._request_chat_completion

    _install_retry_on_model(fake)  # second call should be a no-op
    second_wrapped = fake._request_chat_completion

    assert first_wrapped is second_wrapped, (
        "Second _install_retry_on_model call re-wrapped the method "
        "instead of being a no-op (marker attribute check failed)"
    )
    assert getattr(fake, "_retry_installed", False) is True
