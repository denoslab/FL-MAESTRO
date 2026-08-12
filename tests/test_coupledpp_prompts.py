"""Tests for Feature A prompt rendering."""
from src.agent.prompts import format_fl_state_for_prompt


def _base_state_dict(**overrides):
    base = {
        "round": 0,
        "client_profiles": [],
        "global_model_state": {
            "current_accuracy": 0.0,
            "current_loss": 2.3,
            "convergence_trend": 0.0,
            "rounds_completed": 0,
        },
        "budget_state": {
            "communication_budget_remaining": 1e9,
            "energy_budget_remaining": 1e6,
        },
        "history": {},
        "predicted_failures": [],
        "predicted_failures_by_threshold": {},
    }
    base.update(overrides)
    return base


def test_format_renders_multithreshold_lists_when_populated():
    state = _base_state_dict(
        predicted_failures=[7, 8],
        predicted_failures_by_threshold={2: [], 3: [7], 5: [7, 8]},
    )
    rendered = format_fl_state_for_prompt(state)
    assert "predicted_failures_at_2" in rendered or "at 2 epochs" in rendered
    assert "predicted_failures_at_3" in rendered or "at 3 epochs" in rendered
    assert "predicted_failures_at_5" in rendered or "at 5 epochs" in rendered


def test_format_handles_empty_multithreshold_dict():
    """Legacy FLState without multi-threshold data must still render cleanly."""
    state = _base_state_dict(predicted_failures=[7])
    rendered = format_fl_state_for_prompt(state)
    # Should still render the legacy predicted_failures line
    assert "7" in rendered
    # Must not crash


def test_format_includes_threshold_numbers_in_rendered_text():
    state = _base_state_dict(
        predicted_failures_by_threshold={2: [3], 3: [3, 4], 5: [3, 4, 5]},
    )
    rendered = format_fl_state_for_prompt(state)
    # All three client IDs appear somewhere
    for cid in [3, 4, 5]:
        assert str(cid) in rendered
