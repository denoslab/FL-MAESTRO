from src.agent.prompts import format_fl_state_for_prompt

def test_format_prompt_shows_accuracy_and_history():
    """format_fl_state_for_prompt includes accuracy and decision history."""
    from src.agent.prompts import format_fl_state_for_prompt
    state = {
        "round": 5,
        "client_profiles": [
            {"id": 0, "status": "active", "battery": 0.8, "compute_capability": 1.0,
             "bandwidth": 10.0, "data_size": 500, "local_eval_loss": 1.5, "can_aggregate": False},
        ],
        "global_model_state": {"current_loss": 1.2, "current_accuracy": 0.55, "convergence_trend": 0.01, "rounds_completed": 5},
        "budget_state": {"communication_budget_remaining": float('inf'), "energy_budget_remaining": 1e6},
        "history": {
            "previous_topologies": ["star", "star"],
            "previous_costs": [80e6, 80e6],
            "previous_selections": [[0, 1, 2], [1, 2, 3]],
            "previous_accuracy_gains": [0.02, 0.01],
            "previous_accuracies": [0.52, 0.54],
        },
    }
    result = format_fl_state_for_prompt(state)
    assert "Current accuracy: 0.5500" in result
    assert "unconstrained" in result
    assert "Decision-Outcome History" in result


def test_aggregation_agent_prompt_exists_and_mentions_aggregation():
    from src.agent.prompts import AGGREGATION_AGENT_PROMPT
    assert "aggregation" in AGGREGATION_AGENT_PROMPT.lower()
    assert "weighting" in AGGREGATION_AGENT_PROMPT.lower() or "scheme" in AGGREGATION_AGENT_PROMPT.lower()


def test_coordinator_prompt_no_longer_templates_num_select():
    from src.agent.prompts import COORDINATOR_PROMPT
    assert "{num_select}" not in COORDINATOR_PROMPT
    assert "exactly" not in COORDINATOR_PROMPT.lower()  # the old "select exactly K" rule is gone


def test_coordinator_prompt_mentions_active_clients_and_aggregation():
    from src.agent.prompts import COORDINATOR_PROMPT
    assert "active_clients" in COORDINATOR_PROMPT
    assert "aggregation_scheme" in COORDINATOR_PROMPT


def test_resource_agent_prompt_references_predicted_failures():
    from src.agent.prompts import RESOURCE_AGENT_PROMPT
    assert (
        "predicted_failures" in RESOURCE_AGENT_PROMPT.lower()
        or "predicted failure" in RESOURCE_AGENT_PROMPT.lower()
    )


def test_format_fl_state_includes_predicted_failures_line():
    from src.agent.prompts import format_fl_state_for_prompt
    state_dict = {
        "round": 0,
        "client_profiles": [
            {"id": 0, "status": "active", "battery": 0.5,
             "compute_capability": 1.0, "bandwidth": 10.0, "data_size": 500,
             "local_eval_loss": 1.5, "can_aggregate": False}
        ],
        "global_model_state": {
            "current_loss": 1.0, "current_accuracy": 0.0,
            "convergence_trend": 0.0, "rounds_completed": 0,
        },
        "budget_state": {
            "communication_budget_remaining": 1e9,
            "energy_budget_remaining": 1e6,
        },
        "history": {},
        "predicted_failures": [0],
    }
    text = format_fl_state_for_prompt(state_dict)
    assert "redicted" in text  # covers both "Predicted" and lowercase variants
    assert "[0]" in text or "0" in text


def test_selection_agent_prompt_alias_resolves_to_aggregation():
    """The deprecated SELECTION_AGENT_PROMPT alias must point at the renamed
    AGGREGATION_AGENT_PROMPT string so any stray importer keeps working until
    the alias is removed."""
    from src.agent.prompts import SELECTION_AGENT_PROMPT, AGGREGATION_AGENT_PROMPT
    assert SELECTION_AGENT_PROMPT is AGGREGATION_AGENT_PROMPT
