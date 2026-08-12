"""Tests for the safe_epoch_budget tool (Feature A)."""
from src.agent.tools import safe_epoch_budget


def test_safe_epoch_budget_returns_highest_safe_k():
    predicted_by_threshold = {2: [], 3: [], 5: [7], 7: [7, 8], 10: [7, 8, 9]}
    # Client 7 fails at 5+; safe at 3. Highest safe k from {2, 3, 5, 7, 10} is 3.
    assert safe_epoch_budget(7, predicted_by_threshold) == 3


def test_safe_epoch_budget_returns_max_threshold_when_always_safe():
    predicted_by_threshold = {2: [], 3: [], 5: [], 7: [], 10: []}
    assert safe_epoch_budget(42, predicted_by_threshold) == 10


def test_safe_epoch_budget_returns_none_when_always_unsafe():
    predicted_by_threshold = {2: [5], 3: [5], 5: [5], 7: [5], 10: [5]}
    assert safe_epoch_budget(5, predicted_by_threshold) is None


def test_safe_epoch_budget_handles_missing_thresholds_gracefully():
    predicted_by_threshold = {2: [], 5: [7]}  # only {2, 5} present
    # Client 7 safe at 2, unsafe at 5 -> returns 2 (highest available k where safe)
    assert safe_epoch_budget(7, predicted_by_threshold) == 2


def test_safe_epoch_budget_empty_dict_returns_none():
    assert safe_epoch_budget(0, {}) is None
