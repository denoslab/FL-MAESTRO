# tests/test_runner_early_stopping.py
"""Tests for EarlyStoppingTracker (src/experiment/runner.py).

The tracker is a pure state machine — no FL, no training, no IO — so every
test drives it directly with scripted accuracy series and asserts on its
state after each update. See
docs/superpowers/specs/2026-04-12-early-stopping-50-round-design.md for
the stopping rule semantics.
"""
import pytest

from src.experiment.runner import EarlyStoppingTracker


def test_tracker_first_update_sets_best_from_neg_inf():
    """Round 0 is always an improvement (best starts at -inf), so counter stays 0."""
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    should_stop = tracker.update(round_idx=0, accuracy=0.3)
    assert should_stop is False
    assert tracker.best_acc == 0.3
    assert tracker.best_round == 0
    assert tracker.counter == 0
    assert tracker.early_stopped is False
    assert tracker.stopped_at_round is None


def test_tracker_stops_after_patience_nonimprovements():
    """Series [0.5, 0.5, 0.5, 0.5] with patience=3 → stops at round index 3.

    Round 0: improvement from -inf, counter=0.
    Rounds 1, 2, 3: non-improvements, counter 1→2→3, stops when counter == 3.
    """
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    series = [0.5, 0.5, 0.5, 0.5]
    stop_at = None
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            stop_at = i
            break
    assert stop_at == 3
    assert tracker.early_stopped is True
    assert tracker.stopped_at_round == 3
    assert tracker.best_acc == 0.5
    assert tracker.best_round == 0


def test_tracker_counter_resets_on_improvement():
    """Series [0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6] with patience=3 → stops at index 6.

    Counter climbs to 2 across indices 1-2, resets at index 3 (improvement),
    then climbs 1→2→3 across indices 4-6, triggering stop at index 6.
    If reset logic were wrong, the stop would fire at index 2 instead.
    """
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    series = [0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6]
    stop_at = None
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            stop_at = i
            break
    assert stop_at == 6
    assert tracker.best_acc == 0.6
    assert tracker.best_round == 3
    assert tracker.stopped_at_round == 6


def test_tracker_best_accuracy_and_best_round_tracked():
    """Series [0.3, 0.7, 0.5, 0.5, 0.5] with patience=3 → stops at index 4.

    Peak is 0.7 at round index 1. Non-improvements at indices 2-4 trigger
    stop. Best fields must report the peak, not the final round, even
    though final accuracy (0.5) is below peak (0.7).
    """
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    series = [0.3, 0.7, 0.5, 0.5, 0.5]
    stop_at = None
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            stop_at = i
            break
    assert stop_at == 4
    assert tracker.best_acc == pytest.approx(0.7)
    assert tracker.best_round == 1
    assert tracker.stopped_at_round == 4


def test_tracker_min_delta_blocks_tiny_improvements():
    """Series [0.5, 0.5005, 0.5005, 0.5005] with min_delta=0.001 → stops at index 3.

    Index 0: improvement from -inf, best=0.5.
    Index 1: 0.5005 > 0.5 + 0.001 = 0.501 is FALSE → non-improvement.
    Indices 2, 3: same, non-improvements.
    Counter hits 3 at index 3 → stop.

    If min_delta were ignored, the 0.0005 jitter at index 1 would reset
    the counter and the stop would never fire within this series.
    """
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    series = [0.5, 0.5005, 0.5005, 0.5005]
    stop_at = None
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            stop_at = i
            break
    assert stop_at == 3
    assert tracker.best_acc == pytest.approx(0.5)
    assert tracker.best_round == 0
    assert tracker.stopped_at_round == 3


def test_tracker_disabled_never_stops_but_still_tracks_best():
    """With enabled=False, update() always returns False but best fields still track."""
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=False)
    series = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]  # 10 flat rounds
    stops = []
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            stops.append(i)
    assert stops == []
    assert tracker.early_stopped is False
    assert tracker.stopped_at_round is None
    assert tracker.best_acc == 0.5
    assert tracker.best_round == 0
    # Counter still increments internally, but the enabled=False gate keeps
    # update() from ever returning True.
    assert tracker.counter == 9  # 9 non-improvements after the initial round


def test_tracker_state_propagates_to_metrics_summary():
    """Bridge test: confirm the tracker's final state maps cleanly into
    ExperimentMetrics.summary() via the fields added in Task 2.

    This verifies that Task 4's wiring (which copies the tracker's four
    state fields onto the metrics object after the round loop) will
    produce the correct JSON output — the actual Task 4 code path is a
    one-line 4-field assignment, so this test is a meaningful stand-in
    for an end-to-end integration test without paying the cost of
    driving real FL training.
    """
    from src.experiment.metrics import ExperimentMetrics

    tracker = EarlyStoppingTracker(patience=3, min_delta=0.001, enabled=True)
    series = [0.3, 0.7, 0.5, 0.5, 0.5]
    for i, acc in enumerate(series):
        if tracker.update(i, acc):
            break

    metrics = ExperimentMetrics(strategy_name="TestStrat", scenario_name="hard", seed=42)
    metrics.early_stopped = tracker.early_stopped
    metrics.stopped_at_round = tracker.stopped_at_round
    metrics.best_accuracy = tracker.best_acc
    metrics.best_round = tracker.best_round

    summary = metrics.summary()
    assert summary["early_stopped"] is True
    assert summary["stopped_at_round"] == 4
    assert summary["best_accuracy"] == pytest.approx(0.7)
    assert summary["best_round"] == 1


def test_tracker_rejects_invalid_patience():
    """patience < 1 is rejected at construction time.

    The reviewer verified that patience=0 and patience<0 silently fire the
    stop on round 0, which would corrupt any run that reached the bad
    config. Reject at construction instead.
    """
    with pytest.raises(ValueError, match="patience"):
        EarlyStoppingTracker(patience=0, min_delta=0.001)
    with pytest.raises(ValueError, match="patience"):
        EarlyStoppingTracker(patience=-1, min_delta=0.001)
    with pytest.raises(ValueError, match="patience"):
        EarlyStoppingTracker(patience=-999, min_delta=0.001)


def test_tracker_rejects_negative_min_delta():
    """min_delta < 0 is rejected (negative threshold would silently accept
    every round as improvement and disable stopping). min_delta == 0 is
    allowed — strict improvement with no tolerance, matches Keras default.
    """
    with pytest.raises(ValueError, match="min_delta"):
        EarlyStoppingTracker(patience=3, min_delta=-0.001)
    with pytest.raises(ValueError, match="min_delta"):
        EarlyStoppingTracker(patience=3, min_delta=-1.0)
    # min_delta=0 is legitimate and must NOT raise.
    tracker = EarlyStoppingTracker(patience=3, min_delta=0.0)
    assert tracker.min_delta == 0.0
