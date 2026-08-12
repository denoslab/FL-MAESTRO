"""Tests for Feature A multi-threshold failure probing on the FL server."""
import random
import torch

from src.fl.server import FLServer
from src.fl.client import FLClient
from src.fl.models import SimpleCNN


def _make_server_with_varied_batteries():
    """Build an FLServer with clients that will fail at some thresholds but not others."""
    torch.manual_seed(0)
    random.seed(0)
    data = torch.randn(20, 3, 32, 32)
    labels = torch.randint(0, 10, (20,))
    clients = []
    # Battery 0.9: safe at all thresholds; battery 0.15: fails at k=5 but safe at k=2;
    # battery 0.02: fails at all thresholds.
    for i, battery in enumerate([0.9, 0.15, 0.02, 0.5, 0.8]):
        c = FLClient(
            client_id=i,
            battery=battery,
            compute_capability=1.0,
            bandwidth=10.0,
            data_size=0,
            can_aggregate=(i == 0),
            distance_to_server=1.0,
        )
        c.set_data(data, labels)
        clients.append(c)
    server = FLServer(
        model=SimpleCNN(),
        clients=clients,
        test_data=data,
        test_labels=labels,
        battery_depletion=True,
        communication_budget=float("inf"),
    )
    return server


def test_get_state_populates_predicted_failures_by_threshold():
    server = _make_server_with_varied_batteries()
    state = server.get_state()
    assert isinstance(state.predicted_failures_by_threshold, dict)
    assert set(state.predicted_failures_by_threshold.keys()) == {2, 3, 5}


def test_predicted_failures_by_threshold_is_monotonic():
    """A client failing at a lower epoch budget must also fail at every higher budget."""
    server = _make_server_with_varied_batteries()
    state = server.get_state()
    fails_at_2 = set(state.predicted_failures_by_threshold[2])
    fails_at_3 = set(state.predicted_failures_by_threshold[3])
    fails_at_5 = set(state.predicted_failures_by_threshold[5])
    assert fails_at_2 <= fails_at_3, f"fails_at_2={fails_at_2} not subset of fails_at_3={fails_at_3}"
    assert fails_at_3 <= fails_at_5, f"fails_at_3={fails_at_3} not subset of fails_at_5={fails_at_5}"


def test_predicted_failures_backward_compat_equals_threshold_5():
    """The legacy flat predicted_failures field stays in sync with the k=5 slice."""
    server = _make_server_with_varied_batteries()
    state = server.get_state()
    assert set(state.predicted_failures) == set(state.predicted_failures_by_threshold[5])
