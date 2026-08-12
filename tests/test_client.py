# tests/test_client.py
import pytest
import torch
from src.fl.client import FLClient
from src.agent.schemas import ClientStatus
from src.fl.models import SimpleCNN


def test_client_creation():
    client = FLClient(
        client_id=0, battery=0.8, compute_capability=1.0,
        bandwidth=10.0, data_size=500, can_aggregate=True,
        distance_to_server=50.0
    )
    assert client.client_id == 0
    assert client.battery == 0.8
    assert client.status.value == "new"


def test_client_battery_depletion():
    client = FLClient(client_id=0, battery=0.5, compute_capability=1.0,
                      bandwidth=10.0, data_size=100, can_aggregate=False)
    client.deplete_battery(0.1)
    assert abs(client.battery - 0.4) < 1e-6


def test_client_departs_at_zero_battery():
    client = FLClient(client_id=0, battery=0.05, compute_capability=1.0,
                      bandwidth=10.0, data_size=100, can_aggregate=False)
    client.deplete_battery(0.05)
    assert client.battery == 0.0
    assert client.status == ClientStatus.DEPARTED


def test_client_to_profile():
    client = FLClient(client_id=0, battery=0.8, compute_capability=1.0,
                      bandwidth=10.0, data_size=500, can_aggregate=True,
                      distance_to_server=50.0)
    client.label_distribution = {0: 250, 1: 250}
    profile = client.to_profile()
    assert profile.id == 0
    assert profile.battery == 0.8
    assert profile.can_aggregate is True


def test_client_evaluate_local():
    """evaluate_local returns a loss scalar without modifying the model."""
    client = FLClient(client_id=0, battery=0.8, compute_capability=1.0,
                      bandwidth=10.0, data_size=100, can_aggregate=False)
    # Create small dummy data
    data = torch.randn(100, 3, 32, 32)
    labels = torch.randint(0, 10, (100,))
    client.set_data(data, labels)

    model = SimpleCNN()
    original_params = {k: v.clone() for k, v in model.state_dict().items()}

    loss = client.evaluate_local(model)

    # Loss is a positive float
    assert isinstance(loss, float)
    assert loss > 0

    # Model parameters unchanged (inference only)
    for k, v in model.state_dict().items():
        assert torch.equal(v, original_params[k]), f"Model param {k} was modified"

    # Client state unchanged (no rounds_participated increment, no status change)
    assert client.rounds_participated == 0
    assert client.status.value == "new"


def test_client_evaluate_local_no_data():
    """evaluate_local returns None if client has no data."""
    client = FLClient(client_id=0, battery=0.8, compute_capability=1.0,
                      bandwidth=10.0, data_size=0, can_aggregate=False)
    model = SimpleCNN()
    loss = client.evaluate_local(model)
    assert loss is None


def test_client_train_with_momentum():
    client = FLClient(client_id=0, battery=0.8, compute_capability=1.0,
                      bandwidth=10.0, data_size=200, can_aggregate=False)
    data = torch.randn(200, 3, 32, 32)
    labels = torch.randint(0, 10, (200,))
    client.set_data(data, labels)
    model = SimpleCNN()
    result = client.train_local(model, local_epochs=1, lr=0.01, momentum=0.9)
    assert isinstance(result, dict) and len(result) > 0
    result2 = client.train_local(model, local_epochs=1, lr=0.01, momentum=0.0)
    assert isinstance(result2, dict) and len(result2) > 0
