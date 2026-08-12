# tests/test_server.py
import pytest
import torch
from src.fl.server import FLServer
from src.fl.client import FLClient
from src.fl.models import SimpleCNN
from src.agent.schemas import (
    JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
)


def _make_clients(n=5):
    """Create n clients with small random data."""
    clients = []
    for i in range(n):
        c = FLClient(
            client_id=i, battery=0.8, compute_capability=1.0,
            bandwidth=10.0, data_size=0, can_aggregate=(i == 0),
        )
        data = torch.randn(20, 3, 32, 32)
        labels = torch.randint(0, 10, (20,))
        c.set_data(data, labels)
        clients.append(c)
    return clients


def _make_decision(client_ids, topology=TopologyType.STAR):
    return JointFLDecision(
        active_clients=client_ids,
        topology=topology,
        topology_config=TopologyConfig(type=topology),
        resource_allocation={
            cid: ResourceAllocation(local_epochs=1)
            for cid in client_ids
        },
        reasoning="test"
    )


def test_server_get_state():
    model = SimpleCNN()
    clients = _make_clients(3)
    server = FLServer(model, clients)
    state = server.get_state()
    assert state.round == 0
    assert len(state.client_profiles) == 3


def test_server_run_round():
    model = SimpleCNN()
    clients = _make_clients(3)
    test_data = torch.randn(10, 3, 32, 32)
    test_labels = torch.randint(0, 10, (10,))
    server = FLServer(model, clients, test_data, test_labels)

    decision = _make_decision([0, 1, 2])
    metrics = server.run_round(decision)

    assert "accuracy" in metrics
    assert "loss" in metrics
    assert "comm_cost" in metrics
    assert server.current_round == 1


def test_server_multiple_rounds():
    model = SimpleCNN()
    clients = _make_clients(5)
    server = FLServer(model, clients)

    for _ in range(3):
        decision = _make_decision([0, 1, 2])
        metrics = server.run_round(decision)

    assert server.current_round == 3
    assert len(server.history["previous_selections"]) == 3


def test_server_returns_per_round_energy():
    model = SimpleCNN()
    clients = _make_clients(3)
    server = FLServer(model, clients)

    d = _make_decision([0, 1, 2])
    r1 = server.run_round(d)
    r2 = server.run_round(d)

    # Per-round energy should be similar (same clients, same config)
    # NOT cumulative (r2 would be ~2x r1 if cumulative)
    assert r1["energy_cost"] > 0
    assert r2["energy_cost"] > 0
    assert r2["energy_cost"] < r1["energy_cost"] * 1.5


def test_server_no_update_round_preserves_accuracy_and_advances_round():
    model = SimpleCNN()
    clients = _make_clients(3)
    test_data = torch.randn(10, 3, 32, 32)
    test_labels = torch.randint(0, 10, (10,))
    server = FLServer(model, clients, test_data, test_labels)

    active_round = _make_decision([0, 1, 2])
    first = server.run_round(active_round)

    empty_round = _make_decision([])
    second = server.run_round(empty_round)

    assert second["accuracy"] == pytest.approx(first["accuracy"])
    assert second["loss"] == pytest.approx(first["loss"])
    assert second["num_active"] == 0
    assert second["topology"] == TopologyType.STAR.value
    assert server.current_round == 2
    assert len(server.history["previous_selections"]) == 2


def test_server_can_disable_battery_depletion():
    model = SimpleCNN()
    clients = _make_clients(3)
    initial_batteries = [c.battery for c in clients]
    server = FLServer(model, clients, battery_depletion=False)

    server.run_round(_make_decision([0, 1, 2]))

    assert [c.battery for c in clients] == initial_batteries


def test_server_state_has_eval_loss():
    """get_state() populates local_eval_loss for active clients."""
    model = SimpleCNN()
    clients = _make_clients(3)
    server = FLServer(model, clients)
    state = server.get_state()
    # After get_state, all clients with data should have eval loss populated
    eval_losses = [c.local_eval_loss for c in state.client_profiles]
    non_none = [l for l in eval_losses if l is not None]
    assert len(non_none) > 0
    assert all(l > 0 for l in non_none)


def test_server_eval_comm_cost_tracked():
    """Federated evaluation counts model download cost in comm budget."""
    model = SimpleCNN()
    clients = _make_clients(3)
    server = FLServer(model, clients)
    initial_comm = server.comm_used
    server.get_state()
    # Should have charged download cost for 3 active clients
    assert server.comm_used > initial_comm


def test_server_configurable_comm_budget():
    """Server uses custom communication_budget when provided."""
    clients = _make_clients(3)
    model = SimpleCNN()
    server = FLServer(model=model, clients=clients, communication_budget=5e9)
    state = server.get_state()
    # Budget should reflect the custom value minus eval comm cost
    assert state.budget_state.communication_budget_remaining < 5e9
    assert state.budget_state.communication_budget_remaining > 4e9


def test_server_infinite_comm_budget():
    """Server with inf budget never shows negative remaining."""
    clients = _make_clients(3)
    model = SimpleCNN()
    server = FLServer(model=model, clients=clients, communication_budget=float('inf'))
    state = server.get_state()
    assert state.budget_state.communication_budget_remaining == float('inf')


def test_run_round_fails_client_with_insufficient_battery():
    """Client with borderline battery should fail mid-round: battery depleted, no update contributed, tracked in failed_clients."""
    import torch
    from src.fl.server import FLServer
    from src.fl.client import FLClient
    from src.fl.models import SimpleCNN
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )

    rng_data = torch.randn(10, 3, 32, 32)
    rng_labels = torch.randint(0, 10, (10,))
    clients = []
    for cid, bat in [(0, 0.01), (1, 0.9)]:
        c = FLClient(
            client_id=cid, battery=bat, compute_capability=1.0,
            bandwidth=10.0, data_size=0, can_aggregate=False,
            distance_to_server=1.0,
        )
        c.set_data(rng_data, rng_labels)
        clients.append(c)

    server = FLServer(
        model=SimpleCNN(),
        clients=clients,
        test_data=rng_data,
        test_labels=rng_labels,
        battery_depletion=True,
        communication_budget=float("inf"),
    )

    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={
            0: ResourceAllocation(local_epochs=5),
            1: ResourceAllocation(local_epochs=5),
        },
    )

    result = server.run_round(decision)

    assert 0 in result["failed_clients"]
    assert 1 not in result["failed_clients"]
    assert result["wasted_energy"] > 0.0
    assert clients[0].battery == 0.0


def test_run_round_aggregates_only_successful_clients():
    """Failed clients must not contribute to the aggregation; num_active counts successes."""
    import torch
    from src.fl.server import FLServer
    from src.fl.client import FLClient
    from src.fl.models import SimpleCNN
    from src.agent.schemas import (
        JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
    )

    data = torch.randn(10, 3, 32, 32)
    labels = torch.randint(0, 10, (10,))
    clients = []
    for cid, bat in [(0, 0.01), (1, 0.9)]:
        c = FLClient(
            client_id=cid, battery=bat, compute_capability=1.0,
            bandwidth=10.0, data_size=0, can_aggregate=False,
            distance_to_server=1.0,
        )
        c.set_data(data, labels)
        clients.append(c)

    server = FLServer(
        model=SimpleCNN(), clients=clients,
        test_data=data, test_labels=labels,
        battery_depletion=True, communication_budget=float("inf"),
    )
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={
            0: ResourceAllocation(local_epochs=5),
            1: ResourceAllocation(local_epochs=5),
        },
    )
    result = server.run_round(decision)
    assert result["num_active"] == 1


def test_get_state_populates_predicted_failures():
    """get_state() should compute predicted_failures via predict_client_failure
    using a default 5-epoch probe. Low-battery clients must appear; high-battery
    clients must not."""
    import torch
    from src.fl.server import FLServer
    from src.fl.client import FLClient
    from src.fl.models import SimpleCNN

    data = torch.randn(10, 3, 32, 32)
    labels = torch.randint(0, 10, (10,))
    clients = []
    for cid, bat in [(0, 0.005), (1, 0.9)]:
        c = FLClient(
            client_id=cid, battery=bat, compute_capability=1.0,
            bandwidth=10.0, data_size=0, can_aggregate=False,
            distance_to_server=1.0,
        )
        c.set_data(data, labels)
        clients.append(c)

    server = FLServer(
        model=SimpleCNN(), clients=clients,
        test_data=data, test_labels=labels,
        battery_depletion=True, communication_budget=float("inf"),
    )
    state = server.get_state()
    assert 0 in state.predicted_failures
    assert 1 not in state.predicted_failures


def test_run_round_all_clients_fail_records_empty_history_and_wasted_energy():
    """When every active client fails mid-round, the round takes the no-updates
    short-circuit path. previous_selections must record the empty successful list
    (not the input active_ids), and energy_cost must equal wasted_energy."""
    data = torch.randn(20, 3, 32, 32)
    labels = torch.randint(0, 10, (20,))
    clients = []
    for cid, bat in [(0, 0.005), (1, 0.003)]:
        c = FLClient(
            client_id=cid, battery=bat, compute_capability=1.0,
            bandwidth=10.0, data_size=0, can_aggregate=False,
            distance_to_server=1.0,
        )
        c.set_data(data, labels)
        clients.append(c)

    server = FLServer(
        model=SimpleCNN(), clients=clients,
        test_data=data, test_labels=labels,
        battery_depletion=True, communication_budget=float("inf"),
    )
    decision = JointFLDecision(
        active_clients=[0, 1],
        topology=TopologyType.STAR,
        topology_config=TopologyConfig(type=TopologyType.STAR),
        resource_allocation={
            0: ResourceAllocation(local_epochs=5),
            1: ResourceAllocation(local_epochs=5),
        },
    )
    result = server.run_round(decision)

    assert result["num_active"] == 0
    assert set(result["failed_clients"]) == {0, 1}
    assert result["wasted_energy"] > 0.0
    # previous_selections in the no-updates branch must reflect SUCCESSFUL
    # clients (empty here), not the input active_ids.
    assert server.history["previous_selections"][-1] == []
    # energy_cost in the no-updates branch equals the wasted energy.
    assert result["energy_cost"] == pytest.approx(result["wasted_energy"], abs=1e-9)


def test_simple_baselines_include_all_non_departed_clients():
    """FedAvg, TopologyBestFixed, and PipelineIndependent must all include
    every non-departed client in active_clients — no K-of-N random
    sampling."""
    from src.baselines.fedavg import FedAvg
    from src.baselines.topology_best import TopologyBestFixed
    from src.baselines.pipeline import PipelineIndependent
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.9,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        )
        for i in range(8)
    ]
    profiles.append(ClientProfile(
        id=99, status=ClientStatus.DEPARTED, battery=0.0,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 500}, distance_to_server=1.0,
    ))
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12, energy_budget_remaining=1e6,
        ),
        history={},
    )
    for Strategy in (FedAvg, TopologyBestFixed, PipelineIndependent):
        strategy = Strategy()
        decision = strategy.decide(state)
        assert set(decision.active_clients) == set(range(8)), f"{Strategy.__name__} must include all 8 non-departed clients, got {decision.active_clients}"
        assert 99 not in decision.active_clients, f"{Strategy.__name__} must exclude departed client 99"


def test_complex_baselines_include_all_non_departed_clients():
    """ResourceAware and RuleBasedJoint must include every non-departed
    client in active_clients — no K-of-N filtering."""
    from src.baselines.resource_aware import ResourceAware
    from src.baselines.rule_based import RuleBasedJoint
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    profiles = [
        ClientProfile(
            id=i, status=ClientStatus.ACTIVE, battery=0.5 + (i % 3) * 0.15,
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
            can_aggregate=(i == 0),
        )
        for i in range(8)
    ]
    profiles.append(ClientProfile(
        id=99, status=ClientStatus.DEPARTED, battery=0.0,
        compute_capability=1.0, bandwidth=10.0, data_size=500,
        label_distribution={0: 500}, distance_to_server=1.0,
    ))
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12, energy_budget_remaining=1e6,
        ),
        history={},
    )
    for Strategy in (ResourceAware, RuleBasedJoint):
        strategy = Strategy()
        decision = strategy.decide(state)
        assert set(decision.active_clients) == set(range(8)), \
            f"{Strategy.__name__} must include all 8 non-departed clients, got {decision.active_clients}"
        assert 99 not in decision.active_clients


def test_resource_aware_adapts_epochs_to_battery():
    """ResourceAware should give fewer epochs to low-battery clients."""
    from src.baselines.resource_aware import ResourceAware
    from src.agent.schemas import (
        FLState, ClientProfile, ClientStatus, GlobalModelState, BudgetState
    )
    profiles = [
        ClientProfile(
            id=0, status=ClientStatus.ACTIVE, battery=0.2,  # low
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        ),
        ClientProfile(
            id=1, status=ClientStatus.ACTIVE, battery=0.9,  # high
            compute_capability=1.0, bandwidth=10.0, data_size=500,
            label_distribution={0: 500}, distance_to_server=1.0,
        ),
    ]
    state = FLState(
        round=0, client_profiles=profiles,
        global_model_state=GlobalModelState(
            current_loss=1.0, current_accuracy=0.0,
            convergence_trend=0.0, rounds_completed=0,
        ),
        budget_state=BudgetState(
            communication_budget_remaining=1e12, energy_budget_remaining=1e6,
        ),
        history={},
    )
    decision = ResourceAware().decide(state)
    low = decision.resource_allocation[0].local_epochs
    high = decision.resource_allocation[1].local_epochs
    assert low < high, f"low-battery epochs ({low}) should be < high-battery epochs ({high})"
