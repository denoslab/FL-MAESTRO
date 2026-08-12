# src/fl/server.py
"""FL Server: orchestrates training rounds, dispatches to topology aggregation."""
from __future__ import annotations
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.agent.schemas import (
    FLState, GlobalModelState, BudgetState,
    JointFLDecision, TopologyType, TopologyConfig, ResourceAllocation
)
from src.fl.client import FLClient
from src.fl.topology import aggregate
from src.fl.resources import (
    compute_communication_cost, compute_total_client_energy, MODEL_SIZE_BYTES
)


class FLServer:
    def __init__(
        self,
        model: nn.Module,
        clients: list[FLClient],
        test_data: torch.Tensor | None = None,
        test_labels: torch.Tensor | None = None,
        battery_depletion: bool = True,
        communication_budget: float = float('inf'),
    ):
        self.global_model = model
        self.clients = {c.client_id: c for c in clients}
        self.test_data = test_data
        self.test_labels = test_labels
        self.battery_depletion = battery_depletion

        self.current_round = 0
        self.current_loss = float('inf')
        self.previous_loss = float('inf')
        self.history: dict = {
            "previous_selections": [],
            "previous_topologies": [],
            "previous_costs": [],
            "previous_accuracy_gains": [],
        }
        self.communication_budget = communication_budget
        self.energy_budget = 1e6
        self.comm_used = 0.0
        self.energy_used = 0.0
        self._last_eval_round = -1
        self._current_accuracy = 0.0

    def _run_federated_evaluation(self):
        """Evaluate global model on all active clients' local data.

        Each client runs inference-only (torch.no_grad) and reports local_eval_loss.
        No deepcopy needed — evaluate_local does not modify the model.
        Communication cost (model download to each client) is counted.
        Skips if already evaluated this round (prevents double-counting).
        """
        if self._last_eval_round == self.current_round:
            return
        self._last_eval_round = self.current_round

        from src.agent.schemas import ClientStatus

        for client in self.clients.values():
            if client.status == ClientStatus.DEPARTED:
                client.local_eval_loss = None
                continue
            client.local_eval_loss = client.evaluate_local(self.global_model)

        # Count communication cost: download model to each active client
        active_count = sum(
            1 for c in self.clients.values()
            if c.status != ClientStatus.DEPARTED
        )
        eval_comm_cost = MODEL_SIZE_BYTES * active_count  # download only
        self.comm_used += eval_comm_cost

    def get_state(self) -> FLState:
        """Build FL state for agent input. Populates predicted_failures for
        active clients using a default 5-epoch workload as the probe.
        """
        from src.fl.resources import predict_client_failure
        from src.agent.schemas import ClientStatus

        self._run_federated_evaluation()
        profiles = [c.to_profile() for c in self.clients.values()]
        trend = self.previous_loss - self.current_loss if self.current_round > 0 else 0.0

        # Feature A: multi-threshold failure probe. Probes each client at multiple
        # epoch budgets so agents can make finer trade-offs. Backwards-compat: the
        # legacy predicted_failures list equals the k=5 slice exactly.
        default_comm_bytes = MODEL_SIZE_BYTES * 2  # upload + download
        _probe_thresholds = (2, 3, 5)
        predicted_failures_by_threshold: dict[int, list[int]] = {}
        for k in _probe_thresholds:
            predicted_failures_by_threshold[k] = [
                client.client_id
                for client in self.clients.values()
                if client.status != ClientStatus.DEPARTED
                and predict_client_failure(
                    battery=client.battery,
                    compute_capability=client.compute_capability,
                    local_epochs=k,
                    comm_bytes_per_client=default_comm_bytes,
                    bandwidth=client.bandwidth,
                )
            ]
        predicted_failures = list(predicted_failures_by_threshold[5])

        return FLState(
            round=self.current_round,
            client_profiles=profiles,
            global_model_state=GlobalModelState(
                current_loss=self.current_loss,
                current_accuracy=self._current_accuracy,
                convergence_trend=trend,
                rounds_completed=self.current_round,
            ),
            budget_state=BudgetState(
                communication_budget_remaining=self.communication_budget - self.comm_used,
                energy_budget_remaining=self.energy_budget - self.energy_used,
            ),
            history=self.history,
            predicted_failures=predicted_failures,
            predicted_failures_by_threshold=predicted_failures_by_threshold,
        )

    def run_round(self, decision: JointFLDecision, proximal_mu: float = 0.0) -> dict:
        """Execute one FL round with the given joint decision.

        For each active client, predict energy_needed before training. If it
        exceeds battery, simulate failure: deplete battery to 0, track in
        failed_clients, do NOT train, do NOT contribute to aggregation. This
        models the real-world case where naive baselines include doomed
        clients and waste energy on mid-round training.

        Returns dict with round metrics including failed_clients and wasted_energy.
        """
        active_ids = decision.active_clients
        topology = decision.topology
        topo_config = decision.topology_config
        resources = decision.resource_allocation

        updates: dict = {}
        data_sizes: dict = {}
        round_energy = 0.0
        failed_clients: list[int] = []
        wasted_energy = 0.0

        for cid in active_ids:
            client = self.clients.get(cid)
            if client is None:
                continue

            alloc = resources.get(cid, ResourceAllocation())
            comm_per_client = MODEL_SIZE_BYTES * alloc.compression_ratio * 2
            energy_needed = compute_total_client_energy(
                alloc.local_epochs, client.compute_capability,
                comm_per_client, client.bandwidth,
            )

            if self.battery_depletion and energy_needed > client.battery:
                wasted = client.battery
                client.battery = 0.0
                failed_clients.append(cid)
                wasted_energy += wasted
                self.energy_used += wasted
                round_energy += wasted
                continue

            local_model = copy.deepcopy(self.global_model)
            state_dict = client.train_local(
                local_model, local_epochs=alloc.local_epochs,
                proximal_mu=proximal_mu,
            )
            updates[cid] = state_dict
            data_sizes[cid] = client.data_size

            if self.battery_depletion:
                client.deplete_battery(energy_needed)
            self.energy_used += energy_needed
            round_energy += energy_needed

        if not updates:
            accuracy, loss = self._evaluate()
            self._current_accuracy = accuracy
            self.previous_loss = self.current_loss
            self.current_loss = loss

            self.history["previous_selections"].append(list(updates.keys()))
            self.history["previous_topologies"].append(topology.value)
            self.history["previous_costs"].append(0.0)
            acc_gain = self.previous_loss - loss
            self.history["previous_accuracy_gains"].append(acc_gain)
            if "previous_accuracies" not in self.history:
                self.history["previous_accuracies"] = []
            self.history["previous_accuracies"].append(accuracy)

            self.current_round += 1

            return {
                "accuracy": accuracy,
                "loss": loss,
                "comm_cost": 0.0,
                "energy_cost": round_energy,
                "num_active": 0,
                "topology": topology.value,
                "failed_clients": failed_clients,
                "wasted_energy": wasted_energy,
            }

        successful_ids = list(updates.keys())
        avg_compression = sum(
            resources.get(cid, ResourceAllocation()).compression_ratio
            for cid in successful_ids
        ) / max(len(successful_ids), 1)

        aggregated = aggregate(
            topology, updates, data_sizes,
            aggregator_map=topo_config.aggregator_assignments,
            ring_order=successful_ids if topology == TopologyType.RING else None,
            aggregation_weights=decision.aggregation_weights,
        )
        self.global_model.load_state_dict(aggregated)

        num_agg = len(topo_config.aggregator_assignments) if topo_config.aggregator_assignments else 1
        comm_cost = compute_communication_cost(
            topology, MODEL_SIZE_BYTES, len(successful_ids),
            avg_compression, num_aggregators=num_agg,
        )
        self.comm_used += comm_cost

        accuracy, loss = self._evaluate()
        self._current_accuracy = accuracy
        self.previous_loss = self.current_loss
        self.current_loss = loss

        self.history["previous_selections"].append(successful_ids)
        self.history["previous_topologies"].append(topology.value)
        self.history["previous_costs"].append(comm_cost)
        acc_gain = self.previous_loss - loss
        self.history["previous_accuracy_gains"].append(acc_gain)
        if "previous_accuracies" not in self.history:
            self.history["previous_accuracies"] = []
        self.history["previous_accuracies"].append(accuracy)

        self.current_round += 1

        return {
            "accuracy": accuracy,
            "loss": loss,
            "comm_cost": comm_cost,
            "energy_cost": round_energy,
            "num_active": len(successful_ids),
            "topology": topology.value,
            "failed_clients": failed_clients,
            "wasted_energy": wasted_energy,
        }

    def _evaluate(self) -> tuple[float, float]:
        """Evaluate global model on test data. Returns (accuracy, loss)."""
        if self.test_data is None or self.test_labels is None:
            return 0.0, self.current_loss

        self.global_model.eval()
        device = next(self.global_model.parameters()).device
        dataset = TensorDataset(self.test_data.to(device), self.test_labels.to(device))
        loader = DataLoader(dataset, batch_size=256, shuffle=False)

        correct = 0
        total = 0
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for x, y in loader:
                out = self.global_model(x)
                loss = criterion(out, y)
                total_loss += loss.item() * len(y)
                _, pred = out.max(1)
                correct += pred.eq(y).sum().item()
                total += len(y)

        accuracy = correct / max(total, 1)
        avg_loss = total_loss / max(total, 1)
        return accuracy, avg_loss
