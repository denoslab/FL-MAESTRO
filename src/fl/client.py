# src/fl/client.py
"""FL Client: local state, training, and profile generation."""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.agent.schemas import ClientProfile, ClientStatus


class FLClient:
    def __init__(
        self,
        client_id: int,
        battery: float,
        compute_capability: float,
        bandwidth: float,
        data_size: int,
        can_aggregate: bool,
        distance_to_server: float = 0.0,
    ):
        self.client_id = client_id
        self.battery = battery
        self.compute_capability = compute_capability
        self.bandwidth = bandwidth
        self.data_size = data_size
        self.can_aggregate = can_aggregate
        self.distance_to_server = distance_to_server

        self.status = ClientStatus.NEW
        self.label_distribution: dict[int, int] = {}
        self.last_local_loss: float | None = None
        self.rounds_participated: int = 0
        self.last_update_size_bytes: int = 0
        self.local_eval_loss: float | None = None

        self.train_data: torch.Tensor | None = None
        self.train_labels: torch.Tensor | None = None

    def set_data(self, data: torch.Tensor, labels: torch.Tensor):
        self.train_data = data
        self.train_labels = labels
        self.data_size = len(labels)
        unique, counts = labels.unique(return_counts=True)
        self.label_distribution = {int(u): int(c) for u, c in zip(unique, counts)}

    def train_local(
        self,
        model: nn.Module,
        local_epochs: int,
        lr: float = 0.01,
        batch_size: int = 32,
        proximal_mu: float = 0.0,
        momentum: float = 0.9,
    ) -> dict:
        """Train model on local data. Returns state_dict of trained model."""
        if self.train_data is None:
            return model.state_dict()

        device = next(model.parameters()).device
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        criterion = nn.CrossEntropyLoss()

        global_params = {k: v.clone() for k, v in model.state_dict().items()} if proximal_mu > 0 else None

        dataset = TensorDataset(self.train_data.to(device), self.train_labels.to(device))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        total_loss = 0.0
        num_batches = 0
        for _ in range(local_epochs):
            for x_batch, y_batch in loader:
                optimizer.zero_grad()
                out = model(x_batch)
                loss = criterion(out, y_batch)
                if proximal_mu > 0 and global_params is not None:
                    prox = 0.0
                    for name, param in model.named_parameters():
                        prox += ((param - global_params[name]) ** 2).sum()
                    loss = loss + (proximal_mu / 2) * prox
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        self.last_local_loss = avg_loss
        self.rounds_participated += 1
        if self.status == ClientStatus.NEW:
            self.status = ClientStatus.ACTIVE

        return model.state_dict()

    def evaluate_local(self, model: nn.Module) -> float | None:
        """Evaluate global model on local data (inference only, no training).

        Returns loss scalar, or None if client has no data.
        Does NOT modify model parameters, client state, or rounds_participated.
        """
        if self.train_data is None or self.train_labels is None:
            return None

        device = next(model.parameters()).device
        model.eval()
        criterion = nn.CrossEntropyLoss()

        dataset = TensorDataset(self.train_data.to(device), self.train_labels.to(device))
        loader = DataLoader(dataset, batch_size=256, shuffle=False)

        total_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for x, y in loader:
                out = model(x)
                loss = criterion(out, y)
                total_loss += loss.item() * len(y)
                total_samples += len(y)

        return total_loss / max(total_samples, 1)

    def deplete_battery(self, amount: float):
        self.battery = max(0.0, self.battery - amount)
        if self.battery == 0.0:
            self.status = ClientStatus.DEPARTED

    def to_profile(self) -> ClientProfile:
        return ClientProfile(
            id=self.client_id,
            status=self.status,
            battery=self.battery,
            compute_capability=self.compute_capability,
            bandwidth=self.bandwidth,
            data_size=self.data_size,
            label_distribution=self.label_distribution,
            distance_to_server=self.distance_to_server,
            last_local_loss=self.last_local_loss,
            local_eval_loss=self.local_eval_loss,
            rounds_participated=self.rounds_participated,
            last_update_size_bytes=self.last_update_size_bytes,
            can_aggregate=self.can_aggregate,
        )
