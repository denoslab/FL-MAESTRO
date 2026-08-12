# src/fl/data_partition.py
"""Non-IID data partitioning using Dirichlet distribution."""
from __future__ import annotations
import numpy as np
import torch
from torchvision import datasets, transforms


def partition_dirichlet(
    data: np.ndarray,
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition data across clients using Dirichlet distribution.

    Returns list of (data, labels) tuples, one per client.
    Lower alpha = more non-IID. alpha=100 ~ IID.
    """
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(labels))

    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        rng.shuffle(class_indices)

        proportions = rng.dirichlet([alpha] * num_clients)
        proportions = proportions / proportions.sum()
        split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)

        splits = np.split(class_indices, split_points[:-1])
        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    result = []
    for indices in client_indices:
        if len(indices) > 0:
            result.append((data[indices], labels[indices]))
        else:
            result.append((np.array([]), np.array([])))

    return result


def load_cifar10(data_dir: str = "./data") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 and return (train_data, train_labels, test_data, test_labels)."""
    transform = transforms.ToTensor()
    train_set = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=transform)

    train_data = torch.stack([train_set[i][0] for i in range(len(train_set))]).numpy()
    train_labels = np.array(train_set.targets)
    test_data = torch.stack([test_set[i][0] for i in range(len(test_set))]).numpy()
    test_labels = np.array(test_set.targets)

    return train_data, train_labels, test_data, test_labels
