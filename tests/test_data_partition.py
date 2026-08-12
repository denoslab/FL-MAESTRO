# tests/test_data_partition.py
import pytest
import numpy as np
from src.fl.data_partition import partition_dirichlet


def test_partition_returns_correct_num_clients():
    data = np.random.randn(1000, 3, 32, 32).astype(np.float32)
    labels = np.random.randint(0, 10, 1000)
    partitions = partition_dirichlet(data, labels, num_clients=10, alpha=0.5, seed=42)
    assert len(partitions) == 10


def test_partition_covers_all_data():
    data = np.random.randn(500, 3, 32, 32).astype(np.float32)
    labels = np.random.randint(0, 10, 500)
    partitions = partition_dirichlet(data, labels, num_clients=5, alpha=1.0, seed=42)
    total = sum(len(p[1]) for p in partitions)
    assert total == 500


def test_low_alpha_creates_skew():
    labels = np.array([i % 10 for i in range(1000)])
    data = np.random.randn(1000, 3, 32, 32).astype(np.float32)
    partitions = partition_dirichlet(data, labels, num_clients=10, alpha=0.1, seed=42)
    for d, l in partitions:
        if len(l) > 0:
            unique, counts = np.unique(l, return_counts=True)
            max_frac = counts.max() / counts.sum()
            if max_frac > 0.5:
                return  # found skewed client
    pytest.fail("No skewed client found with alpha=0.1 — expected at least one with >50% single-label data")
