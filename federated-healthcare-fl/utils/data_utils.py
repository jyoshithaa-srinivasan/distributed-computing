"""
utils/data_utils.py - Dataset loading and Non-IID partitioning across hospital nodes.

Non-IID distribution simulates realistic hospital variation:
  Node 1 (Cancer Specialist Clinic):   90% malignant, 10% benign
  Node 2 (Oncology Hospital):          70% malignant, 30% benign
  Node 3 (General Diagnostic Center):  50% malignant, 50% benign
  Node 4 (Screening Center):           30% malignant, 70% benign
  Node 5 (Rural General Hospital):     10% malignant, 90% benign
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Number of hospital nodes
NUM_CLIENTS = 5

# Malignant (class 0) ratio per node — (malignant_ratio, benign_ratio)
NON_IID_RATIOS = [
    (0.90, 0.10),  # Node 1 - Cancer Specialist
    (0.70, 0.30),  # Node 2 - Oncology Hospital
    (0.50, 0.50),  # Node 3 - General Diagnostic
    (0.30, 0.70),  # Node 4 - Screening Center
    (0.10, 0.90),  # Node 5 - Rural General Hospital
]

NODE_NAMES = [
    "Cancer Specialist Clinic",
    "Oncology Hospital",
    "General Diagnostic Center",
    "Screening Center",
    "Rural General Hospital",
]


class BreastCancerDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_and_preprocess():
    """Load and normalize the Breast Cancer Wisconsin dataset."""
    data = load_breast_cancer()
    X, y = data.data, data.target  # target: 0=malignant, 1=benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def partition_non_iid(X_train, y_train, iid: bool = False):
    """
    Partition training data across NUM_CLIENTS hospital nodes.

    If iid=True  → equal random split (Phase 1 baseline).
    If iid=False → skewed label split matching NON_IID_RATIOS (realistic hospital sim).

    Returns: list of (X_node, y_node) tuples, one per hospital.
    """
    if iid:
        return _iid_partition(X_train, y_train)
    else:
        return _non_iid_partition(X_train, y_train)


def _iid_partition(X, y):
    """Equal random split across nodes."""
    indices = np.random.permutation(len(y))
    splits = np.array_split(indices, NUM_CLIENTS)
    return [(X[s], y[s]) for s in splits]


def _non_iid_partition(X, y):
    """Label-skewed partition matching hospital NON_IID_RATIOS."""
    malignant_idx = np.where(y == 0)[0]
    benign_idx = np.where(y == 1)[0]

    # Shuffle within each class
    np.random.shuffle(malignant_idx)
    np.random.shuffle(benign_idx)

    partitions = []
    # Determine total samples per node
    samples_per_node = len(y) // NUM_CLIENTS

    for mal_ratio, ben_ratio in NON_IID_RATIOS:
        n_mal = int(samples_per_node * mal_ratio)
        n_ben = samples_per_node - n_mal

        # Clip to available
        n_mal = min(n_mal, len(malignant_idx))
        n_ben = min(n_ben, len(benign_idx))

        node_mal = malignant_idx[:n_mal]
        node_ben = benign_idx[:n_ben]

        # Consume from pool
        malignant_idx = malignant_idx[n_mal:]
        benign_idx = benign_idx[n_ben:]

        node_idx = np.concatenate([node_mal, node_ben])
        np.random.shuffle(node_idx)
        partitions.append((X[node_idx], y[node_idx]))

    return partitions


def get_dataloader(X, y, batch_size: int = 32, shuffle: bool = True):
    dataset = BreastCancerDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_test_loader(X_test, y_test, batch_size: int = 64):
    return get_dataloader(X_test, y_test, batch_size=batch_size, shuffle=False)


def print_partition_stats(partitions):
    """Print class distribution per node for verification."""
    print("\n📊 Data Distribution Across Hospital Nodes:")
    print("-" * 60)
    for i, (X_node, y_node) in enumerate(partitions):
        n_total = len(y_node)
        n_mal = np.sum(y_node == 0)
        n_ben = np.sum(y_node == 1)
        print(
            f"  Node {i+1} ({NODE_NAMES[i][:22]:22s}): "
            f"{n_total:3d} samples | "
            f"Malignant: {n_mal:3d} ({100*n_mal/n_total:.0f}%) | "
            f"Benign: {n_ben:3d} ({100*n_ben/n_total:.0f}%)"
        )
    print("-" * 60)
