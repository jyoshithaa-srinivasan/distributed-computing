"""
clients/fl_client.py - Flower federated learning client (hospital node).

Each hospital node:
  1. Holds a private partition of the Breast Cancer dataset.
  2. Receives the current global model weights from the server.
  3. Trains locally for `local_epochs` epochs.
  4. Measures and logs L2 drift (distance from global model).
  5. Returns updated weights + metrics to the server.

Supports both FedAvg (standard) and FedProx (proximal term) training.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import OrderedDict
from typing import Dict, List, Tuple

import flwr as fl
from flwr.common import NDArrays, Scalar

from model import BreastCancerNet, get_model_parameters, set_model_parameters
from utils.data_utils import get_dataloader
from utils.metrics import compute_l2_drift, evaluate_model


class HospitalClient(fl.client.NumPyClient):
    """
    Flower NumPyClient representing a single hospital node.
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        local_epochs: int = 5,
        learning_rate: float = 0.001,
        fedprox_mu: float = 0.0,       # 0.0 = FedAvg, >0 = FedProx
        noise_std: float = 0.0,         # 0.0 = no noise, >0 = Phase 4
        device: str = "cpu",
    ):
        self.client_id = client_id
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.fedprox_mu = fedprox_mu
        self.noise_std = noise_std
        self.device = device

        self.model = BreastCancerNet().to(device)
        self.train_loader = get_dataloader(X_train, y_train, batch_size=32, shuffle=True)
        self.test_loader = get_dataloader(X_test, y_test, batch_size=64, shuffle=False)

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        """Return current local model weights."""
        return get_model_parameters(self.model)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict]:
        """
        Receive global weights → train locally → return updated weights + metrics.
        """
        # --- Step 1: Load global model weights ---
        set_model_parameters(self.model, parameters)
        global_params = [p.clone().detach() for p in self.model.parameters()]

        # --- Step 2: Local training ---
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        n_batches = 0

        for epoch in range(self.local_epochs):
            for X_batch, y_batch in self.train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)

                # --- FedProx proximal term ---
                if self.fedprox_mu > 0.0:
                    prox_loss = 0.0
                    for local_p, global_p in zip(self.model.parameters(), global_params):
                        prox_loss += torch.norm(local_p - global_p) ** 2
                    loss += (self.fedprox_mu / 2.0) * prox_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

        # --- Step 3: Compute L2 drift ---
        local_params_np = get_model_parameters(self.model)
        global_params_np = [p.cpu().numpy() for p in global_params]
        drift = compute_l2_drift(local_params_np, global_params_np)

        # --- Step 4: Apply optional Gaussian noise (Phase 4) ---
        if self.noise_std > 0.0:
            local_params_np = [
                p + np.random.normal(0, self.noise_std, p.shape)
                for p in local_params_np
            ]

        avg_loss = total_loss / n_batches if n_batches > 0 else 0.0

        metrics = {
            "client_id": float(self.client_id),
            "train_loss": avg_loss,
            "l2_drift": drift,
        }

        return local_params_np, len(self.train_loader.dataset), metrics

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict]:
        """
        Load global weights → evaluate on local test set → return loss & accuracy.
        """
        set_model_parameters(self.model, parameters)
        loss, accuracy = evaluate_model(self.model, self.test_loader, self.device)

        return loss, len(self.test_loader.dataset), {"accuracy": accuracy}


def create_client_fn(
    partitions: list,
    X_test: np.ndarray,
    y_test: np.ndarray,
    local_epochs: int = 5,
    fedprox_mu: float = 0.0,
    noise_std: float = 0.0,
):
    """
    Factory function that returns a client_fn compatible with Flower's virtual client engine.
    """

    def client_fn(cid: str) -> HospitalClient:
        client_id = int(cid)
        X_node, y_node = partitions[client_id]
        return HospitalClient(
            client_id=client_id,
            X_train=X_node,
            y_train=y_node,
            X_test=X_test,
            y_test=y_test,
            local_epochs=local_epochs,
            fedprox_mu=fedprox_mu,
            noise_std=noise_std,
        )

    return client_fn
