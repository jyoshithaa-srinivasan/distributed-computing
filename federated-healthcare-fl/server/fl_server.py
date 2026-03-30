"""
server/fl_server.py - Central aggregation server strategy.

The server:
  1. Initializes and redistributes the global model each round.
  2. Selects a fraction of hospital clients (simulates partial participation / dropout).
  3. Aggregates local updates via FedAvg weighted averaging.
  4. Logs global accuracy, drift, and participation per round.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from functools import reduce

import flwr as fl
from flwr.common import (
    FitRes, EvaluateRes, Parameters, Scalar, FitIns, EvaluateIns,
    parameters_to_ndarrays, ndarrays_to_parameters,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from model import BreastCancerNet, get_model_parameters


class FederatedAggregationServer(FedAvg):
    """
    Custom FedAvg strategy with enhanced metric logging for distributed system analysis.

    Tracks per-round:
      - Global model accuracy (aggregated from client evaluations)
      - Average L2 client drift
      - Number of clients participated
      - Communication overhead (estimated)
    """

    def __init__(
        self,
        fraction_fit: float = 1.0,
        min_fit_clients: int = 3,
        min_evaluate_clients: int = 3,
        min_available_clients: int = 5,
        round_metrics_log: Optional[dict] = None,
        **kwargs,
    ):
        # Build initial parameters from a fresh model
        initial_model = BreastCancerNet()
        initial_params = ndarrays_to_parameters(get_model_parameters(initial_model))

        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=1.0,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=initial_params,
            **kwargs,
        )

        # Logging storage
        self.round_accuracy: List[float] = []
        self.round_drift: List[float] = []
        self.round_participation: Dict[int, int] = {}
        self.round_metrics_log = round_metrics_log if round_metrics_log is not None else {}

    # ------------------------------------------------------------------
    # Aggregation hook — after fit
    # ------------------------------------------------------------------
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        """Standard FedAvg aggregation + drift logging."""
        aggregated_params, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        # Log participation
        num_participated = len(results)
        self.round_participation[server_round] = num_participated

        # Log average L2 drift
        drifts = [
            res.metrics.get("l2_drift", 0.0)
            for _, res in results
            if res.metrics
        ]
        avg_drift = float(np.mean(drifts)) if drifts else 0.0
        self.round_drift.append(avg_drift)

        print(
            f"  [Round {server_round:02d}] "
            f"Clients: {num_participated} | "
            f"Avg Drift: {avg_drift:.4f}"
        )

        return aggregated_params, aggregated_metrics

    # ------------------------------------------------------------------
    # Evaluation hook — after evaluate
    # ------------------------------------------------------------------
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ):
        """Aggregate accuracy from distributed client evaluations."""
        if not results:
            return None, {}

        # Weighted accuracy
        total_examples = sum(res.num_examples for _, res in results)
        weighted_acc = sum(
            res.metrics.get("accuracy", 0.0) * res.num_examples
            for _, res in results
        ) / total_examples

        self.round_accuracy.append(weighted_acc)

        print(
            f"  [Round {server_round:02d}] "
            f"Global Accuracy: {weighted_acc*100:.2f}%"
        )

        loss_aggregated, _ = super().aggregate_evaluate(server_round, results, failures)
        return loss_aggregated, {"accuracy": weighted_acc}


def get_server_config(num_rounds: int = 20) -> fl.server.ServerConfig:
    return fl.server.ServerConfig(num_rounds=num_rounds)
