"""
run_experiments.py - Main entry point for all four experimental phases.

Phase 1: FedAvg + IID  vs  FedAvg + Non-IID
          → Shows heterogeneity degrades performance
Phase 2: FedAvg + Non-IID  vs  FedProx + Non-IID
          → Shows FedProx improves convergence under heterogeneous data
Phase 3: FedProx + 100% participation  vs  FedProx + 60% participation
          → Shows system operates under 40% node dropout
Phase 4*: FedProx + No Noise  vs  FedProx + Gaussian Noise  (optional)
          → Privacy-utility tradeoff under noise perturbation

Usage:
    python run_experiments.py              # Run all phases
    python run_experiments.py --phase 2    # Run specific phase
    python run_experiments.py --rounds 10  # Reduce rounds for quick test
"""

import argparse
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import flwr as fl

from utils.data_utils import load_and_preprocess, partition_non_iid, print_partition_stats
from utils.metrics import compute_communication_overhead
from utils.plotting import (
    plot_accuracy_curves,
    plot_drift_curves,
    plot_participation_bar,
    print_summary_table,
)
from clients.fl_client import create_client_fn
from server.fl_server import FederatedAggregationServer, get_server_config
from model import BreastCancerNet


os.makedirs("results", exist_ok=True)
SUMMARY_RESULTS = []


def run_simulation(
    label: str,
    partitions: list,
    X_test,
    y_test,
    num_rounds: int,
    fraction_fit: float = 1.0,
    fedprox_mu: float = 0.0,
    noise_std: float = 0.0,
    local_epochs: int = 5,
) -> FederatedAggregationServer:
    """
    Run one federated simulation and return the strategy (with logged metrics).
    """
    print(f"\n{'='*65}")
    print(f"  Running: {label}")
    print(f"  FedProx mu={fedprox_mu} | fraction_fit={fraction_fit} | "
          f"noise_std={noise_std} | rounds={num_rounds}")
    print(f"{'='*65}")

    strategy = FederatedAggregationServer(
        fraction_fit=fraction_fit,
        min_fit_clients=min(3, int(fraction_fit * 5)),
        min_evaluate_clients=min(3, int(fraction_fit * 5)),
        min_available_clients=5,
    )

    client_fn = create_client_fn(
        partitions=partitions,
        X_test=X_test,
        y_test=y_test,
        local_epochs=local_epochs,
        fedprox_mu=fedprox_mu,
        noise_std=noise_std,
    )

    start = time.time()
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=5,
        config=get_server_config(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )
    elapsed = time.time() - start
    print(f"  ⏱  Completed in {elapsed:.1f}s")

    return strategy


def detect_convergence(accs: list, window: int = 3, threshold: float = 0.002) -> int:
    """Round where accuracy plateaus for `window` consecutive rounds."""
    for i in range(window, len(accs)):
        recent = accs[i - window:i]
        if max(recent) - min(recent) < threshold:
            return i - window + 1
    return len(accs)


def log_result(condition, strategy, dropout="No"):
    accs = strategy.round_accuracy
    drifts = strategy.round_drift
    final_acc = accs[-1] if accs else 0.0
    converge_round = detect_convergence(accs)
    avg_drift = float(np.mean(drifts)) if drifts else 0.0
    SUMMARY_RESULTS.append({
        "condition": condition,
        "accuracy": final_acc,
        "rounds": converge_round,
        "avg_drift": avg_drift,
        "dropout": dropout,
    })
    return accs, drifts


# ======================================================================
# PHASE 1 — IID vs Non-IID (FedAvg)
# ======================================================================
def phase1(num_rounds, X_train, X_test, y_train, y_test):
    print("\n\n🔬 PHASE 1: IID vs Non-IID under FedAvg")

    partitions_iid = partition_non_iid(X_train, y_train, iid=True)
    partitions_noniid = partition_non_iid(X_train, y_train, iid=False)

    print("\n--- IID distribution ---")
    print_partition_stats(partitions_iid)
    print("\n--- Non-IID distribution ---")
    print_partition_stats(partitions_noniid)

    s_iid = run_simulation(
        "Phase 1A: FedAvg + IID",
        partitions_iid, X_test, y_test, num_rounds,
        fedprox_mu=0.0,
    )
    s_noniid = run_simulation(
        "Phase 1B: FedAvg + Non-IID",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.0,
    )

    accs_iid, _ = log_result("FedAvg + IID", s_iid)
    accs_noniid, _ = log_result("FedAvg + Non-IID", s_noniid)

    plot_accuracy_curves(
        {"FedAvg + IID": accs_iid, "FedAvg + Non-IID": accs_noniid},
        "Phase 1: Effect of Data Heterogeneity on FedAvg",
        "phase1_iid_vs_noniid.png",
    )
    return partitions_noniid


# ======================================================================
# PHASE 2 — FedAvg vs FedProx (Non-IID)
# ======================================================================
def phase2(num_rounds, partitions_noniid, X_test, y_test):
    print("\n\n🔬 PHASE 2: FedAvg vs FedProx under Non-IID")

    s_fedavg = run_simulation(
        "Phase 2A: FedAvg + Non-IID",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.0,
    )
    s_fedprox = run_simulation(
        "Phase 2B: FedProx + Non-IID (mu=0.1)",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.1,
    )

    accs_avg, drifts_avg = log_result("FedAvg + Non-IID", s_fedavg)
    accs_prox, drifts_prox = log_result("FedProx + Non-IID", s_fedprox)

    plot_accuracy_curves(
        {"FedAvg + Non-IID": accs_avg, "FedProx + Non-IID": accs_prox},
        "Phase 2: FedAvg vs FedProx Convergence (Non-IID)",
        "phase2_fedavg_vs_fedprox_accuracy.png",
    )
    plot_drift_curves(
        {"FedAvg Drift": drifts_avg, "FedProx Drift": drifts_prox},
        "Phase 2: Client Weight Drift — FedAvg vs FedProx",
        "phase2_client_drift.png",
    )


# ======================================================================
# PHASE 3 — Full Participation vs 60% Dropout (FedProx)
# ======================================================================
def phase3(num_rounds, partitions_noniid, X_test, y_test):
    print("\n\n🔬 PHASE 3: Full Participation vs 60% Client Dropout (FedProx)")

    s_full = run_simulation(
        "Phase 3A: FedProx + 100% participation",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.1, fraction_fit=1.0,
    )
    s_dropout = run_simulation(
        "Phase 3B: FedProx + 60% participation (40% dropout)",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.1, fraction_fit=0.6,
    )

    accs_full, _ = log_result("FedProx + Full Participation", s_full)
    accs_drop, _ = log_result("FedProx + 60% Dropout", s_dropout, dropout="Yes (40%)")

    plot_accuracy_curves(
        {"FedProx 100% participation": accs_full, "FedProx 60% participation": accs_drop},
        "Phase 3: Fault Tolerance — Node Dropout Impact",
        "phase3_dropout_resilience.png",
    )
    plot_participation_bar(s_dropout.round_participation, "phase3_participation_log.png")


# ======================================================================
# PHASE 4 — Privacy Noise Experiment (optional)
# ======================================================================
def phase4(num_rounds, partitions_noniid, X_test, y_test):
    print("\n\n🔬 PHASE 4: Privacy Noise Experiment (FedProx + Gaussian Noise)")

    s_clean = run_simulation(
        "Phase 4A: FedProx + No Noise",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.1, noise_std=0.0,
    )
    s_noisy = run_simulation(
        "Phase 4B: FedProx + Gaussian Noise (std=0.01)",
        partitions_noniid, X_test, y_test, num_rounds,
        fedprox_mu=0.1, noise_std=0.01,
    )

    accs_clean, _ = log_result("FedProx + No Noise", s_clean)
    accs_noisy, _ = log_result("FedProx + Gaussian Noise", s_noisy)

    plot_accuracy_curves(
        {"FedProx + No Noise": accs_clean, "FedProx + Noise (std=0.01)": accs_noisy},
        "Phase 4: Privacy-Utility Tradeoff — Noise Perturbation",
        "phase4_privacy_noise.png",
    )


# ======================================================================
# MAIN
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description="Federated Healthcare Learning Experiments")
    parser.add_argument("--phase", type=int, default=0, help="Phase to run (0=all, 1-4=specific)")
    parser.add_argument("--rounds", type=int, default=20, help="Training rounds per simulation")
    args = parser.parse_args()

    print("\n🏥 Federated Learning: Privacy-Preserving Healthcare Diagnostics")
    print("=" * 65)

    # Communication cost estimate
    model = BreastCancerNet()
    cost_kb = compute_communication_overhead(model)
    print(f"\n📡 Model communication overhead: {cost_kb:.2f} KB per client per round")
    print(f"   (vs centralized: ~{569 * 30 * 4 / 1024:.1f} KB for all raw training data)\n")

    # Load and split data once
    X_train, X_test, y_train, y_test = load_and_preprocess()
    print(f"✅ Dataset loaded: {len(X_train)} train / {len(X_test)} test samples")

    # Phase 1 generates the Non-IID partitions used by all subsequent phases
    partitions_noniid = None

    if args.phase in [0, 1]:
        partitions_noniid = phase1(args.rounds, X_train, X_test, y_train, y_test)

    if partitions_noniid is None:
        partitions_noniid = partition_non_iid(X_train, y_train, iid=False)
        print_partition_stats(partitions_noniid)

    if args.phase in [0, 2]:
        phase2(args.rounds, partitions_noniid, X_test, y_test)

    if args.phase in [0, 3]:
        phase3(args.rounds, partitions_noniid, X_test, y_test)

    if args.phase in [0, 4]:
        phase4(args.rounds, partitions_noniid, X_test, y_test)

    # Summary
    if SUMMARY_RESULTS:
        print_summary_table(SUMMARY_RESULTS)
        print("✅ All charts saved in ./results/")


if __name__ == "__main__":
    main()
