"""
utils/plotting.py - Visualization utilities for federated learning results.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_accuracy_curves(histories: dict, title: str, filename: str):
    """
    Plot accuracy-per-round curves for multiple experimental conditions.

    histories: { "Label": [acc_round0, acc_round1, ...], ... }
    """
    plt.figure(figsize=(10, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for (label, accs), color in zip(histories.items(), colors):
        rounds = range(1, len(accs) + 1)
        plt.plot(rounds, [a * 100 for a in accs], label=label, color=color, linewidth=2, marker="o", markersize=4)

    plt.xlabel("Federated Round", fontsize=12)
    plt.ylabel("Global Accuracy (%)", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  📈 Saved: {path}")


def plot_drift_curves(drift_histories: dict, title: str, filename: str):
    """
    Plot client L2 drift per round for FedAvg vs FedProx.

    drift_histories: { "Label": [avg_drift_round0, ...], ... }
    """
    plt.figure(figsize=(10, 5))
    colors = ["#d62728", "#2ca02c"]

    for (label, drifts), color in zip(drift_histories.items(), colors):
        rounds = range(1, len(drifts) + 1)
        plt.plot(rounds, drifts, label=label, color=color, linewidth=2, marker="s", markersize=4)

    plt.xlabel("Federated Round", fontsize=12)
    plt.ylabel("Avg Client Drift (L2 Norm)", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  📉 Saved: {path}")


def plot_participation_bar(participation_log: dict, filename: str):
    """
    Bar chart showing participation rate per round for dropout experiment.

    participation_log: { round_num: num_clients_participated }
    """
    rounds = list(participation_log.keys())
    counts = list(participation_log.values())

    plt.figure(figsize=(12, 4))
    colors = ["#2ca02c" if c >= 4 else "#ff7f0e" if c == 3 else "#d62728" for c in counts]
    plt.bar(rounds, counts, color=colors, edgecolor="white")
    plt.xlabel("Round", fontsize=12)
    plt.ylabel("Clients Participated", fontsize=12)
    plt.title("Client Participation Per Round (60% Dropout Simulation)", fontsize=14, fontweight="bold")
    plt.yticks(range(0, 6))
    plt.axhline(y=3, color="gray", linestyle="--", label="Min threshold (3)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  📊 Saved: {path}")


def print_summary_table(results: list):
    """
    Print a nicely formatted summary table of all experiment results.

    results: list of dicts with keys: condition, accuracy, rounds_to_converge, avg_drift, dropout_handled
    """
    print("\n" + "=" * 90)
    print(f"  {'EXPERIMENT SUMMARY':^86}")
    print("=" * 90)
    header = f"  {'Condition':<30} {'Final Acc':>10} {'Rounds':>8} {'Avg Drift':>12} {'Dropout':>10}"
    print(header)
    print("-" * 90)
    for r in results:
        print(
            f"  {r['condition']:<30} {r['accuracy']*100:>9.1f}% {r['rounds']:>8} "
            f"{r['avg_drift']:>12.4f} {r['dropout']:>10}"
        )
    print("=" * 90 + "\n")
