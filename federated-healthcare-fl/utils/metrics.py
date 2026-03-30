"""
utils/metrics.py - Metrics logging and communication overhead calculation.
"""

import numpy as np
import torch
import torch.nn as nn


def compute_l2_drift(local_params, global_params) -> float:
    """
    Compute L2 norm of difference between local and global model weights.
    This measures 'client drift' — how far a client's model has moved from global.
    """
    total_drift = 0.0
    for lp, gp in zip(local_params, global_params):
        diff = lp - gp
        total_drift += np.sum(diff ** 2)
    return float(np.sqrt(total_drift))


def compute_communication_overhead(model: nn.Module) -> float:
    """
    Estimate communication cost (in KB) for one client sending weights to server.
    Assumes float32 (4 bytes per parameter).
    """
    total_params = sum(p.numel() for p in model.parameters())
    kb = (total_params * 4) / 1024
    return round(kb, 3)


def evaluate_model(model: nn.Module, dataloader, device="cpu"):
    """
    Evaluate model accuracy and loss on a DataLoader.
    Returns (loss, accuracy).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item() * len(y_batch)
            preds = outputs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy
