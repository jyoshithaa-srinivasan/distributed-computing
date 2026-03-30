"""
model.py - Neural network model for breast cancer classification
"""

import torch
import torch.nn as nn


class BreastCancerNet(nn.Module):
    """
    Simple feedforward neural network for binary breast cancer classification.
    Input: 30 features (Breast Cancer Wisconsin Diagnostic)
    Output: 2 classes (malignant=0, benign=1)
    """

    def __init__(self, input_dim: int = 30, hidden_dim: int = 64, output_dim: int = 2):
        super(BreastCancerNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def get_model_parameters(model: nn.Module):
    """Extract model parameters as a list of numpy arrays."""
    return [param.data.numpy() for param in model.parameters()]


def set_model_parameters(model: nn.Module, parameters):
    """Set model parameters from a list of numpy arrays."""
    import numpy as np
    params_dict = zip(model.parameters(), parameters)
    for param, new_param in params_dict:
        param.data = torch.Tensor(np.copy(new_param))
