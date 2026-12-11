"""Part 4 - Position-wise feed-forward network.

See docs/plan.md §4.7.
"""
import numpy as np
from typing import Callable
from nn_lab.NN_Helpers import relu
from transformer.layers.module import Module
from transformer.layers.linear import Linear
from transformer.layers.dropout import Dropout


class PositionwiseFeedForward(Module):
    """Linear(d_model -> d_ff) -> activation -> Linear(d_ff -> d_model), applied per position."""

    def __init__(self, d_model: int, d_ff: int, activation: Callable = relu,
                 dropout: float = 0.0) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, T, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, T, d_model)."""
        raise NotImplementedError
