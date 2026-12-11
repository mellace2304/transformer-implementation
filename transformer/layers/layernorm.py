"""Part 1 - Layer normalization.

See docs/plan.md §4.8.
"""
import numpy as np
from transformer.layers.module import Module


class LayerNorm(Module):
    """Normalize over the last axis, then apply learned gamma/beta."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.d_model = d_model
        self.gamma = np.ones(d_model)
        self.dgamma = np.zeros(d_model)
        self.beta = np.zeros(d_model)
        self.dbeta = np.zeros(d_model)

        self.param_names = ["gamma","beta"]
        self.eps = eps

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(..., d_model) -> (..., d_model)."""
        mean = x.mean(keepdims=True)
        std = x.std(keepdims=True)
        self.x_hat = (x - mean) / (np.sqrt(std**2 + self.eps))
        self.scaler = 1 / (np.sqrt(std**2 + self.eps))
        return self.gamma * self.x_hat + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(..., d_model) -> (..., d_model); stores dgamma, dbeta."""
        
        raise NotImplementedError
