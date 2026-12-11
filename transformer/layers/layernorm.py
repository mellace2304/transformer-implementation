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
        mean = x.mean(axis=-1,keepdims=True)
        std = x.std(axis=-1,keepdims=True)
        self.x_hat = (x - mean) / (np.sqrt(std**2 + self.eps))
        self.scaler = 1 / (np.sqrt(std**2 + self.eps))
        return self.gamma * self.x_hat + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(..., d_model) -> (..., d_model); stores dgamma, dbeta."""
        dout = dout.reshape(-1,self.d_model)
        x_hat = self.x_hat.reshape(-1,self.d_model)

        self.dbeta += dout.sum(0)
        self.dgamma += (x_hat * dout).sum(0)

        dx_hat = dout * self.gamma
        dx = self.scaler.reshape(-1, 1) * (dx_hat - np.mean(dx_hat,axis=-1,keepdims=True) - x_hat * np.mean(dx_hat * x_hat,axis=-1,keepdims=True)) # dx_hat
        
        return dx.reshape(self.x_hat.shape)