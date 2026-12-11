"""Part 1 - Inverted dropout.

See docs/plan.md §4.10.
"""
import numpy as np
from transformer.layers.module import Module


class Dropout(Module):
    """Inverted dropout; identity in eval mode."""

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply a random mask (training) or pass through (eval)."""
        if self.training == False:
            return x
        self.mask = np.random.rand(*x.shape) > self.p
        return x * self.mask / (1-self.p)
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Apply the cached mask to the incoming gradient."""
        return dout * self.mask / (1-self.p)
