"""Part 2 - Token embeddings and positional encodings.

See docs/plan.md §4.2 (TokenEmbedding) and §4.3 (PositionalEncoding).
"""
import numpy as np
from transformer.layers.module import Module


class TokenEmbedding(Module):
    """Lookup table (V, d_model); output scaled by sqrt(d_model)."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        """(B, T) int ids -> (B, T, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> None:
        """Scatter-add dout into the rows of dW that were looked up (no input grad)."""
        raise NotImplementedError


class PositionalEncoding(Module):
    """Fixed sinusoidal encodings added to the embeddings (no parameters)."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, T, d_model) with position signal added."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Gradient passes straight through the addition."""
        raise NotImplementedError
