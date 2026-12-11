"""Part 2 - Token embeddings and positional encodings.

See docs/plan.md §4.2 (TokenEmbedding) and §4.3 (PositionalEncoding).
"""
import numpy as np
from transformer.layers.module import Module


class TokenEmbedding(Module):
    """Lookup table (V, d_model); output scaled by sqrt(d_model)."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.W = np.random.randn(vocab_size, d_model) * 0.02
        self.dW = np.zeros((vocab_size, d_model))
        self.V = vocab_size
        self.param_names = ["W"]
        self.d_model = d_model

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        """(B, T) int ids -> (B, T, d_model)."""
        self.tokens = tokens
        return self.W[tokens] * np.sqrt(self.d_model)

    def backward(self, dout: np.ndarray) -> None:
        """Scatter-add dout into the rows of dW that were looked up (no input grad)."""
        np.add.at(self.dW, self.tokens, dout * np.sqrt(self.d_model))



class PositionalEncoding(Module):
    """Fixed sinusoidal encodings added to the embeddings (no parameters)."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.PE_table = np.ndarray((max_len,d_model))
        
        pos = np.arange(max_len)[:, None]
        i2 = np.arange(0, d_model, 2)[None, :]
        angle = pos / 10000 ** (i2/d_model)

        self.PE_table[:, 0::2] = np.sin(angle)
        self.PE_table[:, 1::2] = np.cos(angle)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, T, d_model) with position signal added."""
        return x + self.PE_table[:x.shape[1]]
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Gradient passes straight through the addition."""
        return dout
