"""Part 5 - Single encoder and decoder layers (sublayers + residual + LayerNorm).

See docs/plan.md §4.9 (residual / norm placement) and §4.11 (EncoderLayer, DecoderLayer).
"""
import numpy as np
from transformer.layers import Module, LayerNorm, Dropout, MultiHeadAttention, PositionwiseFeedForward


class EncoderLayer(Module):
    """Self-attention sublayer then feed-forward sublayer, each wrapped in residual + norm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1, pre_norm: bool = False) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: np.ndarray, src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_src, d_model) -> (B, T_src, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(B, T_src, d_model) -> (B, T_src, d_model)."""
        raise NotImplementedError


class DecoderLayer(Module):
    """Masked self-attention, cross-attention over encoder output, then feed-forward."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 dropout: float = 0.1, pre_norm: bool = False) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, y: np.ndarray, memory: np.ndarray,
                tgt_mask: np.ndarray | None = None,
                src_mask: np.ndarray | None = None) -> np.ndarray:
        """y (B, T_tgt, d_model), memory (B, T_src, d_model) -> (B, T_tgt, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(B, T_tgt, d_model) -> (dy, dmemory)."""
        raise NotImplementedError
