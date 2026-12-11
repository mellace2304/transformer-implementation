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
        self.d_model = d_model
        self.h = num_heads
        self.d_ff = d_ff
        self.pre_norm = pre_norm
        self.attn = MultiHeadAttention(d_model,num_heads,dropout)
        self.ffn = PositionwiseFeedForward(d_model,d_ff,dropout=dropout)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)
                
    def forward(self, x: np.ndarray, src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_src, d_model) -> (B, T_src, d_model)."""
        x_1 = self.norm1.forward(x + self.drop1.forward(self.attn.forward(x,x,src_mask)))
        out = self.norm2.forward(x_1 + self.drop2.forward(self.ffn.forward(x_1)))
        return out
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """(B, T_src, d_model) -> (B, T_src, d_model)."""
        g_2 = self.norm2.backward(dout)
        dx_2 = g_2 + self.ffn.backward(self.drop2.backward(g_2))

        g_1 = self.norm1.backward(dx_2)
        dq, dkv = self.attn.backward(self.drop1.backward(g_1))
        dx  = g_1 + dq + dkv
        return dx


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
