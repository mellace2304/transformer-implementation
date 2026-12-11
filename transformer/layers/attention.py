"""Part 3 - Scaled dot-product attention and multi-head attention.

See docs/plan.md §4.4 (ScaledDotProductAttention), §4.5 (MultiHeadAttention), §4.6 (masks).
"""
import numpy as np
from transformer.layers.module import Module
from transformer.layers.linear import Linear
from transformer.layers.dropout import Dropout
from transformer.functional import softmax


class ScaledDotProductAttention(Module):
    """softmax(Q K^T / sqrt(d_k) + mask) V, computed per head (no parameters)."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                mask: np.ndarray | None = None) -> np.ndarray:
        """Q (B,h,Tq,d_k), K/V (B,h,Tk,d_k), mask broadcastable to (B,h,Tq,Tk) -> (B,h,Tq,d_k)."""
        self.Q = Q
        self.K = K
        self.V = V
        
        self.d_k = Q.shape[-1]
        S = Q @ K.swapaxes(-1, -2) / np.sqrt(self.d_k)
        if mask is not None:
            S = np.where(mask, S, -1e9) 
        P = softmax(S)     

        self.P = P
        
        return P @ V 
    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(B,h,Tq,d_k) -> (dQ, dK, dV)."""
        dV = self.P.swapaxes(-1,-2) @ dout
        dP = dout @ self.V.swapaxes(-1,-2)
        dS = self.P * (dP - np.sum(dP * self.P, axis=-1, keepdims=True))
        dK = dS.swapaxes(-1,-2) @ self.Q / np.sqrt(self.d_k)
        dQ = dS @ self.K / np.sqrt(self.d_k)
        return dQ, dK, dV

class MultiHeadAttention(Module):
    """Project to Q/K/V, split into h heads, attend, merge heads, project out."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        raise NotImplementedError

    def split_heads(self, x: np.ndarray) -> np.ndarray:
        """(B, T, d_model) -> (B, h, T, d_k)."""
        raise NotImplementedError

    def merge_heads(self, x: np.ndarray) -> np.ndarray:
        """(B, h, T, d_k) -> (B, T, d_model)."""
        raise NotImplementedError

    def forward(self, x_q: np.ndarray, x_kv: np.ndarray,
                mask: np.ndarray | None = None) -> np.ndarray:
        """Self-attention when x_q is x_kv; cross-attention otherwise. -> (B, Tq, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(B, Tq, d_model) -> (dx_q, dx_kv); for self-attention the caller sums them."""
        raise NotImplementedError

    def attention_weights(self) -> np.ndarray:
        """Return the cached (B, h, Tq, Tk) attention map for visualization."""
        raise NotImplementedError
