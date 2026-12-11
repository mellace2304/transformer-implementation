"""Part 1 - Stateless helper functions (extends nn_lab/NN_Helpers.py).

See docs/plan.md §4.4 (softmax), §4.6 (masks), §4.7 (FFN activation).
"""
import numpy as np


# activations / normalizers
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""
    # Stability: subtracting each row's max doesn't change the answer
    # (it cancels in the division) but stops exp() from overflowing to inf.
    x = x - np.max(x, axis=axis, keepdims=True)
    return np.exp(x) / np.sum(np.exp(x),axis=axis,keepdims=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax along `axis`."""
    # Stability (same trick as softmax): the max cancels out of z - log(sum(exp z)),
    # and after subtracting it every exp() is <= 1, so nothing overflows.
    x = x - np.max(x, axis=axis, keepdims=True)
    return x - np.log(np.sum(np.exp(x),axis=axis,keepdims=True))


def gelu(x: np.ndarray, deriv: bool = False) -> np.ndarray:
    """GELU activation (optional alternative to relu in the FFN)."""
    raise NotImplementedError


# masks
def make_padding_mask(tokens: np.ndarray, pad_id: int) -> np.ndarray:
    """(B, T) token ids -> (B, 1, 1, T) boolean mask, True where attention is allowed."""
    return (tokens != pad_id)[:, None, None, :]


def make_causal_mask(T: int) -> np.ndarray:
    """(1, 1, T, T) boolean lower-triangular mask: position i may attend to j <= i."""
    return np.tril(np.ones((T,T),dtype=bool))[None, None]