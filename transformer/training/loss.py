"""Part 6 - Training objective (needed for the full-model gradient check).

See docs/plan.md §4.13.
"""
import numpy as np


class CrossEntropyLoss:
    """Softmax cross-entropy over the vocabulary, ignoring PAD targets."""

    def __init__(self, pad_id: int = 0, label_smoothing: float = 0.0) -> None:
        raise NotImplementedError

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        """logits (B, T, V), targets (B, T) ids -> mean loss over non-PAD positions."""
        raise NotImplementedError

    def backward(self) -> np.ndarray:
        """Return dL/dlogits (B, T, V) using the cached softmax probabilities."""
        raise NotImplementedError
