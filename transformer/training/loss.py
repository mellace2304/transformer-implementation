"""Part 6 - Training objective (needed for the full-model gradient check).

See docs/plan.md §4.13.
"""
import numpy as np
from transformer.functional import log_softmax

class CrossEntropyLoss:
    """Softmax cross-entropy over the vocabulary, ignoring PAD targets."""

    def __init__(self, pad_id: int = 0, label_smoothing: float = 0.0) -> None:
        self.pad_id = pad_id

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        """logits (B, T, V), targets (B, T) ids -> mean loss over non-PAD positions."""
        logp = log_softmax(logits)                                   # (B, T, V)
        valid = (targets != self.pad_id)     #         -> (B, T) True/False, False at PAD
        n_valid = np.sum(valid)
        loss = -np.sum(np.take_along_axis(logp,targets[..., None],axis=-1)[...,0]
                * valid) / n_valid
        self.p = np.exp(logp)
        self.targets = targets
        self.valid = valid
        self.n_valid = n_valid
        return loss
    
    def backward(self) -> np.ndarray:
        """Return dL/dlogits (B, T, V) using the cached softmax probabilities."""
        dlogits = self.p.copy()
        idx = self.targets[..., None]
        p_true = np.take_along_axis(dlogits,idx, axis = -1)
        np.put_along_axis(dlogits,idx, p_true-1, axis=-1)
        dlogits /= self.n_valid
        dlogits *= self.valid[..., None]
        return dlogits