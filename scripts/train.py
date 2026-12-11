"""Part 7 - Training entry point.

Usage (from the project root):  python -m scripts.train
See docs/plan.md §7.
"""
import numpy as np
from transformer.data import CharTokenizer, ReversalDataset, ShakespeareDataset, make_batches
from transformer.model import Transformer
from transformer.training import CrossEntropyLoss, Adam, NoamSchedule, clip_grad_norm


def train_epoch(model: Transformer, batches, loss_fn: CrossEntropyLoss, optimizer: Adam,
                schedule: NoamSchedule, max_grad_norm: float = 1.0) -> float:
    """One pass over the batches; return mean training loss."""
    raise NotImplementedError


def evaluate(model: Transformer, batches, loss_fn: CrossEntropyLoss) -> dict[str, float]:
    """Return validation loss, perplexity, and character accuracy."""
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(52)
    # 0. Overfit a single batch first (milestone 10)
    # 1. Build tokenizer and dataset (reversal first, then Shakespeare from data/)
    # 2. Build Transformer, CrossEntropyLoss, Adam, NoamSchedule
    # 3. Loop over epochs: train_epoch, evaluate, log metrics
    # 4. Save model + loss history (for report figures)
    pass
