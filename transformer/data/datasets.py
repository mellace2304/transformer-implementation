"""Part 7 - Datasets and batching for the two tasks.

Raw text (e.g. Tiny Shakespeare input.txt) lives in the top-level data/ folder.
See docs/plan.md §4.1 (batching / teacher forcing) and §7 (tasks).
"""
import numpy as np
from transformer.data.tokenizer import CharTokenizer


class ReversalDataset:
    """Synthetic sanity-check task: target is the source string reversed."""

    def __init__(self, tokenizer: CharTokenizer, num_samples: int, min_len: int,
                 max_len: int, alphabet: str = "abcdefghij", seed: int = 0) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        """Return (src_ids, tgt_ids) for one example."""
        raise NotImplementedError


class ShakespeareDataset:
    """Main task: encoder reads a chunk of text, decoder predicts the following chunk."""

    def __init__(self, path: str, tokenizer: CharTokenizer, src_len: int = 64,
                 tgt_len: int = 64, split: str = "train", val_frac: float = 0.1) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        """Return (src_ids, tgt_ids) for one example."""
        raise NotImplementedError


def make_batches(dataset, batch_size: int, pad_id: int, bos_id: int, eos_id: int,
                 shuffle: bool = True):
    """Yield (src, tgt_in, tgt_out) padded int arrays; tgt_in = BOS + tgt, tgt_out = tgt + EOS."""
    raise NotImplementedError
