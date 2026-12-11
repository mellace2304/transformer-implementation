"""Part 7 - Datasets and batching for the two tasks.

(Written by Claude: plumbing, not the focus of the project.)
Raw text (e.g. Tiny Shakespeare input.txt) lives in the top-level data/ folder.
See docs/plan.md §4.1 (batching / teacher forcing) and §7 (tasks).

Teacher forcing, for the target "cba":
    tgt_in  = [BOS, c, b, a]     what the decoder is fed
    tgt_out = [c,   b, a, EOS]   what it should predict at each position
"""
import numpy as np
from transformer.data.tokenizer import CharTokenizer


class ReversalDataset:
    """Synthetic sanity-check task: target is the source string reversed."""

    def __init__(self, tokenizer: CharTokenizer, num_samples: int, min_len: int,
                 max_len: int, alphabet: str = "abcdefghij", seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        tokenizer.fit(alphabet)
        self.tok = tokenizer
        self.strings = ["".join(rng.choice(list(alphabet), rng.integers(min_len, max_len + 1)))
                        for _ in range(num_samples)]

    def __len__(self) -> int:
        return len(self.strings)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        """Return (src_ids, tgt_ids) for one example."""
        s = self.strings[idx]
        return self.tok.encode(s), self.tok.encode(s[::-1])


class ShakespeareDataset:
    """Main task: encoder reads a chunk of text, decoder predicts the following chunk."""

    def __init__(self, path: str, tokenizer: CharTokenizer, src_len: int = 64,
                 tgt_len: int = 64, split: str = "train", val_frac: float = 0.1) -> None:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        tokenizer.fit(text)                      # fit on ALL text so train/val share one vocab
        cut = int(len(text) * (1 - val_frac))    # contiguous split: no overlapping windows leak
        self.text = text[:cut] if split == "train" else text[cut:]
        self.tok, self.src_len, self.tgt_len = tokenizer, src_len, tgt_len
        self.window = src_len + tgt_len

    def __len__(self) -> int:
        # non-overlapping windows (one epoch = one pass over the text)
        return max(0, (len(self.text) - self.window) // self.window)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        """Return (src_ids, tgt_ids) for one example."""
        s = idx * self.window
        chunk = self.text[s: s + self.window]
        return self.tok.encode(chunk[:self.src_len]), self.tok.encode(chunk[self.src_len:])


def make_batches(dataset, batch_size: int, pad_id: int, bos_id: int, eos_id: int,
                 shuffle: bool = True):
    """Yield (src, tgt_in, tgt_out) padded int arrays; tgt_in = BOS + tgt, tgt_out = tgt + EOS."""
    order = np.random.permutation(len(dataset)) if shuffle else np.arange(len(dataset))
    for start in range(0, len(order), batch_size):
        pairs = [dataset[int(i)] for i in order[start: start + batch_size]]
        srcs = [s for s, _ in pairs]
        tins = [[bos_id] + t for _, t in pairs]
        touts = [t + [eos_id] for _, t in pairs]
        yield _pad(srcs, pad_id), _pad(tins, pad_id), _pad(touts, pad_id)


def _pad(seqs: list[list[int]], pad_id: int) -> np.ndarray:
    """Right-pad a list of id lists to the longest one -> (B, T) int array."""
    out = np.full((len(seqs), max(len(s) for s in seqs)), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out
