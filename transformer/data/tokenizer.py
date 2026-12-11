"""Part 7 - Character-level tokenizer.

(Written by Claude: plumbing, not the focus of the project.)
See docs/plan.md §4.1.

ids 0, 1, 2 are always PAD, BOS, EOS; real characters start at 3.
PAD = 0 means an array made with np.zeros is already "all padding".
"""
import numpy as np


class CharTokenizer:
    """Maps characters <-> integer ids, with PAD/BOS/EOS special tokens."""

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self) -> None:
        self.itos: list[str] = [self.PAD, self.BOS, self.EOS]   # id -> token
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}  # token -> id

    def fit(self, text: str) -> "CharTokenizer":
        """Build the vocabulary from the unique characters in `text`."""
        for ch in sorted(set(text)):
            if ch not in self.stoi:
                self.stoi[ch] = len(self.itos)
                self.itos.append(ch)
        return self

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """String -> list of ids."""
        ids = [self.stoi[ch] for ch in text]
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: list[int] | np.ndarray, skip_special: bool = True) -> str:
        """List of ids -> string."""
        out = []
        for i in ids:
            i = int(i)
            if skip_special and i < 3:
                continue
            out.append(self.itos[i])
        return "".join(out)

    @property
    def vocab_size(self) -> int:
        """Number of tokens including specials."""
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2
