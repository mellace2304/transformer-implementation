"""Part 7 - Character-level tokenizer.

See docs/plan.md §4.1.
"""
import numpy as np


class CharTokenizer:
    """Maps characters <-> integer ids, with PAD/BOS/EOS special tokens."""

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self) -> None:
        raise NotImplementedError

    def fit(self, text: str) -> "CharTokenizer":
        """Build the vocabulary from the unique characters in `text`."""
        raise NotImplementedError

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """String -> list of ids."""
        raise NotImplementedError

    def decode(self, ids: list[int] | np.ndarray, skip_special: bool = True) -> str:
        """List of ids -> string."""
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        """Number of tokens including specials."""
        raise NotImplementedError

    @property
    def pad_id(self) -> int:
        raise NotImplementedError

    @property
    def bos_id(self) -> int:
        raise NotImplementedError

    @property
    def eos_id(self) -> int:
        raise NotImplementedError
