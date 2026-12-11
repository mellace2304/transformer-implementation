"""Part 6 - Encoder stack, decoder stack, and the full encoder-decoder Transformer.

See docs/plan.md §1 (data flow), §4.12 (stacks + output head), §4.15 (greedy decoding).
"""
import numpy as np
from transformer.layers import Module, Linear, LayerNorm, Dropout, TokenEmbedding, PositionalEncoding
from transformer.model.blocks import EncoderLayer, DecoderLayer


class Encoder(Module):
    """Embedding + positional encoding followed by N EncoderLayers."""

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int, max_len: int = 512, dropout: float = 0.1,
                 pre_norm: bool = False) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, src: np.ndarray, src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_src) ids -> memory (B, T_src, d_model)."""
        raise NotImplementedError

    def backward(self, dmemory: np.ndarray) -> None:
        """Backprop the summed memory gradient down to the embedding table."""
        raise NotImplementedError


class Decoder(Module):
    """Embedding + positional encoding followed by N DecoderLayers."""

    def __init__(self, vocab_size: int, d_model: int, num_heads: int, d_ff: int,
                 num_layers: int, max_len: int = 512, dropout: float = 0.1,
                 pre_norm: bool = False) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, tgt_in: np.ndarray, memory: np.ndarray,
                tgt_mask: np.ndarray | None = None,
                src_mask: np.ndarray | None = None) -> np.ndarray:
        """(B, T_tgt) ids + memory -> hidden states (B, T_tgt, d_model)."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Returns dmemory summed over every layer's cross-attention."""
        raise NotImplementedError


class Transformer(Module):
    """Full model: Encoder -> Decoder -> Linear to vocabulary logits."""

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 64,
                 num_heads: int = 4, d_ff: int = 256, num_layers: int = 2,
                 max_len: int = 512, dropout: float = 0.1, pad_id: int = 0,
                 pre_norm: bool = False, tie_weights: bool = False) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, src: np.ndarray, tgt_in: np.ndarray) -> np.ndarray:
        """(B, T_src), (B, T_tgt) ids -> logits (B, T_tgt, V); builds masks internally."""
        raise NotImplementedError

    def backward(self, dlogits: np.ndarray) -> None:
        """Backprop dL/dlogits through the decoder, then the encoder."""
        raise NotImplementedError

    def generate(self, src: np.ndarray, max_new_tokens: int, bos_id: int,
                 eos_id: int) -> np.ndarray:
        """Greedy autoregressive decoding: (B, T_src) -> (B, <= max_new_tokens) ids."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        """Persist parameters to disk."""
        raise NotImplementedError

    def load(self, path: str) -> None:
        """Load parameters from disk."""
        raise NotImplementedError
