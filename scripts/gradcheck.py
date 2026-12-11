"""Run gradient checks one part at a time.

Usage (from the project root):  python -m scripts.gradcheck
See docs/plan.md §5 and §6.
"""
import numpy as np
from transformer.utils.gradcheck import check_module


def check_part1_foundations() -> None:
    """Linear, LayerNorm, Dropout(p=0), softmax."""
    from transformer.layers import Linear
    check_module(Linear(4, 5), (np.random.randn(6, 4),))                  # 2-D input
    check_module(Linear(4, 5), (np.random.randn(2, 3, 4),))               # 3-D input
    check_module(Linear(4, 5, bias=False), (np.random.randn(2, 3, 4),))   # no bias
    from transformer.layers import Dropout
    check_module(Dropout(p=0.0), (np.random.randn(2, 3, 4),))
    from transformer.layers import LayerNorm
    check_module(LayerNorm(4), (np.random.randn(2, 3, 4),))


def check_part2_embeddings() -> None:
    """TokenEmbedding, PositionalEncoding."""
    from transformer.layers import TokenEmbedding
    check_module(TokenEmbedding(10, 4), (np.random.randint(0, 10, (2, 3)),))
    check_module(TokenEmbedding(3, 4), (np.array([[2, 0, 2, 2]]),))   # repeated tokens
    from transformer.layers import PositionalEncoding
    check_module(PositionalEncoding(4), (np.random.randn(2, 3, 4),))


def check_part3_attention() -> None:
    """ScaledDotProductAttention (with/without mask), MultiHeadAttention (self + cross)."""
    raise NotImplementedError


def check_part4_feedforward() -> None:
    """PositionwiseFeedForward."""
    raise NotImplementedError


def check_part5_blocks() -> None:
    """EncoderLayer, DecoderLayer."""
    raise NotImplementedError


def check_part6_full_model() -> None:
    """Transformer + CrossEntropyLoss on a tiny config."""
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(0)
    # Uncomment each part as you finish it.
    check_part1_foundations()
    check_part2_embeddings()
    # check_part3_attention()
    # check_part4_feedforward()
    # check_part5_blocks()
    # check_part6_full_model()
    pass
