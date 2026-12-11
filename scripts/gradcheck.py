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
    from transformer.layers import ScaledDotProductAttention
    from transformer.functional import make_causal_mask, make_padding_mask
    r = lambda *s: np.random.randn(*s)
    check_module(ScaledDotProductAttention(), (r(2, 2, 3, 4), r(2, 2, 3, 4), r(2, 2, 3, 4)))
    check_module(ScaledDotProductAttention(), (r(2, 2, 4, 4), r(2, 2, 4, 4), r(2, 2, 4, 4), make_causal_mask(4)))
    pad = make_padding_mask(np.array([[1, 2, 3, 0, 0], [1, 2, 3, 4, 0]]), 0)
    check_module(ScaledDotProductAttention(), (r(2, 2, 3, 4), r(2, 2, 5, 4), r(2, 2, 5, 4), pad))  # cross-attn shapes
    from transformer.layers import MultiHeadAttention
    check_module(MultiHeadAttention(8, 2), (r(2, 3, 8), r(2, 5, 8), pad))            # cross-attention
    x = r(2, 4, 8)
    check_module(MultiHeadAttention(8, 2), (x, x, make_causal_mask(4)))              # self-attention


def check_part4_feedforward() -> None:
    """PositionwiseFeedForward."""
    from transformer.layers import PositionwiseFeedForward
    check_module(PositionwiseFeedForward(4, 16), (np.random.randn(2, 3, 4),))


def check_part5_blocks() -> None:
    """EncoderLayer, DecoderLayer."""
    from transformer.model import EncoderLayer, DecoderLayer
    from transformer.functional import make_causal_mask, make_padding_mask
    r = lambda *s: np.random.randn(*s)
    src_mask = make_padding_mask(np.array([[1, 2, 3], [1, 2, 0]]), 0)
    check_module(EncoderLayer(8, 2, 16, dropout=0.0), (r(2, 3, 8), src_mask))
    check_module(DecoderLayer(8, 2, 16, dropout=0.0),
                 (r(2, 4, 8), r(2, 3, 8), make_causal_mask(4), src_mask))


def check_part6_full_model() -> None:
    """Transformer + CrossEntropyLoss on a tiny config."""
    from transformer.model.transformer import Encoder
    from transformer.functional import make_padding_mask
    src = np.array([[1, 2, 3], [1, 2, 0]])
    check_module(Encoder(5, 8, 2, 16, num_layers=2, dropout=0.0), (src, make_padding_mask(src, 0)))
    from transformer.model.transformer import Decoder
    from transformer.functional import make_causal_mask
    tgt = np.array([[1, 4, 2, 3], [1, 3, 3, 0]])
    check_module(Decoder(5, 8, 2, 16, num_layers=2, dropout=0.0),
                 (tgt, np.random.randn(2, 3, 8), make_causal_mask(4), make_padding_mask(src, 0)))
    from transformer.model.transformer import Transformer
    check_module(Transformer(5, 5, d_model=8, num_heads=2, d_ff=16, num_layers=2, dropout=0.0),
                 (src, tgt))
    # End to end: Transformer + CrossEntropyLoss. Nudge every weight, compare to backward.
    from transformer.training.loss import CrossEntropyLoss
    model, loss_fn = Transformer(5, 5, d_model=8, num_heads=2, d_ff=16, num_layers=2, dropout=0.0), CrossEntropyLoss(0)
    tgt_out = np.array([[4, 2, 3, 2], [3, 3, 0, 0]])          # PAD at the end of row 2
    model.zero_grad()
    loss_fn.forward(model.forward(src, tgt), tgt_out)
    model.backward(loss_fn.backward())
    worst, h = 0.0, 1e-5
    print("--- Transformer + CrossEntropyLoss ---")
    for name, P, dP in model.named_params():
        num = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + h; up = loss_fn.forward(model.forward(src, tgt), tgt_out)
            P[i] = old - h; dn = loss_fn.forward(model.forward(src, tgt), tgt_out)
            P[i] = old
            num[i] = (up - dn) / (2 * h)
        scale = np.abs(num).max() + np.abs(dP).max()
        err = np.abs(num - dP).max() / scale if scale > 1e-7 else np.abs(num - dP).max()   # W_k.b: true grad is 0
        worst = max(worst, err)
        print(f"  {'OK  ' if err < 1e-5 else 'FAIL'}  {name:<30} rel. error {err:.1e}")
    print(f"  worst: {worst:.1e}")


if __name__ == "__main__":
    np.random.seed(0)
    # Uncomment each part as you finish it.
    check_part1_foundations()
    check_part2_embeddings()
    check_part3_attention()
    check_part4_feedforward()
    check_part5_blocks()
    check_part6_full_model()
    pass
