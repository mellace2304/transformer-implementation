"""Part 8 - Evaluation helpers: generation, sampling, exact-match accuracy, attention heatmaps.

(Written by Claude: plumbing, not the focus of the project.)
These are the building blocks; scripts/demo.py is what you actually run.
"""
import numpy as np
from transformer.data import CharTokenizer
from transformer.data.datasets import _pad
from transformer.functional import make_padding_mask, make_causal_mask, softmax
from transformer.model import Transformer


def strip_eos(ids, eos_id: int) -> list[int]:
    """Cut a generated id list at the first EOS."""
    ids = [int(i) for i in ids]
    return ids[:ids.index(eos_id)] if eos_id in ids else ids


def reverse_strings(model: Transformer, tok: CharTokenizer, words: list[str]) -> list[str]:
    """Run greedy generate() on a list of strings and decode the answers."""
    model.eval()
    out = model.generate(_pad([tok.encode(w) for w in words], tok.pad_id),
                         max_new_tokens=max(map(len, words)) + 3,
                         bos_id=tok.bos_id, eos_id=tok.eos_id)
    return [tok.decode(strip_eos(row, tok.eos_id)) for row in out]


def exact_match(model: Transformer, dataset, batch_size: int = 100) -> float:
    """Fraction of examples where generate() reproduces the whole target exactly."""
    model.eval()
    tok = dataset.tok
    right = 0
    for start in range(0, len(dataset), batch_size):
        pairs = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        out = model.generate(_pad([s for s, _ in pairs], tok.pad_id),
                             max_new_tokens=max(len(t) for _, t in pairs) + 3,
                             bos_id=tok.bos_id, eos_id=tok.eos_id)
        right += sum(strip_eos(row, tok.eos_id) == t for (_, t), row in zip(pairs, out))
    return right / len(dataset)


def sample(model: Transformer, tokenizer: CharTokenizer, prompt: str,
           max_new_tokens: int = 200, temperature: float = 0.8, src_len: int = 64) -> str:
    """Continue `prompt` for max_new_tokens characters.

    The model was trained as "read 64 chars -> write the next 64", so we write in chunks:
    the encoder reads the last 64 characters so far, the decoder writes up to 64 more, repeat.
    temperature < 1: safer/more repetitive, > 1: wilder. (Greedy = temperature -> 0.)
    """
    model.eval()
    text = prompt
    while len(text) - len(prompt) < max_new_tokens:
        src = np.array([tokenizer.encode(text[-src_len:])])
        src_mask = make_padding_mask(src, model.pad_id)
        memory = model.encoder.forward(src, src_mask)
        ys = np.array([[tokenizer.bos_id]])
        for _ in range(min(src_len, max_new_tokens - (len(text) - len(prompt)))):
            h = model.decoder.forward(ys, memory, make_causal_mask(ys.shape[1]), src_mask)
            logits = model.out.forward(h)[0, -1]
            logits[:3] = -1e9                                  # never pick PAD/BOS/EOS mid-text
            p = softmax(logits / temperature)
            nxt = np.random.choice(len(p), p=p)
            ys = np.concatenate([ys, [[nxt]]], axis=1)
        text += tokenizer.decode(ys[0])
    return text


def attention_maps(model: Transformer, tok: CharTokenizer, src_text: str, tgt_text: str):
    """Teacher-forced forward pass; returns the attention weights of every layer.

    Returns a dict: name -> array (heads, T_query, T_key), e.g. "dec0.cross".
    """
    model.eval()
    src = np.array([tok.encode(src_text)])
    tgt_in = np.array([tok.encode(tgt_text, add_bos=True)])
    model.forward(src, tgt_in)
    maps = {}
    for i, layer in enumerate(model.encoder.layers):
        maps[f"enc{i}.self"] = layer.attn.attn.P[0]
    for i, layer in enumerate(model.decoder.layers):
        maps[f"dec{i}.self"] = layer.attn1.attn.P[0]
        maps[f"dec{i}.cross"] = layer.attn2.attn.P[0]
    return maps


def plot_attention(model: Transformer, tokenizer: CharTokenizer, src_text: str, tgt_text: str,
                   which: str = "dec1.cross", out_path: str | None = None) -> None:
    """Heatmap of every head of one attention layer (figure for the paper/slides)."""
    import matplotlib.pyplot as plt
    P = attention_maps(model, tokenizer, src_text, tgt_text)[which]   # (heads, Tq, Tk)
    q_labels = ["<bos>"] + list(tgt_text)                             # decoder input positions
    k_labels = list(src_text) if which.endswith("cross") or which.startswith("enc") else q_labels
    if which.startswith("enc"):
        q_labels = list(src_text)
    heads = P.shape[0]
    fig, axes = plt.subplots(1, heads, figsize=(3.2 * heads, 3.4))
    for h, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(P[h], cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(k_labels)), k_labels)
        ax.set_yticks(range(len(q_labels)), q_labels)
        ax.set_title(f"{which}  head {h}")
        ax.set_xlabel("looked at (key)")
    np.atleast_1d(axes)[0].set_ylabel("looking (query)")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
        print(f"saved {out_path}")
    else:
        plt.show()
    plt.close(fig)
