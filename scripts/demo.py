"""Part 8 - Demos and experiments for the paper and presentation.

(Written by Claude: plumbing, not the focus of the project.)

Train first (weights go to results/):
    py -3.13 -m scripts.train reversal
    py -3.13 -m scripts.train shakespeare

Then, from the project root:
    py -3.13 -m scripts.demo reverse [words...]    reverse strings with the trained model
    py -3.13 -m scripts.demo accuracy              exact match on unseen strings, by length
    py -3.13 -m scripts.demo attention [word]      attention heatmaps   -> figures/
    py -3.13 -m scripts.demo curves                loss curves          -> figures/
    py -3.13 -m scripts.demo pe                    positional-encoding heatmap -> figures/
    py -3.13 -m scripts.demo shakespeare ["prompt"]  write Shakespeare-ish text
    py -3.13 -m scripts.demo ablations             retrain small variants (~5-10 min) -> figures/
"""
import json
import os
import sys

import numpy as np
from transformer.data import CharTokenizer, ReversalDataset, make_batches
from transformer.layers import PositionalEncoding
from transformer.model import Transformer
from transformer.training import CrossEntropyLoss, Adam, SGD, NoamSchedule
from scripts.train import load, train_epoch, evaluate
from scripts.evaluate import reverse_strings, exact_match, sample, plot_attention

FIG = "figures"
ALPHABET = "abcdefghij"            # the reversal task only knows these letters


def reversal_model() -> tuple[Transformer, CharTokenizer]:
    """Rebuild the reversal model with the settings train.py used, and load its weights."""
    tok = CharTokenizer().fit(ALPHABET)
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=64, num_heads=4, d_ff=256,
                        num_layers=2, pad_id=tok.pad_id)
    return load(model, "results/reversal_weights.npz"), tok


def shakespeare_model() -> tuple[Transformer, CharTokenizer]:
    tok = CharTokenizer().fit(open("data/input.txt", encoding="utf-8").read())
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=64, num_heads=4, d_ff=256,
                        num_layers=2, pad_id=tok.pad_id)
    return load(model, "results/shakespeare_weights.npz"), tok


# ---------------------------------------------------------------- reversal demos
def demo_reverse(words: list[str]) -> None:
    model, tok = reversal_model()
    words = words or ["abcdefg", "jihgf", "deadbeef", "cabbage", "aaabbbccc", "bad", "hijjihabcdef"]
    bad = [w for w in words if set(w) - set(ALPHABET)]
    if bad:
        sys.exit(f"only letters a-j are allowed (the model never saw others): {bad}")
    for w, got in zip(words, reverse_strings(model, tok, words)):
        print(f"{w:>16} -> {got:<16} {'OK' if got == w[::-1] else 'WRONG (want ' + w[::-1] + ')'}")


def demo_accuracy() -> None:
    """Exact match by string length; lengths 5-12 were seen in training, the rest weren't."""
    model, tok = reversal_model()
    print("length  exact match   (trained on lengths 5-12)")
    for n in range(2, 17):
        data = ReversalDataset(CharTokenizer(), num_samples=100, min_len=n, max_len=n, seed=100 + n)
        print(f"{n:6d}  {exact_match(model, data):10.0%}{'' if 5 <= n <= 12 else '   <- unseen length'}")


def demo_attention(word: str = "abcdefg") -> None:
    model, tok = reversal_model()
    os.makedirs(FIG, exist_ok=True)
    for which in ["enc0.self", "dec0.self", "dec0.cross", "dec1.cross"]:
        plot_attention(model, tok, word, word[::-1], which, f"{FIG}/attn_reversal_{which}.png")
    print("Rows = decoder positions (the char it just read), columns = source chars.\n"
          "Look for: dec0.cross finding the SAME letter in the source, and dec1.cross\n"
          "looking one step LEFT of it, which is the next letter to write.")


# ---------------------------------------------------------------- figures
def demo_curves() -> None:
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    for name in ["overfit", "reversal", "shakespeare"]:
        path = f"results/{name}_history.json"
        if not os.path.exists(path):
            print(f"skip {name}: run  py -3.13 -m scripts.train {name}  first")
            continue
        h = json.load(open(path))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        if name == "overfit":
            ax.plot(h["step"], h["loss"]); ax.set_xlabel("step"); ax.set_yscale("log")
        else:
            ax.plot(h["epoch"], h["train_loss"], label="train")
            ax.plot(h["epoch"], h["val_loss"], label="validation")
            ax.set_xlabel("epoch"); ax.legend()
        ax.set_ylabel("cross-entropy loss"); ax.set_title(name)
        fig.tight_layout(); fig.savefig(f"{FIG}/curve_{name}.png", dpi=150); plt.close(fig)
        print(f"saved {FIG}/curve_{name}.png")


def demo_pe() -> None:
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    pe = PositionalEncoding(64, max_len=100).PE_table
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(pe, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xlabel("dimension"); ax.set_ylabel("position"); ax.set_title("Sinusoidal positional encoding")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(f"{FIG}/pe.png", dpi=150); plt.close(fig)
    print(f"saved {FIG}/pe.png")


# ---------------------------------------------------------------- Shakespeare
def demo_shakespeare(prompt: str | None = None) -> None:
    if not os.path.exists("results/shakespeare_weights.npz"):
        sys.exit("train it first:  py -3.13 -m scripts.train shakespeare")
    model, tok = shakespeare_model()
    prompt = prompt or "ROMEO:\nBut soft, what light through yonder window breaks?\n"
    for temp in [0.5, 0.8, 1.0]:
        print(f"===== temperature {temp} =====")
        print(sample(model, tok, prompt, max_new_tokens=300, temperature=temp))
        print()


# ---------------------------------------------------------------- ablations
def run_variant(epochs: int = 6, num_heads: int = 4, num_layers: int = 2, use_pe: bool = True,
                optimizer: str = "adam", seed: int = 0) -> dict:
    """Train a fresh reversal model with one setting changed; return its results."""
    np.random.seed(seed)
    tok = CharTokenizer()
    train = ReversalDataset(tok, num_samples=4000, min_len=5, max_len=12, seed=0)
    val = ReversalDataset(tok, num_samples=300, min_len=5, max_len=12, seed=1)
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=64, num_heads=num_heads,
                        d_ff=256, num_layers=num_layers, dropout=0.1, pad_id=tok.pad_id)
    if not use_pe:                           # "no PE": the position signal becomes all zeros
        model.encoder.posembed.PE_table[...] = 0
        model.decoder.posembed.PE_table[...] = 0
    loss_fn = CrossEntropyLoss(tok.pad_id)
    if optimizer == "adam":
        opt = Adam(model.params(), model.grads())
        schedule = NoamSchedule(opt, d_model=64, warmup_steps=400)
    else:
        opt, schedule = SGD(model.params(), model.grads(), lr=0.1), None
    curve = []
    for _ in range(epochs):
        train_epoch(model, make_batches(train, 32, 0, 1, 2), loss_fn, opt, schedule)
        curve.append(evaluate(model, make_batches(val, 100, 0, 1, 2, False), loss_fn)["loss"])
    return {"val_loss": curve, "exact_match": exact_match(model, val)}


def demo_ablations() -> None:
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    variants = {
        "baseline (4 heads, 2 layers, PE, Adam)": {},
        "no positional encoding": {"use_pe": False},
        "1 head": {"num_heads": 1},
        "1 layer": {"num_layers": 1},
        "SGD instead of Adam": {"optimizer": "sgd"},
    }
    results = {}
    for name, kw in variants.items():
        print(f"training: {name} ...", flush=True)
        results[name] = run_variant(**kw)
        r = results[name]
        print(f"   final val loss {r['val_loss'][-1]:.3f}   exact match {r['exact_match']:.0%}")
    json.dump(results, open("results/ablations.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, r in results.items():
        ax.plot(range(1, len(r["val_loss"]) + 1), r["val_loss"], marker="o", label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss"); ax.set_yscale("log")
    ax.set_title("Reversal task ablations"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/ablations.png", dpi=150); plt.close(fig)
    print(f"saved results/ablations.json and {FIG}/ablations.png")


if __name__ == "__main__":
    np.random.seed(0)
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("reverse", [])
    commands = {
        "reverse": lambda: demo_reverse(args),
        "accuracy": demo_accuracy,
        "attention": lambda: demo_attention(*args[:1]),
        "curves": demo_curves,
        "pe": demo_pe,
        "shakespeare": lambda: demo_shakespeare(*args[:1]),
        "ablations": demo_ablations,
    }
    if cmd not in commands:
        sys.exit(__doc__)
    commands[cmd]()
