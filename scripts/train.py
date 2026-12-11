"""Part 7 - Training entry point.

(Written by Claude: plumbing, not the focus of the project.)

Usage (from the project root):
    py -3.13 -m scripts.train overfit       # milestone: loss on ONE batch should go to ~0
    py -3.13 -m scripts.train reversal      # sanity task: learn to reverse strings
    py -3.13 -m scripts.train shakespeare   # main task (needs data/input.txt)
Results (loss history + weights) are saved in results/.
See docs/plan.md §7.
"""
import json
import os
import sys
import time

import numpy as np
from transformer.data import CharTokenizer, ReversalDataset, ShakespeareDataset, make_batches
from transformer.model import Transformer
from transformer.training import CrossEntropyLoss, Adam, NoamSchedule, clip_grad_norm


def train_step(model: Transformer, batch, loss_fn: CrossEntropyLoss, optimizer: Adam,
               schedule: NoamSchedule | None = None, max_grad_norm: float = 1.0) -> float:
    """One update: forward -> loss -> backward -> clip -> step. Returns the loss."""
    src, tgt_in, tgt_out = batch
    model.zero_grad()                                   # grads use +=, so clear them first
    loss = loss_fn.forward(model.forward(src, tgt_in), tgt_out)
    model.backward(loss_fn.backward())
    clip_grad_norm(model.grads(), max_grad_norm)        # guard against one huge update
    if schedule is not None:
        schedule.step()                                 # sets optimizer.lr for this step
    optimizer.step()
    return loss


def train_epoch(model: Transformer, batches, loss_fn: CrossEntropyLoss, optimizer: Adam,
                schedule: NoamSchedule | None = None, max_grad_norm: float = 1.0) -> float:
    """One pass over the batches; return mean training loss."""
    model.train()
    losses = [train_step(model, b, loss_fn, optimizer, schedule, max_grad_norm) for b in batches]
    return float(np.mean(losses))


def evaluate(model: Transformer, batches, loss_fn: CrossEntropyLoss) -> dict[str, float]:
    """Return validation loss, perplexity, and character accuracy (teacher-forced)."""
    model.eval()                                        # dropout off
    total_loss, total_tokens, correct = 0.0, 0, 0
    for src, tgt_in, tgt_out in batches:
        logits = model.forward(src, tgt_in)
        loss = loss_fn.forward(logits, tgt_out)
        valid = tgt_out != loss_fn.pad_id
        n = int(valid.sum())
        total_loss += loss * n
        total_tokens += n
        correct += int(((logits.argmax(-1) == tgt_out) & valid).sum())
    model.train()
    mean = total_loss / total_tokens
    return {"loss": mean, "perplexity": float(np.exp(mean)), "char_acc": correct / total_tokens}


def save(model: Transformer, history: dict, name: str) -> None:
    """Write weights (npz) and the loss history (json) to results/."""
    os.makedirs("results", exist_ok=True)
    np.savez(f"results/{name}_weights.npz", **{n: p for n, p, _ in model.named_params()})
    with open(f"results/{name}_history.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"saved results/{name}_weights.npz and results/{name}_history.json")


def load(model: Transformer, path: str) -> Transformer:
    """Copy weights saved by save() back into a model built with the same settings."""
    saved = np.load(path)
    for n, p, _ in model.named_params():
        p[...] = saved[n]
    return model


def run_overfit() -> None:
    """Milestone: memorise one small batch. If loss doesn't head to ~0, something is wired wrong."""
    tok = CharTokenizer()
    data = ReversalDataset(tok, num_samples=8, min_len=4, max_len=6)
    batch = next(make_batches(data, 8, tok.pad_id, tok.bos_id, tok.eos_id, shuffle=False))
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=32, num_heads=4, d_ff=64,
                        num_layers=2, dropout=0.0, pad_id=tok.pad_id)
    loss_fn, opt = CrossEntropyLoss(tok.pad_id), Adam(model.params(), model.grads(), lr=3e-3)
    history = {"step": [], "loss": []}
    for step in range(1, 301):
        loss = train_step(model, batch, loss_fn, opt)
        history["step"].append(step); history["loss"].append(loss)
        if step % 25 == 0 or step == 1:
            print(f"step {step:4d}  loss {loss:.4f}")
    save(model, history, "overfit")


def run_reversal(epochs: int = 20) -> None:
    """Sanity task: the only way to solve it is cross-attention to the right source position."""
    tok = CharTokenizer()
    train = ReversalDataset(tok, num_samples=4000, min_len=5, max_len=12, seed=0)
    val = ReversalDataset(tok, num_samples=400, min_len=5, max_len=12, seed=1)
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=64, num_heads=4, d_ff=256,
                        num_layers=2, dropout=0.1, pad_id=tok.pad_id)
    loss_fn = CrossEntropyLoss(tok.pad_id)
    opt = Adam(model.params(), model.grads())
    schedule = NoamSchedule(opt, d_model=64, warmup_steps=400)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_char_acc": []}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, make_batches(train, 32, tok.pad_id, tok.bos_id, tok.eos_id),
                         loss_fn, opt, schedule)
        ev = evaluate(model, make_batches(val, 64, tok.pad_id, tok.bos_id, tok.eos_id, False), loss_fn)
        for k, v in [("epoch", epoch), ("train_loss", tr), ("val_loss", ev["loss"]),
                     ("val_char_acc", ev["char_acc"])]:
            history[k].append(v)
        print(f"epoch {epoch:3d}  train {tr:.4f}  val {ev['loss']:.4f}  "
              f"char acc {ev['char_acc']:.3f}  lr {opt.lr:.2e}  ({time.time() - t0:.0f}s)")
    save(model, history, "reversal")


def run_shakespeare(epochs: int = 10, path: str = "data/input.txt") -> None:
    """Main task: read 64 characters, continue with the next 64."""
    if not os.path.exists(path):
        sys.exit(f"{path} not found: put Tiny Shakespeare's input.txt in data/ first.")
    tok = CharTokenizer()
    train = ShakespeareDataset(path, tok, split="train")
    val = ShakespeareDataset(path, tok, split="val")
    model = Transformer(tok.vocab_size, tok.vocab_size, d_model=64, num_heads=4, d_ff=256,
                        num_layers=2, dropout=0.1, pad_id=tok.pad_id)
    loss_fn = CrossEntropyLoss(tok.pad_id)
    opt = Adam(model.params(), model.grads())
    schedule = NoamSchedule(opt, d_model=64, warmup_steps=1000)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_perplexity": []}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, make_batches(train, 32, tok.pad_id, tok.bos_id, tok.eos_id),
                         loss_fn, opt, schedule)
        ev = evaluate(model, make_batches(val, 64, tok.pad_id, tok.bos_id, tok.eos_id, False), loss_fn)
        for k, v in [("epoch", epoch), ("train_loss", tr), ("val_loss", ev["loss"]),
                     ("val_perplexity", ev["perplexity"])]:
            history[k].append(v)
        print(f"epoch {epoch:3d}  train {tr:.4f}  val {ev['loss']:.4f}  "
              f"ppl {ev['perplexity']:.2f}  ({time.time() - t0:.0f}s)")
    save(model, history, "shakespeare")


if __name__ == "__main__":
    np.random.seed(52)
    task = sys.argv[1] if len(sys.argv) > 1 else "overfit"
    {"overfit": run_overfit, "reversal": run_reversal, "shakespeare": run_shakespeare}[task]()
