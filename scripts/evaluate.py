"""Part 8 - Evaluation, sample generation, and figures for the paper/slides.

Usage (from the project root):  python -m scripts.evaluate
See docs/plan.md §7 and §8.
"""
import numpy as np
from transformer.data import CharTokenizer, ReversalDataset, ShakespeareDataset, make_batches
from transformer.model import Transformer


def sample(model: Transformer, tokenizer: CharTokenizer, prompt: str,
           max_new_tokens: int = 200) -> str:
    """Encode prompt, run greedy generation, decode to text."""
    raise NotImplementedError


def plot_attention(model: Transformer, tokenizer: CharTokenizer, text: str,
                   layer: int = 0, head: int = 0, out_path: str | None = None) -> None:
    """Heatmap of one head's attention weights (figure for the paper/slides)."""
    raise NotImplementedError


if __name__ == "__main__":
    np.random.seed(42)
    # 1. Load tokenizer + trained model
    # 2. Report test loss / perplexity / character accuracy
    # 3. Print generated samples
    # 4. Save attention heatmaps
    pass
