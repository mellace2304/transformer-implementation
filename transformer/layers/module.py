"""Part 1 - Base class: the interface every layer implements.

You write forward() and backward() in each layer. Everything else here
(params, grads, zero_grad, train, eval) is already done and works automatically.

HOW TO USE IT in a new layer:
    1. Call super().__init__() first in __init__.
    2. For each trainable array, e.g. self.W, also make a gradient array named
       with a "d" in front, e.g. self.dW = np.zeros_like(self.W).
    3. List the parameter names:  self.param_names = ["W", "b"]
    4. Child layers stored as attributes (self.fc1 = Linear(...)) or in lists
       (self.layers = [EncoderLayer(...), ...]) are found automatically.

See docs/plan.md §3.
"""
import numpy as np


class Module:
    """Common interface: forward caches, backward returns dx and stores grads."""

    def __init__(self) -> None:
        self.training: bool = True
        self.param_names: list[str] = []   # names of this layer's OWN trainable arrays

    # ---- you implement these two in every layer ----
    def forward(self, *args, **kwargs):
        """Compute the output and cache what backward needs."""
        raise NotImplementedError

    def backward(self, dout: np.ndarray):
        """Given dL/d(output), store parameter grads and return dL/d(input)."""
        raise NotImplementedError

    # ---- already implemented: bookkeeping ----
    def children(self) -> list[tuple[str, "Module"]]:
        """(name, module) for every child layer stored on this layer."""
        found = []
        for name, value in vars(self).items():
            if isinstance(value, Module):
                found.append((name, value))
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        found.append((f"{name}[{i}]", item))
        return found

    def named_params(self, prefix: str = "") -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(name, param, grad) for this layer and all children, e.g. ("ffn.fc1.W", W, dW)."""
        out = [(prefix + n, getattr(self, n), getattr(self, "d" + n)) for n in self.param_names]
        for child_name, child in self.children():
            out += child.named_params(prefix + child_name + ".")
        return out

    def params(self) -> list[np.ndarray]:
        """All trainable parameter arrays (including those of child modules)."""
        return [p for _, p, _ in self.named_params()]

    def grads(self) -> list[np.ndarray]:
        """Gradient arrays, in the same order as params()."""
        return [g for _, _, g in self.named_params()]

    def zero_grad(self) -> None:
        """Reset all stored gradients to zero (in place, so the optimizer still sees them)."""
        for g in self.grads():
            g.fill(0.0)

    def train(self) -> None:
        """Switch this module (and children) to training mode."""
        self.training = True
        for _, child in self.children():
            child.train()

    def eval(self) -> None:
        """Switch this module (and children) to evaluation mode (turns dropout off)."""
        self.training = False
        for _, child in self.children():
            child.eval()
