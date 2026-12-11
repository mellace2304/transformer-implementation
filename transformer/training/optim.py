"""Part 7 - Optimizers, learning-rate schedule, and gradient clipping.

(Written by Claude: plumbing, not the focus of the project.)
See docs/plan.md §4.14.

Every optimizer gets two lists made by the model, in the same order:
    params = model.params()   # the weight arrays
    grads  = model.grads()    # their gradient arrays (filled by backward)
Updates are done IN PLACE (p -= ...), so the model's own arrays change.
"""
import numpy as np


class SGD:
    """Plain gradient descent (what nn_lab Model.fit does), for comparison."""

    def __init__(self, params: list[np.ndarray], grads: list[np.ndarray],
                 lr: float = 0.01) -> None:
        self.params, self.grads, self.lr = params, grads, lr

    def step(self) -> None:
        """Update every parameter in place."""
        for p, g in zip(self.params, self.grads):
            p -= self.lr * g                      # theta <- theta - lr * dtheta


class Adam:
    """Adam with bias correction."""

    def __init__(self, params: list[np.ndarray], grads: list[np.ndarray],
                 lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.98),
                 eps: float = 1e-9) -> None:
        self.params, self.grads, self.lr = params, grads, lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]   # running mean of g    ("which way")
        self.v = [np.zeros_like(p) for p in params]   # running mean of g^2  ("how big")

    def step(self) -> None:
        """Update every parameter in place using first/second moment estimates."""
        self.t += 1
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g
            v[...] = self.b2 * v + (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1 ** self.t)        # m and v start at 0; undo that bias
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class NoamSchedule:
    """lr = factor * d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)."""

    def __init__(self, optimizer: Adam, d_model: int, warmup_steps: int = 4000,
                 factor: float = 1.0) -> None:
        self.opt, self.d_model, self.warmup, self.factor = optimizer, d_model, warmup_steps, factor
        self.step_num = 0

    def step(self) -> float:
        """Advance one step, set optimizer.lr, and return the new learning rate."""
        self.step_num += 1
        s = self.step_num
        lr = self.factor * self.d_model ** -0.5 * min(s ** -0.5, s * self.warmup ** -1.5)
        self.opt.lr = lr
        return lr


def clip_grad_norm(grads: list[np.ndarray], max_norm: float) -> float:
    """Scale grads in place so their global L2 norm <= max_norm; return the original norm."""
    norm = float(np.sqrt(sum(np.sum(g * g) for g in grads)))
    if norm > max_norm:
        for g in grads:
            g *= max_norm / (norm + 1e-6)
    return norm
