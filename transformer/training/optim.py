"""Part 7 - Optimizers, learning-rate schedule, and gradient clipping.

See docs/plan.md §4.14.
"""
import numpy as np


class SGD:
    """Plain gradient descent (what nn_lab Model.fit does), for comparison."""

    def __init__(self, params: list[np.ndarray], grads: list[np.ndarray],
                 lr: float = 0.01) -> None:
        raise NotImplementedError

    def step(self) -> None:
        """Update every parameter in place."""
        raise NotImplementedError


class Adam:
    """Adam with bias correction."""

    def __init__(self, params: list[np.ndarray], grads: list[np.ndarray],
                 lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.98),
                 eps: float = 1e-9) -> None:
        raise NotImplementedError

    def step(self) -> None:
        """Update every parameter in place using first/second moment estimates."""
        raise NotImplementedError


class NoamSchedule:
    """lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)."""

    def __init__(self, optimizer: Adam, d_model: int, warmup_steps: int = 4000,
                 factor: float = 1.0) -> None:
        raise NotImplementedError

    def step(self) -> float:
        """Advance one step, set optimizer.lr, and return the new learning rate."""
        raise NotImplementedError


def clip_grad_norm(grads: list[np.ndarray], max_norm: float) -> float:
    """Scale grads in place so their global L2 norm <= max_norm; return the original norm."""
    raise NotImplementedError
