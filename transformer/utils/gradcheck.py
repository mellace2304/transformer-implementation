"""Part 1 - Finite-difference gradient checking for every Module.backward.

Already implemented; you don't need to write this file. Use it on each layer you finish:

    from transformer.utils.gradcheck import check_module
    check_module(Linear(4, 5), (np.random.randn(2, 3, 4),))

It prints one line per input / parameter. Errors below about 1e-6 mean your backward is right.

See docs/plan.md §5.
"""
import numpy as np
from typing import Callable
from transformer.layers.module import Module


def numerical_gradient(f: Callable[[], float], x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference estimate of df/dx, perturbing x in place one entry at a time."""
    grad = np.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + eps
        f_plus = f()
        x[idx] = old - eps
        f_minus = f()
        x[idx] = old                       # always restore
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| / max(|a| + |b|), or the plain difference when both gradients are ~0.

    Some gradients are truly zero (e.g. the bias of W_k in attention), and then the
    relative error would be noise divided by noise. In that case report |a - b| instead.
    """
    scale = np.max(np.abs(a) + np.abs(b))
    diff = np.max(np.abs(a - b))
    if scale < 1e-7:
        return float(diff)
    return float(diff / scale)


def check_module(module: Module, inputs: tuple[np.ndarray, ...], eps: float = 1e-5,
                 tol: float = 1e-6, seed: int = 0, verbose: bool = True) -> dict[str, float]:
    """Compare analytic vs numerical grads for inputs and params; return errors by name.

    - Float inputs are checked; int inputs (token ids) and bool inputs (masks) are skipped.
    - backward may return one array or a tuple (one entry per float input, None allowed).
    - Passing the SAME array twice (self-attention: x as query and key/value) is handled:
      its two analytic gradients are added together, as they should be.
    - Use dropout p=0 (or call module.eval()) first, or results will be random.
    """
    rng = np.random.default_rng(seed)
    inputs = tuple(inputs)

    out = module.forward(*inputs)
    G = rng.standard_normal(out.shape)     # random upstream gradient ("dout")

    def f() -> float:                      # scalar whose gradient wrt output is exactly G
        return float(np.sum(module.forward(*inputs) * G))

    # analytic gradients
    module.zero_grad()
    module.forward(*inputs)
    d_inputs = module.backward(G)
    if not isinstance(d_inputs, tuple):
        d_inputs = (d_inputs,)
    analytic_params = [(name, g.copy()) for name, _, g in module.named_params()]

    float_inputs = [i for i, x in enumerate(inputs)
                    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating)]

    errors: dict[str, float] = {}

    # inputs (group repeated arrays, e.g. self-attention)
    seen: dict[int, int] = {}
    analytic_by_array: dict[int, np.ndarray] = {}
    for k, i in enumerate(float_inputs):
        if k >= len(d_inputs) or d_inputs[k] is None:
            continue
        key = id(inputs[i])
        analytic_by_array[key] = analytic_by_array.get(key, 0) + d_inputs[k]
        seen.setdefault(key, i)
    for key, i in seen.items():
        num = numerical_gradient(f, inputs[i], eps)
        errors[f"input[{i}]"] = relative_error(analytic_by_array[key], num)

    # parameters
    for (name, param, _), (_, analytic) in zip(module.named_params(), analytic_params):
        num = numerical_gradient(f, param, eps)
        errors[name] = relative_error(analytic, num)

    if verbose:
        print(f"--- {type(module).__name__} ---")
        for name, err in errors.items():
            print(f"  {'OK  ' if err < tol else 'FAIL'}  {name:<30} rel. error {err:.1e}")
    return errors
