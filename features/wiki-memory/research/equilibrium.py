"""One-head GDN equilibrium oracle. No model hooks or KV mutations."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Affine:
    linear: np.ndarray  # acts on K, first axis of the K-by-V state
    bias: np.ndarray

    def after(self, before):
        return Affine(self.linear @ before.linear,
                      self.linear @ before.bias + self.bias)


def identity(d_key, d_value):
    return Affine(np.eye(d_key), np.zeros((d_key, d_value)))


def page(keys, values, decay, beta):
    """Compile one page for fixed post-convolution K,V and activated gates.

    Matches the orientation in upstream gdn_mma_test.cu. The native kernel
    stores each V column contiguously; this reference writes S as K by V.
    """
    keys, values, decay, beta = [np.asarray(x, dtype=np.float64)
                                for x in (keys, values, decay, beta)]
    if not all(np.isfinite(x).all() for x in (keys, values, decay, beta)):
        raise ValueError("nonfinite GDN inputs")
    if keys.ndim != 2 or values.ndim != 2 or len(keys) != len(values):
        raise ValueError("expected matching [time, key] and [time, value] matrices")
    if not keys.shape[1] or not values.shape[1] or not len(keys):
        raise ValueError("empty page or state axis")
    if decay.shape != (len(keys),) or beta.shape != decay.shape:
        raise ValueError("expected a decay and beta per token")
    if any((x < 0).any() or (x > 1).any() for x in (decay, beta)):
        raise ValueError("decay and beta must be in [0,1]")
    if (np.einsum("ti,ti->t", keys, keys) > 1 + 1e-6).any():
        raise ValueError("keys must be normalized")
    a = identity(keys.shape[1], values.shape[1])
    linear, bias = a.linear, a.bias
    for k, v, g, b in zip(keys, values, decay, beta, strict=True):
        linear = g * (linear - b * np.outer(k, k @ linear))
        bias = g * (bias - b * np.outer(k, k @ bias)) + b * np.outer(k, v)
    return Affine(linear, bias)


def average_rotations(pages):
    """Average *cycle maps*, not their individually solved fixed points.

    A rotation beginning at i executes i..end then 0..i-1. Prefix and suffix
    composition give all rotations in O(P) dense matrix compositions, not O(P²).
    """
    pages = tuple(pages)
    if not pages:
        raise ValueError("expected at least one page")
    d_key, d_value = pages[0].bias.shape
    unit = identity(d_key, d_value)
    prefixes = [unit]
    for transform in pages:
        if transform.linear.shape != unit.linear.shape or transform.bias.shape != unit.bias.shape:
            raise ValueError("page maps must have the same head dimensions")
        prefixes.append(transform.after(prefixes[-1]))
    suffix = unit
    linear, bias = np.zeros_like(unit.linear), np.zeros_like(unit.bias)
    for i in range(len(pages) - 1, -1, -1):
        suffix = suffix.after(pages[i])
        rotation = prefixes[i].after(suffix)
        linear += rotation.linear
        bias += rotation.bias
    return Affine(linear / len(pages), bias / len(pages))


def solve(pages):
    """Solve (I-mean A) S = mean B directly; fail on ambiguous/numerically weak maps."""
    transform = average_rotations(pages)
    lhs = np.eye(len(transform.linear)) - transform.linear
    singular = np.linalg.svd(lhs, compute_uv=False)
    if singular[-1] <= 1e-12 * max(1.0, singular[0]):
        raise ValueError("equilibrium is singular or ill-conditioned")
    state = np.linalg.solve(lhs, transform.bias)
    residual = np.linalg.norm(lhs @ state - transform.bias)
    if not np.isfinite(state).all() or residual > 1e-10 * max(1.0, np.linalg.norm(transform.bias)):
        raise ValueError("equilibrium residual too large")
    return state
