"""Batched version of the fixed-projection GDN cycle map, for Qwen head groups."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroupAffine:
    linear: np.ndarray   # [value_head, key, key]
    bias: np.ndarray     # [value_head, key, value]

    def after(self, before):
        return GroupAffine(self.linear @ before.linear,
                           self.linear @ before.bias + self.bias)


def identity(heads, dim, values):
    return GroupAffine(np.broadcast_to(np.eye(dim), (heads, dim, dim)).copy(),
                       np.zeros((heads, dim, values)))


def page(keys, values, decay, beta):
    keys, values, decay, beta = [np.asarray(x, dtype=np.float64) for x in (keys, values, decay, beta)]
    if (keys.ndim != 3 or values.ndim != 3 or not all(keys.shape) or not all(values.shape)
            or len(keys) != len(values) or decay.shape != values.shape[:2] or beta.shape != decay.shape
            or not all(np.isfinite(x).all() for x in (keys, values, decay, beta))
            or any(np.any((x < 0) | (x > 1)) for x in (decay, beta))):
        raise ValueError("invalid native GDN group projections/gates")
    if np.any(np.einsum("thi,thi->th", keys, keys) > 1 + 1e-6):
        raise ValueError("GDN grouped keys must be normalized")
    # Qwen native recurrence maps value heads to key heads by modulo,
    # not contiguous groups. Preserve native state orientation [K,V].
    heads = values.shape[1]
    mapping = np.arange(heads) % keys.shape[1]
    probe = identity(heads, keys.shape[2], values.shape[2])
    a, b = probe.linear, probe.bias
    for raw_k, v, g, s in zip(keys, values, decay, beta, strict=True):
        k = raw_k[mapping]
        scale = g[:, None, None]
        ket = s[:, None, None] * k[:, :, None]
        a = scale * (a - ket * (k[:, None, :] @ a))
        b = scale * (b - ket * (k[:, None, :] @ b)) + ket * v[:, None, :]
    return GroupAffine(a, b)


def average_rotations(pages):
    pages = tuple(pages)
    if not pages or pages[0].bias.ndim != 3:
        raise ValueError("expected grouped affine pages")
    unit = identity(*pages[0].bias.shape)
    prefixes = [unit]
    for transform in pages:
        if transform.linear.shape != unit.linear.shape or transform.bias.shape != unit.bias.shape:
            raise ValueError("group page dimensions differ")
        prefixes.append(transform.after(prefixes[-1]))
    a, b = np.zeros_like(unit.linear), np.zeros_like(unit.bias)
    suffix = unit
    for i in range(len(pages)-1, -1, -1):
        suffix = suffix.after(pages[i])
        rotation = prefixes[i].after(suffix)
        a += rotation.linear
        b += rotation.bias
    return GroupAffine(a/len(pages), b/len(pages))


def solve(pages):
    return solve_affine(average_rotations(pages))


def solve_affine(cycle):
    lhs = np.eye(cycle.linear.shape[-1]) - cycle.linear
    singular = np.linalg.svd(lhs, compute_uv=False)
    if np.any(singular[:, -1] <= 1e-12 * np.maximum(1, singular[:, 0])):
        raise ValueError("ill-conditioned GDN head in cyclic solve")
    state = np.linalg.solve(lhs, cycle.bias)
    residual = np.max(np.abs(lhs @ state - cycle.bias))
    if not np.isfinite(state).all() or residual > 1e-10*max(1.0, np.max(np.abs(cycle.bias))):
        raise ValueError("GDN grouped equilibrium residual too large")
    return state
