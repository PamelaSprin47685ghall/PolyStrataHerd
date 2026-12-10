"""Text-only Qwen4 QSA geometry for fixed projected rows.

This is an oracle for row movement, not an assertion that projections from a
stale contextual encode equal a newly encoded prompt. No native archive bytes
are written by this module.
"""
from dataclasses import dataclass

import numpy as np


def rotate(keys, positions, *, n_rot, theta_scale):
    """Split-half RoPE used by Qwen4; scalar text positions or deltas per row."""
    keys = np.asarray(keys, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.int64)
    if (keys.ndim != 2 or positions.ndim != 1 or len(positions) != len(keys)
            or not 0 <= n_rot <= keys.shape[1] or n_rot % 2
            or not np.isfinite(theta_scale) or not 0 < theta_scale <= 1
            or not np.isfinite(keys).all()):
        raise ValueError("invalid text RoPE geometry")
    half = n_rot // 2
    angles = positions[:, None] * theta_scale ** np.arange(half)
    c, s = np.cos(angles), np.sin(angles)
    out = keys.copy()
    out[:, :half] = keys[:, :half] * c - keys[:, half:n_rot] * s
    out[:, half:n_rot] = keys[:, :half] * s + keys[:, half:n_rot] * c
    return out


@dataclass(frozen=True)
class IndexRows:
    pooled: np.ndarray
    raw_tail: np.ndarray


def index_rows(raw_keys, norm, *, ratio, eps, n_rot, theta_scale, start=0):
    """Mean -> RMSNorm -> RoPE at the first row of each complete QSA block."""
    raw_keys = np.asarray(raw_keys, dtype=np.float64)
    norm = np.asarray(norm, dtype=np.float64)
    if (type(ratio) is not int or ratio < 1 or type(start) is not int or start < 0 or start % ratio
            or raw_keys.ndim != 2 or not raw_keys.shape[1] or norm.shape != raw_keys.shape[1:]
            or not np.isfinite(eps) or eps <= 0 or not np.isfinite(raw_keys).all() or not np.isfinite(norm).all()):
        raise ValueError("invalid indexer rows or unaligned block start")
    n, width = raw_keys.shape
    blocks = n // ratio
    complete = blocks * ratio
    means = raw_keys[:complete].reshape(blocks, ratio, width).mean(axis=1)
    normalized = means * norm / np.sqrt(np.mean(means**2, axis=1, keepdims=True) + eps)
    return IndexRows(rotate(normalized, start + ratio * np.arange(blocks),
                            n_rot=n_rot, theta_scale=theta_scale), raw_keys[complete:].copy())


@dataclass(frozen=True)
class Edit:
    before: range
    replacement: range
    old_suffix: range
    new_suffix: range


def edit_rows(n, first, end, size):
    """Model create/replace/delete as an ordered interval splice."""
    if any(type(x) is not int for x in (n, first, end, size)) or not 0 <= first <= end <= n or size < 0:
        raise ValueError("invalid page splice")
    return Edit(range(first), range(first, first + size), range(end, n),
                range(first + size, first + size + n - end))


def relocate_complete_pool(pool, old_position, new_position, *, ratio, n_rot, theta_scale):
    """Transport complete blocks only when boundaries still align.

    An unaligned edit requires repooling new groups from all source raw keys,
    not moving pooled vectors or padding from zero. The native save format
    retains only the pending raw tail, so an arbitrary archive is insufficient.
    """
    if (type(ratio) is not int or ratio < 1 or type(old_position) is not int
            or type(new_position) is not int or min(old_position, new_position) < 0
            or old_position % ratio or new_position % ratio):
        raise ValueError("QSA pool relocation needs aligned complete blocks")
    return rotate(pool, np.full(len(pool), new_position - old_position, dtype=np.int64),
                  n_rot=n_rot, theta_scale=theta_scale)
