"""Text-only Qwen4 QSA geometry for fixed projected rows.

This is an oracle for row movement, not an assertion that projections from a
stale contextual encode equal a newly encoded prompt. No native archive bytes
are written by this module.
"""
from dataclasses import dataclass

import numpy as np


def _immutable(array):
    """Use immutable backing bytes, not a reversible ndarray write flag."""
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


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


@dataclass(frozen=True)
class ProjectedPage:
    """Immutable row projections, gathered under a declared encode condition.

    page_id is logical; these bytes, not a title, determine block reuse.
    """
    page_id: str
    projections: np.ndarray

    def __post_init__(self):
        raw = np.array(self.projections, dtype="<f8", order="C", copy=True)
        if raw.ndim != 2 or not raw.shape[0] or not raw.shape[1] or not np.isfinite(raw).all():
            raise ValueError("invalid projected page")
        raw = _immutable(raw)
        object.__setattr__(self, "projections", raw)
        import hashlib
        h = hashlib.sha256()
        h.update(str(raw.shape).encode("ascii"))
        h.update(raw.data)
        object.__setattr__(self, "digest", h.digest())


@dataclass(frozen=True)
class PooledBlock:
    source: tuple
    position: int
    vector: np.ndarray


class PageIndex:
    """Reference sparse-index maintenance on fixed projections, not model replay."""

    def __init__(self, pages, norm, *, ratio, eps, n_rot, theta_scale, previous=None):
        pages = tuple(pages)
        norm = np.array(norm, dtype=np.float64, copy=True)
        norm = _immutable(norm)
        if (len({p.page_id for p in pages}) != len(pages) or
                norm.ndim != 1 or not len(norm) or
                any(p.projections.shape[1:] != norm.shape for p in pages)):
            raise ValueError("page identities and projected index widths must agree")
        self.config = dict(ratio=ratio, eps=eps, n_rot=n_rot, theta_scale=theta_scale)
        index_rows(np.empty((0, len(norm))), norm, **self.config)
        self.pages, self.norm = pages, norm
        prior = {}
        if previous is not None:
            if previous.config != self.config or not np.array_equal(previous.norm, norm):
                raise ValueError("cannot reuse blocks across different index layouts")
            prior = {block.source: block for block in previous.blocks}
        blocks = []
        reused = repooled = 0
        # Metadata only for reusable blocks; assemble and normalize raw
        # arrays solely when block membership changed.
        pending = []
        for page in pages:
            for i in range(len(page.projections)):
                pending.append((page, i))
                if len(pending) != ratio:
                    continue
                pos = len(blocks) * ratio
                source = tuple((p.page_id, p.digest, row) for p, row in pending)
                old = prior.get(source)
                if old is not None:
                    vector = old.vector if old.position == pos else relocate_complete_pool(
                        old.vector[None], old.position, pos, ratio=ratio,
                        n_rot=n_rot, theta_scale=theta_scale,
                    )[0]
                    reused += 1
                else:
                    raw = np.stack([p.projections[row] for p, row in pending])
                    vector = index_rows(raw, norm, start=pos, **self.config).pooled[0]
                    repooled += 1
                if old is None or old.position != pos:
                    vector = _immutable(vector)
                blocks.append(PooledBlock(source, pos, vector))
                pending.clear()
        self.blocks = tuple(blocks)
        self.raw_tail = (np.stack([p.projections[row] for p, row in pending])
                         if pending else np.empty((0, len(norm))))
        self.raw_tail = _immutable(self.raw_tail)
        self.reused, self.repooled = reused, repooled

    def edit(self, position, delete, replacements):
        edit_rows(len(self.pages), position, position + delete, len(replacements))
        new = self.pages[:position] + tuple(replacements) + self.pages[position + delete:]
        return PageIndex(new, self.norm, previous=self, **self.config)

    def packed(self):
        return IndexRows(np.stack([b.vector for b in self.blocks]) if self.blocks
                         else np.empty((0, len(self.norm))), self.raw_tail)
