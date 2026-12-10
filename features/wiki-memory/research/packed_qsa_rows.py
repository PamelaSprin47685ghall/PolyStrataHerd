"""Rebase packed native Qwen4 Q8 rows under text-only, block-aligned moves.

The native serializer stores checked planes (K codes, K scales, V codes,
V scales) for each attention layer, then pooled indexer planes. This
operates on one contiguous slab from save_rows, not a session file. It
does not repair causal effects or the separate native raw index/conv state.
"""
from dataclasses import dataclass

import numpy as np

from qsa_edit import relocate_complete_pool, rotate


@dataclass(frozen=True)
class Q8Geometry:
    attention_layers: int
    kv_heads: int
    head_dim: int
    qsa_layers: int
    index_dim: int
    rotary_dims: int
    ratio: int
    theta_scale: float

    def __post_init__(self):
        ints = (self.attention_layers, self.kv_heads, self.head_dim, self.qsa_layers,
                self.index_dim, self.rotary_dims, self.ratio)
        if (any(type(i) is not int or i <= 0 for i in ints) or self.head_dim % 32
                or self.qsa_layers > self.attention_layers or self.rotary_dims % 2
                or self.rotary_dims > min(self.head_dim, self.index_dim)
                or not np.isfinite(self.theta_scale) or not 0 < self.theta_scale <= 1):
            raise ValueError("invalid native Qwen4 Q8 geometry")

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim

    @property
    def scale_width(self):
        return self.kv_width // 32

    @property
    def row_bytes(self):
        return self.attention_layers * 2 * (self.kv_width + 2 * self.scale_width) + 4 * self.qsa_layers * self.index_dim


def decode_q8(codes, scales):
    return codes.reshape(*scales.shape, 32).astype(np.float64) * scales[..., None]


def encode_q8(values):
    scale = np.max(np.abs(values), axis=-1) / 127
    with np.errstate(over="ignore"):
        half = scale.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("rotated Q8 scale exceeds fp16 geometry")
    denom = np.where(half != 0, half.astype(np.float64), 1.0)
    q = np.clip(np.rint(values / denom[..., None]), -127, 127).astype(np.int8)
    q[half == 0] = 0
    return q, half


def relocate(slab, *, start, count, new_start, geometry):
    """Shift normalized K and pooled QSA positions; V remains byte-identical."""
    g = geometry
    if (any(type(i) is not int for i in (start, count, new_start))
            or min(start, count, new_start) < 0
            or any(i % g.ratio for i in (start, count, new_start))
            or len(slab) != count * g.row_bytes):
        raise ValueError("packed Q8 transport requires a complete aligned slab")
    if not count or start == new_start:
        return bytes(slab)
    view = memoryview(slab)
    offset = 0
    fields = []
    delta = new_start - start

    def field(dtype, size):
        nonlocal offset
        width = np.dtype(dtype).itemsize * size
        a = view[offset:offset+width]
        offset += width
        return a

    for _ in range(g.attention_layers):
        k, ks = field("i1", count*g.kv_width), field("<f2", count*g.scale_width)
        v, vs = field("i1", count*g.kv_width), field("<f2", count*g.scale_width)
        scale = np.frombuffer(ks, dtype="<f2").reshape(count, g.kv_heads, g.head_dim//32)
        values = decode_q8(np.frombuffer(k, dtype="i1"), scale).reshape(-1, g.head_dim)
        moved = rotate(values, np.full(len(values), delta, dtype=np.int64),
                       n_rot=g.rotary_dims, theta_scale=g.theta_scale)
        q, s = encode_q8(moved.reshape(count, g.kv_heads, -1, 32))
        fields.extend((q.tobytes(), s.tobytes(), v, vs))
    for _ in range(g.qsa_layers):
        original = field("<f4", count*g.index_dim)
        packed = np.frombuffer(original, dtype="<f4").reshape(count, g.index_dim)
        end = np.arange(count) % g.ratio == g.ratio-1
        if np.any(packed[~end]):
            raise ValueError("QSA packed plane has data outside block ends")
        moved = np.zeros_like(packed)
        moved[end] = relocate_complete_pool(packed[end], start, new_start,
            ratio=g.ratio, n_rot=g.rotary_dims, theta_scale=g.theta_scale)
        fields.append(moved.tobytes())
    assert offset == len(view)
    return b"".join(fields)
