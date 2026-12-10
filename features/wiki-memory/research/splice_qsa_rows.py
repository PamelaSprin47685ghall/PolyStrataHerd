"""Q8 row splice independent of QSA block alignment.

Raw indexer rows travel with their original K/V rows. Pooled entries are
derived in target order and never copied from a deleted or shifted block.
This is the host-side serializer for the native packed Qwen4 row format;
it does not mutate an engine on its own.
"""
from dataclasses import dataclass

import numpy as np

from packed_qsa_rows import Q8Geometry, decode_q8, encode_q8
from qsa_edit import index_rows, rotate


@dataclass(frozen=True)
class Rows:
    start: int
    count: int
    packed: bytes
    raw_index: np.ndarray  # [QSA layer, raw row, index dimension]


@dataclass(frozen=True)
class Splice:
    packed: bytes
    raw_index: np.ndarray
    raw_tail: np.ndarray


def _planes(slab, g):
    if (type(slab.start) is not int or slab.start < 0 or
            type(slab.count) is not int or slab.count < 0 or
            len(slab.packed) != slab.count * g.row_bytes):
        raise ValueError("invalid native row slab")
    n = slab.count
    p = memoryview(slab.packed)
    offset = 0

    def take(dtype, width):
        nonlocal offset
        a = np.frombuffer(p, dtype, n * width, offset).reshape(n, width)
        offset += a.nbytes
        return a

    for _ in range(g.attention_layers):
        yield (take("i1", g.kv_width), take("<f2", g.scale_width),
               take("i1", g.kv_width), take("<f2", g.scale_width))


def splice(slabs, g: Q8Geometry, norms, eps):
    """Assemble a complete target sequence starting at logical position zero.

    Slabs may start/end at any token of their original sequence. Keep V
    byte-for-byte, rotate K by the relative displacement, and rebuild the
    QSA index from raw projections including across new splice boundaries.
    """
    slabs = tuple(slabs)
    norms = np.asarray(norms, dtype=np.float64)
    if norms.shape != (g.qsa_layers, g.index_dim):
        raise ValueError("invalid QSA norms")
    planes, raw = [], []
    for slab in slabs:
        planes.append(tuple(_planes(slab, g)))
        arr = np.asarray(slab.raw_index, dtype=np.float32)
        if arr.shape != (g.qsa_layers, slab.count, g.index_dim) or not np.isfinite(arr).all():
            raise ValueError("invalid or missing QSA raw rows")
        raw.append(arr)
    joined = (np.concatenate(raw, axis=1) if raw else
              np.empty((g.qsa_layers, 0, g.index_dim), dtype=np.float32))
    count = joined.shape[1]
    result = []
    for layer in range(g.attention_layers):
        k, ks, v, vs = [], [], [], []
        dst = 0
        for slab, fields in zip(slabs, planes, strict=True):
            c, s, vc, sv = fields[layer]
            if slab.count and dst != slab.start:
                keys = decode_q8(c, s).reshape(-1, g.head_dim)
                shifted = rotate(keys, np.full(len(keys), dst - slab.start, dtype=np.int64),
                                 n_rot=g.rotary_dims, theta_scale=g.theta_scale)
                c, s = encode_q8(shifted.reshape(slab.count, g.scale_width, 32))
            k.append(c.tobytes()); ks.append(s.tobytes())
            v.append(vc.tobytes()); vs.append(sv.tobytes())
            dst += slab.count
        result.extend((*k, *ks, *v, *vs))

    tails = []
    for layer in range(g.qsa_layers):
        rows = index_rows(joined[layer], norms[layer], ratio=g.ratio, eps=eps,
                          n_rot=g.rotary_dims, theta_scale=g.theta_scale)
        index = np.zeros((count, g.index_dim), dtype="<f4")
        index[g.ratio - 1::g.ratio] = rows.pooled
        result.append(index.tobytes())
        tails.append(rows.raw_tail)
    packed = b"".join(result)
    if len(packed) != count * g.row_bytes:
        raise AssertionError("native row serializer length mismatch")
    return Splice(packed, joined, np.asarray(tails, dtype="<f4"))
