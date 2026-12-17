"""Compare all native QSA pooled planes with a raw-tape reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np

from packed_qsa_rows import Q8Geometry
from qsa_raw_tape import read_tape
from splice_qsa_rows import Rows, splice


def verify(raw_path, packed_path, count, layers, kv_heads=2, head_dim=256):
    with raw_path.open("rb") as f:
        raw, norms, (dim, ratio, rotary, theta, eps) = read_tape(f, count=count, layers=layers)
    original = packed_path.read_bytes()
    geometry = Q8Geometry(len(layers), kv_heads, head_dim, len(layers), dim, rotary, ratio, theta)
    out = splice([Rows(0, count, original, raw)], geometry, norms, eps)
    base = len(layers) * count * 2 * (geometry.kv_width + 2 * geometry.scale_width)
    if out.packed[:base] != original[:base]:
        raise ValueError("unmoved K/V bytes changed")
    native = np.frombuffer(original, dtype="<f4", offset=base).reshape(len(layers), count, dim)
    derived = np.frombuffer(out.packed, dtype="<f4", offset=base).reshape(*native.shape)
    if (not np.isfinite(native).all() or count < ratio
            or np.any(native[:, np.arange(count) % ratio != ratio - 1])):
        raise ValueError("invalid native pooled plane")
    np.testing.assert_allclose(derived, native, atol=3e-5, rtol=3e-5)
    return dict(rows=count, layers=list(layers), blocks_per_layer=count//ratio,
                absolute_max_error=np.max(np.abs(derived - native), axis=(1, 2)).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("packed", type=Path)
    cli.add_argument("--count", type=int, required=True)
    cli.add_argument("--layers", type=int, nargs="+", required=True)
    args = cli.parse_args()
    print(json.dumps(verify(args.raw, args.packed, args.count, args.layers), indent=2))
