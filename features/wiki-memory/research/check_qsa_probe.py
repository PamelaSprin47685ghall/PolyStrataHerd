"""Cross-check one native Qwen4 indexer trace against fixed-projection edits."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from qsa_edit import PageIndex, ProjectedPage, index_rows


HEADER = struct.Struct("<7i2f")


def read(path):
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("unexpectedly large QSA receipt")
    raw_parts, pools = [], []
    expected, origin, offset = 0, None, 0
    data = path.read_bytes()
    while offset < len(data):
        if len(data) - offset < HEADER.size:
            raise ValueError("incomplete QSA header")
        pos, n, width, ratio, n_rot, lo, hi, theta, eps = HEADER.unpack_from(data, offset)
        offset += HEADER.size
        if (pos != expected or not 1 <= n <= 256 or pos + n > 256 or not 1 <= width <= 256
                or ratio < 1 or lo != pos // ratio or hi != (pos + n) // ratio):
            raise ValueError("unexpected or noncontiguous QSA capture geometry")
        count = (n + 1 + hi - lo) * width
        if count * 4 > len(data) - offset:
            raise ValueError("incomplete QSA tensor body")
        tensor = np.frombuffer(data, dtype="<f4", count=count, offset=offset).reshape(-1, width)
        offset += count * 4
        geom = dict(ratio=ratio, eps=eps, n_rot=n_rot, theta_scale=theta)
        if origin is None:
            origin = (geom, tensor[n].copy())
        elif origin[0] != geom or not np.array_equal(origin[1], tensor[n]):
            raise ValueError("different QSA layers or parameters in one trace")
        raw_parts.append(tensor[:n])
        pools.append(tensor[n+1:])
        expected += n
    if not raw_parts or not any(len(p) for p in pools):
        raise ValueError("no complete QSA blocks found")
    return np.concatenate(raw_parts), np.concatenate(pools), *origin


def verify(path):
    raw, native, geom, weights = read(path)
    full = index_rows(raw, weights, **geom)
    np.testing.assert_allclose(full.pooled, native, atol=3e-5, rtol=3e-5)
    ratio = geom["ratio"]
    if len(raw) < 3 * ratio:
        raise ValueError("need three pages for edit verification")
    a = ProjectedPage("a", raw[:ratio])
    b = ProjectedPage("b", raw[ratio:2*ratio])
    c = ProjectedPage("c", raw[2*ratio:])
    base = PageIndex([a, b, c], weights, **geom)
    edits = {}
    for name, pos, count, new in (
            ("create", 1, 0, [ProjectedPage("new", a.projections)]),
            ("replace", 1, 1, [ProjectedPage("b", -b.projections)]),
            ("delete", 1, 1, []),
            ("unaligned", 0, 0, [ProjectedPage("insert", a.projections[:1])])):
        updated = base.edit(pos, count, new)
        oracle = index_rows(np.concatenate([page.projections for page in updated.pages]),
                            weights, **geom)
        np.testing.assert_allclose(updated.packed().pooled, oracle.pooled, atol=1e-12)
        np.testing.assert_array_equal(updated.raw_tail, oracle.raw_tail)
        edits[name] = dict(reused=updated.reused, repooled=updated.repooled)
    return dict(rows=len(raw), native_blocks=len(native),
                native_max_abs=float(np.max(np.abs(full.pooled - native))), edits=edits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    print(json.dumps(verify(parser.parse_args().receipt), indent=2))
