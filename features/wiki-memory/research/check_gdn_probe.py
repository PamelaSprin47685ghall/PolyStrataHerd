"""Check the affine GDN update using one native Qwen4 head's captured state."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from equilibrium import average_rotations, page, solve
import gdn_groups


def verify(path, state_out=None, state_expected=None, group_state_out=None):
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("unexpectedly large GDN capture")
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError("incomplete GDN header")
    rows, dim, kh, vh = struct.unpack_from("<4i", raw)
    if not 4 <= rows <= 64 or not 1 <= dim <= 256 or not 1 <= kh <= vh <= 128:
        raise ValueError("unexpected GDN geometry")
    width, sq = (2 * kh + vh) * dim, dim**2
    raw_count = (len(raw) - 16) // 4 - rows * (width + 2 * vh)
    if (len(raw) - 16) % 4 or raw_count % (2 * sq):
        raise ValueError("invalid native GDN record size")
    saved_heads = raw_count // (2 * sq)
    if saved_heads not in (1, vh):
        raise ValueError("expected first head or complete layer state")
    nstate = saved_heads * sq
    data = np.frombuffer(raw, dtype="<f4", offset=16)
    initial = data[:nstate].reshape(saved_heads, dim, dim).swapaxes(-1,-2).astype(np.float64)
    ending = data[nstate:2*nstate].reshape(saved_heads, dim, dim).swapaxes(-1,-2).astype(np.float64)
    projected = data[2*nstate:2*nstate+rows*width].reshape(rows, width)
    gates = data[2*nstate+rows*width:].reshape(2, rows, vh)
    k = projected[:, kh*dim:(kh+1)*dim]
    v = projected[:, 2*kh*dim:(2*kh+1)*dim]
    decay, beta = gates[:, :, 0]
    if state_expected is not None:
        expected = np.fromfile(state_expected, dtype="<f4")
        if expected.size != nstate:
            raise ValueError("unexpected expected GDN state shape")
        np.testing.assert_array_equal(initial.swapaxes(-1,-2).ravel(), expected)
    group_keys = projected[:, kh*dim:2*kh*dim].reshape(rows, kh, dim)
    group_values = projected[:, 2*kh*dim:].reshape(rows, vh, dim)
    if saved_heads == 1:
        compiled = page(k, v, decay, beta)
        predicted = (compiled.linear @ initial[0] + compiled.bias)[None]
    else:
        grouped = gdn_groups.page(group_keys, group_values, *gates)
        predicted = grouped.linear @ initial + grouped.bias
    np.testing.assert_allclose(predicted, ending, rtol=3e-4, atol=3e-5)
    cuts = np.array_split(np.arange(rows), 3)
    pages = [page(k[i], v[i], decay[i], beta[i]) for i in cuts]
    cycle = average_rotations(pages)
    equilibrium = solve(pages)
    np.testing.assert_allclose(cycle.linear @ equilibrium + cycle.bias, equilibrium, rtol=1e-10, atol=1e-10)
    if state_out is not None:
        with state_out.open("xb") as file:
            file.write(equilibrium.T.astype("<f4").tobytes())
    if group_state_out is not None:
        grouped = [gdn_groups.page(group_keys[i], group_values[i], gates[0,i], gates[1,i]) for i in cuts]
        solved = gdn_groups.solve(grouped)
        with group_state_out.open("xb") as file:
            file.write(solved.swapaxes(-1,-2).astype("<f4").tobytes())
    return dict(rows=rows, key_dim=dim, heads_checked=saved_heads, native_max_abs=float(np.max(np.abs(predicted - ending))),
                average_map_max_abs=float(np.max(np.abs(cycle.linear @ equilibrium + cycle.bias - equilibrium))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--state-out", type=Path, help="emit one fixed-projection equilibrium as a probe vector")
    parser.add_argument("--state-expected", type=Path, help="check the native before-state against a probe vector")
    parser.add_argument("--group-state-out", type=Path, help="emit equilibrium for all value heads")
    args = parser.parse_args()
    print(json.dumps(verify(args.receipt, args.state_out, args.state_expected, args.group_state_out), indent=2))
