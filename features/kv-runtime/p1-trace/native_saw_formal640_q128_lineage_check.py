#!/usr/bin/env python3
"""Independently contract all 160 Q heads against producer-addressed packed data."""
import argparse
import hashlib
import math
import pathlib
import struct

from native_saw_formal640_q128_check import check as check_gate, N, ATOL, RTOL
from native_saw_q51_packed_oracle import evaluate_heads, SLICES

D = 256
ROWS = 129
HEADER = 72
SIZE = HEADER + 10 * (4*N*4 + 2*ROWS*sum(SLICES))


def check(log, logits, side):
    if (len(side) != SIZE or side[:8] != b"SAW640L2"
        or struct.unpack_from("<8Q",side,8) != (2,128,129,640,10,16,D,1023)):
        raise ValueError("bad portable lineage extent/header")
    gate_only = bytearray(b"SAW640G1" + struct.pack("<8Q",1,128,129,640,10,16,D,1023))
    layers = []
    off = HEADER
    for _ in range(10):
        pre = struct.unpack_from(f"<{N}f",side,off)
        gate_only.extend(side[off:off+3*N*4])
        off += 3*N*4
        q = side[off:off+N*4]
        off += N*4
        groups = []
        for _ in range(2):
            planes = []
            for w in SLICES:
                planes.append(side[off:off+ROWS*w])
                off += ROWS*w
            groups.append(tuple(planes))
        layers.append((pre,q,groups))
    gate_error = check_gate(log,logits,gate_only)
    merge_error = 0.
    for i,(pre,q,groups) in enumerate(layers):
        queries = tuple(q[h*D*4:(h+1)*D*4] for h in range(16))
        refs = tuple(ref[ROWS] for g in range(2)
                     for ref in evaluate_heads(queries[g*8:(g+1)*8], groups[g], ROWS, (ROWS,)))
        for h,ref in enumerate(refs):
            lo, hi = h*D, (h+1)*D
            for chan,(x,y) in enumerate(zip(pre[lo:hi],ref,strict=True)):
                err = abs(x-y)
                merge_error = max(merge_error,err)
                if not math.isfinite(err) or err > max(ATOL,RTOL*abs(y)):
                    raise ValueError(f"same-packed mismatch layer={3+4*i} head={h} "
                                     f"channel={chan} actual={x!r} expected={y!r} abs={err!r}")
    return merge_error,gate_error


def main():
    p = argparse.ArgumentParser()
    for arg in ("log","logits","sidecar"):
        p.add_argument(arg,type=pathlib.Path)
    args = p.parse_args()
    logits,side = args.logits.read_bytes(),args.sidecar.read_bytes()
    merge,gate = check(args.log.read_text(),logits,side)
    print(f"SAW_FORMAL640_Q128_LINEAGE_PASS layers=10 heads=160 rows=129 "
          f"merge_max_abs={merge:.9g} gate_max_abs={gate:.9g} "
          f"logits_sha256={hashlib.sha256(logits).hexdigest()} side_sha256={hashlib.sha256(side).hexdigest()}")


if __name__ == "__main__":
    main()
