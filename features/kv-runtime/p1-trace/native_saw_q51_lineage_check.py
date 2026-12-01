"""Read-only numerical cross-check for an independently bound q51 sidecar."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import native_saw_q51_packed_oracle as packed
import native_saw_q51_source_oracle as source

N = 130784
# Diagnostic only, deliberately fixed before observing any native result.
# The independent reference uses FP64 sums and returns pre-F32 values.
DEVICE_REL = 2e-6
DEVICE_ABS = 2e-6


def check(raw):
    if len(raw) != N:
        raise ValueError("wrong q51 lineage framing")
    offset = 0

    def take(n):
        nonlocal offset
        out = raw[offset:offset+n]
        offset += n
        return out

    query = take(1024)
    k,v = take(53248),take(53248)
    planes = tuple(take(52*width) for width in packed.SLICES)
    deltas = source.compare(k,v,planes)
    host = packed.evaluate(query,planes)
    detail = {}
    for end in packed.PREFIXES:
        candidate = struct.unpack("<256f", take(1024))
        if not all(map(math.isfinite,candidate)):
            raise ValueError("nonfinite detached output")
        errors = [abs(a-b) for a,b in zip(candidate,host[end])]
        out_of_bound = [i for i,e in enumerate(errors)
                        if e>max(DEVICE_ABS,DEVICE_REL*abs(host[end][i]))]
        detail[end] = {"max_abs": max(errors), "outside": out_of_bound}
    assert offset == N
    return {"source_plane_mismatches": deltas, "outputs": detail,
            "matched": not deltas and not any(d["outside"] for d in detail.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sidecar", type=Path)
    p.add_argument("--independent-sha256", required=True)
    args = p.parse_args()
    try:
        if not re.fullmatch("[0-9a-f]{64}",args.independent_sha256):
            raise ValueError("invalid independent SHA")
        with args.sidecar.open("rb") as f:
            raw = f.read(N+1)
        if hashlib.sha256(raw).hexdigest() != args.independent_sha256:
            raise ValueError("not the independently pinned byte snapshot")
        report = check(raw)
        print(json.dumps(report, sort_keys=True, separators=(",",":")))
        if not report["matched"]:
            p.exit(1, "q51 mismatch: preserve raw data for causal/precision diagnosis\n")
    except (OSError,ValueError) as exc:
        p.exit(2,f"q51 sidecar rejected: {exc}\n")


if __name__ == "__main__":
    main()
