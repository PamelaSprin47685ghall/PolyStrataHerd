#!/usr/bin/env python3
"""Check one sealed private q128 candidate; not a packed attention/logits oracle."""
import argparse
import hashlib
import math
import pathlib
import struct

N = 16 * 256
VOCAB = 248320
# Same native sigmoid comparison limits as the existing q51 gate checker:
# gate is a local fp32 elementwise operation, not attention/logits parity.
ATOL, RTOL = 2e-6, 2e-6


def check(log, logits, side):
    lines = log.splitlines()
    records = [(i, x) for i, x in enumerate(lines) if x.startswith("SAW_FORMAL640_")]
    events = [x.split()[0] for _, x in records]
    expected = ["INPUT", "READY", "SPAN", "SPAN", "ROUTE"] + ["LAYER"] * 10 + ["DONE"]
    if events != ["SAW_FORMAL640_" + e for e in expected]:
        raise ValueError("incorrect candidate event sequence")
    msg = [x for _, x in records]
    if ("role=observer " not in msg[0] or "role=observer " not in msg[1]
        or " context=640 " not in msg[1] or " experts=9500 " not in msg[1]
        or msg[2] != "SAW_FORMAL640_SPAN role=observer first=0 accepted=128 logits=0"
        or msg[3] != "SAW_FORMAL640_SPAN role=observer first=128 accepted=129 logits=1"
        or msg[4] != "SAW_FORMAL640_ROUTE mask=1023 kind=all_candidate"
        or " pos=129 samples=1 bytes=993280 context=640 experts=9500 pristine=0" not in msg[-1]):
        raise ValueError("wrong singleton/capacity/coverage")
    for j, line in enumerate(msg[5:15]):
        if line != (f"SAW_FORMAL640_LAYER layer={3+4*j} first=128 end=129 "
                    "q=16 kv=2 batches=6 projected=candidate projection_retired=1"):
            raise ValueError("wrong per-layer projection receipt")
    if len(logits) != VOCAB*4 or not all(math.isfinite(x) for x, in struct.iter_unpack("<f", logits)):
        raise ValueError("bad logits extent or finite check")
    if (len(side) != 72+10*3*N*4 or side[:8] != b"SAW640G1"
        or struct.unpack_from("<8Q", side, 8) != (1,128,129,640,10,16,256,1023)):
        raise ValueError("bad portable sidecar extent/header")
    error = 0.
    for i in range(10):
        triples = [struct.unpack_from(f"<{N}f", side, 72+(3*i+j)*N*4) for j in range(3)]
        for x, gate, y in zip(*triples):
            if not all(map(math.isfinite, (x,gate,y))):
                raise ValueError("nonfinite gate lineage")
            exp = math.exp(-abs(gate))
            ref = x * (1 if gate >= 0 else exp) / (1 + exp)
            delta = abs(y-ref)
            error = max(error, delta)
            if delta > max(ATOL,RTOL*abs(ref)):
                raise ValueError(f"FP64 independent gate differs at layer {3+4*i}")
    return error


def main():
    p = argparse.ArgumentParser()
    for arg in ("log", "logits", "sidecar"):
        p.add_argument(arg, type=pathlib.Path)
    a = p.parse_args()
    logits, side = a.logits.read_bytes(), a.sidecar.read_bytes()
    delta = check(a.log.read_text(), logits, side)
    print(f"SAW_FORMAL640_Q128_GATE_PASS heads=160 projection_retired=10 max_abs={delta:.9g} "
          f"logits_sha256={hashlib.sha256(logits).hexdigest()} side_sha256={hashlib.sha256(side).hexdigest()}")


if __name__ == "__main__":
    main()
