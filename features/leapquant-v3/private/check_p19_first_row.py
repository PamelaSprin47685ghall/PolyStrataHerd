#!/usr/bin/env python3
"""Offline byte audit for the isolated Leap p19→p20 hardware receipt."""
import argparse
import json
from pathlib import Path

import fixed_input_host_driver as host
import replay_receipt as io

PAST, MATRIX = host.PAST_BYTES, host.MATRIX_BYTES
PAIR, ROW = PAST + MATRIX, 4 * host.READOUT_WIDTH
N, START = 57, 19
PACK = 737024 * 4
RETAINED = 3 * PAIR + 2 * N * ROW
CANDIDATE = 2 * PAIR + ROW
FROZEN_PIN = "fbcd877805e3a13d76069a639e7d75cec9da68996ab3ebe1b7a0deecc5252199"
RETAINED_PIN = "628cc49a3d1e2144446d8fdb58b7b2e3e1a1839845e3a9a124847bd18ba25bf8"
DONE = (b"LEAP_P19_FIRST_ROW_DONE pci=0000:07:00.0 range=19:20 untouched_original=verified "
        b"observable=post-rms-silu-gate-pre-wo poison=verified imported=readback-exact "
        b"state=disjoint events=3 values=1101824\n")


def pinned(path, size, digest):
    raw = io.whole(path, size)
    if len(raw) != size or io.sha(raw) != digest:
        raise ValueError(f"wrong exact artifact or pin: {path}")
    return raw


def verify(frozen_path, retained_path, receipt, candidate_pin):
    if (io.whole(receipt / "native.stdout", 1024) != DONE or
            io.whole(receipt / "native.stderr", 1024) or
            io.whole(receipt / "native.exit", 16) != b"0\n"):
        raise ValueError("incomplete or rejected private run")
    frozen = pinned(frozen_path, PACK, FROZEN_PIN)
    retained = pinned(retained_path, RETAINED, RETAINED_PIN)
    candidate = pinned(receipt / "candidate.bin", CANDIDATE, candidate_pin)
    host.validate_bytes(candidate, CANDIDATE, "p19 candidate")
    at = PAIR + N * ROW
    whole_row = PAIR + START * ROW
    split_row = len(retained) - (N - START) * ROW
    proj = frozen[:N * 8192 * 4]
    if candidate[:PAIR] != retained[at:at+PAIR]:
        raise ValueError("candidate import does not equal the retained p19 pair")
    if candidate[PAIR:PAIR+PAST] != host.past_plane(proj, START+1):
        raise ValueError("candidate p20 B.past is not causal")
    if not candidate[-ROW:] == retained[whole_row:whole_row+ROW] == retained[split_row:split_row+ROW]:
        raise ValueError("candidate row 19 differs from retained whole/split control")
    return {"range": [START, START+1], "import_exact": True, "past_p20_causal": True,
            "row19_exact": True, "row19_sha256": io.sha(candidate[-ROW:]),
            "matrix_p20_independent_reference": False, "original_unchanged_reported_by_driver": True,
            "candidate_sha256": candidate_pin, "scope": "isolated_exact_full_precision"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen", "retained", "receipt"):
        p.add_argument(arg, type=Path)
    p.add_argument("candidate_sha256")
    a = p.parse_args()
    try:
        print(json.dumps(verify(a.frozen, a.retained, a.receipt, a.candidate_sha256), sort_keys=True))
    except (OSError, ValueError) as exc:
        p.exit(2, f"Leap first-row receipt rejected: {exc}\n")
