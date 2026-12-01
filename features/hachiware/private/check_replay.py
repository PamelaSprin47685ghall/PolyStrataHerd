#!/usr/bin/env python3
"""Check one completed fixed-fixture Hachi attempt; does not launch Sage."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import re

PROMPT = "9163f015ce3dbbe42aaf3c7da1a0380bff179baeb36f480532b65102c0b93895"
FORCED = "65d65429df12e25abc12305c266617ca72cb9dd0db290bfe74cb4346ca100e04"
VOCAB, SAMPLES = 248320, 33
CAPTURE = re.compile(r"HACHI_CAPTURE pos=(\d+) rows=(\d+) layer_mask=3ff anchor=39 "
                     r"n_rot=(\d+) theta=(\S+) eps=(\S+) sections=(\d+) event=completed")
EXPERTS = re.compile(r"strata-poly: cache set (\d+) experts fnv ([0-9a-f]{16})")


def records(stdout, stderr, experts, returncode, require_rope=False):
    if returncode != 0 or not 1 <= experts <= 10240:
        raise ValueError("run failed or invalid expected expert count")
    expected_out = [f"HACHI_CAPTURE_INPUT fixture=exposed-staged prompt_rows=58 forced_rows=32 "
                    f"prompt_sha256={PROMPT} forced_sha256={FORCED} experts={experts}",
                    "HACHI_CAPTURE_DONE pos=90 captures=34 samples=33 bytes=32778240"]
    seen_out = [r for r in stdout.splitlines() if r.startswith("HACHI_")]
    if require_rope:
        if len(seen_out) != 3 or not re.fullmatch(
            r"HACHI_ROPE_CHECK pos=89 layers=10 checked_pairs=20 informative_pairs=([1-9]|1[0-9]|20)",
            seen_out[1]
        ):
            raise ValueError("missing or non-informative committed-row RoPE receipt")
        seen_out.pop(1)
    if seen_out != expected_out:
        raise ValueError("missing, extra or mismatched fixed input/done receipt")
    captures, fingerprints = [], []
    for line in stderr.splitlines():
        if line.startswith("HACHI_"):
            m = CAPTURE.fullmatch(line)
            if not m:
                raise ValueError("invalid capture receipt")
            pos, rows, rot, theta, eps, sections = m.groups()
            n, t, e, s = int(rot), float(theta), float(eps), int(sections)
            if n < 0 or n > 256 or n % 2 or not (0 < t <= 1 and math.isfinite(e) and e > 0) or s < 0:
                raise ValueError("invalid native RoPE settings")
            captures.append(((int(pos), int(rows)), (n,t,e,s)))
        elif line.startswith("strata-poly: cache set"):
            m = EXPERTS.fullmatch(line)
            if not m or int(m[1]) != experts:
                raise ValueError("wrong runtime expert placement")
            fingerprints.append(m[2])
    expected_ranges = [(0,57)] + [(p,1) for p in range(57,90)]
    if [row[0] for row in captures] != expected_ranges or len({row[1] for row in captures}) != 1:
        raise ValueError("wrong capture ranges or changed native RoPE settings")
    if len(fingerprints) != 1:
        raise ValueError("exactly one actual expert fingerprint required")
    return fingerprints[0]


def raw_rows(path):
    itemsize = array.array("f").itemsize
    expected_bytes = VOCAB*SAMPLES*4
    if itemsize != 4 or path.stat().st_size != expected_bytes:
        raise ValueError("wrong binary32 file extent")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for _ in range(SAMPLES):
            row = f.read(VOCAB*4)
            if len(row) != VOCAB*4:
                raise ValueError("short logits row")
            values = array.array("f")
            values.frombytes(row)
            if any(not math.isfinite(x) for x in values):
                raise ValueError("nonfinite logits row")
            digest.update(row)
        if f.read(1):
            raise ValueError("trailing logits bytes")
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stdout", type=Path, required=True)
    p.add_argument("--stderr", type=Path, required=True)
    p.add_argument("--logits", type=Path, required=True)
    p.add_argument("--expected-experts", type=int, required=True)
    p.add_argument("--exit-code", type=int, required=True)
    p.add_argument("--require-rope-check", action="store_true")
    p.add_argument("--matched-control-logits", type=Path)
    p.add_argument("--matched-control-fingerprint")
    a = p.parse_args()
    try:
        fnv = records(a.stdout.read_text(), a.stderr.read_text(), a.expected_experts, a.exit_code, a.require_rope_check)
        digest = raw_rows(a.logits)
        if bool(a.matched_control_logits) != bool(a.matched_control_fingerprint):
            raise ValueError("supply both matched-control logits and fingerprint or neither")
        matched = None
        if a.matched_control_logits:
            if a.matched_control_fingerprint != fnv:
                raise ValueError("mismatched control placement")
            matched = digest == raw_rows(a.matched_control_logits)
        print(json.dumps({"expert_fnv64": fnv, "logits_sha256": digest, "captures": 34, "rows": SAMPLES,
                          "matched_control_bytes": matched, "checked_committed_text_rope": a.require_rope_check,
                          "active_bank": False, "formal_pass": False}))
        return 1 if matched is False else 0
    except (OSError, ValueError, OverflowError) as e:
        p.exit(2, f"Hachi capture witness: {e}\n")


if __name__ == "__main__":
    raise SystemExit(main())
