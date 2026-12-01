#!/usr/bin/env python3
"""Validate one private Hachi first-lease witness; never opens the model or GPU."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import struct

import check_replay as replay

PREFIX = ("HACHI_FIRST_LEASE_DIAG_V1 pos=7 layer=39 kv_head=1 q_head=9 width=256 coordinate=255 "
          "support=0,1,2,3,4,5,6,7 support_scope=first-lease-prefix native_route=ordinary-causal "
          "base=0 frontier=57 lease=1 serial=1 ")
IDENTITY = r"([0-9a-f]{64})"
NUMBER = r"((?:0|[1-9][0-9]{0,20})(?:\.[0-9]{1,21})?(?:e[+-][0-9]{1,4})?)"
PATTERN = re.compile(re.escape(PREFIX) + "model_sha256_external=" + IDENTITY
                     + " rotary_policy_sha256=" + IDENTITY
                     + "".join(f" rank{r}_{k}=" + NUMBER for r in (1, 8)
                               for k in ("tv", "v_error", "coordinate_bound")))
NATIVE = "d62dfacbe185dfbb447e79c5fb1091ae189afc64/qwen35/text-split-rope/abs/"


def check_stdout(stdout, stderr, experts, exit_code, verified_model):
    if not re.fullmatch(IDENTITY, verified_model) or verified_model == "0"*64:
        raise ValueError("expected independent nonzero model SHA-256")
    out = stdout.splitlines()
    markers = [i for i, line in enumerate(out) if line.startswith("HACHI_")]
    if len(markers) != 3:
        raise ValueError("expected exactly the fixed input, first lease, and completion records")
    match = PATTERN.fullmatch(out.pop(markers[1]))
    if not match:
        raise ValueError("wrong first lease scope, ticket, support, or fixed rank set")
    seen_model, seen_policy, *numbers = match.groups()
    if seen_model != verified_model:
        raise ValueError("externally qualified model identity mismatch")
    # Capture at max_digits10: preserve the native long-double values as
    # decimal strings. They are diagnostics, not gate thresholds.
    bounds = {}
    for rank, i in ((1, 0), (8, 3)):
        fields = numbers[i:i+3]
        tv, value_error, bound = map(Decimal, fields)
        if not (0 <= tv <= 1 and 0 <= value_error <= bound):
            raise ValueError("inconsistent diagnostic arithmetic")
        if tv == 0 and bound != value_error:
            raise ValueError("zero-TV bound must equal coordinate reconstruction error")
        bounds[str(rank)] = dict(zip(("tv_upper_bound", "max_value_error", "coordinate_bound"), fields))
    fnv = replay.records("\n".join(out), stderr, experts, exit_code)
    captures = [m for line in stderr.splitlines() if (m := replay.CAPTURE.fullmatch(line))]
    _, _, rot, theta, _, _ = captures[0].groups()
    if int(rot) < 2:
        raise ValueError("native rotation width too small")
    theta_bits = int.from_bytes(struct.pack(">f", float(theta)), byteorder="big")
    if hashlib.sha256(f"{NATIVE}{int(rot)}/theta-f32-bits/{theta_bits}".encode("ascii")).hexdigest() != seen_policy:
        raise ValueError("rotary policy disagrees with first accepted event")
    return {"schema": "hachi-first-lease-diagnostic-v1", "expert_fnv64": fnv,
            "model_sha256_external": seen_model, "rotary_policy_sha256": seen_policy,
            "query_position": 7, "support": list(range(8)), "accepted": [0, 57],
            "query_head": 9, "kv_head": 1, "width": 256, "layer": 39, "coordinate": 255,
            "native_route": "ordinary-causal", "packed_native_parity": None,
            "rank_bounds": bounds, "native_output_match": None, "active_bank": False,
            "compression_quality": "not-assessed", "formal_pass": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("stdout", "stderr", "logits", "prompt", "forced", "exit-file"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--expected-experts", type=int, required=True)
    p.add_argument("--independently-verified-model-sha256", required=True)
    a = p.parse_args()
    try:
        if a.exit_file.read_text() != "0\n":
            raise ValueError("expected actual successful process exit receipt")
        for path, expected, limit in ((a.prompt, replay.PROMPT, 406), (a.forced, replay.FORCED, 224)):
            with path.open("rb") as handle:
                data = handle.read(limit+1)
            if len(data)>limit or hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError("candidate fixture SHA-256 mismatch")
        report = check_stdout(a.stdout.read_text(), a.stderr.read_text(), a.expected_experts, 0,
                              a.independently_verified_model_sha256)
        report["logits_sha256"] = replay.raw_rows(a.logits)
        print(json.dumps(report, sort_keys=True))
        return 0
    except (ValueError, OSError, OverflowError, struct.error, ArithmeticError) as exc:
        p.exit(2, f"Hachi first lease receipt: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
