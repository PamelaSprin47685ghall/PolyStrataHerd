#!/usr/bin/env python3
"""Validate one private Hachi singleton receipt and completed replay on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import check_replay as replay

POS, LEASE = 89, 34
PREFIX = ("HACHI_SINGLETON_DIAG pos=89 layer=39 kv_head=1 q_head=9 width=256 coordinate=255 "
          "rank_k=1 rank_v=1 support=89 support_scope=lease-local prior_context_rows_excluded=89 "
          "compression_quality=not-assessed base=89 frontier=90 lease=34 serial=34 ")
PATTERN = re.compile(re.escape(PREFIX)
                     + r"model_sha256_external=([a-f0-9]{64}) rotary_policy_sha256=([a-f0-9]{64}) "
                       r"tv=(\S+) v_error=(\S+) coordinate_bound=(\S+)")
NATIVE = "d62dfacbe185dfbb447e79c5fb1091ae189afc64/qwen35/text-split-rope/abs/"


def check_stdout(stdout, stderr, experts, exit_code, verified_model):
    if not re.fullmatch("[0-9a-f]{64}", verified_model) or verified_model == "0"*64:
        raise ValueError("expected independent nonzero model SHA-256")
    out = stdout.splitlines()
    markers = [i for i, line in enumerate(out) if line.startswith("HACHI_")]
    if len(markers) != 3:
        raise ValueError("expected exactly the fixed input, singleton, and completion records")
    match = PATTERN.fullmatch(out[markers[1]])
    if not match:
        raise ValueError("singleton scope, support, configuration, or ticket receipt missing/incorrect")
    seen_model, seen_policy, a, b, c = match.groups()
    if seen_model != verified_model:
        raise ValueError("externally qualified candidate model identity does not match")
    tv, v_error, bound = map(float, (a, b, c))
    # Identical singleton support has TV exactly zero, so the coordinate
    # expression equals the V error. No magnitude threshold implied.
    if tv != 0 or not math.isfinite(v_error) or v_error < 0 or bound != v_error:
        raise ValueError("invalid singleton diagnostic arithmetic")
    del out[markers[1]]
    fingerprint = replay.records("\n".join(out), stderr, experts, exit_code)
    captures = [m for line in stderr.splitlines() if (m := replay.CAPTURE.fullmatch(line))]
    assert len(captures) == 34  # already checked by replay.records
    _, _, rot, theta, _, _ = captures[-1].groups()
    if int(rot) < 2:
        raise ValueError("rotation width too small")
    theta_bits = int.from_bytes(struct.pack(">f", float(theta)), byteorder="big")
    fingerprint_input = f"{NATIVE}{int(rot)}/theta-f32-bits/{theta_bits}"
    if hashlib.sha256(fingerprint_input.encode("ascii")).hexdigest() != seen_policy:
        raise ValueError("rotary policy disagrees with event-backed native capture receipt")
    return {"expert_fnv64": fingerprint, "model_sha256_external": seen_model,
            "rotary_policy_sha256": seen_policy, "support": [POS], "lease": LEASE,
            "query_head": 9, "kv_head": 1, "width": 256, "layer": 39, "coordinate": 255,
            "prior_context_rows_excluded": POS, "local_tv": tv, "max_value_error": v_error,
            "coordinate_bound": bound, "compression_quality": "not-assessed",
            "native_output_match": None, "active_bank": False, "formal_pass": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("stdout", "stderr", "logits", "prompt", "forced", "exit-file"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--expected-experts", type=int, required=True)
    p.add_argument("--independently-verified-model-sha256", required=True)
    a = p.parse_args()
    try:
        # Deliberately no output-equality mode: the fixed scope and 34 receipts
        # alone cannot establish identity of a separate native reference image.
        if a.exit_file.read_text().strip() != "0":
            raise ValueError("expected actual successful process exit receipt")
        for path, expected, limit in ((a.prompt, replay.PROMPT, 406), (a.forced, replay.FORCED, 224)):
            with path.open("rb") as handle:
                data = handle.read(limit+1)
            if len(data)>limit or hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError("candidate fixture SHA-256 mismatch")
        report = check_stdout(a.stdout.read_text(), a.stderr.read_text(),
                              a.expected_experts, 0, a.independently_verified_model_sha256)
        report["logits_sha256"] = replay.raw_rows(a.logits)
        print(json.dumps(report, sort_keys=True))
        return 0
    except (ValueError, OSError, OverflowError, struct.error) as exc:
        p.exit(2, f"Hachi singleton receipt: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
