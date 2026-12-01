#!/usr/bin/env python3
"""Offline verification of a Hachi RoPE observer and the matched short native control."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "attention-reference"))
import p1_native_long_witness as native
import p1_long_input as tokens
import check_replay as hachi


def model_identity(first, second):
    if not re.fullmatch(r"[0-9a-f]{64}", first) or first == "0"*64 or first != second:
        raise ValueError("the two independently verified model SHA-256 receipts must agree")
    return first


def check_native_receipt(meta, hachi_fingerprint):
    if (meta["max_rows"], meta["eval_calls"], meta["rows"], meta["bytes"]) != (
            128, 34, 33, 32778240):
        raise ValueError("native control has a differently named or chunked eval schedule")
    if meta["expert_fnv"] != hachi_fingerprint:
        raise ValueError("actual native and Hachi expert placement fingerprints disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("native", "observer"):
        for kind in ("stdout", "stderr", "logits"):
            parser.add_argument(f"--{role}-{kind}", type=Path, required=True)
        parser.add_argument(f"--{role}-exit-code", required=True, type=int)
        parser.add_argument(f"--{role}-model-sha256", required=True)
    parser.add_argument("--expected-experts", required=True, type=int)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--forced", required=True, type=Path)
    args = parser.parse_args()
    try:
        model = model_identity(args.native_model_sha256, args.observer_model_sha256)
        if args.native_exit_code != 0:
            raise ValueError("native run did not complete successfully")
        if any(line.startswith("HACHI_") for path in (args.native_stdout, args.native_stderr)
               for line in path.read_text().splitlines()):
            raise ValueError("Hachi observer markers present in native control")
        fixture = tokens.verify(args.prompt, args.forced, 58, 32, hachi.PROMPT, hachi.FORCED, 128)
        a = native.check_process(args.native_stdout, args.native_stderr, args.native_logits,
                                 fixture, args.expected_experts)
        observed = hachi.records(args.observer_stdout.read_text(), args.observer_stderr.read_text(),
                                 args.expected_experts, args.observer_exit_code, require_rope=True)
        check_native_receipt(a, observed)
        b = native.file_logits_digest(args.observer_logits)
        match = a["sha256"] == b and native.exact_same(args.native_logits, args.observer_logits)
        print(json.dumps({"kind": "private-hachi-native-observer-pair", "matching_bytes": match,
                          "rows": a["rows"], "expert_fnv64": observed, "model_sha256": model,
                          "native_logits_sha256": a["sha256"], "observer_logits_sha256": b,
                          "active_bank": False, "formal_pass": False}, sort_keys=True))
        return 0 if match else 1
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(2, f"Hachi paired receipt: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
