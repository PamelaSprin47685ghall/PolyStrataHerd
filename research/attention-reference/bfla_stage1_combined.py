#!/usr/bin/env python3
"""Engineering-only check of one known sequential/set -e combined-log replay."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import bfla_stage1_pair as pair
import p1_long_input as tokens


def bounded(path, limit):
    with ExitStack() as stack:
        f, sig = pair.checked_open(stack, path)
        raw = f.read(limit + 1)
        if len(raw) > limit or sig[2] != len(raw):
            raise ValueError(f"oversized or unstable artifact: {path}")
        pair.still_bound(path, f, sig)
    return raw


def load_log(path):
    raw = bounded(path, pair.LOG_LIMIT)
    if not raw.endswith(b"\n"):
        raise ValueError(f"combined log lacks final LF: {path}")
    lines = raw.decode("utf-8", errors="strict").split("\n")[:-1]
    return lines, {"sha256": hashlib.sha256(raw).hexdigest(),
                   "bytes": len(raw), "lines": len(lines)}


def verify(run_dir, prompt, forced, prompt_sha256, forced_sha256, *,
           experts, confirm_set_e_chain, expected_fnv=None):
    if confirm_set_e_chain is not True:
        raise ValueError("caller must attest this wrapper ran both children sequentially with set -e")
    if type(experts) is not int or not 1 <= experts <= 10240:
        raise ValueError("expert pin must be 1..10240")
    root = Path(run_dir)
    status = bounded(root/"exit.txt", 16)
    if status != b"0\n":
        raise ValueError("wrapper did not record exact exit 0 LF")
    inputs = tokens.verify(prompt, forced, pair.PROMPT, pair.FORCED,
                           prompt_sha256, forced_sha256, pair.CONTEXT)
    a, ax = load_log(root/"native.log")
    b, bx = load_log(root/"observer.log")
    if any(s.startswith(pair.EXTRA + ("BFLA_STAGE1",)) for s in a):
        raise ValueError("observer or owner activity in native log")
    if any(s.startswith(pair.EXTRA + ("P1_LONG",)) for s in b):
        raise ValueError("foreign native/control or owner marker in observer log")
    cache = "strata-poly: cache set"
    natives = [i for i,s in enumerate(a) if s.startswith("P1_LONG")]
    af = [i for i,s in enumerate(a) if s.startswith(cache)]
    observers = [i for i,s in enumerate(b) if s.startswith("BFLA_STAGE1")]
    bf = [i for i,s in enumerate(b) if s.startswith(cache)]
    if len(natives) < 2 or len(af) != 1 or not natives[0] < af[0] < natives[1]:
        raise ValueError("native combined log placement must be INPUT, cache, READY...")
    if len(observers) < 3 or len(bf) != 1 or not observers[0] < bf[0] < observers[1]:
        raise ValueError("observer combined log placement must be INPUT, cache, layer spans...")
    if not b[observers[-1]].startswith("BFLA_STAGE1_DONE "):
        raise ValueError("observer completion must follow all Stage 1 spans")
    # The lists below are syntactic record partitions only. No records are
    # rewritten, reordered within the original category, or assigned OS
    # stream provenance. The combined source chronology is checked above.
    ncheck = pair.match_native([a[i] for i in natives], [a[af[0]]], inputs, experts)
    ocheck = pair.match_stage1([b[observers[0]], b[observers[-1]]],
                               [b[bf[0]]] + [b[i] for i in observers[1:-1]],
                               inputs, experts, allow_legacy=True)
    if (ocheck["expert_fnv"] != ncheck["expert_fnv"] or
            (expected_fnv is not None and ncheck["expert_fnv"] != expected_fnv)):
        raise ValueError("observed expert placement disagreement")
    equal, digests = pair.compare_logits(root/"native.f32", root/"observer.f32")
    return {
        "schema": "herd-bfla-stage1-combined-diagnostic-v1",
        "status": "legacy-combined-diagnostic" if equal else "different-logits",
        "formal_pass": False, "combined_log_stream_provenance": None,
        "observed_wrapper_exit": 0, "child_exit_codes": None,
        "wrapper_contract": "caller-attested-sequential-set-e",
        "exit_artifact_sha256": hashlib.sha256(status).hexdigest(),
        "combined_logs": {"native": ax, "stage1": bx},
        "native": ncheck, "stage1": ocheck, "inputs": inputs,
        "logits_sha256": dict(zip(("native", "stage1"), digests)), "raw_byte_equal": equal,
        "unverified": ["separate stdout/stderr provenance", "separately emitted child exit statuses",
                       "observer-consumed parsed LE32 digest", "observer effective-option record"],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("run-dir", "prompt", "forced"):
        p.add_argument("--"+field, type=Path, required=True)
    for field in ("prompt-sha256", "forced-sha256"):
        p.add_argument("--"+field, required=True)
    p.add_argument("--expected-fnv")
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--confirm-set-e-chain", action="store_true", required=True)
    a = p.parse_args(argv)
    try:
        report = verify(a.run_dir, a.prompt, a.forced, a.prompt_sha256, a.forced_sha256,
                        experts=a.experts, expected_fnv=a.expected_fnv,
                        confirm_set_e_chain=a.confirm_set_e_chain)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"bfla combined replay: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 3 if report["raw_byte_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
