#!/usr/bin/env python3
"""Verify an offline BFLA Stage 1/natural Q8 8K replay pair, not a quality gate."""

import argparse
import array
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys

import p1_long_input as token_files
import p1_logits_witness as common
import p1_native_long_witness as native

CONTEXT, PROMPT, FORCED, MAX_ROWS = 8192, 8160, 32, 128
LAYERS = tuple(range(3, 40, 4))
VOCAB, SAMPLES = token_files.VOCAB, FORCED + 1
WIDTH = VOCAB * 4
LOG_LIMIT = 2 << 20
EXPECTED_EVALS = 97
EXPECTED_RECORDS = EXPECTED_EVALS * len(LAYERS)
_STAGE = re.compile(r"BFLA_STAGE1 phase=(prompt|forced) layer=([0-9]+) pos=([0-9]+)"
                    r" rows=([0-9]+) experts=([0-9]+) completed_blocks=([0-9]+)")
EXTRA = ("P1_OWNER_", "P1_SAW_", "P1_NATIVE_FINE", "P1_TENSOR_")


def checked_open(stack, path):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    f = stack.enter_context(os.fdopen(fd, "rb"))
    info = os.fstat(f.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected regular artifact: {path}")
    sig = token_files._signature(info)
    if sig != token_files._signature(path.lstat()):
        raise ValueError(f"artifact pathname changed before reading: {path}")
    return f, sig


def still_bound(path, f, sig):
    if sig != token_files._signature(os.fstat(f.fileno())) or sig != token_files._signature(Path(path).lstat()):
        raise ValueError(f"artifact changed during validation: {path}")


def read_log(path):
    with ExitStack() as stack:
        f, sig = checked_open(stack, path)
        data = f.read(LOG_LIMIT + 1)
        if len(data) > LOG_LIMIT or len(data) != sig[2]:
            raise ValueError(f"oversized or unstable log: {path}")
        still_bound(path, f, sig)
    return data.decode("utf-8", errors="strict").splitlines()


def match_stage1(stdout, stderr, preflight, experts, *, allow_legacy=False):
    if any(s.startswith(EXTRA + ("P1_LONG",)) for s in stdout + stderr):
        raise ValueError("unexpected owner or native transcript in Stage 1 logs")
    candidates = [line for line in stdout if line.startswith("BFLA_STAGE1")]
    prompt, forced = preflight["prompt"], preflight["forced"]
    request = (f"BFLA_STAGE1_INPUT prompt_rows={PROMPT} forced_rows={FORCED}"
               f" prompt_sha256={prompt['raw_sha256']} forced_sha256={forced['raw_sha256']} experts={experts}")
    full_request = (request + f" prompt_ids_le32_sha256={prompt['ids_le32_sha256']}"
                    f" forced_ids_le32_sha256={forced['ids_le32_sha256']}")
    done = f"BFLA_STAGE1_DONE pos={CONTEXT} samples={SAMPLES} bytes={SAMPLES * WIDTH}"
    expected = {"context": CONTEXT, "max_rows": MAX_ROWS, "batch": 0, "graphs": False,
                "draft": False, "window": 1, "kv_format": "q8_0", "kv_grow": False,
                "kv_resident": 0, "vocab": VOCAB, "experts": experts}
    missing = []
    if candidates == [request, done]:
        if not allow_legacy:
            raise ValueError("legacy Stage 1 logs lack consumed LE32 and effective-option attestations")
        missing = ["stage1-consumed-ids-le32", "stage1-effective-options"]
    elif (len(candidates) == 3 and candidates[0] == full_request and
          candidates[1].startswith("BFLA_STAGE1_READY ") and candidates[2] == done):
        body = common.decode_json(candidates[1].removeprefix("BFLA_STAGE1_READY "))
        native.strict_fields(body, expected)
    else:
        raise ValueError("bad Stage 1 INPUT/READY/DONE format, order, or artifact identity")

    cache = [i for i, line in enumerate(stderr) if line.startswith("strata-poly: cache set")]
    stage = [i for i, line in enumerate(stderr) if line.startswith("BFLA_STAGE1")]
    exp = native.EXPERT.fullmatch(stderr[cache[0]]) if len(cache) == 1 else None
    if not exp or int(exp[1]) != experts:
        raise ValueError("Stage 1 expert placement fingerprint is missing or wrong")
    if len(stage) != EXPECTED_RECORDS or cache[0] >= stage[0]:
        raise ValueError(f"expected {EXPECTED_RECORDS} ordered Stage 1 records after expert placement")
    spans = native.expected_spans(PROMPT, MAX_ROWS)
    for call, (pos, rows, _) in enumerate(spans):
        is_prompt = pos < PROMPT
        phase = "prompt" if is_prompt else "forced"
        complete = (pos + rows if is_prompt else PROMPT) // 128
        for ordinal, layer in enumerate(LAYERS):
            i = call * len(LAYERS) + ordinal
            marker = _STAGE.fullmatch(stderr[stage[i]])
            want = phase, str(layer), str(pos), str(rows), str(experts), str(complete)
            if marker is None or marker.groups() != want:
                raise ValueError(f"wrong Stage 1 marker at eval {call}, layer {layer}; expected {want}")
    return {"expert_fnv": exp[2], "evals": len(spans), "records": len(stage),
            "completed_blocks_per_layer": PROMPT // 128,
            "verified_profile": None if missing else expected, "missing_attestations": missing}


def match_native(stdout, stderr, inputs, experts):
    forbidden = EXTRA + ("BFLA_STAGE1",)
    if any(s.startswith(forbidden) for s in stdout + stderr):
        raise ValueError("unexpected owner or Stage 1 activity in the native arm")
    if any(s.startswith("P1_LONG") for s in stderr):
        raise ValueError("native-long receipt must be in stdout")
    cache = [s for s in stderr if s.startswith("strata-poly: cache set")]
    match = native.EXPERT.fullmatch(cache[0]) if len(cache) == 1 else None
    if match is None or int(match[1]) != experts:
        raise ValueError("native expert placement fingerprint is missing or wrong")
    msgs = iter(s for s in stdout if s.startswith("P1_LONG"))

    def take(marker, expected, variable=()):
        prefix = "P1_LONG_" + marker + " "
        line = next(msgs, "")
        if not line.startswith(prefix):
            raise ValueError(f"missing or out-of-order {prefix.strip()} receipt")
        actual = common.decode_json(line[len(prefix):])
        native.strict_fields(actual, expected, variable)
        return actual

    selected = {"context": CONTEXT, "prompt_count": PROMPT, "forced_count": FORCED}
    for role in ("prompt", "forced"):
        selected[role + "_sha256"] = inputs[role]["raw_sha256"]
        selected[role + "_ids_le32_sha256"] = inputs[role]["ids_le32_sha256"]
    take("INPUT", selected)
    profile = {"context": CONTEXT, "max_rows": MAX_ROWS, "batch": 0,
               "kv_grow": False, "kv_resident": 0, "vocab": VOCAB, "experts": experts}
    ready = take("READY", profile, ("vram_free_mib",))
    vram = {"ready": ready["vram_free_mib"]}
    spans = native.expected_spans(PROMPT, MAX_ROWS)
    for pos, rows, logits in spans:
        take("EVAL", {"pos": pos, "rows": rows, "logits": logits})
        end = pos + rows
        if end in (PROMPT, CONTEXT):
            name = "prefill" if end == PROMPT else "decode"
            p = take("PHASE", {"phase": name, "pos": end}, ("vram_free_mib",))
            vram[name] = p["vram_free_mib"]
    take("DONE", {"pos": CONTEXT, "samples": SAMPLES, "vocab": VOCAB, "bytes": SAMPLES * WIDTH})
    if next(msgs, None) is not None:
        raise ValueError("extra native-long receipts")
    return {"expert_fnv": match[2], "max_rows": MAX_ROWS,
            "engine_phase_vram_free_mib": vram, "eval_calls": len(spans),
            "rows": SAMPLES, "bytes": SAMPLES * WIDTH, "verified_profile": profile}


def compare_logits(native_path, shadow_path):
    """Finite binary32 and exact stream comparison using the same opened bytes."""
    with ExitStack() as stack:
        files = (checked_open(stack, native_path), checked_open(stack, shadow_path))
        if files[0][1][:2] == files[1][1][:2]:
            raise ValueError("two arms must not alias the same logits artifact")
        for f, sig in files:
            if sig[2] != SAMPLES * WIDTH:
                raise ValueError("wrong exact full-logits file size")
        ds = (hashlib.sha256(), hashlib.sha256())
        equal = True
        for row in range(SAMPLES):
            left, right = (f.read(WIDTH) for f, _ in files)
            for role, data, digest in zip(("native", "stage1"), (left, right), ds):
                if len(data) != WIDTH:
                    raise ValueError(f"{role}: truncated logits row {row}")
                vals = array.array("f")
                if vals.itemsize != 4:
                    raise ValueError("expected binary32 array")
                vals.frombytes(data)
                if sys.byteorder != "little":
                    vals.byteswap()
                if not all(map(math.isfinite, vals)):
                    raise ValueError(f"{role}: nonfinite logits row {row}")
                digest.update(data)
            equal &= left == right
        for path, (f, sig) in zip((native_path, shadow_path), files):
            if f.read(1):
                raise ValueError("extra bytes following the final logits row")
            still_bound(path, f, sig)
        return equal, [d.hexdigest() for d in ds]


def verify(prompt, forced, prompt_sha256, forced_sha256, native_dir, stage1_dir, *,
           experts, native_exit, stage1_exit, expected_fnv=None, allow_legacy=False):
    if any(type(v) is not int or v != 0 for v in (native_exit, stage1_exit)):
        raise ValueError("observed exit-zero statuses are required from the caller for both arms")
    if type(experts) is not int or not 1 <= experts <= 10_240:
        raise ValueError("exact expert count must be 1..10240")
    if expected_fnv is not None and re.fullmatch("[0-9a-f]{16}", expected_fnv) is None:
        raise ValueError("expected FNV must be 16 lowercase hex digits")
    paths = [Path(native_dir), Path(stage1_dir)]
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("the two replay arms need distinct receipt directories")
    inputs = token_files.verify(prompt, forced, PROMPT, FORCED, prompt_sha256, forced_sha256, CONTEXT)
    native_out, native_err = (paths[0] / p for p in ("stdout", "stderr"))
    shadow_out, shadow_err = (paths[1] / p for p in ("stdout", "stderr"))
    base = match_native(read_log(native_out), read_log(native_err), inputs, experts)
    shadow = match_stage1(read_log(shadow_out), read_log(shadow_err), inputs, experts,
                          allow_legacy=allow_legacy)
    raw = [p / "logits.bin" for p in paths]
    if shadow["expert_fnv"] != base["expert_fnv"] or (expected_fnv is not None and expected_fnv != base["expert_fnv"]):
        raise ValueError("observed expert placement fingerprints disagree")
    equal, digests = compare_logits(*raw)
    return {"schema": "herd-bfla-stage1-pair-v1",
            "status": "different-logits" if not equal else ("legacy-diagnostic" if shadow["missing_attestations"] else "pair-verified"),
            "formal_pass": False, "scope": "8k-stage1-shadow-engineering-only",
            "inputs": inputs, "native": base, "stage1": shadow,
            "raw_byte_equal": equal, "logits_sha256": dict(zip(("native", "stage1"), digests)),
            "exit_codes_from_caller": {"native": native_exit, "stage1": stage1_exit}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prompt", "forced", "native-dir", "stage1-dir"):
        parser.add_argument("--"+key, required=True, type=Path)
    for key in ("prompt-sha256", "forced-sha256"):
        parser.add_argument("--"+key, required=True)
    for key in ("experts", "native-exit", "stage1-exit"):
        parser.add_argument("--"+key, required=True, type=int)
    parser.add_argument("--expected-fnv")
    parser.add_argument("--allow-legacy-stage1", action="store_true",
                        help="report legacy-only diagnostics (exit 3), never pair-verified")
    a = parser.parse_args(argv)
    try:
        r = verify(a.prompt, a.forced, a.prompt_sha256, a.forced_sha256, a.native_dir, a.stage1_dir,
                   experts=a.experts, native_exit=a.native_exit, stage1_exit=a.stage1_exit,
                   expected_fnv=a.expected_fnv, allow_legacy=a.allow_legacy_stage1)
    except (OSError, UnicodeError, ValueError) as err:
        print(f"bfla stage1 pair: {err}", file=sys.stderr)
        return 2
    print(json.dumps(r, allow_nan=False, sort_keys=True, indent=2))
    return {"pair-verified": 0, "different-logits": 1, "legacy-diagnostic": 3}[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
