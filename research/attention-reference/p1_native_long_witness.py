#!/usr/bin/env python3
"""Verify two fresh native-Q8 full-logit runs; not an owner or quality comparison."""

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import sys
import time

import p1_long_input as token_files
import p1_logits_witness as shared

FORCED = 32
VOCAB = token_files.VOCAB
CONTEXTS = (128, 8192)
EXPERT = re.compile(r"strata-poly: cache set ([0-9]+) experts fnv ([0-9a-f]{16})")
DEFAULT_ROCM = Path("/opt/rocm/core-10.2")


def regular_file(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"expected regular file: {path}")
    return shared.identity(path)


def nonnegative_sensor(path):
    value = int(path.read_text(encoding="ascii").strip())
    if value < 0:
        raise ValueError(f"negative memory reading: {path}")
    return value


def file_logits_digest(path):
    identity = regular_file(path)
    digest = hashlib.sha256()
    width = VOCAB * 4
    with path.open("rb") as f:
        for row in range(FORCED + 1):
            raw = f.read(width)
            if len(raw) != width:
                raise ValueError(f"truncated full-vocabulary logits row {row}")
            values = array.array("f")
            if values.itemsize != 4:
                raise ValueError("native float array is not binary32")
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
            if not all(map(math.isfinite, values)):
                raise ValueError(f"non-finite logits at row {row}")
            digest.update(raw)
        if f.read(1):
            raise ValueError("extra bytes after the full-vocabulary logits")
    if regular_file(path) != identity:
        raise ValueError("logits artifact changed while validating its bytes")
    return digest.hexdigest()


def exact_same(a, b):
    with a.open("rb") as left, b.open("rb") as right:
        while True:
            one, two = left.read(1 << 20), right.read(1 << 20)
            if one != two:
                return False
            if not one:
                return True


def launch(argv, env, stdout, stderr, timeout, sensor, gtt, period):
    before = nonnegative_sensor(sensor)
    if before >= shared.VRAM_IDLE_LIMIT:
        raise ValueError(f"GPU not idle: {before} bytes already used")
    evidence = {"vram_before_bytes": before, "sampled_device_vram_max_bytes": None,
                "sampled_device_gtt_max_bytes": None, "period_s": period, "samples": 0}
    if gtt:
        evidence["gtt_before_bytes"] = nonnegative_sensor(gtt)
    with stdout.open("xb") as sout, stderr.open("xb") as serr:
        started = time.monotonic()
        child = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=sout, stderr=serr)
        try:
            while True:
                if period:
                    evidence["samples"] += 1
                    for kind, path in (("vram", sensor), ("gtt", gtt)):
                        if path:
                            key = f"sampled_device_{kind}_max_bytes"
                            v = nonnegative_sensor(path)
                            prior = evidence[key]
                            evidence[key] = v if prior is None else max(v, prior)
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    rc = child.wait(timeout=min(period, remaining) if period else remaining)
                    break
                except subprocess.TimeoutExpired:
                    if not period:
                        raise
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        if rc:
            raise ValueError(f"native driver exit {rc}; see {stderr}")
    return evidence


def expected_spans(prompt, max_rows):
    if not 1 <= max_rows <= 128:
        raise ValueError("unexpected Engine max_rows")
    prefill = [(p, min(max_rows, prompt - 1 - p), False)
               for p in range(0, prompt - 1, max_rows)]
    return prefill + [(p, 1, True) for p in range(prompt - 1, prompt + FORCED)]


def strict_fields(actual, expected, variable=()):
    if type(actual) is not dict or actual.keys() != expected.keys() | set(variable):
        raise ValueError("wrong receipt fields")
    for k, v in expected.items():
        if type(actual[k]) is not type(v) or actual[k] != v:
            raise ValueError(f"receipt field {k} does not match")
    for name in variable:
        if type(actual[name]) is not int or actual[name] < 0:
            raise ValueError(f"receipt field {name} is not a non-negative integer")


def check_process(stdout, stderr, out, preflight, experts):
    lines = stderr.read_text(encoding="utf-8").splitlines()
    cache_lines = [line for line in lines if line.startswith("strata-poly: cache set")]
    match = EXPERT.fullmatch(cache_lines[0]) if len(cache_lines) == 1 else None
    if not match or int(match.group(1)) != experts:
        raise ValueError("missing or wrong exact expert-cache fingerprint")
    output = stdout.read_text(encoding="utf-8").splitlines()
    if any(line.startswith(("P1_OWNER_", "P1_SAW_", "P1_NATIVE_FINE", "P1_TENSOR_"))
           for line in lines + output):
        raise ValueError("owner activity in native-only witness")
    messages = []
    for line in output:
        if line.startswith("P1_LONG"):
            key, sep, data = line.partition(" ")
            if not sep:
                raise ValueError("malformed native-long marker")
            messages.append((key, shared.decode_json(data)))
    if any(line.startswith("P1_LONG") for line in lines):
        raise ValueError("native-long receipt not in stdout")

    def take(key):
        if not messages or messages[0][0] != f"P1_LONG_{key}":
            raise ValueError(f"missing or out-of-order {key} receipt")
        return messages.pop(0)[1]

    context = preflight["context_cap"]
    prompt = preflight["prompt"]["count"]
    chosen = {"context": context, "prompt_count": prompt, "forced_count": FORCED}
    for kind in ("prompt", "forced"):
        chosen[f"{kind}_sha256"] = preflight[kind]["raw_sha256"]
        chosen[f"{kind}_ids_le32_sha256"] = preflight[kind]["ids_le32_sha256"]
    strict_fields(take("INPUT"), chosen)
    ready = take("READY")
    strict_fields(ready, {"context": context, "batch": 0, "kv_grow": context == 128,
                          "kv_resident": 0, "vocab": VOCAB, "experts": experts},
                  ("max_rows", "vram_free_mib"))
    phases = {"ready": ready["vram_free_mib"]}
    spans = expected_spans(prompt, ready["max_rows"])
    for pos, rows, logits in spans:
        strict_fields(take("EVAL"), {"pos": pos, "rows": rows, "logits": logits})
        end = pos + rows
        if end in (prompt, prompt + FORCED):
            phase = "prefill" if end == prompt else "decode"
            record = take("PHASE")
            strict_fields(record, {"phase": phase, "pos": end}, ("vram_free_mib",))
            phases[phase] = record["vram_free_mib"]
    size = (FORCED + 1) * VOCAB * 4
    strict_fields(take("DONE"), {"pos": prompt + FORCED, "samples": FORCED + 1,
                                 "vocab": VOCAB, "bytes": size})
    if messages:
        raise ValueError("extra native-long receipts")
    return {"expert_fnv": match.group(2), "max_rows": ready["max_rows"],
            "engine_phase_vram_free_mib": phases, "eval_calls": len(spans),
            "rows": FORCED + 1, "bytes": size, "sha256": file_logits_digest(out)}


def run(exe, model, prompt, forced, out, *, prompt_count, prompt_sha256, forced_sha256,
        experts, context=8192, timeout=300, sensor=shared.DEFAULT_SENSOR, gtt=None,
        sample_period=0.0, rocm=DEFAULT_ROCM, exe_sha256=None):
    if context not in CONTEXTS or type(context) is not int:
        raise ValueError("only context 128 or 8192 is supported")
    if type(experts) is not int or not 1 <= experts <= 10240:
        raise ValueError("pin an exact expert count from 1 to 10240")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("require a finite positive timeout")
    if not math.isfinite(sample_period) or (sample_period and not 0.05 <= sample_period <= 60):
        raise ValueError("sample period must be 0 (disabled) or 0.05 to 60 seconds")
    if type(prompt_count) is not int or not 2 <= prompt_count <= context - FORCED:
        raise ValueError("prompt token count outside the declared context")
    if context == 8192 and prompt_count != 8160:
        raise ValueError("8K witness requires exactly 8160 prompt plus 32 forced IDs")
    exe, model, out, sensor, rocm = [Path(p).resolve() for p in (exe, model, out, sensor, rocm)]
    prompt, forced = Path(prompt).absolute(), Path(forced).absolute()
    gtt = None if gtt is None else Path(gtt).resolve()
    identity = [regular_file(p) for p in (exe, model)]
    pin = shared.digest(exe)
    if exe_sha256 is not None and exe_sha256 != pin:
        raise ValueError("executable does not match the declared SHA-256")
    preflight = token_files.verify(prompt, forced, prompt_count, FORCED, prompt_sha256,
                                  forced_sha256, context)
    out.mkdir(mode=0o700)
    report = {"status": "invalid", "kind": "p1-native-q8-repeat-v1", "exe_sha256": pin,
              "model_identity": identity[1], "inputs": preflight, "experts_requested": experts,
              "runs": []}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HERD_", "STRATA_")) and k not in
           ("LD_PRELOAD", "LD_AUDIT", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
    env.update(STRATA_GPU_EXPERTS=str(experts), ROCM_PATH=str(rocm),
               LD_LIBRARY_PATH=str(rocm / "lib"), HIP_VISIBLE_DEVICES="0")
    try:
        outputs = []
        output_identities = []
        for serial in (1, 2):
            group = out / f"fresh-{serial}"
            group.mkdir(mode=0o700)
            stdout, stderr, logits = (group / name for name in ("stdout", "stderr", "logits.bin"))
            args = [str(exe), "--model", str(model), "--context", str(context),
                    "--prompt", str(prompt), "--prompt-count", str(prompt_count),
                    "--prompt-sha256", prompt_sha256, "--forced", str(forced),
                    "--forced-sha256", forced_sha256, "--out", str(logits)]
            evidence = launch(args, env, stdout, stderr, timeout, sensor, gtt, sample_period)
            output_identity = regular_file(logits)
            item = check_process(stdout, stderr, logits, preflight, experts)
            if output_identity != regular_file(logits):
                raise ValueError("logits artifact changed while checking process")
            item["memory"] = evidence
            report["runs"].append(item)
            outputs.append(logits)
            output_identities.append(output_identity)
            if [regular_file(p) for p in (exe, model)] != identity or shared.digest(exe) != pin:
                raise ValueError("executable or model identity changed during the witness")
        left, right = report["runs"]
        if (left["expert_fnv"], left["max_rows"]) != (right["expert_fnv"], right["max_rows"]):
            raise ValueError("expert placement or engine shape changed across repeats")
        equal = left["sha256"] == right["sha256"] and exact_same(*outputs)
        if [regular_file(p) for p in outputs] != output_identities:
            raise ValueError("logits artifact identity changed across repeat comparison")
        report["status"] = "pass" if equal else "fail"
        if not equal:
            report["error"] = "fresh native full-vocabulary logits are not byte-identical"
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "model", "prompt", "forced", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("prompt-sha256", "forced-sha256"):
        parser.add_argument(f"--{key}", required=True)
    for key in ("experts", "prompt-count"):
        parser.add_argument(f"--{key}", required=True, type=int)
    parser.add_argument("--exe-sha256")
    parser.add_argument("--context", type=int, choices=CONTEXTS, default=8192)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--sensor", type=Path, default=shared.DEFAULT_SENSOR)
    parser.add_argument("--gtt", type=Path)
    parser.add_argument("--sample-period", type=float, default=0.0)
    parser.add_argument("--rocm", type=Path, default=DEFAULT_ROCM)
    cfg = vars(parser.parse_args())
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        report = run(**cfg)
    except (OSError, ValueError) as exc:
        print(f"p1 native long witness: {exc}", file=sys.stderr)
        return 2
    print(f"{report['status'].upper()}: {cfg['out'] / 'result.json'}")
    if "error" in report:
        print(report["error"], file=sys.stderr)
    return {"pass": 0, "fail": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
