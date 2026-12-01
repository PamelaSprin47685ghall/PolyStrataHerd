#!/usr/bin/env python3
"""Verify private A→B→A full-logit replay separately for native and G64-owner."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys

import p1_logits_witness as paired

EXPERT = re.compile(r"strata-poly: cache set ([0-9]+) experts fnv ([0-9a-f]{16})")
ORDER = ("A1", "B", "A2")
OWNER_ENV = {
    "HERD_KV_P1_OWNER": "1",
    "HERD_KV_P1_Q8_V": "1",
    "HERD_KV_P1_FINE_K": "g64",
    "HERD_KV_P1_NATIVE_FINE": "1",
}
PROFILE = "P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1"


def spans(frozen):
    p = len(frozen["prompt_ids"])
    end = p + len(frozen["forced_ids"])
    # Private driver fixes both context and prompt chunk at 128.
    return [(layer, pos, n) for pos, n in [(0, p - 1), *((i, 1) for i in range(p - 1, end))]
            for layer in paired.LAYERS]


def frames(lines, cases, warm):
    expected = [
        line for label, frozen in cases for line in (
            f"P1_REPLAY_BEGIN case={label} pos=0",
            f"P1_REPLAY_END case={label} pos={sum(map(len, frozen.values()))}",
            *([f"P1_REPLAY_RESET from={label} pos=0"] if label != "A2" else []),
        )
    ] if warm else []
    seen = []
    current = None
    found = {label: [] for label, _ in cases}
    for line in lines:
        if line.startswith("P1_REPLAY_"):
            if len(seen) >= len(expected) or line != expected[len(seen)]:
                raise ValueError(f"unexpected replay boundary: {line}")
            seen.append(line)
            current = line.split()[1].removeprefix("case=") if line.startswith("P1_REPLAY_BEGIN ") else None
        elif line.startswith(("P1_OWNER_", "P1_NATIVE_FINE")):
            label = current if warm else cases[0][0]
            if label is None:
                raise ValueError("owner receipt outside a replay case")
            found[label].append(line)
    if seen != expected:
        raise ValueError("incomplete replay boundaries")
    return found


def full_logits_digest(path, samples):
    if array.array("f").itemsize != 4:
        raise ValueError("native float array is not binary32")
    digest = hashlib.sha256()
    nbytes = paired.VOCAB * 4
    with path.open("rb") as stream:
        for i in range(samples):
            data = stream.read(nbytes)
            if len(data) != nbytes:
                raise ValueError("truncated logits row")
            values = array.array("f")
            values.frombytes(data)
            if not all(map(math.isfinite, values)):
                raise ValueError(f"nonfinite logits at row {i}")
            digest.update(data)
        if stream.read(1):
            raise ValueError("unexpected additional logits data")
    return digest.hexdigest()


def check_process(stdout, stderr, cases, *, warm, owner, experts):
    logs = stderr.read_text(errors="strict").splitlines()
    expert_lines = [line for line in logs if line.startswith("strata-poly: cache set ")]
    expert_match = EXPERT.fullmatch(expert_lines[0]) if len(expert_lines) == 1 else None
    if not expert_match or int(expert_match.group(1)) != experts:
        raise ValueError("invalid or missing exact expert-cache receipt")
    expect_profile = [PROFILE] if owner else []
    if [line for line in logs if line.startswith("P1_SAW_PROFILE")] != expect_profile:
        raise ValueError("wrong private owner profile")
    owners = frames(logs, [(label, frozen) for label, frozen, _ in cases], warm)
    output = stdout.read_text(errors="strict").splitlines()
    if len(output) != 2 * len(cases):
        raise ValueError("wrong number of stdout lines")
    evidence = {}
    for i, (label, frozen, out) in enumerate(cases):
        first, summary = output[2*i:2*i+2]
        if not first.startswith("P1_INPUT "):
            raise ValueError("missing prompt/forced ID receipt")
        receipt = paired.decode_json(first.removeprefix("P1_INPUT "))
        if not isinstance(receipt, dict) or type(receipt.get("batch")) is not int or receipt.pop("batch") != 0:
            raise ValueError("batch=0 receipt missing")
        if paired.tokens(json.dumps(receipt), paired.VOCAB) != frozen:
            raise ValueError("receipt token IDs differ from the replay inputs")
        samples = len(frozen["forced_ids"]) + 1
        if summary != f"vocab={paired.VOCAB} samples={samples} output={out}":
            raise ValueError("wrong logits summary")
        size = samples * paired.VOCAB * 4
        if not out.is_file() or out.stat().st_size != size:
            raise ValueError("wrong logits file size")
        expected = []
        if owner:
            for layer, pos, n in spans(frozen):
                route = "staged" if n >= 32 else "short"
                expected.extend((f"P1_NATIVE_FINE layer={layer} pos={pos} rows={n} route={route}",
                                 f"P1_OWNER_WRITE layer={layer} pos={pos} rows={n}",
                                 f"P1_OWNER_READ layer={layer} pos={pos} rows={n}"))
        if owners[label] != expected:
            raise ValueError(f"incorrect exact owner read/write/route coverage for {label}")
        evidence[label] = {"rows": samples, "bytes": size, "sha256": full_logits_digest(out, samples),
                           "owner_spans": len(expected) // 3}
    return {"expert_fnv": expert_match.group(2), "cases": evidence}


def run(exe, model, a_path, b_path, out, sensor, rocm, experts, timeout):
    if type(experts) is not int or not 1 <= experts <= 10240 or timeout <= 0:
        raise ValueError("Sage resident replay requires 1..10240 pinned experts and a positive timeout")
    exe, model, a_path, b_path, out, sensor, rocm = (Path(p).resolve() for p in
        (exe, model, a_path, b_path, out, sensor, rocm))
    a, b = [paired.tokens(p.read_text(encoding="utf-8"), paired.VOCAB) for p in (a_path, b_path)]
    if not 2 <= len(a["prompt_ids"]) <= 32 < len(b["prompt_ids"]) or any(
            len(x["forced_ids"]) != paired.PLANNED_FORCED for x in (a, b)):
        raise ValueError("requires a short A and a staged B, each with 32 forced tokens")
    if b["prompt_ids"][:len(a["prompt_ids"])] == a["prompt_ids"] or a["forced_ids"] == b["forced_ids"]:
        raise ValueError("A and B must have distinct prompt content and distinct forced continuations")
    exe_id, model_id = paired.identity(exe), paired.identity(model)
    sha = paired.digest(exe)
    out.mkdir(mode=0o700)
    report = {"status": "invalid", "exe_sha256": sha, "model": model_id, "experts_requested": experts,
              "fixtures": {"A": a, "B": b}, "arms": {}}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES="kv-p1-trace", STRATA_GPU_EXPERTS=str(experts), ROCM_PATH=str(rocm),
               LD_LIBRARY_PATH=str(rocm / "lib"), HIP_VISIBLE_DEVICES="0")

    def csv(values):
        return ",".join(map(str, values))

    def execute(arm, group, cases, warm):
        p = out / f"{arm}-{group}"
        p.mkdir(mode=0o700)
        plans = [(label, frozen, p / f"{label}.bin") for label, frozen in cases]
        first = plans[0][1]
        args = [str(exe), "--model", str(model), "--tokens", csv(first["prompt_ids"]),
                "--decode", csv(first["forced_ids"])]
        if warm:
            second = plans[1][1]
            args += ["--tokens-b", csv(second["prompt_ids"]), "--decode-b", csv(second["forced_ids"]),
                     "--out-a1", str(plans[0][2]), "--out-b", str(plans[1][2]), "--out-a2", str(plans[2][2])]
        else:
            args += ["--out", str(plans[0][2])]
        used = int(sensor.read_text().strip())
        if not 0 <= used < paired.VRAM_IDLE_LIMIT:
            raise ValueError(f"{arm} {group}: GPU not idle ({used} bytes)")
        stdout, stderr = p / "stdout", p / "stderr"
        with stdout.open("wb") as sout, stderr.open("wb") as serr:
            result = subprocess.run(args, env=env | (OWNER_ENV if arm == "owner" else {}),
                                    stdin=subprocess.DEVNULL, stdout=sout, stderr=serr,
                                    timeout=timeout, check=False)
        if result.returncode:
            raise ValueError(f"{arm} {group} exited {result.returncode}; see {stderr}")
        if paired.identity(exe) != exe_id or paired.identity(model) != model_id:
            raise ValueError("executable or model changed across replay")
        evidence = check_process(stdout, stderr, plans, warm=warm, owner=arm == "owner", experts=experts)
        evidence["argv"] = args
        evidence["vram_used_before_bytes"] = used
        return evidence

    try:
        all_fingerprints = set()
        for arm in ("native", "owner"):
            result = report["arms"][arm] = {}
            for group, cases, warm in (
                ("fresh-a1", [("A1", a)], False), ("fresh-b", [("B", b)], False),
                ("fresh-a2", [("A2", a)], False), ("warm", list(zip(ORDER, (a, b, a))), True),
            ):
                result[group] = execute(arm, group, cases, warm)
                all_fingerprints.add(result[group]["expert_fnv"])
                if len(all_fingerprints) != 1:
                    raise ValueError("expert-cache fingerprint changed across replay")
            result["mismatched"] = [
                label for label, group in zip(ORDER, ("fresh-a1", "fresh-b", "fresh-a2"))
                if result["warm"]["cases"][label]["sha256"] != result[group]["cases"][label]["sha256"]
            ]
            result["fresh_a_repeated"] = (result["fresh-a1"]["cases"]["A1"]["sha256"] ==
                                          result["fresh-a2"]["cases"]["A2"]["sha256"])
        if paired.digest(exe) != sha:
            raise ValueError("executable digest changed across replay")
        report["status"] = "pass" if all(item["fresh_a_repeated"] and not item["mismatched"]
                                       for item in report["arms"].values()) else "fail"
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "model", "a", "b", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--experts", required=True, type=int)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--vram-sensor", type=Path, default=paired.DEFAULT_SENSOR)
    p.add_argument("--rocm", type=Path, default=Path("/opt/rocm/core-10.2"))
    a = p.parse_args()
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        result = run(a.exe, a.model, a.a, a.b, a.out, a.vram_sensor, a.rocm, a.experts, a.timeout)
    except (OSError, ValueError) as exc:
        print(f"p1 resident: {exc}", file=sys.stderr)
        return 2
    print(f"{result['status'].upper()}: {a.out / 'result.json'}")
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return {"pass": 0, "fail": 1, "invalid": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
