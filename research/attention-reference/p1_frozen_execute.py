#!/usr/bin/env python3
"""Execute one externally pinned, private Sage P1 pair; never a panel pass.

Run this serial two-arm attempt asynchronously. Only the jykj GPU profile
(card1 VRAM sensor, HIP logical device 0) is supported by the CLI. The idle
sample admits each launch, not unrelated clients that start afterwards. A
private, trusted workspace and immutable single-file model are required.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import os
import stat
import subprocess
import sys

import p1_effective_receipt as effective
import p1_frozen_pair as frozen
import p1_logits_witness as witness

SCHEMA = "herd-p1-frozen-execution-v1"
GPU_SENSOR = Path("/sys/class/drm/card1/device/mem_info_vram_used")
ROCM = Path("/opt/rocm/core-10.2")
ROLES = ("control", "candidate")
SAW_MARKER = "P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1"


def pin_descriptor(stack, item):
    fd = os.open(item["path"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    stack.callback(os.close, fd)
    check_descriptor(fd, item)
    return fd


def check_descriptor(fd, item):
    info = os.fstat(fd)
    sig = frozen.signature(info)
    if (not stat.S_ISREG(info.st_mode) or any(item[k] != v for k, v in sig.items())
            or sig != frozen.signature(Path(item["path"]).lstat())):
        raise ValueError("verified executable or model identity changed")


def csv(ids):
    return ",".join(map(str, ids))


def execute(manifest, expected_sha256, episode, exe, model, out, *,
            timeout=300, sensor=GPU_SENSOR, rocm=ROCM):
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    plan = frozen.build_plan(manifest, expected_sha256, episode, exe, model)
    options = plan["expected_options"]
    if options["expert_profile_sha256"] is not None:
        raise ValueError("expert profile SHA-256 requires a verified full expert inventory")
    out = Path(out)
    out = out.parent.resolve() / out.name
    out.mkdir(mode=0o700)
    receipt = {"schema": SCHEMA, "status": "invalid", "formal_pass": False,
               "plan": plan, "arms": {}}
    try:
        ids = plan["teacher_forcing"]
        artifacts = plan["artifacts"]
        with ExitStack() as stack:
            ef = pin_descriptor(stack, artifacts["executable"])
            mf = pin_descriptor(stack, artifacts["model"])
            for role in ROLES:
                d = out / role
                d.mkdir(mode=0o700)
                stdout, stderr, logits = (d / name for name in ("stdout", "stderr", "logits.bin"))
                active = role == "candidate"
                args = [artifacts["executable"]["path"], "--model", f"/proc/self/fd/{mf}",
                        "--tokens", csv(ids["prompt_ids"]), "--decode", csv(ids["forced_ids"]),
                        "--out", str(logits)]
                # Allowlist: never pass ambient STRATA/HERD/HIP/LD settings.
                env = {"PATH": os.defpath, "LC_ALL": "C", "HOME": str(d),
                       "ROCM_PATH": str(rocm), "LD_LIBRARY_PATH": str(rocm / "lib"),
                       "HIP_VISIBLE_DEVICES": "0"} | plan["arms"][role]["engine_env"]
                check_descriptor(ef, artifacts["executable"])
                check_descriptor(mf, artifacts["model"])
                before = int(sensor.read_text(encoding="ascii"))
                if not 0 <= before < witness.VRAM_IDLE_LIMIT:
                    raise ValueError(f"{role}: expected idle GPU; observed {before} VRAM bytes")
                with stdout.open("xb") as so, stderr.open("xb") as se:
                    proc = subprocess.run(args, executable=f"/proc/self/fd/{ef}", pass_fds=(ef, mf),
                                          env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
                                          timeout=timeout, check=False)
                if proc.returncode:
                    raise ValueError(f"{role}: driver exited {proc.returncode}")
                check_descriptor(ef, artifacts["executable"])
                check_descriptor(mf, artifacts["model"])
                if not stat.S_ISREG(logits.lstat().st_mode):
                    raise ValueError(f"{role}: logits artifact is not a regular file")
                log = stderr.read_text(encoding="utf-8")
                options_seen = effective.verify_arm(log, role, options["gpu_experts"])
                if options_seen["effective"]["device"] != 0:
                    raise ValueError(f"{role}: expected HIP logical device 0")
                profiles = [line for line in log.splitlines() if line.startswith("P1_SAW_PROFILE")]
                if profiles != ([SAW_MARKER] if active else []):
                    raise ValueError(f"{role}: wrong SAW execution profile")
                arm = witness.check_arm(stdout, stderr, logits, ids, witness.VOCAB, active)
                arm["native_fine_spans"] = witness.fine_native_log(stderr, active)
                witness.tensor_log(stderr, False)
                witness.dense_k_log(stderr, False)
                receipt["arms"][role] = arm | options_seen | {"vram_before_bytes": before}
            pair = receipt["arms"]
            if pair["control"]["expert_set_fnv64"] != pair["candidate"]["expert_set_fnv64"]:
                raise ValueError("observed expert placement fingerprints differ")
            digests = {r: pair[r]["logits_sha256"] for r in ROLES}
            raw = [out / r / "logits.bin" for r in ROLES]
            metrics = witness.measure(*raw, witness.VOCAB, plan["expected_rows"], expected_sha256=digests)
            for role, blob in zip(ROLES, raw):
                actual, _ = frozen.read_bound(blob, lambda f: hashlib.file_digest(f, "sha256").hexdigest())
                if actual != digests[role]:
                    raise ValueError(f"{role}: output changed during measurement")
            check_descriptor(ef, artifacts["executable"])
            check_descriptor(mf, artifacts["model"])
        declaration = {k: plan[k] for k in ("episode_id", "episode_sha256", "selected_rows")}
        declaration |= {"logits_sha256": digests, "row_kl": metrics["row_kl"],
                        "row_top1_match": metrics["row_top1_match"]}
        receipt.update(status="pair-verified", metrics=metrics, declaration=declaration)
    except (OSError, ValueError, OverflowError, subprocess.TimeoutExpired) as exc:
        receipt["error"] = str(exc)
    witness.publish_result(out, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=300, help="seconds allowed per arm")
    args = parser.parse_args(argv)
    try:
        result = execute(args.manifest, args.expected_sha256, args.episode, args.exe, args.model,
                         args.out, timeout=args.timeout)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"frozen pair: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "formal_pass": False}))
    return 0 if result["status"] == "pair-verified" else 2


if __name__ == "__main__":
    sys.exit(main())
