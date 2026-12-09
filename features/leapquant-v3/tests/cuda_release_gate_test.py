#!/usr/bin/env python3
"""Adversarial CUDA release-gate checks for LeapQuant.

Real mode targets the production strata-poly image.  Self-test uses a fake
executable and never touches a GPU.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


class CheckError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}


def run(exe: Path, model: Path, *, rank: str, window: str, leap: str = "1",
        modules: str = "leapquant-v3", extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = clean_env()
    env.update(
        HERD_MODULES=modules,
        HERD_LEAP=leap,
        HERD_LEAP_RANK=rank,
        HERD_LEAP_WINDOW=window,
        HERD_SEAM_TRACE="1",
        STRATA_GPU_EXPERTS="1024",
    )
    if extra_env:
        env.update(extra_env)
    args = [
        str(exe), "--model", str(model), "--tokens", "1,2", "--max-new", "1",
        "--max-context", "64", "--prompt-batch", "32", "--kv", "q8_0",
        "--window", "1", "--no-graphs", "--no-draft", "--lookup", "0",
        "--threads", "2", "--vram-reserve-mib", "512",
    ]
    return subprocess.run(args, env=env, text=True, capture_output=True, timeout=30)


def check_allowed(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode == 0, f"{label}: expected success, got {result.returncode}\n{result.stderr[-2000:]}")
    require("compact stride active" in result.stderr or "sigmoid GDN compact state active" in result.stderr,
            f"{label}: no real compact-stride installation trace")
    require("failed the logits quality gate" not in result.stderr, f"{label}: allowed config was rejected")


def check_quality_rejected(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode != 0, f"{label}: expected nonzero exit")
    require("failed the logits quality gate" in result.stderr, f"{label}: missing named quality refusal")
    require(not result.stdout.strip(), f"{label}: refusal produced stdout")


def check_invalid(result: subprocess.CompletedProcess[str], label: str, key: str) -> None:
    require(result.returncode != 0, f"{label}: expected nonzero exit")
    require(f"invalid {key}" in result.stderr, f"{label}: missing invalid-{key} diagnostic")
    require(not result.stdout.strip(), f"{label}: invalid config produced stdout")


def real_mode(exe: Path, model: Path) -> None:
    require(exe.is_file(), f"executable not found: {exe}")
    require(model.is_file(), f"model not found: {model}")
    # Constrained combinatorial table: [rank, window, leap, modules, extra, expect_kind, expect_key]
    table = [
        ("abc", "4", "0", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
        ("0", "0", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
        ("0", "17", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
        ("0", "abc", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
        ("-1", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
        ("5", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
        ("abc", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
        ("0", "4", "2", "leapquant-v3", {}, "invalid", "HERD_LEAP"),
        ("0", "4", "1", "leapquant-v3", {}, "allow", ""),
        ("4", "16", "1", "leapquant-v3", {}, "allow", ""),
        ("0", "16", "1", "leapquant-v3", {}, "allow", ""),
        ("2", "4", "1", "leapquant-v3", {}, "allow", ""),
        ("4", "16", "1", "turboquant-kv,leapquant-v3", {"HERD_TQ_KV": "saw4k4v"}, "allow", ""),
    ]
    for rank, window, leap, mods, extra, kind, key in table:
        res = run(exe, model, rank=rank, window=window, leap=leap, modules=mods, extra_env=extra)
        label = f"mods={mods}/leap={leap}/r={rank}/w={window}"
        if kind == "allow":
            check_allowed(res, label)
        else:
            check_invalid(res, label, key)
    print(f"LEAP_CUDA_RELEASE_GATE_PASS cases={len(table)}")


FAKE_EXE = r'''#!/usr/bin/env python3
import os
import sys

leap = os.environ.get("HERD_LEAP", "")
rank = os.environ.get("HERD_LEAP_RANK", "")
window = os.environ.get("HERD_LEAP_WINDOW", "")
mods = os.environ.get("HERD_MODULES", "")
if leap not in {"", "0", "1", "on", "off", "none"}:
    print(f"leapquant: invalid HERD_LEAP='{leap}' (expected 0/1/on/off/none)", file=sys.stderr)
    raise SystemExit(134)
if rank not in {"0", "1", "2", "3", "4"}:
    print(f"leapquant: invalid HERD_LEAP_RANK='{rank}' (expected integer in [0, 4])", file=sys.stderr)
    raise SystemExit(134)
if window not in {str(i) for i in range(1, 17)}:
    print(f"leapquant: invalid HERD_LEAP_WINDOW='{window}' (expected integer in [1, 16])", file=sys.stderr)
    raise SystemExit(134)
print(f"[herd-leapquant] compact stride active: rank={rank} window={window} mods={mods}", file=sys.stderr)
raise SystemExit(0)
'''


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="leap-release-gate-") as tmp:
        exe = Path(tmp) / "fake-strata-poly"
        exe.write_text(FAKE_EXE)
        exe.chmod(0o755)
        model = Path(tmp) / "fake-sage.gguf"
        model.write_bytes(b"GGUF")
        table = [
            ("abc", "4", "0", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
            ("0", "0", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
            ("0", "17", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
            ("0", "abc", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_WINDOW"),
            ("-1", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
            ("5", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
            ("abc", "4", "1", "leapquant-v3", {}, "invalid", "HERD_LEAP_RANK"),
            ("0", "4", "2", "leapquant-v3", {}, "invalid", "HERD_LEAP"),
            ("0", "4", "1", "leapquant-v3", {}, "allow", ""),
            ("4", "16", "1", "leapquant-v3", {}, "allow", ""),
            ("0", "16", "1", "leapquant-v3", {}, "allow", ""),
            ("2", "4", "1", "leapquant-v3", {}, "allow", ""),
            ("4", "16", "1", "turboquant-kv,leapquant-v3", {"HERD_TQ_KV": "saw4k4v"}, "allow", ""),
        ]
        for rank, window, leap, mods, extra, kind, key in table:
            res = run(exe, model, rank=rank, window=window, leap=leap, modules=mods, extra_env=extra)
            label = f"self mods={mods}/leap={leap}/r={rank}/w={window}"
            if kind == "allow":
                check_allowed(res, label)
            else:
                check_invalid(res, label, key)
    print(f"LEAP_CUDA_RELEASE_GATE_SELF_TEST_PASS cases={len(table)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", nargs="?", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            return 0
        if args.exe is None or args.model is None:
            parser.error("real mode requires <strata-poly-exe> and --model <gguf>")
        real_mode(args.exe.resolve(), args.model.resolve())
        return 0
    except (CheckError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
