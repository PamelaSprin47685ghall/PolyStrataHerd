#!/usr/bin/env python3
"""Adversarial CUDA release-gate checks for YaRN RoPE.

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


def run(exe: Path, model: Path, *, factor: str) -> subprocess.CompletedProcess[str]:
    env = clean_env()
    env.update(
        HERD_MODULES="yarn-rope",
        HERD_YARN_FACTOR=factor,
        HERD_SEAM_TRACE="1",
        STRATA_GPU_EXPERTS="1024",
    )
    args = [
        str(exe), "--model", str(model), "--tokens", "1,2", "--max-new", "1",
        "--max-context", "64", "--prompt-batch", "32", "--kv", "q8_0",
        "--window", "1", "--no-graphs", "--no-draft", "--lookup", "0",
        "--threads", "2", "--vram-reserve-mib", "512",
    ]
    return subprocess.run(args, env=env, text=True, capture_output=True, timeout=30)


def check_allowed(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode == 0, f"{label}: expected success, got {result.returncode}\n{result.stderr[-2000:]}")
    require("yarn-rope:" in result.stderr and "factor=" in result.stderr,
            f"{label}: missing real YaRN installation trace")
    require("failed the logits quality gate" not in result.stderr, f"{label}: allowed factor was rejected")


def check_quality_rejected(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode != 0, f"{label}: expected nonzero exit")
    require("failed the logits quality gate" in result.stderr, f"{label}: missing named quality refusal")
    require(not result.stdout.strip(), f"{label}: refusal produced stdout")


def check_inkling_rejected(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode != 0, f"{label}: expected nonzero exit")
    require("learned relative position bias" in result.stderr, f"{label}: missing Inkling-specific refusal")
    require(not result.stdout.strip(), f"{label}: Inkling refusal produced stdout")


def check_invalid(result: subprocess.CompletedProcess[str], label: str) -> None:
    require(result.returncode != 0, f"{label}: expected nonzero exit")
    require("must be > 1" in result.stderr or "must be a finite number" in result.stderr,
            f"{label}: missing invalid-factor diagnostic")
    require(not result.stdout.strip(), f"{label}: invalid factor produced stdout")


def real_mode(exe: Path, model: Path) -> None:
    require(exe.is_file(), f"executable not found: {exe}")
    require(model.is_file(), f"model not found: {model}")
    for factor in ("1.25", "1.5", "2"):
        check_allowed(run(exe, model, factor=factor), f"factor={factor}")
    for factor in ("1", "-1", "abc", "nan"):
        check_invalid(run(exe, model, factor=factor), f"factor={factor}")
    print("YARN_CUDA_RELEASE_GATE_PASS")


FAKE_EXE = r'''#!/usr/bin/env python3
import math
import os
import sys

raw = os.environ.get("HERD_YARN_FACTOR", "")
model = " ".join(sys.argv[1:]).lower()
try:
    factor = float(raw)
except ValueError:
    print("yarn-rope: HERD_YARN_FACTOR must be a finite number", file=sys.stderr)
    raise SystemExit(134)
if not math.isfinite(factor):
    print("yarn-rope: HERD_YARN_FACTOR must be a finite number", file=sys.stderr)
    raise SystemExit(134)
if factor <= 1.0:
    print("yarn-rope: HERD_YARN_FACTOR must be > 1 with a representable reciprocal", file=sys.stderr)
    raise SystemExit(134)
if "inkling" in model:
    print("yarn-rope: Inkling2 target uses learned relative position bias, not RoPE; leave HERD_YARN_FACTOR unset", file=sys.stderr)
    raise SystemExit(1)
arch = "qwen4exp" if "qwen4" in model else "qwen35moe"
print(f"[herd] yarn-rope: {arch} factor={factor:.4f} orig_ctx=262144 freq_base=10000000 n_rot=64 corr=[14, 22]", file=sys.stderr)
raise SystemExit(0)
'''


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="yarn-release-gate-") as tmp:
        exe = Path(tmp) / "fake-strata-poly"
        exe.write_text(FAKE_EXE)
        exe.chmod(0o755)
        sage = Path(tmp) / "fake-sage.gguf"
        sage.write_bytes(b"GGUF")
        inkling = Path(tmp) / "fake-inkling.gguf"
        inkling.write_bytes(b"GGUF")
        for factor in ("1.25", "1.5", "2"):
            check_allowed(run(exe, sage, factor=factor), f"self factor={factor}")
        check_inkling_rejected(run(exe, inkling, factor="1.25"), "self Inkling")
        qwen4 = Path(tmp) / "fake-qwen4.gguf"
        qwen4.write_bytes(b"GGUF")
        for factor in ("1.25", "1.5", "2"):
            check_allowed(run(exe, qwen4, factor=factor), f"self Qwen4 factor={factor}")
        for factor in ("1", "-1", "abc", "nan"):
            check_invalid(run(exe, sage, factor=factor), f"self factor={factor}")
    print("YARN_CUDA_RELEASE_GATE_SELF_TEST_PASS cases=12")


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
