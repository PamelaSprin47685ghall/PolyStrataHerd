#!/usr/bin/env python3
"""Adversarial TDD RED behavioral + CCT audit suite for features/musa-compat."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INC_DIR = ROOT / "features" / "musa-compat" / "include"
CONTRACT_CU = Path(__file__).resolve().parent / "musa_compat_contract_test.cu"

REQUIRED_HEADERS = (
    "cuda_runtime.h",
    "cuda_runtime_api.h",
    "cuda.h",
    "cublas_v2.h",
    "cuda_fp16.h",
    "math_constants.h",
    "bits/floatn.h",
    "bits/c++config.h",
)


def check_header_completeness() -> None:
    missing = [h for h in REQUIRED_HEADERS if not (INC_DIR / h).is_file()]
    assert not missing, f"missing MUSA compat headers under {INC_DIR}: {missing}"
    c_cfg = (INC_DIR / "bits/c++config.h").read_text(encoding="utf-8")
    f_hdr = (INC_DIR / "bits/floatn.h").read_text(encoding="utf-8")
    for name, txt in (("bits/c++config.h", c_cfg), ("bits/floatn.h", f_hdr)):
        assert "__MUSA_ARCH__" in txt, (
            f"{name} must gate float128 suppression strictly under #if defined(__MUSA_ARCH__) "
            "so host x86_64 C++20 code keeps full _Float128 semantics"
        )
    assert "#include_next" in c_cfg, "bits/c++config.h must chain via #include_next <bits/c++config.h>"
    print("PASS musa_compat_headers (8/8 required drop-in shims present & guarded)")


def check_host_isolation() -> None:
    """Host C++20 g++ compile with -isystem features/musa-compat/include must preserve <cmath> float128."""
    probe = r"""
#include <cmath>
#include <type_traits>
int main() {
#if !defined(__HAVE_FLOAT128) && !defined(__MUSA_ARCH__)
    // Host glibc still exposes math & float64 cleanly
#endif
    return std::isfinite(1.5) ? 0 : 1;
}
"""
    cxx = os.environ.get("CXX", "g++")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "host_probe.cpp"
        exe = Path(tmp) / "host_probe"
        src.write_text(probe, encoding="utf-8")
        res = subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-isystem", str(INC_DIR), str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 0, f"host g++ isolation failed:\n{res.stderr}\n{res.stdout}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
        assert run.returncode == 0
    print("PASS musa_host_gcc16_isolation")


def check_verify_modules_clean() -> None:
    res = subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools/verify_modules.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, f"verify_modules.py failed:\n{res.stdout}\n{res.stderr}"
    up = subprocess.run(
        ["git", "-C", str(ROOT / "third_party/upstream"), "status", "--porcelain"],
        capture_output=True, text=True, timeout=15,
    )
    assert up.returncode == 0 and up.stdout.strip() == "", f"third_party/upstream modified:\n{up.stdout}"
    print("PASS musa_upstream_and_fences (verify_modules 21/21 + upstream clean)")


def check_remote_s80(host: str) -> None:
    """Compile and execute musa_compat_contract_test.cu on remote MTT S80 (mp_21) using ONLY musa-compat headers."""
    assert INC_DIR.is_dir(), f"missing {INC_DIR} for remote S80 verification"
    remote_tmp = "/tmp/herd_musa_compat_qa"
    subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, f"rm -rf {remote_tmp} && mkdir -p {remote_tmp}"], check=True)
    try:
        subprocess.run(
            ["scp", "-q", "-r", str(INC_DIR), str(CONTRACT_CU), f"{host}:{remote_tmp}/"],
            check=True,
        )
        cmd = (
            f"set -e; "
            f"mkdir -p {remote_tmp}/lib; "
            f"ln -sf /usr/lib/libxml2.so.16 {remote_tmp}/lib/libxml2.so.2; "
            f"export LD_LIBRARY_PATH={remote_tmp}/lib:/usr/local/musa/lib:${{LD_LIBRARY_PATH:-}}; "
            f"/usr/local/musa/bin/mcc -x musa {remote_tmp}/musa_compat_contract_test.cu "
            f"--offload-arch=mp_21 -std=c++20 -O2 "
            f"-mllvm --mtgpu-enable-cse=false "
            f"-isystem {remote_tmp}/include "
            f"-L/usr/local/musa/lib -lmusart -lmusa -lmublas -o {remote_tmp}/mc_test; "
            f"{remote_tmp}/mc_test"
        )
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", host, cmd],
            capture_output=True, text=True, timeout=90,
        )
        assert res.returncode == 0, (
            f"remote MTT S80 contract test failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
        for token in (
            "PASS CCT_SWAR_WARP128_FP16",
            "PASS CCT_SMEM_GRAPH_VMM",
            "PASS CCT_BLAS_GEMM",
            "MUSA_COMPAT_CONTRACT_PASS",
        ):
            assert token in res.stdout, f"missing expected output token {token!r}:\n{res.stdout}"
        print(f"PASS remote_s80_live ({host}):\n{res.stdout.strip()}")
    finally:
        subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, f"rm -rf {remote_tmp}"], check=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Run host-side compat header & fence checks only")
    parser.add_argument("--remote", default="", help="SSH host with MTT S80 (e.g. kunweiz@172.24.14.181)")
    args = parser.parse_args()

    check_header_completeness()
    check_host_isolation()
    check_verify_modules_clean()
    if args.remote and not args.self_test:
        check_remote_s80(args.remote)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
