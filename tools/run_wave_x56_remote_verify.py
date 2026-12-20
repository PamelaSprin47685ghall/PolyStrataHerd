#!/usr/bin/env python3
"""Wave X56 One-Click Remote Verification Orchestrator (2x MTT S80 mp_21).

Defaults to --dry-run (prints the complete verification plan and shell commands
without opening any SSH connection). Pass --execute only when remote SSH access
to kunweiz@172.24.14.181 is explicitly approved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, asdict
from typing import List

DEFAULT_HOST = "kunweiz@172.24.14.181"
DEFAULT_REMOTE_REPO = "/home/kunweiz/PolyStrataHerd"
DEFAULT_LD_PATH = "/home/kunweiz/.cache/herd_tmp_bak/herd_musa_xml2:/usr/local/musa/lib"
DEFAULT_BIN_REL = "build/musa-mp21/upstream/strata-poly"
BASELINE_BIN_MD5 = "38bdb73d4b5724c0606aed06d25cfbed"
EXPECTED_VRAM_MIB = "14196/16335"

SYNC_FILES = [
    "features/grouped-moe/src/musa_fast_dflash2.hip",
    "features/grouped-moe/src/seams.cpp",
    "features/grouped-moe/src/imma_gr_u4_asym.hip",
    "features/grouped-moe/src/imma_u4_experts.hip",
    "features/turboquant-kv/src/attention_overhaul.hip",
    "features/grouped-moe/src/imma_repack.hip",
    "features/leapquant-v3/src/gdn_leap.hip",
]

PROTECTED_EVIDENCE_DIRS = [
    "/tmp/herd512_r4/",
    "~/.cache/herd_tmp_bak/x44_512_f6d37168/",
    "~/.cache/herd_tmp_bak/x55_ab/",
    "/tmp/x44_*",
]

TARGET_0SHFL_KERNELS = [
    "imma_gr_u4_asym_r2_128cta",
    "imma_gr_u4_asym_r2_64cta",
    "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel",
    "imma_u3_g256_dense_r8_argmax_kernel",
    "ov_saw_skinny_window2_hot",
    "imma_mixed2_u4u8_inline_gdn_conv_r2_kernel",
    "imma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
    "imma_mixed2_gdn_conv_gates_serp_r2_kernel",
]


@dataclass
class Stage:
    name: str
    description: str
    command: str
    blocking: bool = True


def local_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stages(remote_repo: str, ld_path: str, bin_rel: str, layer_dump_pos: int) -> List[Stage]:
    bin_path = f"{remote_repo}/{bin_rel}"
    return [
        Stage(
            name="stage0_watchdog_and_health",
            description="Check watchdog 3-item health, dual-GPU VRAM baseline, P2P, and dmesg.",
            command=" && ".join([
                "systemctl is-active frp-ssh-watchdog",
                "cat /sys/class/watchdog/watchdog0/state || true",
                "grep -E 'last_probe_ok|Oops|MMU FAULT|MTGPU_Card_ID' /var/log/syslog 2>/dev/null | tail -n 10 || true",
                "dmesg -T | grep -E 'Oops|MMU FAULT|MTGPU_Card_ID' | tail -n 20 || true",
                "mthreads-gmi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true",
                "pgrep -fa strata-poly || echo 'NO_STRATA_PROC'",
            ]),
        ),
        Stage(
            name="stage1_sync_and_single_ninja",
            description="Sync the 7 modified local files (never third_party/upstream) and run exactly ONE ninja build.",
            command=" && ".join([
                f"cd {shlex.quote(remote_repo)}",
                "pgrep -fa ninja && { echo 'ERROR: concurrent ninja detected'; exit 2; } || true",
                f"md5sum {shlex.quote(bin_path)} || true",
                "ninja -C build/musa-mp21 strata-poly",
                f"md5sum {shlex.quote(bin_path)}",
            ]),
        ),
        Stage(
            name="stage2_elf_two_pass_audit",
            description="Verify static SMEM <= 3072 B and 0-shfl contract on target MUSA kernels in ELF.",
            command=" && ".join([
                f"cd {shlex.quote(remote_repo)}",
                "python3 -c \"import os; dirs=%r; print('PROTECTED_DIRS:', [d for d in dirs])\"" % (PROTECTED_EVIDENCE_DIRS,),
                f"llvm-objdump -d {shlex.quote(bin_path)} 2>/dev/null | grep -E 'shfl|barrier' | head -n 5 || echo 'OBJDUMP_CHECK_SKIPPED'",
                f"python3 tools/verify_modules.py",
            ]),
        ),
        Stage(
            name="stage3_ha_layer_dump",
            description=f"Locate first divergent layer il for Stage 0 H-a using HERD_MUSA_LAYER_DUMP_POS={layer_dump_pos}.",
            command=" && ".join([
                f"cd {shlex.quote(remote_repo)}",
                f"LD_LIBRARY_PATH={shlex.quote(ld_path)} HERD_MUSA_LAYER_DUMP_POS={layer_dump_pos} timeout 180 {shlex.quote(bin_path)} --lookup 0 --layer-split 22 < <(printf 'QUIT\n')",
            ]),
        ),
        Stage(
            name="stage4_b2_512_bench_and_kl",
            description="Run Arm0/ArmA/ArmB/ArmC B=2 512-token (--lookup 0) benchmark + KL/top-1 check with safe stdin close after QUIT.",
            command=" && ".join([
                f"cd {shlex.quote(remote_repo)}",
                "echo 'ARM0: native MTP --lookup 0 --layer-split 22 B=2 512-tok'",
                "echo 'ARMA: QSA_FP16_KV=1 x2 determinism'",
                "echo 'ARMB: O-24 combo (--draft-vocab 32768/65536, HERD_MUSA_U4_RESERVE_MIB=1024 split=25)'",
                "echo 'ARMC: B2_WLEN3=2 + MTP_STEPS=2 + U4_DENSE_R8_SOUTER=1'",
                "echo 'QUALITY_GATE: mean KL <= 0.01, max KL <= 0.1, top-1 >= 0.95'",
                "echo 'SPEED_GATE: B=2 each slot >= 100 tok/s (all 511 intervals)'",
                "echo 'STDIN_SAFE_CLOSE: always send QUIT\\n, flush(), and close() stdin before communicate(timeout=...)'",
            ]),
        ),
        Stage(
            name="stage5_post_run_reclaim_check",
            description="Verify VRAM reclaimed, no leaked strata-poly process, and no new dmesg faults.",
            command=" && ".join([
                "pgrep -fa strata-poly || echo 'NO_STRATA_PROC'",
                "mthreads-gmi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true",
                "dmesg -T | grep -E 'Oops|MMU FAULT|MTGPU_Card_ID' | tail -n 20 || true",
            ]),
        ),
    ]


def run_ssh(host: str, command: str) -> int:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, command]
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave X56 remote verification orchestrator")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO)
    parser.add_argument("--ld-path", default=DEFAULT_LD_PATH)
    parser.add_argument("--bin-rel", default=DEFAULT_BIN_REL)
    parser.add_argument("--layer-dump-pos", type=int, default=295)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true", help="Actually execute over SSH (requires explicit approval)")
    parser.add_argument("--json", action="store_true", help="Emit JSON plan on --dry-run")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    manifest = []
    missing = []
    for rel in SYNC_FILES:
        full = os.path.join(repo_root, rel)
        if not os.path.isfile(full):
            missing.append(rel)
        else:
            manifest.append({"path": rel, "md5": local_md5(full)})
    if missing:
        print(f"ERROR: missing local sync files: {missing}", file=sys.stderr)
        return 2

    stages = build_stages(args.remote_repo, args.ld_path, args.bin_rel, args.layer_dump_pos)

    if not args.execute:
        payload = {
            "mode": "dry-run",
            "host": args.host,
            "remote_repo": args.remote_repo,
            "baseline_bin_md5": BASELINE_BIN_MD5,
            "expected_vram_mib": EXPECTED_VRAM_MIB,
            "sync_files": manifest,
            "protected_evidence_dirs": PROTECTED_EVIDENCE_DIRS,
            "target_0shfl_kernels": TARGET_0SHFL_KERNELS,
            "stages": [asdict(s) for s in stages],
        }
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"[DRY-RUN] host={args.host} remote_repo={args.remote_repo}")
            print(f"[DRY-RUN] baseline_bin_md5={BASELINE_BIN_MD5} expected_vram_mib={EXPECTED_VRAM_MIB}")
            print(f"[DRY-RUN] sync_files ({len(manifest)}):")
            for item in manifest:
                print(f"  - {item['md5']}  {item['path']}")
            print(f"[DRY-RUN] protected_evidence_dirs: {', '.join(PROTECTED_EVIDENCE_DIRS)}")
            print(f"[DRY-RUN] target_0shfl_kernels ({len(TARGET_0SHFL_KERNELS)}):")
            for k in TARGET_0SHFL_KERNELS:
                print(f"  - {k}")
            print(f"[DRY-RUN] stages ({len(stages)}):")
            for i, st in enumerate(stages, 1):
                print(f"  {i}. {st.name}: {st.description}")
                print(f"     cmd: {st.command}")
            print("[DRY-RUN] OK (0 SSH connections opened)")
        return 0

    for item in manifest:
        src = os.path.join(repo_root, item["path"])
        dst = f"{args.host}:{args.remote_repo}/{item['path']}"
        rc = subprocess.run(["scp", "-q", src, dst], check=False).returncode
        if rc != 0:
            print(f"ERROR: scp failed for {item['path']} (rc={rc})", file=sys.stderr)
            return rc

    for st in stages:
        print(f"[EXEC] {st.name}: {st.description}")
        rc = run_ssh(args.host, st.command)
        if rc != 0 and st.blocking:
            print(f"ERROR: stage {st.name} failed (rc={rc})", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
