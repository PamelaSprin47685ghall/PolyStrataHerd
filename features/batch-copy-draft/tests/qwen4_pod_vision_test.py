#!/usr/bin/env python3
"""Verify Qwen4 prefill-over-decode preemption, image fallback, and RX6800 config invariants."""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def check_rx6800_config_invariants() -> None:
    cfg_path = REPO_ROOT / "configs" / "strata-qwen4-rx6800.json"
    srv_path = REPO_ROOT / "scripts" / "serve-qwen4-rx6800.sh"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = cfg["args"]

    def arg_val(flag: str) -> str:
        idx = args.index(flag)
        return args[idx + 1]

    assert arg_val("--max-context") == "1048576", args
    assert int(arg_val("--batch")) == 4, args
    assert arg_val("--kv") == "q8_0", args
    assert int(arg_val("--lookup")) >= 1, args
    for forbidden in ("--no-graphs", "--no-draft", "--kv-resident", "--split", "--dump"):
        assert forbidden not in args, (forbidden, args)
    if "--prompt-batch" in args:
        assert int(arg_val("--prompt-batch")) >= int(arg_val("--batch")), args
    assert arg_val("--vram-reserve-mib") == "256", args
    assert arg_val("--expert-gpu-reserve-mib") == "0", args
    assert arg_val("--ram-experts-mib") == "0", args
    assert arg_val("--conversation-cache-mib") == "1024", args

    vis = cfg["vision"]
    assert vis["gpu"] is False, vis
    assert Path(vis["exe"]).name == "strata-vision", vis

    srv_text = srv_path.read_text(encoding="utf-8")
    for mod in (
        "turboquant-kv",
        "leapquant-v3",
        "grouped-moe",
        "batch-copy-draft",
        "resident-trim",
        "stable-checkpoint",
    ):
        assert mod in srv_text, f"missing module {mod} in serve script"
    for needle in (
        'PORT="${QWEN4_PORT:-8080}"',
        'HERD_TQ_KV="${HERD_TQ_KV:-saw4k4v}"',
        'HERD_BFLA="${HERD_BFLA:-1}"',
        'HERD_HACHI="${HERD_HACHI:-1}"',
        'HERD_LEAP="${HERD_LEAP:-1}"',
        'HERD_PREFILL_OVER_DECODE="${HERD_PREFILL_OVER_DECODE:-1}"',
        'HERD_YARN_FACTOR="${HERD_YARN_FACTOR:-none}"',
    ):
        assert needle in srv_text, f"missing {needle} in serve script"


def probe_available_modules(exe: str) -> set[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(HERD_MODULES="all", HERD_SEAM_TRACE="1", HERD_TQ_KV="saw4k4v", HERD_LEAP="1")
    res = subprocess.run([exe, "--help"], env=env, capture_output=True, text=True, timeout=15)
    mods = set(re.findall(r"module=([a-z0-9-]+)", res.stderr))
    if "stable-checkpoint" in res.stderr:
        mods.add("stable-checkpoint")
    return mods


def run_pod_case(exe: str, model: str, case: dict) -> dict[int, list[int]]:
    prompts = [",".join(str(16 + ((i + s) % 8)) for i in range(64 if s < 2 else 140))
               for s in range(case["batch"])]
    shared = ",".join(str(16 + (i % 8)) for i in range(96))
    if case["use_bco"]:
        prompts[-1] = shared + "," + ",".join(str(16 + ((i + 3) % 8)) for i in range(32))
        prompts[-2] = shared + "," + ",".join(str(16 + ((i + 5) % 8)) for i in range(40))

    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(
        HERD_MODULES=case["modules"],
        HERD_PREFILL_OVER_DECODE=case["pod"],
        HERD_SEAM_TRACE="1",
        HERD_BATCH_COPY_TRACE="1",
    )
    if case.get("extra_env"):
        env.update(case["extra_env"])
    cmd = [
        exe, "--model", model, "--serve",
        "--batch", str(case["batch"]), "--max-context", "8192",
        "--kv", "q8_0", "--vram-reserve-mib", "256",
        "--expert-gpu-reserve-mib", "0", "--ram-experts-mib", "0",
        "--lookup", "3",
    ]
    tokens: dict[int, list[int]] = {s: [] for s in range(case["batch"])}
    with tempfile.TemporaryFile(mode="w+") as stderr, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env,
    ) as proc:
        q: queue.Queue[str | None] = queue.Queue()

        def pump():
            for line in proc.stdout:
                q.put(line)
            q.put(None)

        t = threading.Thread(target=pump, daemon=True)
        t.start()

        def next_line(timeout=120, allow_err=False):
            line = q.get(timeout=timeout)
            assert line is not None, (case["name"], "strata-poly exited prematurely")
            if not allow_err:
                assert not line.startswith("ERR "), (case["name"], f"engine error: {line}")
            return line.strip()

        failed = False
        try:
            ready_timeout = int(os.environ.get("HERD_QWEN4_READY_TIMEOUT", "600"))
            while not next_line(timeout=ready_timeout).startswith("READY "):
                pass

            active_init = case["active_decode"]
            pending_t: int | None = None
            done: set[int] = set()
            for s in range(active_init):
                proc.stdin.write(f"BGEN {s} 64 temperature=0 {prompts[s]}\n")
            proc.stdin.flush()

            admitted_init: set[int] = set()
            while len(admitted_init) < active_init or any(len(tokens[s]) < 3 for s in range(active_init)):
                parts = next_line().split()
                if parts[0] == "T":
                    pending_t = int(parts[1])
                elif parts[0] == "BADM":
                    slot = int(parts[1])
                    assert parts[2] == "1" and pending_t is not None, (case["name"], parts)
                    tokens[slot].append(pending_t)
                    pending_t = None
                    admitted_init.add(slot)
                elif parts[0] == "BT":
                    tokens[int(parts[1])].append(int(parts[2]))
                elif parts[0] == "BDONE":
                    done.add(int(parts[1]))

            while not q.empty():
                item = q.get_nowait()
                if item and item.startswith("BT "):
                    parts = item.split()
                    tokens[int(parts[1])].append(int(parts[2]))
                elif item and item.startswith("BDONE "):
                    done.add(int(item.split()[1]))

            if case["mid_geni_error"]:
                # Inject failing GENI while slot(s) are mid-decode; PrefillGuard MUST reset on failure.
                proc.stdin.write("GENI 1 image_pad=248056 /nonexistent_pod_img.emb 1,2,3\n")
                proc.stdin.flush()
                while True:
                    line = next_line(timeout=30, allow_err=True)
                    if line.startswith("ERR "):
                        break
                    if line.startswith("BT "):
                        parts = line.split()
                        tokens[int(parts[1])].append(int(parts[2]))
                    elif line.startswith("BDONE "):
                        done.add(int(line.split()[1]))

            # Inject remaining prefill slot(s) while active_init decode slots are live.
            if case["use_bco"]:
                proc.stdin.write(f"BCO {case['batch'] - 1} {prompts[-1]}\n")
            inject_slot = active_init
            proc.stdin.write(f"BGEN {inject_slot} 16 temperature=0 {prompts[inject_slot]}\n")
            proc.stdin.flush()

            prefill_started = False
            leaks = 0
            admitted_inj = False
            while not admitted_inj:
                parts = next_line().split()
                if parts[0] == "RESUME":
                    prefill_started = True
                elif parts[0] == "T":
                    pending_t = int(parts[1])
                elif parts[0] == "BADM" and int(parts[1]) == inject_slot:
                    assert parts[2] == "1" and pending_t is not None, (case["name"], parts)
                    tokens[inject_slot].append(pending_t)
                    pending_t = None
                    admitted_inj = True
                elif parts[0] == "BT":
                    slot = int(parts[1])
                    tokens[slot].append(int(parts[2]))
                    if prefill_started and slot < active_init:
                        leaks += 1
                elif parts[0] == "BDONE":
                    done.add(int(parts[1]))

            for s in range(inject_slot + 1, case["batch"]):
                proc.stdin.write(f"BGEN {s} 16 temperature=0 {prompts[s]}\n")
            proc.stdin.flush()

            while len(done) < case["batch"]:
                parts = next_line().split()
                if parts[0] == "T":
                    pending_t = int(parts[1])
                elif parts[0] == "BADM":
                    slot = int(parts[1])
                    assert parts[2] == "1" and pending_t is not None, (case["name"], parts)
                    tokens[slot].append(pending_t)
                    pending_t = None
                elif parts[0] == "BT":
                    tokens[int(parts[1])].append(int(parts[2]))
                elif parts[0] == "BDONE":
                    done.add(int(parts[1]))

            if case["pod"] == "1":
                assert leaks == 0, (case["name"], f"leaked {leaks} decode tokens during prefill")

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
            assert proc.wait(timeout=60) == 0, case["name"]
            t.join(timeout=20)
            stderr.seek(0)
            err = stderr.read()
            if case["pod"] == "1":
                paused_msg = f"[herd] prefill over decode: prefill active (paused {active_init} decode slot(s))"
                assert paused_msg in err, (case["name"], paused_msg, err)
                assert "[herd] prefill over decode: prefill complete, resuming decode" in err, (case["name"], err)
                assert "SVE1 image prompts are incompatible with batch copy" not in err, err
            else:
                assert "[herd] prefill over decode: prefill active" not in err, (case["name"], err)
        except BaseException:
            failed = True
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(f"[{case['name']}] WARNING: SIGTERM did not exit in 30s (skipping SIGKILL)",
                          file=sys.stderr, flush=True)
            if failed:
                stderr.seek(0)
                print(f"[{case['name']}] stderr on failure:\n{stderr.read()[-8000:]}",
                      file=sys.stderr, flush=True)
    return tokens


def run_qwen4_pod_and_image_guard(exe: str, model: str) -> int:
    avail = probe_available_modules(exe)
    # Constrained Combinatorial Testing: [pod, batch, active_decode, use_bco, mid_geni_error, modules]
    cases = [
        # 1. Error-prone first: mid-decode failing GENI MUST NOT wedge PrefillGuard.
        {"name": "pod1_b2_mid_geni_error_recovery", "pod": "1", "batch": 2, "active_decode": 1,
         "use_bco": False, "mid_geni_error": True, "modules": "batch-copy-draft"},
        # 2. POD=0 control on identical batch=2 geometry -> exact token parity.
        {"name": "pod0_b2_control", "pod": "0", "batch": 2, "active_decode": 1,
         "use_bco": False, "mid_geni_error": False, "modules": "batch-copy-draft"},
        # 3. batch=4 multi-slot active decode (2 slots) + BCO co-prefix prefill preemption.
        {"name": "pod1_b4_multislot_bco", "pod": "1", "batch": 4, "active_decode": 2,
         "use_bco": True, "mid_geni_error": False, "modules": "batch-copy-draft"},
    ]
    ortho_mods = [m for m in ("grouped-moe", "batch-copy-draft", "resident-trim", "stable-checkpoint") if m in avail]
    if len(ortho_mods) > 1:
        cases.append({
            "name": "pod1_b4_orthogonal_stack", "pod": "1", "batch": 4, "active_decode": 2,
            "use_bco": True, "mid_geni_error": False, "modules": ",".join(ortho_mods),
        })

    outcomes = {c["name"]: run_pod_case(exe, model, c) for c in cases}
    assert outcomes["pod1_b2_mid_geni_error_recovery"] == outcomes["pod0_b2_control"], (
        "POD=1 (with mid-decode GENI error) diverged from POD=0 baseline")
    if "pod1_b4_orthogonal_stack" in outcomes:
        assert outcomes["pod1_b4_orthogonal_stack"] == outcomes["pod1_b4_multislot_bco"], (
            "Orthogonal module stack diverged from batch-copy-draft batch=4 baseline")
    print("PASS: qwen4 combinatorial prefill-over-decode + BCO + error-recovery + orthogonal stack verified")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        check_rx6800_config_invariants()
        print("QWEN4_POD_VISION_SELF_TEST_PASS")
        return 0
    if len(sys.argv) < 2:
        print("usage: qwen4_pod_vision_test.py <strata-poly-exe> [qwen4-model-path]")
        return 1
    exe = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else os.environ.get(
        "HERD_QWEN4_MODEL",
        "/home/kunweiz/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-merged.gguf",
    )
    if not Path(model).is_file():
        print("Qwen4 model not found; skipping GPU test")
        return 77
    check_rx6800_config_invariants()
    return run_qwen4_pod_and_image_guard(exe, model)


if __name__ == "__main__":
    sys.exit(main())
