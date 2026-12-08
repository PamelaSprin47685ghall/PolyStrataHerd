#!/usr/bin/env python3
"""Verify Qwen4 prefill-over-decode preemption, image fallback, and RX6800 config invariants."""

import json
import os
import queue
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
    assert arg_val("--batch") == "4", args
    assert arg_val("--kv") == "q8_0", args
    assert "--no-graphs" not in args, args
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


def run_qwen4_pod_and_image_guard(exe: str, model: str) -> int:
    # Real Qwen4-35B-A3B prompt tokens (non-periodic)
    p0 = ",".join(str(1000 + i * 7) for i in range(64))
    p1 = ",".join(str(5000 + i * 11) for i in range(160))

    for pod_flag in ("1", "0"):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
        env.update(
            HERD_MODULES="batch-copy-draft",
            HERD_PREFILL_OVER_DECODE=pod_flag,
            HERD_SEAM_TRACE="1",
            HERD_BATCH_COPY_TRACE="1",
        )
        cmd = [
            exe, "--model", model, "--serve",
            "--batch", "2", "--max-context", "8192",
            "--kv", "q8_0", "--vram-reserve-mib", "256",
            "--expert-gpu-reserve-mib", "0", "--ram-experts-mib", "0",
            "--lookup", "3",
        ]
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

            def next_line(timeout=120):
                line = q.get(timeout=timeout)
                assert line is not None, "strata-poly exited prematurely"
                assert not line.startswith("ERR "), f"engine error: {line}"
                return line.strip()

            try:
                while True:
                    if next_line(timeout=300).startswith("READY "):
                        break

                proc.stdin.write(f"BGEN 0 24 temperature=0 {p0}\n")
                proc.stdin.flush()

                bt0 = 0
                while bt0 < 3:
                    parts = next_line().split()
                    if parts[0] == "BT" and parts[1] == "0":
                        bt0 += 1

                while not q.empty():
                    item = q.get_nowait()
                    if item and item.startswith("BT 0 "):
                        bt0 += 1

                proc.stdin.write(f"BGEN 1 16 temperature=0 {p1}\n")
                proc.stdin.flush()

                prefill_started = False
                slot0_leaks = 0
                admitted_1 = False
                while not admitted_1:
                    parts = next_line().split()
                    if parts[0] == "RESUME":
                        prefill_started = True
                    elif parts[0] == "BADM" and parts[1] == "1":
                        assert parts[2] == "1", parts
                        admitted_1 = True
                    elif parts[0] == "BT" and parts[1] == "0" and prefill_started:
                        slot0_leaks += 1

                done = set()
                while len(done) < 2:
                    parts = next_line().split()
                    if parts[0] == "BDONE":
                        done.add(int(parts[1]))

                if pod_flag == "1":
                    assert slot0_leaks == 0, f"slot 0 leaked {slot0_leaks} tokens during prefill"
                    # Verify malformed/missing GENI file yields upstream file-open error rather than
                    # batch-copy-draft's old SVE1 parse_gen rejection.
                    proc.stdin.write("GENI 1 image_pad=248056 /nonexistent_pod_img.emb 1,2,3\n")
                    proc.stdin.flush()
                    err_line = q.get(timeout=30)
                    assert err_line is not None and err_line.startswith("ERR "), err_line

                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                t.join(timeout=20)
                stderr.seek(0)
                err = stderr.read()
                if pod_flag == "1":
                    assert "[herd] prefill over decode: prefill active (paused 1 decode slot(s))" in err, err
                    assert "[herd] prefill over decode: prefill complete, resuming decode" in err, err
                    assert "SVE1 image prompts are incompatible with batch copy" not in err, err
                else:
                    assert "[herd] prefill over decode: prefill active" not in err, err
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    print("PASS: qwen4 prefill-over-decode + image guard verified")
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
