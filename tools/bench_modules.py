#!/usr/bin/env python3
"""Repository-owned A/B acceptance driver for the herd feature modules.

It measures `none`, `turboquant-kv`, `dflash2` and both together on the same
binary and the same prompt, and reports the engine's own figures plus the
wall-clock intervals a client sees.  No upstream file is touched and nothing
here patches the engine.

PROTOCOL THIS DRIVER RESTS ON (read from third_party/upstream/engine/src/poly/main.cpp)

  * `--serve` speaks a line protocol on stdin/stdout.  `READY` means the model
    is loaded.  `GEN <max_new> [key=value ...] <id,id,...>` answers one prompt
    with a `T <id>` line per token and one `DONE` line at the end; the sampling
    keys may be inlined, so `GEN 512 temperature=0 top_k=1 <ids>` is greedy.
    (`--tokens` exists but prints no `T` lines, so its timing cannot exclude the
    load: this driver always uses `--serve`.)
  * `DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts accepted>
    <drafts offered> <reused> <experts from VRAM> <experts> ... <prompt read>`
    is the authoritative timing: `prompt_ms` covers reading the prompt's new
    tokens, `decode_ms` the generation.  The driver never re-derives those two
    from `T` timestamps; it reports the engine figures and the client intervals
    side by side, because a burst of tokens arriving in one read inflates a
    p50 while leaving the mean honest.
  * `--batch 2` adds `BGEN <slot> <max_new> <id,id,...>`, which prefills and then
    leaves the slot active with `produced=1`; `BADM <slot> <0|1>` reports
    `goes_on`; `step()` then batches every active slot into one engine step and
    prints `BT <slot> <token>` per slot and `BDONE <slot> <produced> <finish>
    <ms>` at the end.  A client sends no `BADM`: the engine never parses it and
    answers `ERR expected: GEN ...`.
  * `dflash2` arms only with `--batch 0 --no-graphs`.  A dual run of a drafting
    module is therefore refused rather than silently measured on another path.

THE THREE METRICS A MODULE MUST WIN

  1. single-stream decode, engine `decode_ms` (tok/s), 512 tokens;
  2. single-stream prefill, engine `prompt_ms` (tok/s) on a long real prompt;
  3. true concurrent `--batch 2`, combined and steady tok/s over two 512-token
     slots (`BT` lines), for modules that can run concurrency at all.

A module ships only if its own ratio against `none` is above 1.0 on the metric
it targets and not below 0.95 elsewhere; `first8` equality and the
`uniq`/`period` statistics are the cheap degeneration guard, not a precision
proof.  Precision still needs the teacher-forced KL check of each module.

USAGE

  # what the current build does, single stream, 512 tokens, 3 interleaved rounds
  python3 tools/bench_modules.py --order none,tq,dflash,both --max-new 512 --rounds 3

  # true concurrent --batch 2, none vs turboquant-kv, 2 interleaved rounds
  python3 tools/bench_modules.py --mode dual --order none,tq --max-new 512 --rounds 2

  # long-prompt prefill, real text encoded by the offline tokenizer
  python3 tools/bench_modules.py --mode single --order none,tq --max-new 128 \
      --prompt-text "$(cat prompt.txt)" --out /tmp/bench-65k.json

  # a token file made once by the tokenizer (see --ids-file)
  python3 tools/bench_modules.py --mode single --order none,tq --ids-file /tmp/ids.json

The process must run where /dev/kfd is reachable for the target user; this
script re-executes the engine under `sudo -n -u kunweiz env ...` exactly as
`scripts/serve-sage-a1p5.sh` does, so start it from an unprivileged shell.

Exit codes: 0 all runs clean, 1 a run failed or the GPU was busy, 2 bad usage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = ROOT / "build/wip-sage/upstream/strata-poly"
DEFAULT_GGUF = Path("/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf")
DEFAULT_DRAFT = Path("/home/kunweiz/models/dflash2-qwen36-35b-a3b/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf")
DEFAULT_TOKENIZER = ROOT / "runtime/sage-a1p5/tokenizer"
VRAM_USED = "/sys/class/drm/card1/device/mem_info_vram_used"
ROCM = "/opt/rocm/core-10.2"
RUN_AS = "kunweiz"

RE_READY = re.compile(r"^READY")
RE_T = re.compile(r"^T (-?\d+)$")
RE_BT = re.compile(r"^BT (\d+) (-?\d+)$")
RE_BDONE = re.compile(r"^BDONE (\d+) (\d+) (\S+) ([\d.]+)$")
RE_BADM = re.compile(r"^BADM (\d+) ([01])$")
RE_DONE = re.compile(r"^DONE (\d+) (\d+) ([\d.]+) ([\d.]+) (\S+)")


@dataclass(frozen=True)
class Spec:
    """One configuration under test: the HERD_MODULES string plus what arming needs."""

    tag: str
    modules: str
    env: dict
    batch: int | None = None       # None: take --batch; 0 also forces --no-graphs
    notes: tuple = ()


# Environment keys this driver owns.  Every arm writes all of them, so a layout
# chosen by one arm can never leak into the next through the invoking shell.
MANAGED_ENV = ("HERD_TQ_KV", "HERD_BFLA", "HERD_HACHI", "HERD_LEAP")
ENV_OFF = {
    "HERD_TQ_KV": "none",
    "HERD_BFLA": "0",
    "HERD_HACHI": "0",
    "HERD_LEAP": "0",
}

# Keys that must be scrubbed from the invoking shell before an arm runs.  A leaked
# diagnostic (HERD_TURBOQUANT_DIAG_Q8 makes any batch>0 prompt throw), a YaRN factor,
# or the seam trace silently changes the path an arm measures, so `env -u KEY` clears
# each one; an explicit assignment below still wins for the keys an arm sets on purpose.
UNSET_ENV = ("HERD_TURBOQUANT_DIAG_Q8", "HERD_TURBOQUANT_DIAG_V", "HERD_DIAG_LAYERS",
             "HERD_YARN_FACTOR", "HERD_YARN_ORIG_CTX", "HERD_SEAM_TRACE",
             "HERD_TQ_KV", "HERD_BFLA", "HERD_HACHI", "HERD_LEAP",
             "HERD_HACHI_RANK", "HERD_HACHI_MIN_KEYS", "HERD_HACHI_SINK",
             "HERD_HACHI_RECENT", "HERD_HACHI_EB_RATIO", "HERD_HACHI_AUTO_ROUTE",
             "HERD_HACHI_SCB_HEAD", "HERD_HACHI_EB_HEAD", "HERD_HACHI_RANK_K", "HERD_HACHI_RANK_V",
             "HERD_LEAP_WINDOW", "HERD_LEAP_RANK", "HERD_LEAP_PREFILL_COMPACT",
             "HERD_BFLA_RATIO", "HERD_BFLA_MIN_KEYS", "HERD_BFLA_TAIL",
             "HERD_MODULES")


def arm_env(spec: Spec) -> list:
    """The `KEY=VALUE` list for one arm, with every managed key stated.

    A managed key the arm does not choose is written as `none`, the upstream
    spelling for "off".  Stating it every time makes the arm independent of
    whatever the parent shell exported: `none` runs with both keys off rather
    than unset-but-inherited.
    """
    env = {key: ENV_OFF[key] for key in MANAGED_ENV}
    env.update(spec.env)
    return ["%s=%s" % item for item in env.items()]


def specs(draft: Path) -> dict:
    return {
        "none": Spec("none", "none", {}),
        "tq": Spec("tq", "turboquant-kv", {},
                   notes=("HERD_TQ_KV none, so zero seams: the unpatched turboquant owner",)),
        "tq4k3v": Spec("tq4k3v", "turboquant-kv", {"HERD_TQ_KV": "turbo4k3v"},
                       notes=("4-bit K + 3-bit V, 464 B/row; the current production default",)),
        "tq3v": Spec("tq3v", "turboquant-kv", {"HERD_TQ_KV": "turbo3v"},
                     notes=("Q8 K + 3-bit V, 744 B/row; the historical layout",)),
        "saw": Spec("saw", "turboquant-kv", {"HERD_TQ_KV": "saw4k4v"},
                    notes=("SAW-K4V4 H16/G256, 520 B/row; K-only rotation, no inverse WHT on output",)),
        "saw_bfla": Spec("saw_bfla", "turboquant-kv", {"HERD_TQ_KV": "saw4k4v", "HERD_BFLA": "1"},
                         notes=("SAW-K4V4 rows plus the BFLA prefill selector",)),
        "tq4k3v_bfla": Spec("tq4k3v_bfla", "turboquant-kv",
                            {"HERD_TQ_KV": "turbo4k3v", "HERD_BFLA": "1"},
                            notes=("4-bit K + 3-bit V rows plus the BFLA prefill selector",)),
        "tq4k3v_hachi": Spec("tq4k3v_hachi", "turboquant-kv",
                             {"HERD_TQ_KV": "turbo4k3v", "HERD_HACHI": "1"},
                             notes=("4-bit K + 3-bit V rows plus HachiWare SCB/EB decode",)),
        "leap": Spec("leap", "leapquant-v3", {"HERD_LEAP": "1"},
                     notes=("LeapQuant V3 in-place compressed GDN recurrence",)),
        "leap_r0w4": Spec("leap_r0w4", "leapquant-v3",
                          {"HERD_LEAP": "1", "HERD_LEAP_RANK": "0", "HERD_LEAP_WINDOW": "4"},
                          notes=("LeapQuant rank0/window4; CUDA quality-qualified candidate",)),
        "yarn125": Spec("yarn125", "yarn-rope", {"HERD_YARN_FACTOR": "1.25"},
                        notes=("YaRN factor 1.25; CUDA quality-qualified candidate",)),
        "yarn150": Spec("yarn150", "yarn-rope", {"HERD_YARN_FACTOR": "1.5"},
                        notes=("YaRN factor 1.5; CUDA quality-qualified candidate",)),
        "grouped": Spec("grouped", "grouped-moe", {},
                        notes=("Grouped MoE CUDA/HIP resident direct slots + prefill",)),
        "all4": Spec("all4", "turboquant-kv,leapquant-v3",
                     {"HERD_TQ_KV": "saw4k4v", "HERD_BFLA": "1", "HERD_HACHI": "1", "HERD_LEAP": "1"},
                     notes=("SAW-K4V4 + BFLA + HachiWare + LeapQuant all on at once",)),
        "all4_tq4": Spec("all4_tq4", "turboquant-kv,leapquant-v3",
                         {"HERD_TQ_KV": "turbo4k3v", "HERD_BFLA": "1", "HERD_HACHI": "1", "HERD_LEAP": "1"},
                         notes=("Turbo4K3V + BFLA + HachiWare + LeapQuant all on at once",)),
        "dflash": Spec("dflash", "dflash2", {"HERD_DFLASH2_CHECKPOINT": str(draft)}, batch=0,
                      notes=("dflash2 arms only with --batch 0 --no-graphs",)),
        "both": Spec("both", "dflash2,turboquant-kv", {"HERD_DFLASH2_CHECKPOINT": str(draft)}, batch=0,
                     notes=("dflash2 forces --batch 0 --no-graphs; the turboquant seam set is then on the single-stream path only",
                            "both-at-once concurrency is not measurable until dflash2 supports --batch 2")),
    }


def vram_mib() -> int:
    try:
        return int(Path(VRAM_USED).read_text().strip()) // 1048576
    except OSError:
        return -1


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iq_stats(values: list) -> dict | None:
    if not values:
        return None
    s = sorted(values)
    return {"n": len(s), "mean": round(statistics.mean(s), 2), "p50": round(statistics.median(s), 2),
            "p95": round(s[int(0.95 * (len(s) - 1))], 2), "min": round(s[0], 2), "max": round(s[-1], 2)}


def period_stats(seq: list, max_p: int = 128) -> dict:
    """uniq plus the strongest short period: the longest run of seq[i] == seq[i-p].

    A degenerate answer repeats with a short period and a high ratio; a healthy
    one has a high uniq count.  This catches the period-55 collapse that a
    naive B-bit V format produced without any benchmark being wrong.
    """
    n = len(seq)
    if n < 3:
        return {"uniq": len(set(seq)), "period": None, "run": 0, "ratio": 0.0}
    best = (None, 0, 0.0)
    for p in range(1, min(max_p, n - 1) + 1):
        run = longest = 0
        for i in range(p, n):
            if seq[i] == seq[i - p]:
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        if longest > best[1]:
            best = (p, longest, longest / float(n - p))
    return {"uniq": len(set(seq)), "period": best[0], "run": best[1], "ratio": round(best[2], 3)}


class Engine:
    """One engine process under its own HERD_MODULES, its stdout parsed as it arrives."""

    def __init__(self, args, spec: Spec):
        self.args = args
        self.spec = spec
        self.tag = spec.tag
        self.q = queue.Queue()
        self.proc = None
        self.info = {"tag": spec.tag, "modules": spec.modules, "notes": list(spec.notes)}
        self.log_path = Path(args.log_dir) / ("%s.log" % spec.tag)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "w", buffering=1)
        self.peak = 0
        self._stop_sampler = False

    def command(self) -> list:
        batch = self.spec.batch if self.spec.batch is not None else self.args.batch
        env = ["ROCM_PATH=%s" % ROCM, "LD_LIBRARY_PATH=%s/lib" % ROCM,
               "HIP_VISIBLE_DEVICES=%s" % self.args.hip_visible, "HERD_SEAM_TRACE=0",
               "HERD_MODULES=%s" % self.spec.modules]
        env += arm_env(self.spec)
        if self.args.module_env:
            env += self.args.module_env
        # `env -u KEY` first clears any leaked parent-shell key; the assignments after
        # it (including arm_env and --module-env) decide every managed key explicitly.
        cmd = ["env"]
        for key in UNSET_ENV:
            cmd += ["-u", key]
        cmd += env + [
            str(self.args.exe), "--serve", "--model", str(self.args.gguf),
            "--max-context", str(self.args.max_context), "--batch", str(batch),
            "--kv", self.args.kv, "--vram-reserve-mib", str(self.args.vram_reserve)]
        if batch == 0 or self.args.no_graphs:
            cmd.append("--no-graphs")
        cmd += list(self.args.extra_args)
        return cmd

    def _reader(self):
        for line in self.proc.stdout:
            self.q.put((time.monotonic(), line.rstrip("\n")))
        self.q.put((time.monotonic(), None))

    def _sampler(self):
        while not self._stop_sampler:
            self.peak = max(self.peak, vram_mib())
            time.sleep(1.0)

    def start(self) -> bool:
        cmd = self.command()
        self.log.write("CMD " + " ".join(cmd) + "\n")
        self.info["cmd"] = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._sampler, daemon=True).start()
        return self.await_ready()

    def next_line(self, timeout: float):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return (time.monotonic(), "")

    def await_ready(self) -> bool:
        deadline = time.monotonic() + self.args.load_timeout
        while time.monotonic() < deadline:
            now, line = self.next_line(deadline - time.monotonic())
            if line is None:
                self.info["error"] = "engine exited before READY"
                return False
            if line:
                self.log.write("%9.3f %s\n" % (now, line))
                for key in ("expert_slots", "expert_cache_mib", "vram_free_mib"):
                    m = re.search(key + r"=(\d+)", line)
                    if m and key not in self.info:
                        self.info[key] = int(m.group(1))
                if RE_READY.match(line):
                    # load_s is measured from the process start the caller recorded in info["t_start"]
                    start = self.info.pop("t_start", None)
                    self.info["load_s"] = round(now - start, 2) if start is not None else None
                    return True
                if line.startswith("ERR") or line.startswith("FATAL"):
                    self.info["error"] = line
                    return False
        self.info["error"] = "no READY in %.0f s" % self.args.load_timeout
        return False

    def send(self, text: str):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def finish(self):
        self._stop_sampler = True
        try:
            self.send("QUIT")
        except Exception:
            pass
        # The upstream frontend sends QUIT and then closes stdin. Mirror that
        # contract so the engine's line reader can observe EOF and exit.
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        self.info["teardown"] = "quit"
        try:
            self.proc.wait(timeout=120)   # SIGTERM would leave rocprof/rocpd unflushed
        except subprocess.TimeoutExpired:
            self.info["teardown"] = "kill-after-quit-timeout"
            self.proc.kill()
            self.proc.wait()
        self.info["returncode"] = self.proc.returncode
        if self.proc.returncode != 0:
            self.info.setdefault("error", "engine teardown: %s (exit %s)" %
                                 (self.info["teardown"], self.proc.returncode))
        # The reader reached EOF when the process closed stdout. Retire its
        # pipe without leaving an unread file descriptor across rounds.
        self._reader_thread.join(timeout=2)
        if not self._reader_thread.is_alive():
            self.proc.stdout.close()
        self.log.close()
        self.info["vram_peak_mib"] = self.peak


# ---- single stream -------------------------------------------------------

def run_single(args, spec: Spec, ids: list) -> dict:
    eng = Engine(args, spec)
    eng.info["mode"] = "single"
    eng.info["ctx_tokens"] = len(ids)
    eng.info["max_new"] = args.max_new
    eng.info["sampling"] = "greedy (temperature=0 top_k=1)"
    t_start = time.monotonic()
    eng.info["t_start"] = t_start
    if not eng.start():
        eng.finish()
        eng.info["load_s"] = round(time.monotonic() - t_start, 2)
        return eng.info
    t_send = time.monotonic()
    eng.send("GEN %d temperature=0 top_k=1 %s" % (args.max_new, ",".join(map(str, ids))))
    ts, toks, done = [], [], None
    deadline = t_send + args.timeout
    while time.monotonic() < deadline:
        now, line = eng.next_line(min(5.0, max(0.2, deadline - time.monotonic())))
        if line is None:
            eng.info["error"] = "engine closed stdout"
            break
        if line == "":
            if ts and time.monotonic() - ts[-1] > args.idle_grace:
                eng.info["error"] = "no T for %.0f s" % args.idle_grace
                break
            continue
        eng.log.write("%9.3f %s\n" % (now - t_send, line))
        m = RE_T.match(line)
        if m:
            ts.append(now)
            toks.append(int(m.group(1)))
            continue
        m = RE_DONE.match(line)
        if m:
            done = {"generated": int(m.group(1)), "prompt_tokens": int(m.group(2)),
                    "prompt_ms": float(m.group(3)), "decode_ms": float(m.group(4)), "finish": m.group(5)}
            f = line.split()
            if len(f) >= 8:
                done["drafts_accepted"] = int(f[6])
                done["drafts_offered"] = int(f[7])
            if len(f) >= 9:
                done["reused"] = int(f[8])
            break
        if line.startswith("ERR") or line.startswith("FATAL"):
            eng.info["error"] = line
            break
    wall = time.monotonic() - t_send
    if done is None:
        eng.info.setdefault("error", "missing DONE before request timeout")
    elif done["generated"] != len(toks):
        eng.info.setdefault("error", "DONE token count does not match observed T lines")
    eng.finish()
    iv = [(b - a) * 1000.0 for a, b in zip(ts, ts[1:])]
    out = {"tokens": len(toks), "first8": toks[:8], "ttft_s": round(ts[0] - t_send, 3) if ts else None,
           "wall_decode_tok_s": round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 2 else None,
           "interval_ms": iq_stats(iv), "period": period_stats(toks), "done": done,
           "client_wall_s": round(wall, 2)}
    if done and done["prompt_ms"] > 0 and done["prompt_tokens"]:
        out["prefill_tok_s"] = round(1000.0 * done["prompt_tokens"] / done["prompt_ms"], 2)
    if done and done["decode_ms"] > 0:
        out["decode_tok_s"] = round(1000.0 * done["generated"] / done["decode_ms"], 2)
    if done and done.get("drafts_offered"):
        out["accept_rate"] = round(done["drafts_accepted"] / done["drafts_offered"], 4)
    eng.info.update(out)
    return eng.info


# ---- true concurrent --batch 2 -------------------------------------------

def run_dual(args, spec: Spec, prompt_a: list, prompt_b: list) -> dict:
    eng = Engine(args, spec)
    eng.info["mode"] = "dual"
    if spec.batch == 0:
        eng.info["error"] = "refused: --batch 0 cannot run two slots"
        return eng.info
    if args.batch != 2:
        eng.info["error"] = "refused: dual needs --batch 2, got %d" % args.batch
        return eng.info
    t_start = time.monotonic()
    eng.info["t_start"] = t_start
    eng.info["max_new"] = args.max_new
    eng.info["sampling"] = "engine side: the batch path is greedy in this build"
    if not eng.start():
        eng.finish()
        eng.info["load_s"] = round(time.monotonic() - t_start, 2)
        return eng.info
    slots = {0: {"ts": [], "ids": [], "badm": None, "bdone": None},
             1: {"ts": [], "ids": [], "badm": None, "bdone": None}}
    first = []          # T lines carry no slot id: assigned in BGEN order
    t_send = time.monotonic()
    eng.send("BGEN 0 %d %s" % (args.max_new, ",".join(map(str, prompt_a))))
    eng.send("BGEN 1 %d %s" % (args.max_new, ",".join(map(str, prompt_b))))
    deadline = t_send + args.timeout
    acked = {0: None, 1: None}
    last_seen = t_send
    while time.monotonic() < deadline:
        now, line = eng.next_line(min(5.0, max(0.2, deadline - time.monotonic())))
        if line is None:
            eng.info["error"] = "engine closed stdout"
            break
        if line == "":
            if all(v == 1 for v in acked.values()) and time.monotonic() - last_seen > args.idle_grace:
                eng.info["error"] = "no BT for %.0f s after BADM 1/1" % args.idle_grace
                break
            continue
        last_seen = now
        eng.log.write("%9.3f %s\n" % (now - t_send, line))
        m = RE_T.match(line)
        if m:
            first.append((now, int(m.group(1))))
            continue
        m = RE_BT.match(line)
        if m:
            slot = int(m.group(1))
            if slot in slots:
                slots[slot]["ts"].append(now)
                slots[slot]["ids"].append(int(m.group(2)))
            continue
        m = RE_BADM.match(line)
        if m:
            slot = int(m.group(1))
            acked[slot] = int(m.group(2))
            slots[slot]["badm"] = acked[slot]
            continue
        m = RE_BDONE.match(line)
        if m:
            slot = int(m.group(1))
            if slot in slots:
                slots[slot]["bdone"] = {"produced": int(m.group(2)), "finish": m.group(3),
                                        "ms": round(float(m.group(4)), 1)}
            if all(s["bdone"] for s in slots.values()):
                break
            continue
        if line.startswith("ERR") or line.startswith("FATAL"):
            eng.info["error"] = line
            break
    wall = time.monotonic() - t_send
    if any(s["bdone"] is None for s in slots.values()):
        eng.info.setdefault("error", "missing BDONE before request timeout")
    if len(first) != 2:
        eng.info.setdefault("error", "expected two untargeted first-token T lines")
    for slot, state in slots.items():
        if state["badm"] is None:
            eng.info.setdefault("error", "missing BADM for slot %d" % slot)
        if state["bdone"] and state["bdone"]["produced"] != len(state["ids"]) + 1:
            eng.info.setdefault("error", "BDONE token count does not match slot %d" % slot)
    eng.finish()
    per, starts, ends, n_bt = [], [], [], 0
    for i, (now, tok) in enumerate(first[:2]):
        slots[i]["ids"].insert(0, tok)
        slots[i]["ts"].insert(0, now)
    for s in (0, 1):
        st = slots[s]
        span = (st["ts"][-1] - st["ts"][0]) if len(st["ts"]) > 1 else 0.0
        if st["ts"]:
            starts.append(st["ts"][0])
            ends.append(st["ts"][-1])
        n_bt += len(st["ts"])
        per.append({"slot": s, "tokens": len(st["ts"]),
                    "decode_tok_s": round((len(st["ts"]) - 1) / span, 2) if span > 0 else None,
                    "interval_ms": iq_stats([(b - a) * 1000.0 for a, b in zip(st["ts"], st["ts"][1:])]),
                    "ttft_s": round(st["ts"][0] - t_send, 2) if st["ts"] else None,
                    "badm": st["badm"], "bdone": st["bdone"],
                    "first8": st["ids"][:8], "period": period_stats(st["ids"])})
    steady = (max(ends) - min(starts)) if starts and ends else 0.0
    eng.info.update({"wall_s": round(wall, 2), "tokens_total": n_bt,
                     "combined_tok_s": round(n_bt / wall, 2) if wall > 0 else None,
                     "steady_combined_tok_s": round((n_bt - 2) / steady, 2) if steady > 0 and n_bt > 2 else None,
                     "per_slot": per,
                     "note": "per-slot decode_tok_s = (BT-1)/(last BT - first BT); T has no slot id and is assigned in BGEN order"})
    return eng.info


# ---- prompt material -----------------------------------------------------

def load_ids(args) -> list:
    if args.prompt_ids:
        return [int(x) for x in args.prompt_ids.replace(" ", "").split(",") if x]
    if args.ids_file:
        ids = json.loads(Path(args.ids_file).read_text())
        ids = ids if isinstance(ids, list) else ids.get("ids", [])
        return [int(x) for x in ids][: args.ctx_tokens or None]
    if args.prompt_text:
        sys.path.insert(0, str(ROOT / "third_party/upstream/terminal"))
        try:
            from serve.server import load_tokenizer      # the server's own loader: one definition of the vocabulary
        except Exception as exc:                        # noqa: BLE001 - the message is the report
            raise SystemExit("cannot import serve.server for --prompt-text (%s); encode once and pass --ids-file" % exc)
        tok = load_tokenizer(Path(args.tokenizer))
        encode = getattr(tok, "encode", None)
        if encode is None:
            raise SystemExit("the loader at %s returned %s without encode(); pass --ids-file instead" %
                             (args.tokenizer, type(tok).__name__))
        try:
            ids = encode(args.prompt_text, parse_special=True)
        except TypeError:      # a loader whose encode takes no keyword: the ids do not cross a special token
            ids = encode(args.prompt_text)
        if args.ctx_tokens:
            ids = list(ids)[: args.ctx_tokens]
        return [int(x) for x in ids]
    raise SystemExit("one of --prompt-text, --ids-file or --prompt-ids is required")


def ratio(new, base):
    try:
        return round(float(new) / float(base), 4) if base else None
    except (TypeError, ValueError):
        return None


def pair_report(runs: list) -> dict:
    """Pair each non-`none` run with the `none` run of the same round.

    Rounds are contiguous blocks of the `--order` list, so run i pairs with the
    first run of round i // len(order).  Interleaving is what cancels the
    drift that a single sequential A/B cannot see; measure at least 3 rounds.
    """
    by_round = {}
    for run in runs:
        by_round.setdefault(run.get("round"), []).append(run)
    out = []
    for rnd, group in sorted(by_round.items()):
        base = next((r for r in group if r.get("modules") == "none"), None)
        if not base:
            continue
        for run in group:
            if run is base:
                continue
            entry = {"round": rnd, "tag": run.get("tag"), "mode": run.get("mode"),
                     "decode_ratio": ratio(run.get("decode_tok_s"), base.get("decode_tok_s")),
                     "prefill_ratio": ratio(run.get("prefill_tok_s"), base.get("prefill_tok_s")),
                     "combined_ratio": ratio(run.get("combined_tok_s"), base.get("combined_tok_s")),
                     "steady_ratio": ratio(run.get("steady_combined_tok_s"), base.get("steady_combined_tok_s")),
                     "accept_rate": run.get("accept_rate"),
                     "first8_same": run.get("first8") == base.get("first8")}
            if (run.get("mode") == "dual" and base.get("mode") == "dual"
                    and len(run.get("per_slot") or []) == 2 and len(base.get("per_slot") or []) == 2):
                entry["slot_ratios"] = [ratio(run["per_slot"][k].get("decode_tok_s"),
                                              base["per_slot"][k].get("decode_tok_s")) for k in (0, 1)]
                entry["slot_first8_same"] = [run["per_slot"][k].get("first8") == base["per_slot"][k].get("first8")
                                             for k in (0, 1)]
            out.append(entry)
    return {"pairs": out}


def markdown(runs: list, pairs: dict, meta: dict) -> str:
    lines = ["# bench_modules — %s" % time.strftime("%Y-%m-%d %H:%M:%S"), "",
             "binary `%s` md5 `%s`, mode `%s`, max_new %d, max-context %d, kv %s" %
             (meta["exe"], meta["md5"], meta["mode"], meta["max_new"], meta["max_context"], meta["kv"]), ""]
    head = "| round | tag | modules | load s | prefill tok/s | decode tok/s | wall decode | p50 / p95 ms | uniq / period / run | accept | slots | vram MiB | first8 |"
    lines += [head, "|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|"]
    for run in runs:
        iv = run.get("interval_ms") or {}
        per = run.get("period") or {}
        first8 = run.get("first8")

        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            run.get("round"), run.get("tag"), run.get("modules"), run.get("load_s"),
            run.get("prefill_tok_s"), run.get("decode_tok_s"), run.get("wall_decode_tok_s"),
            "%s / %s" % (iv.get("p50"), iv.get("p95")),
            "%s / %s / %s" % (per.get("uniq"), per.get("period"), per.get("run")),
            run.get("accept_rate"), run.get("expert_slots"), run.get("vram_peak_mib"),
            " ".join(map(str, first8 or []))))
    if pairs.get("pairs"):
        lines += ["", "## ratios against `none` in the same round", "",
                  "| round | tag | mode | decode | prefill | combined | steady | first8 same |",
                  "|---|---|---|---:|---:|---:|---:|---|"]
        for p in pairs["pairs"]:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                p["round"], p["tag"], p["mode"], p["decode_ratio"], p["prefill_ratio"],
                p["combined_ratio"], p["steady_ratio"], p["first8_same"]))
    dual = [r for r in runs if r.get("mode") == "dual"]
    if dual:
        lines += ["", "## dual `--batch 2` per slot", "",
                  "| round | tag | tokens | combined | steady | slot0 tok/s | slot1 tok/s | slot0 ttft | slot1 ttft |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in dual:
            ps = r.get("per_slot") or [{}, {}]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r.get("round"), r.get("tag"), r.get("tokens_total"), r.get("combined_tok_s"),
                r.get("steady_combined_tok_s"), ps[0].get("decode_tok_s"), ps[1].get("decode_tok_s"),
                ps[0].get("ttft_s"), ps[1].get("ttft_s")))
    errs = [r for r in runs if r.get("error")]
    if errs:
        lines += ["", "## failures", ""]
        lines += ["- `%s` (%s): %s" % (r.get("tag"), r.get("mode"), r["error"]) for r in errs]
    lines += ["", "`decode tok/s` is the engine's own `DONE` figure (`generated / decode_ms`); `wall decode` is",
              "`(T-1)/(last T - first T)`. `p50` can read small when tokens arrive in one pipe burst: trust the mean",
              "and the engine figure. `uniq / period / run` is the degeneration guard, not a precision proof.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["single", "dual"], default="single")
    ap.add_argument("--order", default="none,tq",
                    help="comma list of none | tq | tq4k3v | tq3v | saw | saw_bfla | tq4k3v_bfla | "
                         "tq4k3v_hachi | leap | all4 | all4_tq4 | dflash | both")
    ap.add_argument("--rounds", type=int, default=1, help="interleave the order this many times")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--prompt-text", default=None)
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--prompt-ids", default=None)
    ap.add_argument("--ctx-tokens", type=int, default=0, help="truncate the prompt to this many tokens")
    ap.add_argument("--prompt-b-ids", default=None, help="dual: second prompt; default: the same prompt")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--vram-reserve", type=int, default=1024)
    ap.add_argument("--hip-visible", default="0")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--extra-arg", action="append", default=[], dest="extra_args")
    ap.add_argument("--module-env", action="append", default=[], help="KEY=VALUE set on every engine")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--load-timeout", type=float, default=400.0)
    ap.add_argument("--idle-grace", type=float, default=60.0)
    ap.add_argument("--log-dir", default="/tmp/bench-modules")
    ap.add_argument("--out", default="/tmp/bench-modules/result.json")
    ap.add_argument("--markdown", default=None)
    ap.add_argument("--allow-busy-gpu", action="store_true")
    args = ap.parse_args(argv)

    table = specs(args.draft)
    plan = [t.strip() for t in args.order.split(",") if t.strip()]
    unknown = [t for t in plan if t not in table]
    if unknown:
        print("unknown tags: %s (choose from %s)" % (",".join(unknown), ",".join(table)), file=sys.stderr)
        return 2
    if not args.exe.exists():
        print("missing engine: %s" % args.exe, file=sys.stderr)
        return 2

    used = vram_mib()
    print("GPU VRAM used before start: %d MiB" % used, flush=True)
    if used > 2048 and not args.allow_busy_gpu:
        print("REFUSING: another process holds the GPU (--allow-busy-gpu overrides)", file=sys.stderr)
        return 1

    ids = load_ids(args)
    ids_b = None
    if args.mode == "dual":
        ids_b = ([int(x) for x in args.prompt_b_ids.replace(" ", "").split(",") if x]
                 if args.prompt_b_ids else ids)
    print("prompt %d tokens, max_new %d, mode %s, plan %s x %d" %
          (len(ids), args.max_new, args.mode, ",".join(plan), args.rounds), flush=True)

    meta = {"exe": str(args.exe), "md5": md5_of(args.exe), "gguf": str(args.gguf),
            "draft": str(args.draft), "mode": args.mode, "max_new": args.max_new,
            "max_context": args.max_context, "batch": args.batch, "kv": args.kv,
            "ctx_tokens": len(ids), "sampling": "temperature=0",
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    runs = []
    for rnd in range(args.rounds):
        for tag in plan:
            spec = table[tag]
            print("RUN round %d %s (HERD_MODULES=%s)" % (rnd, tag, spec.modules), flush=True)
            info = run_single(args, spec, ids) if args.mode == "single" else run_dual(args, spec, ids, ids_b)
            info["round"] = rnd
            info["n"] = len(runs)
            runs.append(info)
            print("RESULT " + json.dumps({k: info.get(k) for k in
                                          ("tag", "round", "decode_tok_s", "prefill_tok_s", "combined_tok_s",
                                           "steady_combined_tok_s", "expert_slots", "error")}, ensure_ascii=False), flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump({"meta": meta, "runs": runs}, open(args.out, "w"), indent=1)
            if info.get("error"):
                print("ABORT after %s: %s" % (tag, info["error"]), file=sys.stderr)
                break
            time.sleep(3)
        else:
            continue
        break

    pairs = pair_report(runs)
    payload = {"meta": meta, "runs": runs, "pairs": pairs["pairs"]}
    json.dump(payload, open(args.out, "w"), indent=1)
    md = markdown(runs, pairs, meta)
    md_path = Path(args.markdown) if args.markdown else Path(args.out).with_suffix(".md")
    md_path.write_text(md)
    print(md)
    print("written: %s and %s" % (args.out, md_path), flush=True)
    return 0 if all(not r.get("error") for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
