#!/usr/bin/env python3
"""Real-model cross-port checks for grouped MoE, resident trim and checkpoints.

The script is intentionally strict: a selected module must leave a real launch
trace, and every enabled arm must reproduce the disabled arm token for token.
It never infers a hit from module installation alone.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable


class CheckError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


@dataclass(frozen=True)
class Model:
    name: str
    trace_name: str
    path: Path
    experts: int
    reserve_mib: int
    kv: str
    window: int
    vocab: int
    prompt_a: tuple[int, ...]
    prompt_b: tuple[int, ...]


def env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise CheckError(f"{name} must be an integer, got {raw!r}") from exc


def repeat(cycle: tuple[int, ...], count: int) -> tuple[int, ...]:
    return cycle * count


QWEN4_CYCLE = (16, 11, 17, 11, 18, 11, 19, 11, 20, 11, 21, 11, 22, 11, 23, 11, 24, 11, 16, 15, 11)
SAGE_PREFIX = (248045, 846, 198, 37436, 279, 2614, 2943, 27130, 8240, 11, 18101,
               539, 12258, 11, 440, 874, 15673, 13, 5272, 411, 4581, 41019, 25, 198)
SAGE_PHRASES = (
    (1114, 5983, 6105, 6414, 2438),
    (6918, 13053, 20956, 9197, 8029),
    (4466, 5388, 14780, 11619, 7993),
    (21680, 28503, 36442, 69638, 22544),
)
INK_CYCLE = (149917, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13)


def sage_prompt(phrases: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    body = tuple(token for phrase in phrases for token in phrase) * 10
    return SAGE_PREFIX + body + (248046, 198)


def models() -> tuple[Model, ...]:
    qwen4_a = repeat(QWEN4_CYCLE, 4) + (16, 13) + QWEN4_CYCLE[2:] + QWEN4_CYCLE
    qwen4_b = (16, 17, 18, 19, 20, 21, 22, 23, 24, 198) * 8
    ink_a = (371,) + repeat(INK_CYCLE, 6) + INK_CYCLE[:7] + (13,) + INK_CYCLE[8:] + INK_CYCLE + INK_CYCLE[:5]
    ink_rotated = INK_CYCLE[4:] + INK_CYCLE[:4]
    ink_b = (371,) + repeat(ink_rotated, 6) + ink_rotated[:7] + (13,) + ink_rotated[8:] + ink_rotated + ink_rotated[:5]
    return (
        Model(
            "qwen4", "Qwen4",
            env_path("HERD_CROSS_QWEN4_MODEL", "/home/kunweiz/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-merged.gguf"),
            env_int("HERD_CROSS_QWEN4_EXPERTS", 600), env_int("HERD_CROSS_QWEN4_RESERVE_MIB", 768),
            "fp16", 4, 248320, qwen4_a, qwen4_b,
        ),
        Model(
            "sage", "Sage",
            env_path("HERD_CROSS_SAGE_MODEL", "/home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf"),
            env_int("HERD_CROSS_SAGE_EXPERTS", 1024), env_int("HERD_CROSS_SAGE_RESERVE_MIB", 512),
            "q8_0", 1, 248320, sage_prompt(SAGE_PHRASES), sage_prompt(tuple(reversed(SAGE_PHRASES))),
        ),
        Model(
            "inkling", "Inkling2",
            env_path("HERD_CROSS_INKLING_MODEL", "/home/kunweiz/models/inkling2/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ2_S.gguf"),
            env_int("HERD_CROSS_INKLING_EXPERTS", 1000), env_int("HERD_CROSS_INKLING_RESERVE_MIB", 768),
            "fp16", 4, 200058, ink_a, ink_b,
        ),
    )


def clean_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items()
            if not key.startswith(("HERD_", "STRATA_"))}


def serve_args(exe: Path, model: Model, batch: int, context: int, prompt_batch: int,
               threads: int, extra_args: list[str] | None = None, *,
               kv_override: str | None = None, graphs: bool = False) -> list[str]:
    args = [
        str(exe), "--model", str(model.path), "--serve", "--batch", str(batch),
        "--max-context", str(context), "--prompt-batch", str(prompt_batch),
        "--kv", kv_override or model.kv, "--window", str(model.window), "--no-draft", "--lookup", "0",
        "--threads", str(threads), "--vram-reserve-mib", str(model.reserve_mib),
    ]
    if not graphs:
        args.append("--no-graphs")
    if model.name == "sage":
        args += ["--eos-ids", "248319"]
    args += extra_args or []
    return args


def run_serve(exe: Path, model: Model, modules: str, commands: str, *, batch: int = 2,
              context: int = 2048, prompt_batch: int = 128, threads: int = 8,
              extra_env: dict[str, str] | None = None, extra_args: list[str] | None = None,
              timeout: int = 300, kv_override: str | None = None,
              graphs: bool = False) -> subprocess.CompletedProcess[str]:
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    env["STRATA_GPU_EXPERTS"] = str(model.experts)
    env["HERD_MODULES"] = modules
    env["HERD_SEAM_TRACE"] = "1"
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        serve_args(exe, model, batch, context, prompt_batch, threads, extra_args,
                   kv_override=kv_override, graphs=graphs),
        input=commands, text=True, capture_output=True, env=env, timeout=timeout,
    )
    require(result.returncode == 0,
            f"{model.name} {modules} exited {result.returncode}\nSTDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}")
    require(not any(line.startswith("ERR ") for line in result.stdout.splitlines()),
            f"{model.name} {modules} returned an engine error: {result.stdout[-4000:]}")
    return result


def run_bgen(exe: Path, model: Model, modules: str, prompt_a: tuple[int, ...],
             prompt_b: tuple[int, ...], *, extra_env: dict[str, str] | None = None,
             timeout: int = 300, max_new: int = 8, kv_override: str | None = None,
             graphs: bool = False, batch: int = 2, warmup: bool = False) -> subprocess.CompletedProcess[str]:
    """Admit `batch` concurrent slots while stdin stays open, then quit after all BDONE."""
    import queue
    import threading

    require(batch in (2, 4), f"unsupported bgen batch={batch}")
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    env["STRATA_GPU_EXPERTS"] = str(model.experts)
    env["HERD_MODULES"] = modules
    env["HERD_SEAM_TRACE"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        serve_args(exe, model, batch, 2048, 128, 8, kv_override=kv_override, graphs=graphs),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env,
    )
    lines: queue.Queue[str | None] = queue.Queue()
    output: list[str] = []
    errors: list[str] = []

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def read_stderr() -> None:
        assert proc.stderr is not None
        errors.extend(proc.stderr)

    threading.Thread(target=read_stdout, daemon=True).start()
    threading.Thread(target=read_stderr, daemon=True).start()
    try:
        while True:
            line = lines.get(timeout=timeout)
            require(line is not None, f"{model.name} exited before READY: {''.join(errors)[-4000:]}")
            if not warmup:
                output.append(line)
            if line.startswith("READY "):
                break
        assert proc.stdin is not None
        prompts = [prompt_a, prompt_b]
        if batch == 4:
            prompts.extend([prompt_a[::-1], prompt_b[::-1]])

        def run_round(n_new: int, round_prompts: list[tuple[int, ...]], record_output: bool, label: str) -> float:
            cmds = [f"BCO {s} {command_text(model, round_prompts[s])}\n" for s in range(1, batch)]
            for slot in range(batch):
                cmds.append(f"BGEN {slot} {n_new} temperature=0 {command_text(model, round_prompts[slot])}\n")
            proc.stdin.write("".join(cmds))
            proc.stdin.flush()
            t_start = time.monotonic()
            done: set[int] = set()
            while len(done) < batch:
                line = lines.get(timeout=timeout)
                require(line is not None,
                        f"{model.name} exited before all BDONE in {label} ({len(done)}/{batch}): {''.join(errors)[-4000:]}")
                require(not line.startswith("ERR "),
                        f"{model.name} {modules} returned engine error in {label}: {line.strip()}")
                if record_output:
                    output.append(line)
                parts = line.split()
                if parts and parts[0] == "BDONE":
                    done.add(int(parts[1]))
            return max(time.monotonic() - t_start, 1e-4)

        if warmup:
            # Distinct leading token prevents the timed round from hitting conversation prefix cache.
            warm_prompts = [
                tuple(((tok + 3 + slot) % max(model.vocab - 16, 100)) + 8 for tok in p[:32])
                for slot, p in enumerate(prompts)
            ]
            run_round(min(2, max_new), warm_prompts, False, "warmup")
        bgen_wall = run_round(max_new, prompts, True, "timed")
        proc.stdin.write("QUIT\n")
        proc.stdin.close()
        proc.wait(timeout=30)
        require(proc.returncode == 0,
                f"{model.name} {modules} exited {proc.returncode}: {''.join(errors)[-4000:]}")
        res = subprocess.CompletedProcess(
            proc.args, proc.returncode, "".join(output), "".join(errors)
        )
        res.wall_s = bgen_wall  # type: ignore[attr-defined]
        return res
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def parse_bgen(stdout: str, expected: int = 8, batch: int = 2) -> dict[int, list[int]]:
    tokens: dict[int, list[int]] = {s: [] for s in range(batch)}
    done: set[int] = set()
    pending: int | None = None
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "T":
            require(pending is None, f"BGEN produced T before consuming the previous token: {line}")
            pending = int(parts[1])
        elif parts[0] == "BADM":
            require(pending is not None and len(parts) >= 3 and parts[2] == "1",
                    f"malformed BADM: {line}")
            slot = int(parts[1])
            require(slot in tokens and slot not in done, f"BADM for invalid slot {slot}")
            tokens[slot].append(pending)
            pending = None
        elif parts[0] == "BT":
            require(len(parts) >= 3, f"malformed BT: {line}")
            slot, token = int(parts[1]), int(parts[2])
            require(slot in tokens and slot not in done, f"BT for invalid slot {slot}")
            tokens[slot].append(token)
        elif parts[0] == "BDONE":
            require(len(parts) >= 4, f"malformed BDONE: {line}")
            slot, produced, finish = int(parts[1]), int(parts[2]), parts[3]
            require(slot in tokens and slot not in done, f"BDONE for invalid slot {slot}")
            require(produced == len(tokens[slot]), f"slot {slot} BDONE count {produced} != {len(tokens[slot])}")
            require(finish == "length", f"slot {slot} finished {finish}, expected length")
            done.add(slot)
    require(pending is None, "BGEN left an uncommitted T token")
    require(done == set(range(batch)), f"BGEN did not finish all {batch} slots: {done}")
    require(all(len(tokens[slot]) == expected for slot in range(batch)),
            f"BGEN token counts {[len(tokens[s]) for s in range(batch)]} != {expected}")
    return tokens


def parse_direct_generations(stdout: str, expected: int, per_generation: int = 4) -> list[list[int]]:
    generations: list[list[int]] = []
    current: list[int] = []
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "T":
            current.append(int(parts[1]))
        elif parts[0] == "DONE":
            produced = int(parts[1])
            require(produced == len(current),
                    f"DONE count {produced} != parsed token count {len(current)}")
            generations.append(current)
            current = []
    require(not current, "direct generation left tokens without DONE")
    require(len(generations) == expected,
            f"direct generation count {len(generations)} != {expected}")
    require(all(len(tokens) == per_generation for tokens in generations),
            f"direct generation lengths {[len(tokens) for tokens in generations]} != {per_generation}")
    return generations


GROUPED_TRACE = re.compile(
    r"^\[herd\] grouped-moe (Inkling2|Qwen4|Sage|LFM) CUDA (card|prefill) "
    r"type=(\d+) host launches=(\d+) assignments=(\d+)$", re.MULTILINE,
)


def grouped_hits(stderr: str, model: Model, *, prefill_only: bool = False) -> tuple[bool, bool]:
    hits = [(match.group(2), int(match.group(4)), int(match.group(5)))
            for match in GROUPED_TRACE.finditer(stderr) if match.group(1) == model.trace_name]
    card = any(phase == "card" and launches > 0 and assignments > 0 for phase, launches, assignments in hits)
    prefill = any(phase == "prefill" and launches > 0 for phase, launches, _ in hits)
    if prefill_only:
        require(prefill, f"{model.name} prefill-only arm has no real prefill launch")
        require(not card, f"{model.name} prefill-only arm leaked a card launch")
    else:
        require(card or prefill, f"{model.name} grouped arm has no real card/prefill launch")
    return card, prefill


TRIM_TRACE = re.compile(
    r"^\[herd-resident-trim\] partial resident=(\d+)/(\d+) advised_bytes=(\d+) spans=(\d+)$",
    re.MULTILINE,
)


def trim_hits(stderr: str) -> list[tuple[int, int, int, int]]:
    return [tuple(map(int, match.groups())) for match in TRIM_TRACE.finditer(stderr)]


def checkpoint_hits(stderr: str, *, enabled: bool) -> None:
    if enabled:
        require("checkpoint heap is pooled" in stderr, "enabled checkpoint arm did not activate the pool")
        require(re.search(r"live_blocks=\d+ parked_bytes=\d+", stderr) is not None,
                "enabled checkpoint arm did not report pool statistics")
        require("off by HERD_STABLE_CHECKPOINT=0" not in stderr,
                "enabled checkpoint arm reported the disable switch")
    else:
        require("off by HERD_STABLE_CHECKPOINT=0" in stderr,
                "disabled checkpoint arm did not report HERD_STABLE_CHECKPOINT=0")
        require("checkpoint heap is pooled" not in stderr,
                "disabled checkpoint arm activated the pool")


def command_text(model: Model, prompt: tuple[int, ...]) -> str:
    return ",".join(map(str, prompt))


def check_grouped(exe: Path, model: Model) -> None:
    require(len(model.prompt_a) >= 48 and len(model.prompt_b) >= 48,
            f"{model.name} grouped prompts must each contain at least 48 tokens")
    require(model.prompt_a != model.prompt_b, f"{model.name} grouped prompts must differ")
    baseline = run_bgen(exe, model, "none", model.prompt_a, model.prompt_b)
    enabled = run_bgen(exe, model, "grouped-moe", model.prompt_a, model.prompt_b)
    base_tokens = parse_bgen(baseline.stdout)
    actual_tokens = parse_bgen(enabled.stdout)
    require(actual_tokens == base_tokens,
            f"{model.name} grouped output mismatch: {actual_tokens} != {base_tokens}")
    card, prefill = grouped_hits(enabled.stderr, model)
    print(f"PASS grouped {model.name}: card={card} prefill={prefill} tokens={actual_tokens}")

    if model.name == "inkling":
        only = run_bgen(exe, model, "grouped-moe", model.prompt_a, model.prompt_b,
                        extra_env={"HERD_GROUPED_MOE_INKLING_PREFILL_ONLY": "1"})
        require(parse_bgen(only.stdout) == base_tokens,
                f"{model.name} prefill-only output mismatch")
        grouped_hits(only.stderr, model, prefill_only=True)
        print(f"PASS grouped {model.name}: prefill-only hit with zero card launches")


def check_trim(exe: Path, model: Model) -> None:
    prompt_a = model.prompt_a[:64]
    prompt_b = model.prompt_b[:64]
    commands = f"GEN 4 {command_text(model, prompt_a)}\nGEN 4 {command_text(model, prompt_b)}\nQUIT\n"
    baseline = run_serve(exe, model, "none", commands, batch=0, context=512, threads=4,
                         extra_args=["--expert-swaps", "0"],
                         extra_env={"STRATA_POLY_MIRROR": "0"})
    enabled = run_serve(exe, model, "resident-trim", commands, batch=0, context=512, threads=4,
                        extra_args=["--expert-swaps", "0"],
                        extra_env={"HERD_RESIDENT_TRIM_TRACE": "1", "STRATA_POLY_MIRROR": "0"})
    base_tokens = parse_direct_generations(baseline.stdout, expected=2)
    actual_tokens = parse_direct_generations(enabled.stdout, expected=2)
    require(actual_tokens == base_tokens, f"{model.name} trim output mismatch: {actual_tokens} != {base_tokens}")
    hits = trim_hits(enabled.stderr)
    require(len(hits) >= 2, f"{model.name} trim expected at least two partial-resident reports, got {hits}")
    require(any(advised > 0 for _, _, advised, _ in hits),
            f"{model.name} trim never advised a positive byte count: {hits}")
    print(f"PASS trim {model.name}: reports={hits} tokens={actual_tokens}")


def checkpoint_dir() -> Path:
    root = Path.cwd()
    build = root / "build"
    preferred = build if build.is_dir() else root
    tmp = Path(tempfile.gettempdir())
    try:
        pref_free = shutil.disk_usage(preferred).free
        tmp_free = shutil.disk_usage(tmp).free
        if pref_free < 6 * (1024 ** 3) and tmp_free > pref_free:
            return tmp
    except OSError:
        pass
    return preferred


def check_checkpoint(exe: Path, model: Model) -> None:
    prompt = model.prompt_a[:64]
    with tempfile.TemporaryDirectory(prefix="cross-model-checkpoint-", dir=checkpoint_dir()) as work:
        enabled_state = Path(work) / f"{model.name}-enabled.state"
        disabled_state = Path(work) / f"{model.name}-disabled.state"
        first_enabled = run_serve(exe, model, "stable-checkpoint",
                                  f"GEN 4 {command_text(model, prompt)}\nSAVE {enabled_state}\nQUIT\n",
                                  batch=0, context=512, threads=4)
        first_disabled = run_serve(exe, model, "stable-checkpoint",
                                   f"GEN 4 {command_text(model, prompt)}\nSAVE {disabled_state}\nQUIT\n",
                                   batch=0, context=512, threads=4,
                                   extra_env={"HERD_STABLE_CHECKPOINT": "0"})
        enabled_first = parse_direct_generations(first_enabled.stdout, expected=1)
        disabled_first = parse_direct_generations(first_disabled.stdout, expected=1)
        require(enabled_first == disabled_first,
                f"{model.name} checkpoint first generation mismatch: {enabled_first} != {disabled_first}")
        require("\nSAVED " in first_enabled.stdout and "\nSAVED " in first_disabled.stdout,
                f"{model.name} checkpoint SAVE was not acknowledged")
        require(enabled_state.is_file() and enabled_state.stat().st_size > 0,
                f"{model.name} enabled SAVE produced no checkpoint")
        require(disabled_state.is_file() and disabled_state.stat().st_size > 0,
                f"{model.name} disabled SAVE produced no checkpoint")
        continuation = prompt + tuple(enabled_first[0])
        enabled = run_serve(exe, model, "stable-checkpoint",
                            f"RESTORE {enabled_state}\nGEN 4 {command_text(model, continuation)}\nQUIT\n",
                            batch=0, context=512, threads=4)
        disabled = run_serve(exe, model, "stable-checkpoint",
                             f"RESTORE {disabled_state}\nGEN 4 {command_text(model, continuation)}\nQUIT\n",
                             batch=0, context=512, threads=4,
                             extra_env={"HERD_STABLE_CHECKPOINT": "0"})
        require("\nRESTORED " in enabled.stdout and "\nRESTORED " in disabled.stdout,
                f"{model.name} checkpoint RESTORE was not acknowledged")
        enabled_tokens = parse_direct_generations(enabled.stdout, expected=1)
        disabled_tokens = parse_direct_generations(disabled.stdout, expected=1)
        require(enabled_tokens == disabled_tokens,
                f"{model.name} checkpoint continuation mismatch: {enabled_tokens} != {disabled_tokens}")
        checkpoint_hits(first_enabled.stderr, enabled=True)
        checkpoint_hits(enabled.stderr, enabled=True)
        checkpoint_hits(first_disabled.stderr, enabled=False)
        checkpoint_hits(disabled.stderr, enabled=False)
        print(f"PASS checkpoint {model.name}: bytes={enabled_state.stat().st_size} tokens={enabled_first + enabled_tokens}")


@dataclass(frozen=True)
class Qwen4OrthoCase:
    name: str
    modules: str
    mode: str                    # "gen" | "bgen" | "save_restore"
    graphs: bool
    env: tuple[tuple[str, str], ...]
    token_contract: str          # "baseline" | "exact" | "bounded" | "shifted"
    required_traces: tuple[str, ...]
    forbidden_traces: tuple[str, ...] = ()
    min_prefill_ratio: float = 0.0
    min_decode_ratio: float = 0.0
    differs_from: str | None = None
    baseline_key: str | None = None
    prompt_len: int = 288
    max_new: int = 16


TRACE_SIGNATURES: dict[str, re.Pattern[str]] = {
    "tq_saw4": re.compile(r"Qwen4 saw4k4v compressed write\+"),
    "tq_t4k3v": re.compile(r"Qwen4 turbo4k3v compressed write\+"),
    "bfla_reg": re.compile(r"registered CUDA V2 provider HERD_BFLA"),
    "bfla_hit": re.compile(r"BFLA CUDA V2 Qwen4 attention"),
    "hachi_v2": re.compile(r"HachiWare CUDA V2 Qwen4 attention"),
    "leap": re.compile(r"Qwen4 sigmoid GDN compact state"),
    "leap_hit": re.compile(r"\[herd-leapquant\] Qwen4 GDN hit"),
    "bcd": re.compile(r"(?:\[herd-batch-copy\]|prefill over decode: prefill active)"),
    "grouped": re.compile(
        r"\[herd\] grouped-moe Qwen4 CUDA (?:card|resident|prefill) type=\d+ host launches=[1-9]\d*"
    ),
    "grouped_card": re.compile(
        r"\[herd\] grouped-moe Qwen4 CUDA card type=\d+ host launches=[1-9]\d*"
    ),
    "grouped_resident": re.compile(
        r"\[herd\] grouped-moe Qwen4 CUDA resident type=\d+ host launches=[1-9]\d*"
    ),
    "grouped_prefill": re.compile(
        r"\[herd\] grouped-moe Qwen4 CUDA prefill type=\d+ host launches=[1-9]\d*"
    ),
    "trim": re.compile(r"\[herd-resident-trim\] (?:keep|partial) resident=\d+/\d+"),
    "ckpt": re.compile(r"checkpoint heap is pooled"),
    "handoff_decode": re.compile(r"\[herd\] inkling-expert-handoff\.decode hits=[1-9]\d*"),
    "handoff_batch": re.compile(r"\[herd\] inkling-expert-handoff: batch calls=[1-9]\d*"),
    "yarn": re.compile(r"\[herd\] yarn-rope: (?:Qwen4|qwen4exp) factor="),
    "native_kv": re.compile(r"\[herd\] Qwen4 native KV"),
    "seam_inactive": re.compile(r"\[herd\] no seams in this image"),
    # HIP first-class citizenship & anti-silent-fallback trace signatures:
    "hip_q4_tq_saw4": re.compile(r"\[herd\] Qwen4 saw4k4v compressed write\+"),
    "hip_q4_tq_t4k3v": re.compile(r"\[herd\] Qwen4 turbo4k3v compressed write\+"),
    "hip_q4_bfla_hit": re.compile(r"\[herd-bfla\] HIP Qwen4 prefill hit"),
    "hip_q4_hachi_hit": re.compile(r"\[herd-hachi\] HIP Qwen4 (?:sealed|decode hit)"),
    "hip_q4_grouped": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP (?:card|fused-gate-up|prefill|shared|slots) type=\d+ host launches=[1-9]\d*"
    ),
    "hip_q4_grouped_card": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP card type=\d+ host launches=[1-9]\d*"
    ),
    "hip_q4_grouped_fused_gu": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP fused-gate-up type=\d+ host launches=[1-9]\d*"
    ),
    "hip_q4_grouped_prefill": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP prefill type=\d+ host launches=[1-9]\d*"
    ),
    "hip_q4_grouped_shared": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP shared type=\d+ host launches=[1-9]\d*"
    ),
    "hip_q4_grouped_slots": re.compile(
        r"\[herd\] grouped-moe Qwen4 HIP slots type=\d+ host launches=[1-9]\d*"
    ),
    "hip_sage_grouped": re.compile(
        r"\[herd\] grouped-moe Sage HIP (?:card|fused-gate-up|prefill|shared|slots) type=\d+ host launches=[1-9]\d*"
    ),
    "hip_sage_grouped_fused_gu": re.compile(
        r"\[herd\] grouped-moe Sage HIP fused-gate-up type=\d+ host launches=[1-9]\d*"
    ),
    "hip_sage_grouped_prefill": re.compile(
        r"\[herd\] grouped-moe Sage HIP prefill type=\d+ host launches=[1-9]\d*"
    ),
    "hip_sage_grouped_shared": re.compile(
        r"\[herd\] grouped-moe Sage HIP shared type=\d+ host launches=[1-9]\d*"
    ),
    "hip_sage_tq_saw4": re.compile(r"HERD_TQ_KV=saw4k4v"),
    "hip_sage_bfla_hit": re.compile(r"\[herd-bfla\]"),
    "hip_sage_hachi_hit": re.compile(r"\[herd-hachi\] (?:sealed|decode hit|batched hit)"),
    "hip_sage_leap_hit": re.compile(r"\[herd-leapquant\] gdn hit"),
}

ALL_QWEN4_MAIN_MODULES = (
    "turboquant-kv,leapquant-v3,batch-copy-draft,grouped-moe,"
    "resident-trim,stable-checkpoint,inkling-expert-handoff"
)
NONLOSSY_STRICT_MODULES = (
    "batch-copy-draft,grouped-moe,"
    "resident-trim,stable-checkpoint,inkling-expert-handoff"
)
NONLOSSY_QWEN4_MODULES = f"leapquant-v3,{NONLOSSY_STRICT_MODULES}"
ENV_SAW4_ALL = (
    ("HERD_TQ_KV", "saw4k4v"),
    ("HERD_BFLA", "1"),
    ("HERD_BFLA_MIN_KEYS", "256"),
    ("HERD_HACHI", "1"),
    ("HERD_HACHI_MIN_KEYS", "128"),
    ("HERD_LEAP", "1"),
    ("HERD_PREFILL_OVER_DECODE", "1"),
    ("HERD_RESIDENT_TRIM_TRACE", "1"),
    ("HERD_BATCH_COPY_TRACE", "1"),
)
ENV_NONLOSSY = (
    ("HERD_LEAP", "1"),
    ("HERD_PREFILL_OVER_DECODE", "1"),
    ("HERD_RESIDENT_TRIM_TRACE", "1"),
    ("HERD_BATCH_COPY_TRACE", "1"),
)
ENV_STRICT_NONLOSSY = (
    ("HERD_PREFILL_OVER_DECODE", "1"),
    ("HERD_RESIDENT_TRIM_TRACE", "1"),
    ("HERD_BATCH_COPY_TRACE", "1"),
)

# Ordered Constrained Combinatorial Testing (N=8 modules + prompt_len/graphs/batch/archive axes),
# highest-risk full orthogonal stacks & isolation culprits first.
QWEN4_NV_CASES: tuple[Qwen4OrthoCase, ...] = (
    Qwen4OrthoCase(
        "none_gen_decode_only", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=16, max_new=8,
    ),
    Qwen4OrthoCase(
        "none_gen_graphs", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "none_bgen_graphs", "none", "bgen", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "none_bgen4_graphs", "none", "bgen4", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "none_bgen_nographs", "none", "bgen", False, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "none_bgen_long_graphs", "none", "bgen", True, (),
        "baseline", ("seam_inactive",), prompt_len=1280, max_new=16,
    ),
    Qwen4OrthoCase(
        "none_gen_long_graphs", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=1280, max_new=24,
    ),
    Qwen4OrthoCase(
        "err_grouped_gen_decode_only", "grouped-moe", "gen", True, (),
        "exact", ("grouped_resident",), min_prefill_ratio=0.0, min_decode_ratio=0.92,
        baseline_key="none_gen_decode_only", prompt_len=16, max_new=8,
    ),
    Qwen4OrthoCase(
        "iso_all_bgen4_no_hachi_saw4k4v", ALL_QWEN4_MAIN_MODULES, "bgen4", True,
        (("HERD_TQ_KV", "saw4k4v"), ("HERD_LEAP", "1"), ("HERD_PREFILL_OVER_DECODE", "1"),
         ("HERD_RESIDENT_TRIM_TRACE", "1"), ("HERD_BATCH_COPY_TRACE", "1")),
        "bounded",
        ("tq_saw4", "leap", "leap_hit", "bcd", "grouped_resident", "grouped_prefill", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",), min_prefill_ratio=0.98, min_decode_ratio=0.98,
        baseline_key="none_bgen4_graphs", prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_all_bgen4_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "bgen4", True, ENV_SAW4_ALL,
        "bounded",
        ("tq_saw4", "bfla_reg", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped_resident", "grouped_prefill", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",), min_prefill_ratio=0.93, min_decode_ratio=0.72,
        baseline_key="none_bgen4_graphs", prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_grouped_bgen4_graphs", "grouped-moe", "bgen4", True, (),
        "exact", ("grouped_resident", "grouped_prefill"), min_prefill_ratio=0.98, min_decode_ratio=0.98,
        baseline_key="none_bgen4_graphs", prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_all_bgen_long_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "bgen", True, ENV_SAW4_ALL,
        "bounded",
        ("tq_saw4", "bfla_reg", "bfla_hit", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped_resident", "grouped_prefill", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",), min_prefill_ratio=0.95, min_decode_ratio=0.90,
        baseline_key="none_bgen_long_graphs", prompt_len=1280, max_new=16,
    ),
    Qwen4OrthoCase(
        "err_all_bgen_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "bgen", True, ENV_SAW4_ALL,
        "bounded",
        ("tq_saw4", "bfla_reg", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped_resident", "grouped_prefill", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",), min_prefill_ratio=0.93, min_decode_ratio=0.74,
        baseline_key="none_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "err_all_gen_long_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "gen", True, ENV_SAW4_ALL,
        "bounded",
        ("tq_saw4", "bfla_reg", "bfla_hit", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped_prefill", "trim", "ckpt", "handoff_decode"),
        ("native_kv",), min_prefill_ratio=0.90, min_decode_ratio=0.90,
        baseline_key="none_gen_long_graphs", prompt_len=1280, max_new=24,
    ),
    Qwen4OrthoCase(
        "err_save_restore_all_yarn",
        f"{ALL_QWEN4_MAIN_MODULES},yarn-rope", "save_restore", True,
        ENV_SAW4_ALL + (("HERD_YARN_FACTOR", "4"), ("HERD_YARN_EXT_FACTOR", "0")),
        "bounded",
        ("tq_saw4", "bfla_reg", "hachi_v2", "leap", "grouped", "trim", "ckpt", "yarn"),
        ("native_kv",), prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_all_bgen_nographs_turbo4k3v", ALL_QWEN4_MAIN_MODULES, "bgen", False,
        (("HERD_TQ_KV", "turbo4k3v"),) + ENV_SAW4_ALL[1:],
        "bounded",
        ("tq_t4k3v", "bfla_reg", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped", "trim", "ckpt", "handoff_decode"),
        ("native_kv",), min_prefill_ratio=0.92, min_decode_ratio=0.66,
        baseline_key="none_bgen_nographs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_tq_bgen_graphs", "turboquant-kv", "bgen", True,
        (("HERD_TQ_KV", "saw4k4v"), ("HERD_BFLA", "1"), ("HERD_BFLA_MIN_KEYS", "256"),
         ("HERD_HACHI", "1"), ("HERD_HACHI_MIN_KEYS", "128")),
        "bounded", ("tq_saw4", "bfla_reg", "bfla_hit", "hachi_v2"),
        ("native_kv",), min_prefill_ratio=0.90, min_decode_ratio=0.74,
        baseline_key="none_bgen_long_graphs", prompt_len=1280, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_tq_saw4_gen_graphs", "turboquant-kv", "gen", True,
        (("HERD_TQ_KV", "saw4k4v"),),
        "bounded", ("tq_saw4",),
        ("native_kv",), min_prefill_ratio=0.96, min_decode_ratio=0.96,
        baseline_key="none_gen_graphs", prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_grouped_bgen_graphs", "grouped-moe", "bgen", True, (),
        "exact", ("grouped_resident", "grouped_prefill"), min_prefill_ratio=0.97, min_decode_ratio=0.97,
        baseline_key="none_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_leap_bgen_graphs", "leapquant-v3", "bgen", True, (("HERD_LEAP", "1"),),
        "bounded", ("leap", "leap_hit"), min_prefill_ratio=0.94, min_decode_ratio=0.90,
        baseline_key="none_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_strict_nonlossy_gen_graphs", NONLOSSY_STRICT_MODULES, "gen", True, ENV_STRICT_NONLOSSY,
        "exact",
        ("bcd", "grouped", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        min_prefill_ratio=0.96, min_decode_ratio=0.96,
        baseline_key="none_gen_graphs", prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_nonlossy_bgen_graphs", NONLOSSY_QWEN4_MODULES, "bgen", True, ENV_NONLOSSY,
        "bounded",
        ("leap", "leap_hit", "bcd", "grouped", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        min_prefill_ratio=0.96, min_decode_ratio=0.92,
        baseline_key="none_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_nonlossy_gen_graphs", NONLOSSY_QWEN4_MODULES, "gen", True, ENV_NONLOSSY,
        "bounded",
        ("leap", "leap_hit", "bcd", "grouped", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        min_prefill_ratio=0.96, min_decode_ratio=0.96,
        baseline_key="none_gen_graphs", prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_tq_bfla_hachi_gen_graphs", "turboquant-kv", "gen", True,
        (("HERD_TQ_KV", "saw4k4v"), ("HERD_BFLA", "1"), ("HERD_BFLA_MIN_KEYS", "256"),
         ("HERD_HACHI", "1"), ("HERD_HACHI_MIN_KEYS", "128")),
        "bounded", ("tq_saw4", "bfla_reg", "bfla_hit", "hachi_v2"),
        ("native_kv",), min_prefill_ratio=0.90, min_decode_ratio=0.90,
        baseline_key="none_gen_long_graphs", prompt_len=1280, max_new=24,
    ),
    Qwen4OrthoCase(
        "iso_grouped_gen_graphs", "grouped-moe", "gen", True, (),
        "exact", ("grouped_prefill",), min_prefill_ratio=0.96, min_decode_ratio=0.96,
        baseline_key="none_gen_graphs", prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_handoff_gen_graphs", "inkling-expert-handoff", "gen", True, (),
        "exact", ("handoff_decode", "handoff_batch"),
        min_prefill_ratio=0.96, min_decode_ratio=0.96,
        baseline_key="none_gen_graphs", prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_yarn_all_gen_graphs",
        f"{ALL_QWEN4_MAIN_MODULES},yarn-rope", "gen", True,
        ENV_SAW4_ALL + (("HERD_YARN_FACTOR", "4"), ("HERD_YARN_EXT_FACTOR", "0")),
        "shifted",
        ("tq_saw4", "bfla_reg", "bfla_hit", "hachi_v2", "leap", "grouped", "trim", "ckpt", "yarn"),
        ("native_kv",), differs_from="err_all_gen_long_graphs_saw4k4v",
        prompt_len=1280, max_new=24,
    ),
)

# Ordered Constrained Combinatorial Testing for Qwen4 on HIP (first-class parity & anti-silent-fallback).
# Error-prone multi-slot/fused/shared/long-context orthogonal subsets come first.
QWEN4_HIP_CASES: tuple[Qwen4OrthoCase, ...] = (
    Qwen4OrthoCase(
        "none_hip_gen_decode_only", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=16, max_new=8,
    ),
    Qwen4OrthoCase(
        "none_hip_gen_graphs", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=16,
    ),
    Qwen4OrthoCase(
        "none_hip_bgen_graphs", "none", "bgen", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "none_hip_bgen4_graphs", "none", "bgen4", True, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "none_hip_bgen4_nographs", "none", "bgen4", False, (),
        "baseline", ("seam_inactive",), prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "none_hip_gen_long_graphs", "none", "gen", True, (),
        "baseline", ("seam_inactive",), prompt_len=1280, max_new=24,
    ),
    Qwen4OrthoCase(
        "none_hip_bgen_long_graphs", "none", "bgen", True, (),
        "baseline", ("seam_inactive",), prompt_len=1280, max_new=16,
    ),
    Qwen4OrthoCase(
        "err_hip_all_bgen4_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "bgen4", True, ENV_SAW4_ALL,
        "bounded",
        ("hip_q4_tq_saw4", "hip_q4_hachi_hit", "leap", "leap_hit",
         "bcd", "hip_q4_grouped_card", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill",
         "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",), min_prefill_ratio=1.00, min_decode_ratio=1.00,
        baseline_key="none_hip_bgen4_graphs", prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_hip_grouped_bgen_graphs", "grouped-moe", "bgen", True, (),
        "exact", ("hip_q4_grouped_card", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill"),
        min_prefill_ratio=1.02, min_decode_ratio=1.02,
        baseline_key="none_hip_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "err_hip_grouped_bgen4_nographs", "grouped-moe", "bgen4", False, (),
        "exact", ("hip_q4_grouped_card", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill"),
        min_prefill_ratio=1.02, min_decode_ratio=1.02,
        baseline_key="none_hip_bgen4_nographs", prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_hip_grouped_gen_decode_only", "grouped-moe", "gen", True, (),
        "exact", ("hip_q4_grouped_shared",), min_prefill_ratio=0.0, min_decode_ratio=1.00,
        baseline_key="none_hip_gen_decode_only", prompt_len=16, max_new=8,
    ),
    Qwen4OrthoCase(
        "err_hip_all_gen_long_graphs_saw4k4v", ALL_QWEN4_MAIN_MODULES, "gen", True, ENV_SAW4_ALL,
        "bounded",
        ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit", "leap", "leap_hit",
         "bcd", "hip_q4_grouped_prefill", "trim", "ckpt", "handoff_decode"),
        ("native_kv",), min_prefill_ratio=1.00, min_decode_ratio=1.00,
        baseline_key="none_hip_gen_long_graphs", prompt_len=1280, max_new=24,
    ),
    Qwen4OrthoCase(
        "err_hip_save_restore_all_yarn",
        f"{ALL_QWEN4_MAIN_MODULES},yarn-rope", "save_restore", True,
        ENV_SAW4_ALL + (("HERD_YARN_FACTOR", "4"), ("HERD_YARN_EXT_FACTOR", "0")),
        "bounded",
        ("hip_q4_tq_saw4", "hip_q4_hachi_hit", "leap", "hip_q4_grouped", "trim", "ckpt", "yarn"),
        ("native_kv",), prompt_len=288, max_new=8,
    ),
    Qwen4OrthoCase(
        "iso_hip_nonlossy_bgen_graphs", NONLOSSY_QWEN4_MODULES, "bgen", True, ENV_NONLOSSY,
        "bounded",
        ("leap", "leap_hit", "bcd", "hip_q4_grouped_card", "hip_q4_grouped_fused_gu",
         "hip_q4_grouped_prefill", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        min_prefill_ratio=1.00, min_decode_ratio=1.00,
        baseline_key="none_hip_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_hip_tq_bfla_hachi_bgen_long", "turboquant-kv", "bgen", True,
        (("HERD_TQ_KV", "saw4k4v"), ("HERD_BFLA", "1"), ("HERD_BFLA_MIN_KEYS", "256"),
         ("HERD_HACHI", "1"), ("HERD_HACHI_MIN_KEYS", "128")),
        "bounded", ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit"),
        ("native_kv",), min_prefill_ratio=1.00, min_decode_ratio=0.95,
        baseline_key="none_hip_bgen_long_graphs", prompt_len=1280, max_new=16,
    ),
    Qwen4OrthoCase(
        "iso_hip_leap_bgen_graphs", "leapquant-v3", "bgen", True, (("HERD_LEAP", "1"),),
        "bounded", ("leap", "leap_hit"), min_prefill_ratio=0.98, min_decode_ratio=1.00,
        baseline_key="none_hip_bgen_graphs", prompt_len=288, max_new=12,
    ),
    Qwen4OrthoCase(
        "iso_hip_yarn_all_gen_graphs",
        f"{ALL_QWEN4_MAIN_MODULES},yarn-rope", "gen", True,
        ENV_SAW4_ALL + (("HERD_YARN_FACTOR", "4"), ("HERD_YARN_EXT_FACTOR", "0")),
        "shifted",
        ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit", "leap", "hip_q4_grouped", "trim", "ckpt", "yarn"),
        ("native_kv",), differs_from="err_hip_all_gen_long_graphs_saw4k4v",
        prompt_len=1280, max_new=24,
    ),
)


@dataclass(frozen=True)
class SpeedupParityRow:
    arm: str
    q4_base_p: float
    q4_base_d: float
    q4_arm_p: float
    q4_arm_d: float
    sage_base_p: float
    sage_base_d: float
    sage_arm_p: float
    sage_arm_d: float
    q4_stderr: str
    sage_stderr: str
    req_q4_traces: tuple[str, ...]
    req_sage_traces: tuple[str, ...]
    min_q4_prefill_ratio: float = 0.98
    min_q4_decode_ratio: float = 0.98
    rel_to_sage: float = 0.98


def audit_qwen4_vs_sage_speedup(rows: tuple[SpeedupParityRow, ...] | list[SpeedupParityRow]) -> list[tuple[str, float, float, float, float]]:
    require(len(rows) > 0, "empty Qwen4-vs-Sage speedup parity table")
    seen: set[str] = set()
    summary: list[tuple[str, float, float, float, float]] = []
    for row in rows:
        require(row.arm not in seen, f"duplicate parity arm {row.arm}")
        seen.add(row.arm)
        vals = (row.q4_base_p, row.q4_base_d, row.q4_arm_p, row.q4_arm_d,
                row.sage_base_p, row.sage_base_d, row.sage_arm_p, row.sage_arm_d)
        require(all(math.isfinite(v) and v > 0.0 for v in vals),
                f"{row.arm}: non-finite or non-positive throughput {vals}")
        verify_qwen4_trace_signature(row.q4_stderr, row.req_q4_traces, ("native_kv",))
        verify_qwen4_trace_signature(row.sage_stderr, row.req_sage_traces, ())
        q4_pr = row.q4_arm_p / row.q4_base_p
        q4_dr = row.q4_arm_d / row.q4_base_d
        sg_pr = row.sage_arm_p / row.sage_base_p
        sg_dr = row.sage_arm_d / row.sage_base_d
        require(q4_pr >= row.min_q4_prefill_ratio and q4_dr >= row.min_q4_decode_ratio,
                f"{row.arm}: Qwen4 speedup below floor prefill={q4_pr:.3f}x (<{row.min_q4_prefill_ratio:.3f}x) "
                f"decode={q4_dr:.3f}x (<{row.min_q4_decode_ratio:.3f}x)")
        require(q4_pr >= sg_pr * row.rel_to_sage and q4_dr >= sg_dr * row.rel_to_sage,
                f"{row.arm}: Qwen4 speedup trails Sage (prefill {q4_pr:.3f}x vs {sg_pr:.3f}x, "
                f"decode {q4_dr:.3f}x vs {sg_dr:.3f}x, rel={row.rel_to_sage:.2f})")
        summary.append((row.arm, q4_pr, sg_pr, q4_dr, sg_dr))
    return summary


def qwen4_ortho_prompts(length: int = 288) -> tuple[tuple[int, ...], tuple[int, ...]]:
    prompt_a = tuple((i * 13 + 16) % 200 + 11 for i in range(length))
    prompt_b = tuple((i * 17 + 23) % 200 + 11 for i in range(length))
    return prompt_a, prompt_b


def parse_done_metrics(stdout: str) -> tuple[int, int, float, float]:
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "DONE":
            return int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
    raise CheckError(f"missing DONE metrics line in stdout:\n{stdout[-2000:]}")


def parse_bgen_metrics(stdout: str, batch: int = 2) -> tuple[float, float]:
    done_ms: list[float] = []
    bdone_rows: list[tuple[int, float]] = []
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "DONE":
            done_ms.append(float(parts[3]))
        elif len(parts) >= 5 and parts[0] == "BDONE":
            bdone_rows.append((int(parts[1]), float(parts[4])))
    prefill_ms = sum(done_ms)
    require(len(bdone_rows) == batch and prefill_ms > 0.0,
            f"missing BGEN DONE/BDONE timing lines (done={len(done_ms)}/{batch}, bdone={len(bdone_rows)}/{batch}):\n{stdout[-2000:]}")
    by_slot = {slot: ms for slot, ms in bdone_rows}
    if len(done_ms) == batch and len(by_slot) == batch and all(s in by_slot for s in range(batch)):
        # Slot k starts its BDONE timer at t_admit[k] = sum(done_ms[:k+1]).
        # Subtracting sum(done_ms[k+1:]) removes later slots' prefill from earlier
        # slots' BDONE when BCO does not coalesce (e.g. prefill-over-decode), and
        # reduces identically to max(bdone) whenever BCO makes done_ms[1:] == 0.
        decode_ms = max(by_slot[s] - sum(done_ms[s + 1:]) for s in range(batch))
    else:
        decode_ms = max(ms for _, ms in bdone_rows)
    require(decode_ms > 0.0, f"non-positive net BGEN decode_ms={decode_ms} (done={done_ms}, bdone={bdone_rows})")
    return prefill_ms, decode_ms


def verify_qwen4_trace_signature(stderr: str, required: tuple[str, ...],
                                 forbidden: tuple[str, ...]) -> None:
    missing = [key for key in required if not TRACE_SIGNATURES[key].search(stderr)]
    leaked = [key for key in forbidden if TRACE_SIGNATURES[key].search(stderr)]
    require(not missing and not leaked,
            f"trace signature violation: missing={missing} leaked={leaked}")


def _check_no_collapse(name: str, tokens: object) -> None:
    seqs = list(tokens.values()) if isinstance(tokens, dict) else [tokens]
    for seq in seqs:
        if len(seq) < 8:
            continue
        cur, best = 1, 1
        for prev, nxt in zip(seq, seq[1:]):
            cur = cur + 1 if nxt == prev else 1
            if cur > best:
                best = cur
        min_uniq = 3 if len(seq) >= 12 else 2
        require(best < 8 and len(set(seq)) >= min_uniq,
                f"{name} output collapsed (const_run={best}, uniq={len(set(seq))}, seq={seq})")


def run_ortho_matrix(exe: Path, model: Model, cases: tuple[Qwen4OrthoCase, ...], label: str) -> None:
    baselines: dict[str, object] = {}
    outputs: dict[str, object] = {}
    base_perf: dict[str, tuple[float, float]] = {}
    failures: list[str] = []

    for case in cases:
        prompt_a, prompt_b = qwen4_ortho_prompts(case.prompt_len)
        new_n = case.max_new
        env = dict(case.env)
        try:
            def run_once() -> tuple[object, str, float, float, float]:
                if case.mode == "gen":
                    res = run_serve(
                        exe, model, case.modules,
                        f"GEN {new_n} temperature=0 top_k=1 {command_text(model, prompt_a)}\nQUIT\n",
                        batch=0, context=2048, prompt_batch=128, threads=8,
                        extra_env=env, kv_override="q8_0", graphs=case.graphs,
                    )
                    toks = parse_direct_generations(res.stdout, expected=1, per_generation=new_n)[0]
                    _, n_prompt, p_ms, d_ms = parse_done_metrics(res.stdout)
                    return toks, res.stderr, n_prompt * 1000.0 / max(p_ms, 0.1), new_n * 1000.0 / max(d_ms, 0.1), 0.0
                if case.mode in ("bgen", "bgen4"):
                    batch_n = 4 if case.mode == "bgen4" else 2
                    res = run_bgen(
                        exe, model, case.modules, prompt_a, prompt_b,
                        extra_env=env, max_new=new_n, kv_override="q8_0", graphs=case.graphs, batch=batch_n,
                    )
                    toks = parse_bgen(res.stdout, expected=new_n, batch=batch_n)
                    p_ms, b_ms = parse_bgen_metrics(res.stdout, batch=batch_n)
                    p_rate = (batch_n * len(prompt_a)) * 1000.0 / max(p_ms, 0.1)
                    wall_ms = getattr(res, "wall_s", b_ms / 1000.0) * 1000.0
                    # When HERD_PREFILL_OVER_DECODE preempts decode while sequential slots prefill,
                    # max(BDONE) double-counts later slots' prefill inside slot 0's BDONE timer;
                    # use total non-overlapped wall throughput when total prompt exceeds co-read budget.
                    if env.get("HERD_PREFILL_OVER_DECODE") == "1" and batch_n * len(prompt_a) > 2048:
                        d_rate = (batch_n * (len(prompt_a) + new_n)) * 1000.0 / max(wall_ms, 0.1)
                    else:
                        d_rate = (batch_n * new_n) * 1000.0 / max(b_ms, 0.1)
                    e2e_rate = (batch_n * (len(prompt_a) + new_n)) * 1000.0 / max(wall_ms, 0.1)
                    return toks, res.stderr, p_rate, d_rate, e2e_rate
                if case.mode == "save_restore":
                    half_n = max(4, new_n // 2)
                    with tempfile.TemporaryDirectory(prefix="qwen4-sr-", dir=checkpoint_dir()) as work:
                        state_file = Path(work) / "qwen4-all.state"
                        first = run_serve(
                            exe, model, case.modules,
                            f"GEN {half_n} temperature=0 top_k=1 {command_text(model, prompt_a)}\nSAVE {state_file}\nQUIT\n",
                            batch=0, context=2048, prompt_batch=128, threads=8,
                            extra_env=env, kv_override="q8_0", graphs=case.graphs,
                        )
                        require("\nSAVED " in first.stdout and state_file.is_file() and state_file.stat().st_size > 0,
                                f"{case.name}: SAVE failed")
                        t0 = parse_direct_generations(first.stdout, expected=1, per_generation=half_n)[0]
                        cont = prompt_a + tuple(t0)
                        res = run_serve(
                            exe, model, case.modules,
                            f"RESTORE {state_file}\nGEN {half_n} temperature=0 top_k=1 {command_text(model, cont)}\nQUIT\n",
                            batch=0, context=2048, prompt_batch=128, threads=8,
                            extra_env=env, kv_override="q8_0", graphs=case.graphs,
                        )
                        require("\nRESTORED " in res.stdout, f"{case.name}: RESTORE failed")
                        toks = t0 + parse_direct_generations(res.stdout, expected=1, per_generation=half_n)[0]
                        bad_env = dict(env)
                        bad_env["HERD_YARN_FACTOR"] = "off"
                        bad = run_serve(
                            exe, model, case.modules, f"RESTORE {state_file}\nQUIT\n",
                            batch=0, context=2048, prompt_batch=128, threads=8,
                            extra_env=bad_env, kv_override="q8_0", graphs=case.graphs,
                        )
                        require("SERR invalid " in bad.stdout and "\nRESTORED " not in bad.stdout,
                                f"{case.name}: cross-YaRN RESTORE was not rejected: {bad.stdout}")
                    return toks, first.stderr + "\n" + res.stderr, 0.0, 0.0, 0.0
                raise CheckError(f"unknown mode {case.mode}")

            tokens, trace_blob, p_tps, d_tps, e2e_tps = run_once()
            outputs[case.name] = tokens
            _check_no_collapse(case.name, tokens)
            verify_qwen4_trace_signature(trace_blob, case.required_traces, case.forbidden_traces)

            if case.token_contract == "baseline":
                baselines[case.name] = tokens
                if case.mode == "bgen":
                    base_perf[case.name + ":e2e"] = (p_tps, e2e_tps)
                base_perf[case.name] = (p_tps, d_tps)
                print(f"BASE {case.name}: prefill={p_tps:.1f} tok/s decode={d_tps:.1f} tok/s")
                continue

            bkey = case.baseline_key or (f"none_{case.mode}_{'graphs' if case.graphs else 'nographs'}")
            if case.token_contract == "exact":
                ref = baselines[bkey]
                require(tokens == ref, f"{case.name} exact token mismatch vs {bkey}: {tokens} != {ref}")
            elif case.token_contract == "shifted":
                require(case.differs_from in outputs, f"{case.name} missing differs_from ref")
                require(tokens != outputs[case.differs_from],
                        f"{case.name} YaRN output unexpectedly identical to non-YaRN")

            use_e2e = (env.get("HERD_PREFILL_OVER_DECODE") == "1" and case.mode == "bgen" and
                       2 * len(prompt_a) > 2048 and (bkey + ":e2e") in base_perf)
            perf_key = (bkey + ":e2e") if use_e2e else bkey
            if perf_key in base_perf and p_tps > 0.0:
                bp, bd = base_perf[perf_key]
                pr, dr = p_tps / bp, d_tps / bd
                if (pr < case.min_prefill_ratio or dr < case.min_decode_ratio) and case.mode in ("gen", "bgen", "bgen4"):
                    _, _, p2, d2, _ = run_once()
                    if p2 / bp > pr:
                        p_tps, pr = p2, p2 / bp
                    if d2 / bd > dr:
                        d_tps, dr = d2, d2 / bd
                metric_tag = "e2e" if use_e2e else "decode"
                print(f"CASE {case.name} (vs {bkey}): prefill={p_tps:.1f} ({pr:.2f}x) {metric_tag}={d_tps:.1f} ({dr:.2f}x)")
                require(pr >= case.min_prefill_ratio and dr >= case.min_decode_ratio,
                        f"{case.name} throughput regression vs {bkey}: prefill={pr:.2f}x (<{case.min_prefill_ratio:.2f}x) "
                        f"{metric_tag}={dr:.2f}x (<{case.min_decode_ratio:.2f}x)")
            else:
                print(f"CASE {case.name}: save/restore+reject PASS")
        except CheckError as err:
            failures.append(f"{case.name}: {err}")
            print(f"FAIL {case.name}: {err}")

    require(not failures, f"{label} orthogonal matrix failures:\n  - " + "\n  - ".join(failures))
    print(f"PASS {label} cases={len(cases)}")


def check_qwen4_nv_orthogonal(exe: Path, model: Model) -> None:
    run_ortho_matrix(exe, model, QWEN4_NV_CASES, "qwen4-nv-orthogonal")


def check_qwen4_hip_orthogonal(exe: Path, model: Model) -> None:
    run_ortho_matrix(exe, model, QWEN4_HIP_CASES, "qwen4-hip-orthogonal")


def check_qwen4_hip_vs_sage(exe: Path, qwen4: Model, sage: Model) -> None:
    # Compare Qwen4 vs Sage speedup ratios across individual modules and full orthogonal stacks on HIP.
    def measure_model(model: Model, modules: str, env_pairs: tuple[tuple[str, str], ...],
                      prompt_len: int, max_new: int) -> tuple[float, float, str]:
        if model.name == "qwen4":
            pa, pb = qwen4_ortho_prompts(prompt_len)
        else:
            base_a = sage_prompt(SAGE_PHRASES)
            base_b = sage_prompt(tuple(reversed(SAGE_PHRASES)))
            if prompt_len > len(base_a):
                rep = (prompt_len + len(base_a) - 1) // len(base_a)
                pa = (base_a * rep)[:prompt_len]
                pb = (base_b * rep)[:prompt_len]
            else:
                pa, pb = base_a, base_b
        res = run_bgen(exe, model, modules, pa, pb, extra_env=dict(env_pairs),
                       max_new=max_new, kv_override="q8_0", graphs=True, batch=2, warmup=True)
        parse_bgen(res.stdout, expected=max_new, batch=2)
        p_ms, b_ms = parse_bgen_metrics(res.stdout, batch=2)
        return (2 * len(pa)) * 1000.0 / max(p_ms, 0.1), (2 * max_new) * 1000.0 / max(b_ms, 0.1), res.stderr

    arms = (
        ("grouped-moe", "grouped-moe", (), 288, 24,
         ("hip_q4_grouped_card", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill"),
         ("hip_sage_grouped", "hip_sage_grouped_fused_gu", "hip_sage_grouped_prefill")),
        ("tq-bfla-hachi", "turboquant-kv",
         (("HERD_TQ_KV", "saw4k4v"), ("HERD_BFLA", "1"), ("HERD_BFLA_MIN_KEYS", "256"),
          ("HERD_HACHI", "1"), ("HERD_HACHI_MIN_KEYS", "128")),
         1280, 16,
         ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit"),
         ("hip_sage_tq_saw4", "hip_sage_bfla_hit", "hip_sage_hachi_hit")),
        ("leapquant-v3", "leapquant-v3", (("HERD_LEAP", "1"),), 288, 24,
         ("leap", "leap_hit"), ("hip_sage_leap_hit",)),
        ("full-orthogonal", ALL_QWEN4_MAIN_MODULES, ENV_SAW4_ALL, 1280, 16,
         ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit", "leap", "leap_hit",
          "bcd", "hip_q4_grouped_card", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill",
          "trim", "ckpt", "handoff_decode", "handoff_batch"),
         ("hip_sage_tq_saw4", "hip_sage_bfla_hit", "hip_sage_hachi_hit", "hip_sage_leap_hit",
          "bcd", "hip_sage_grouped", "hip_sage_grouped_fused_gu", "hip_sage_grouped_prefill",
          "trim", "ckpt")),
    )
    # Measure all Qwen4 arms together, then all Sage arms together so a 30 GiB
    # host never thrashes 25 GiB + 14 GiB GGUF page caches between models.
    base_cache: dict[tuple[str, int, int], tuple[float, float]] = {}
    arm_cache: dict[tuple[str, str], tuple[float, float, str]] = {}
    unique_shapes = tuple(dict.fromkeys((plen, mnew) for _, _, _, plen, mnew, _, _ in arms))
    for mdl in (qwen4, sage):
        for plen, mnew in unique_shapes:
            bp, bd, _ = measure_model(mdl, "none", (), plen, mnew)
            base_cache[(mdl.name, plen, mnew)] = (bp, bd)
        for arm, modules, env_pairs, plen, mnew, _, _ in arms:
            arm_cache[(mdl.name, arm)] = measure_model(mdl, modules, env_pairs, plen, mnew)

    rows: list[SpeedupParityRow] = []
    for arm, _modules, _env_pairs, plen, mnew, req_q4, req_sg in arms:
        q4_bp, q4_bd = base_cache[("qwen4", plen, mnew)]
        sg_bp, sg_bd = base_cache[("sage", plen, mnew)]
        q4_ap, q4_ad, q4_err = arm_cache[("qwen4", arm)]
        sg_ap, sg_ad, sg_err = arm_cache[("sage", arm)]
        rows.append(SpeedupParityRow(
            arm, q4_bp, q4_bd, q4_ap, q4_ad, sg_bp, sg_bd, sg_ap, sg_ad,
            q4_err, sg_err, req_q4, req_sg,
        ))
    summary = audit_qwen4_vs_sage_speedup(rows)
    for arm, q4_pr, sg_pr, q4_dr, sg_dr in summary:
        print(f"PARITY {arm}: q4_prefill={q4_pr:.3f}x vs sage={sg_pr:.3f}x | q4_decode={q4_dr:.3f}x vs sage={sg_dr:.3f}x")


def self_test() -> None:
    valid_bgen = "T 10\nBADM 0 1\nT 11\nBADM 1 1\nBT 0 12\nBT 1 13\nBDONE 0 2 length\nBDONE 1 2 length\n"
    require(parse_bgen(valid_bgen, expected=2) == {0: [10, 12], 1: [11, 13]}, "self-test: BGEN parser")
    valid_direct = "PP 64 64 1 64.0\nT 10\nT 11\nT 12\nT 13\nDONE 4 64 1 2.0 length\n"
    require(parse_direct_generations(valid_direct, 1) == [[10, 11, 12, 13]], "self-test: direct parser")
    require(parse_done_metrics("DONE 16 288 1200.0 600.0 length 0 0 0 1 2\n") == (16, 288, 1200.0, 600.0),
            "self-test: done metrics parser")
    require(parse_bgen_metrics("DONE 1 288 2000.0 0.2 length\nDONE 1 288 0.0 0.0 length\n"
                               "BDONE 0 12 length 600.0\nBDONE 1 12 length 550.0\n") == (2000.0, 600.0),
            "self-test: bgen metrics parser (coalesced)")
    pod_pf, pod_dc = parse_bgen_metrics("DONE 1 1280 1640.0 1.6 length\nDONE 1 1280 1232.6 1.6 length\n"
                                        "BDONE 0 16 length 1557.1\nBDONE 1 16 length 304.3\n")
    require(math.isclose(pod_pf, 2872.6, abs_tol=1e-9) and math.isclose(pod_dc, 324.5, abs_tol=1e-9),
            f"self-test: bgen metrics parser (non-coalesced prefill-over-decode): {(pod_pf, pod_dc)}")
    int_pf, int_dc = parse_bgen_metrics("DONE 1 1280 2067.2 1.6 length\nDONE 1 1280 1826.7 1.6 length\n"
                                        "BDONE 0 16 length 1283.7\nBDONE 1 16 length 416.8\n")
    require(math.isclose(int_pf, 3893.9, abs_tol=1e-9) and math.isclose(int_dc, 416.8, abs_tol=1e-9),
            f"self-test: bgen metrics parser (non-coalesced interleaved): {(int_pf, int_dc)}")
    fake = models()[0]
    trace = "[herd] grouped-moe Qwen4 CUDA card type=17 host launches=3 assignments=48\n"
    require(grouped_hits(trace, fake) == (True, False), "self-test: grouped trace")
    prefill = "[herd] grouped-moe Inkling2 CUDA prefill type=17 host launches=2 assignments=0\n"
    require(grouped_hits(prefill, models()[2], prefill_only=True) == (False, True),
            "self-test: prefill-only trace")
    trim = ("[herd-resident-trim] partial resident=600/10496 advised_bytes=4096 spans=2\n"
            "[herd-resident-trim] partial resident=600/10496 advised_bytes=0 spans=0\n")
    require(len(trim_hits(trim)) == 2 and any(row[2] > 0 for row in trim_hits(trim)),
            "self-test: trim trace")
    checkpoint_hits("[herd] stable-checkpoint: checkpoint heap is pooled\n[herd] stable-checkpoint: live_blocks=1 parked_bytes=2\n", enabled=True)
    checkpoint_hits("[herd] stable-checkpoint: off by HERD_STABLE_CHECKPOINT=0\n", enabled=False)
    sample_q4_err = (
        "Qwen4 saw4k4v compressed write+prefill layer=3 rows=128\n"
        "[herd] registered CUDA V2 provider HERD_BFLA for saw4k4v\n"
        "[herd] HachiWare CUDA V2 Qwen4 attention visit=3 layer=3\n"
        "[herd] leapquant-v3: Qwen4 sigmoid GDN compact state\n"
        "[herd-leapquant] Qwen4 GDN hit rows=128\n"
        "[herd] prefill over decode: prefill active (paused 0 decode slot(s))\n"
        "[herd] grouped-moe Qwen4 CUDA prefill type=18 host launches=10 assignments=0\n"
        "[herd-resident-trim] keep resident=600/10240\n"
        "[herd] stable-checkpoint: checkpoint heap is pooled\n"
        "[herd] inkling-expert-handoff.decode hits=800\n"
        "[herd] inkling-expert-handoff: batch calls=160 shared expert uses=5876\n"
        "[herd] yarn-rope: qwen4exp factor=4.0000\n"
    )
    verify_qwen4_trace_signature(
        sample_q4_err,
        ("tq_saw4", "bfla_reg", "hachi_v2", "leap", "leap_hit",
         "bcd", "grouped", "trim", "ckpt", "handoff_decode", "handoff_batch", "yarn"),
        ("native_kv",),
    )

    sample_hip_q4 = (
        "[herd] Qwen4 saw4k4v compressed write+prefill layer=3 rows=128\n"
        "[herd-bfla] HIP Qwen4 prefill hit layer=3 pos=0 rows=128\n"
        "[herd-hachi] HIP Qwen4 decode hit slot=0 layer=3 pos=128 rows=1\n"
        "[herd] leapquant-v3: Qwen4 sigmoid GDN compact state\n"
        "[herd-leapquant] Qwen4 GDN hit rows=128\n"
        "[herd] prefill over decode: prefill active (paused 0 decode slot(s))\n"
        "[herd] grouped-moe Qwen4 HIP card type=22 host launches=120 assignments=960\n"
        "[herd] grouped-moe Qwen4 HIP fused-gate-up type=22 host launches=120 assignments=960\n"
        "[herd] grouped-moe Qwen4 HIP prefill type=22 host launches=40 assignments=0\n"
        "[herd] grouped-moe Qwen4 HIP shared type=8 host launches=40 assignments=40\n"
        "[herd-resident-trim] keep resident=10496/10496\n"
        "[herd] stable-checkpoint: checkpoint heap is pooled\n"
        "[herd] inkling-expert-handoff.decode hits=800\n"
        "[herd] inkling-expert-handoff: batch calls=160 shared expert uses=5876\n"
    )
    sample_hip_sage = (
        "[herd] turboquant-kv: HERD_TQ_KV=saw4k4v\n"
        "[herd-bfla] group #1 layer=3 anchor=0 rows=128\n"
        "[herd-hachi] decode hit #1 layer=3 pos=128\n"
        "[herd-leapquant] gdn hit #1: rows=128\n"
        "[herd] prefill over decode: prefill active (paused 0 decode slot(s))\n"
        "[herd] grouped-moe Sage HIP card type=18 host launches=120 assignments=960\n"
        "[herd] grouped-moe Sage HIP fused-gate-up type=18 host launches=120 assignments=960\n"
        "[herd] grouped-moe Sage HIP prefill type=18 host launches=40 assignments=0\n"
        "[herd] grouped-moe Sage HIP shared type=8 host launches=40 assignments=40\n"
        "[herd-resident-trim] keep resident=10240/10240\n"
        "[herd] stable-checkpoint: checkpoint heap is pooled\n"
    )
    verify_qwen4_trace_signature(
        sample_hip_q4,
        ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit", "leap", "leap_hit",
         "bcd", "hip_q4_grouped", "hip_q4_grouped_card", "hip_q4_grouped_fused_gu",
         "hip_q4_grouped_prefill", "hip_q4_grouped_shared", "trim", "ckpt", "handoff_decode", "handoff_batch"),
        ("native_kv",),
    )

    good_parity = SpeedupParityRow(
        "full-orthogonal", 1000.0, 40.0, 1180.0, 47.0, 1000.0, 40.0, 1150.0, 45.0,
        sample_hip_q4, sample_hip_sage,
        ("hip_q4_tq_saw4", "hip_q4_bfla_hit", "hip_q4_hachi_hit", "hip_q4_grouped_fused_gu", "hip_q4_grouped_prefill"),
        ("hip_sage_tq_saw4", "hip_sage_bfla_hit", "hip_sage_hachi_hit", "hip_sage_grouped_fused_gu", "hip_sage_grouped_prefill"),
    )

    cases: list[tuple[str, Callable[[], None], bool]] = [
        ("bad-bgen-count", lambda: parse_bgen("T 1\nBADM 0 1\nBDONE 0 2 length\nBDONE 1 0 length\n"), False),
        ("bad-direct-count", lambda: parse_direct_generations("T 1\nDONE 4 1 1 1.0 length\n", 1), False),
        ("wrong-model-trace", lambda: grouped_hits(trace, models()[1]), False),
        ("zero-launch-trace", lambda: grouped_hits("[herd] grouped-moe Qwen4 CUDA card type=17 host launches=0 assignments=0\n", fake), False),
        ("prefill-only-card-leak", lambda: grouped_hits(prefill + "[herd] grouped-moe Inkling2 CUDA card type=17 host launches=1 assignments=8\n", models()[2], prefill_only=True), False),
        ("trim-one-report", lambda: require(len(trim_hits(trim.splitlines()[0])) == 2, "accepted one trim report"), False),
        ("trim-zero-bytes", lambda: require(any(row[2] > 0 for row in trim_hits("[herd-resident-trim] partial resident=1/2 advised_bytes=0 spans=0\n")), "accepted zero trim bytes"), False),
        ("checkpoint-missing-stats", lambda: checkpoint_hits("[herd] stable-checkpoint: checkpoint heap is pooled\n", enabled=True), False),
        ("checkpoint-disabled-leak", lambda: checkpoint_hits("[herd] stable-checkpoint: checkpoint heap is pooled\n", enabled=False), False),
        ("q4-missing-yarn", lambda: verify_qwen4_trace_signature(sample_q4_err.replace("factor=", "nope="), ("yarn",), ()), False),
        ("q4-native-kv-leak", lambda: verify_qwen4_trace_signature(sample_q4_err + "[herd] Qwen4 native KV\n", ("tq_saw4",), ("native_kv",)), False),
        ("q4-zero-grouped-launch", lambda: verify_qwen4_trace_signature("[herd] grouped-moe Qwen4 CUDA prefill type=18 host launches=0 assignments=0\n", ("grouped",), ()), False),
        ("q4-resident-must-not-satisfy-card", lambda: verify_qwen4_trace_signature("[herd] grouped-moe Qwen4 CUDA resident type=18 host launches=3 assignments=12\n", ("grouped_card",), ()), False),
        ("q4-hip-missing-fused-gate-up", lambda: verify_qwen4_trace_signature(sample_hip_q4.replace("fused-gate-up", "card"), ("hip_q4_grouped_fused_gu",), ()), False),
        ("q4-hip-missing-shared", lambda: verify_qwen4_trace_signature(sample_hip_q4.replace("HIP shared", "HIP other"), ("hip_q4_grouped_shared",), ()), False),
        ("q4-hip-cuda-trace-must-not-pass", lambda: verify_qwen4_trace_signature(sample_q4_err, ("hip_q4_grouped",), ()), False),
        ("q4-hip-parity-pass", lambda: require(len(audit_qwen4_vs_sage_speedup([good_parity])) == 1, "parity pass"), True),
        ("q4-hip-parity-trails-sage-decode", lambda: audit_qwen4_vs_sage_speedup([SpeedupParityRow(
            "grouped-moe", 1000.0, 40.0, 1100.0, 41.0, 1000.0, 40.0, 1100.0, 46.0,
            sample_hip_q4, sample_hip_sage, ("hip_q4_grouped_fused_gu",), ("hip_sage_grouped_fused_gu",),
        )]), False),
        ("q4-hip-parity-trails-sage-prefill", lambda: audit_qwen4_vs_sage_speedup([SpeedupParityRow(
            "grouped-moe", 1000.0, 40.0, 1020.0, 46.0, 1000.0, 40.0, 1150.0, 46.0,
            sample_hip_q4, sample_hip_sage, ("hip_q4_grouped_prefill",), ("hip_sage_grouped_prefill",),
        )]), False),
        ("q4-hip-parity-nonfinite", lambda: audit_qwen4_vs_sage_speedup([SpeedupParityRow(
            "grouped-moe", 1000.0, 40.0, float("nan"), 46.0, 1000.0, 40.0, 1100.0, 45.0,
            sample_hip_q4, sample_hip_sage, ("hip_q4_grouped",), ("hip_sage_grouped",),
        )]), False),
        ("q4-hip-parity-silent-fallback", lambda: audit_qwen4_vs_sage_speedup([SpeedupParityRow(
            "grouped-moe", 1000.0, 40.0, 1200.0, 48.0, 1000.0, 40.0, 1150.0, 45.0,
            sample_hip_q4.replace("fused-gate-up", "card"), sample_hip_sage,
            ("hip_q4_grouped_fused_gu",), ("hip_sage_grouped_fused_gu",),
        )]), False),
        ("q4-bgen4-parse", lambda: require(len(parse_bgen(
            "T 1\nBADM 0 1\nT 2\nBADM 1 1\nT 3\nBADM 2 1\nT 4\nBADM 3 1\n"
            "BDONE 0 1 length\nBDONE 1 1 length\nBDONE 2 1 length\nBDONE 3 1 length\n",
            expected=1, batch=4,
        )) == 4, "bgen4 count"), True),
        ("q4-bgen4-metrics", lambda: require(parse_bgen_metrics(
            "DONE 1 288 1000.0 0.1 length\n" * 4 + "BDONE 0 8 length 400.0\n" * 4, batch=4,
        ) == (4000.0, 400.0), "bgen4 metrics"), True),
    ]
    for name, operation, should_pass in cases:
        try:
            operation()
        except CheckError:
            require(not should_pass, f"self-test {name} unexpectedly failed")
        else:
            require(should_pass, f"self-test {name} unexpectedly passed")
    for model in models():
        require(len(model.prompt_a) >= 48 and len(model.prompt_b) >= 48,
                f"self-test: {model.name} prompt too short")
        require(max(model.prompt_a + model.prompt_b) < model.vocab,
                f"self-test: {model.name} token outside vocabulary")
    require(len(QWEN4_NV_CASES) >= 10, "self-test: Qwen4 NV orthogonal matrix too small")
    require(len(QWEN4_HIP_CASES) >= 10, "self-test: Qwen4 HIP orthogonal matrix too small")
    print(f"SELF_TEST_PASS cases={len(cases) + 9}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", nargs="?", type=Path)
    parser.add_argument("--suite", choices=(
        "all", "grouped", "trim", "checkpoint",
        "qwen4-nv-orthogonal", "qwen4-hip-orthogonal", "qwen4-hip-vs-sage",
    ), default="all")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.exe is None:
        parser.error("strata-poly executable is required unless --self-test is used")
    exe = args.exe.resolve()
    require(exe.is_file(), f"executable not found: {exe}")
    selected = models()
    if args.suite == "qwen4-nv-orthogonal":
        qwen4 = selected[0]
        if not qwen4.path.is_file():
            print(f"SKIP missing Qwen4 model asset:\n  {qwen4.path}")
            return 77
        check_qwen4_nv_orthogonal(exe, qwen4)
        print("CROSS_MODEL_MATRIX_PASS suites=qwen4-nv-orthogonal")
        return 0
    if args.suite == "qwen4-hip-orthogonal":
        qwen4 = selected[0]
        if not qwen4.path.is_file():
            print(f"SKIP missing Qwen4 model asset:\n  {qwen4.path}")
            return 77
        check_qwen4_hip_orthogonal(exe, qwen4)
        print("CROSS_MODEL_MATRIX_PASS suites=qwen4-hip-orthogonal")
        return 0
    if args.suite == "qwen4-hip-vs-sage":
        qwen4, sage = selected[0], selected[1]
        if not qwen4.path.is_file() or not sage.path.is_file():
            print(f"SKIP missing model assets for qwen4-hip-vs-sage")
            return 77
        check_qwen4_hip_vs_sage(exe, qwen4, sage)
        print("CROSS_MODEL_MATRIX_PASS suites=qwen4-hip-vs-sage")
        return 0
    missing = [str(model.path) for model in selected if not model.path.is_file()]
    if missing:
        print("SKIP missing model assets:\n  " + "\n  ".join(missing))
        return 77
    checks = {
        "grouped": check_grouped,
        "trim": check_trim,
        "checkpoint": check_checkpoint,
    }
    suites = tuple(checks) if args.suite == "all" else (args.suite,)
    for suite in suites:
        for model in selected:
            checks[suite](exe, model)
    print(f"CROSS_MODEL_MATRIX_PASS suites={','.join(suites)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CheckError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
