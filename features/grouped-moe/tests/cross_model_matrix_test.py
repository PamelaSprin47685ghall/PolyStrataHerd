#!/usr/bin/env python3
"""Real-model cross-port checks for grouped MoE, resident trim and checkpoints.

The script is intentionally strict: a selected module must leave a real launch
trace, and every enabled arm must reproduce the disabled arm token for token.
It never infers a hit from module installation alone.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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
               threads: int, extra_args: list[str] | None = None) -> list[str]:
    args = [
        str(exe), "--model", str(model.path), "--serve", "--batch", str(batch),
        "--max-context", str(context), "--prompt-batch", str(prompt_batch),
        "--kv", model.kv, "--window", str(model.window), "--no-draft", "--lookup", "0",
        "--threads", str(threads), "--vram-reserve-mib", str(model.reserve_mib), "--no-graphs",
    ]
    if model.name == "sage":
        args += ["--eos-ids", "248319"]
    args += extra_args or []
    return args


def run_serve(exe: Path, model: Model, modules: str, commands: str, *, batch: int = 2,
              context: int = 2048, prompt_batch: int = 128, threads: int = 8,
              extra_env: dict[str, str] | None = None, extra_args: list[str] | None = None,
              timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["STRATA_GPU_EXPERTS"] = str(model.experts)
    env["HERD_MODULES"] = modules
    env["HERD_SEAM_TRACE"] = "1"
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        serve_args(exe, model, batch, context, prompt_batch, threads, extra_args),
        input=commands, text=True, capture_output=True, env=env, timeout=timeout,
    )
    require(result.returncode == 0,
            f"{model.name} {modules} exited {result.returncode}\nSTDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}")
    require(not any(line.startswith("ERR ") for line in result.stdout.splitlines()),
            f"{model.name} {modules} returned an engine error: {result.stdout[-4000:]}")
    return result


def run_bgen(exe: Path, model: Model, modules: str, prompt_a: tuple[int, ...],
             prompt_b: tuple[int, ...], *, extra_env: dict[str, str] | None = None,
             timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Admit both slots while stdin stays open, then quit after two BDONE."""
    import queue
    import threading

    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["STRATA_GPU_EXPERTS"] = str(model.experts)
    env["HERD_MODULES"] = modules
    env["HERD_SEAM_TRACE"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        serve_args(exe, model, 2, 2048, 128, 8),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env,
    )
    lines: queue.Queue[str | None] = queue.Queue()
    output: list[str] = []
    errors: list[str] = []

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            output.append(line)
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
            if line.startswith("READY "):
                break
        assert proc.stdin is not None
        proc.stdin.write(
            f"BCO 1 {command_text(model, prompt_b)}\n"
            f"BGEN 0 8 temperature=0 {command_text(model, prompt_a)}\n"
            f"BGEN 1 8 temperature=0 {command_text(model, prompt_b)}\n"
        )
        proc.stdin.flush()
        done: set[int] = set()
        while len(done) < 2:
            line = lines.get(timeout=timeout)
            require(line is not None, f"{model.name} exited before both BDONE: {''.join(errors)[-4000:]}")
            parts = line.split()
            if parts and parts[0] == "BDONE":
                done.add(int(parts[1]))
        proc.stdin.write("QUIT\n")
        proc.stdin.close()
        proc.wait(timeout=30)
        require(proc.returncode == 0,
                f"{model.name} {modules} exited {proc.returncode}: {''.join(errors)[-4000:]}")
        return subprocess.CompletedProcess(
            proc.args, proc.returncode, "".join(output), "".join(errors)
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def parse_bgen(stdout: str, expected: int = 8) -> dict[int, list[int]]:
    tokens: dict[int, list[int]] = {0: [], 1: []}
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
    require(done == {0, 1}, f"BGEN did not finish both slots: {done}")
    require(all(len(tokens[slot]) == expected for slot in (0, 1)),
            f"BGEN token counts {[len(tokens[s]) for s in (0, 1)]} != {expected}")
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
    return build if build.is_dir() else root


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


def self_test() -> None:
    valid_bgen = "T 10\nBADM 0 1\nT 11\nBADM 1 1\nBT 0 12\nBT 1 13\nBDONE 0 2 length\nBDONE 1 2 length\n"
    require(parse_bgen(valid_bgen, expected=2) == {0: [10, 12], 1: [11, 13]}, "self-test: BGEN parser")
    valid_direct = "PP 64 64 1 64.0\nT 10\nT 11\nT 12\nT 13\nDONE 4 64 1 2.0 length\n"
    require(parse_direct_generations(valid_direct, 1) == [[10, 11, 12, 13]], "self-test: direct parser")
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
    print(f"SELF_TEST_PASS cases={len(cases) + 5}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", nargs="?", type=Path)
    parser.add_argument("--suite", choices=("all", "grouped", "trim", "checkpoint"), default="all")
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
