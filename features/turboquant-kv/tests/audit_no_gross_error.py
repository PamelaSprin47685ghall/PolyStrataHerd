#!/usr/bin/env python3
"""Adversarial auditor for the 'no gross error' (无粗大误差) release criteria.

Checks three mandatory pillars for every model/path arm plus structural
fail-closed guardrails:
  1. Teacher-forced full-vocab logits (finite, aligned, recomputed KL/top-1):
     mean_kl <= 0.10, max_kl <= 0.60, top1_match >= 0.85.
  2. 512-token greedy generation anti-degeneration guard:
     exact length == 512, uniq >= 100, max periodic ratio <= 0.35, max_run <= 64.
  3. Real execution path trace presence & absence of runtime errors/leakage.
  4. Structural fail-closed guardrails (invalid KV format, incompatible model,
     invalid environment overrides) still abort/refuse with expected message.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None


MAX_MEAN_KL = 0.10
MAX_SAMPLE_KL = 0.60
MIN_TOP1_MATCH = 0.85

EXPECTED_GREEDY_LEN = 512
MIN_GREEDY_UNIQ = 100
MAX_PERIOD_RATIO = 0.35
MAX_PERIOD_RUN = 64

DEFAULT_FORBIDDEN_TRACES = (
    r"(?m)^ERR ",
    r"FATAL",
    r"Aborted",
    r"core dumped",
    r"CUDA_ERROR_OUT_OF_MEMORY",
    r"no seams in this image",
    r"failed the logits quality gate",
)

REQUIREMENT_NAMES = [
    "R1_manifest_schema",
    "R2_logits_binary_integrity",
    "R3_logits_kl_bounds",
    "R4_logits_top1_bound",
    "R5_greedy_length_and_range",
    "R6_greedy_anti_degeneration",
    "R7_real_trace_and_clean_runtime",
    "R8_explicit_off_control",
    "R9_fail_closed_guardrails",
    "R10_full_matrix_aggregation",
]


@dataclass(frozen=True)
class Thresholds:
    max_mean_kl: float = MAX_MEAN_KL
    max_sample_kl: float = MAX_SAMPLE_KL
    min_top1_match: float = MIN_TOP1_MATCH
    greedy_len: int = EXPECTED_GREEDY_LEN
    min_uniq: int = MIN_GREEDY_UNIQ
    max_period_ratio: float = MAX_PERIOD_RATIO
    max_period_run: int = MAX_PERIOD_RUN


def compute_logits_metrics(ref_path: Path, cand_path: Path, vocab: int, expected_samples: int | None = None) -> dict[str, Any]:
    if vocab <= 0:
        raise ValueError(f"invalid vocab {vocab}")
    if not ref_path.is_file():
        raise ValueError(f"missing ref_logits: {ref_path}")
    if not cand_path.is_file():
        raise ValueError(f"missing cand_logits: {cand_path}")
    ref_size = ref_path.stat().st_size
    cand_size = cand_path.stat().st_size
    row_bytes = vocab * 4
    if ref_size == 0 or cand_size == 0:
        raise ValueError(f"empty logits file: ref={ref_size} cand={cand_size}")
    if ref_size != cand_size:
        raise ValueError(f"logits size mismatch: ref={ref_size} cand={cand_size}")
    if ref_size % row_bytes != 0:
        raise ValueError(f"logits size {ref_size} not divisible by row_bytes {row_bytes}")
    count = ref_size // row_bytes
    if count < 2:
        raise ValueError(f"at least 2 samples required, found {count}")
    if expected_samples is not None and count != expected_samples:
        raise ValueError(f"sample count {count} != expected {expected_samples}")

    if np is not None:
        ref_arr = np.fromfile(ref_path, dtype="<f4").reshape(count, vocab)
        cand_arr = np.fromfile(cand_path, dtype="<f4").reshape(count, vocab)
        if not np.isfinite(ref_arr).all():
            raise ValueError(f"{ref_path}: non-finite logits detected")
        if not np.isfinite(cand_arr).all():
            raise ValueError(f"{cand_path}: non-finite logits detected")
        kls: list[float] = []
        matches = 0
        for i in range(count):
            r = ref_arr[i].astype(np.float64)
            c = cand_arr[i].astype(np.float64)
            rmax = float(np.max(r))
            cmax = float(np.max(c))
            r_shift = r - rmax
            c_shift = c - cmax
            exp_r = np.exp(r_shift)
            exp_c = np.exp(c_shift)
            rsum = float(np.sum(exp_r))
            csum = float(np.sum(exp_c))
            p_r = exp_r / rsum
            kl = float(np.sum(p_r * (r_shift - c_shift))) + math.log(csum) - math.log(rsum)
            kls.append(max(0.0, kl))
            if int(np.argmax(r)) == int(np.argmax(c)):
                matches += 1
    else:
        kls = []
        matches = 0
        with ref_path.open("rb") as rf, cand_path.open("rb") as cf:
            for i in range(count):
                r_row = array.array("f")
                c_row = array.array("f")
                r_row.fromfile(rf, vocab)
                c_row.fromfile(cf, vocab)
                if any(not math.isfinite(x) for x in r_row):
                    raise ValueError(f"{ref_path}: non-finite logit at sample {i}")
                if any(not math.isfinite(x) for x in c_row):
                    raise ValueError(f"{cand_path}: non-finite logit at sample {i}")
                rmax, cmax = max(r_row), max(c_row)
                rsum = math.fsum(math.exp(x - rmax) for x in r_row)
                csum = math.fsum(math.exp(x - cmax) for x in c_row)
                kl = math.fsum(
                    math.exp(rv - rmax) / rsum * ((rv - rmax) - (cv - cmax))
                    for rv, cv in zip(r_row, c_row)
                ) + math.log(csum) - math.log(rsum)
                kls.append(max(0.0, kl))
                if r_row.index(rmax) == c_row.index(cmax):
                    matches += 1

    mean_kl = math.fsum(kls) / count
    max_kl = max(kls)
    top1 = matches / count
    return {
        "samples": count,
        "vocab": vocab,
        "mean_kl": mean_kl,
        "max_kl": max_kl,
        "top1_match": top1,
        "matches": matches,
    }


def check_compare_txt(compare_path: Path, metrics: dict[str, Any]) -> None:
    if not compare_path.is_file():
        raise ValueError(f"missing compare_txt: {compare_path}")
    text = compare_path.read_text(errors="replace")
    m = re.search(
        r"samples=(\d+)\s+vocab=(\d+)\s+mean_kl=([0-9eE.+_-]+)\s+max_kl=([0-9eE.+_-]+)\s+top1_match=([0-9eE.+_-]+)\s+\((\d+)/(\d+)\)",
        text,
    )
    if not m:
        raise ValueError(f"malformed compare_txt: {compare_path}")
    samples, vocab = int(m.group(1)), int(m.group(2))
    mean_kl, max_kl, top1 = float(m.group(3)), float(m.group(4)), float(m.group(5))
    matches, total = int(m.group(6)), int(m.group(7))
    if samples != metrics["samples"] or vocab != metrics["vocab"] or total != metrics["samples"]:
        raise ValueError(f"compare_txt shape mismatch in {compare_path}")
    if matches != metrics["matches"] or abs(mean_kl - metrics["mean_kl"]) > 1e-4 or abs(max_kl - metrics["max_kl"]) > 1e-4 or abs(top1 - metrics["top1_match"]) > 1e-5:
        raise ValueError(
            f"compare_txt disagrees with raw logits in {compare_path}: "
            f"txt=({mean_kl},{max_kl},{matches}) raw=({metrics['mean_kl']},{metrics['max_kl']},{metrics['matches']})"
        )


def load_tokens(spec: Any, base_dir: Path) -> list[int]:
    if isinstance(spec, list):
        raw_vals = spec
    elif isinstance(spec, str):
        path = Path(spec)
        if not path.is_absolute() and not path.exists():
            path = base_dir / spec
        if not path.is_file():
            raise ValueError(f"missing greedy_tokens file: {spec}")
        text = path.read_text().strip()
        if path.suffix == ".json":
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                loaded = loaded.get("tokens")
            if not isinstance(loaded, list):
                raise ValueError(f"invalid json greedy tokens in {path}")
            raw_vals = loaded
        else:
            parts = [tok for tok in re.split(r"[\s,]+", text) if tok]
            raw_vals = []
            for tok in parts:
                if not re.fullmatch(r"-?\d+", tok):
                    raise ValueError(f"non-integer token '{tok}' in {path}")
                raw_vals.append(int(tok))
    else:
        raise ValueError(f"invalid greedy_tokens spec type: {type(spec).__name__}")

    tokens: list[int] = []
    for v in raw_vals:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"non-integer token entry: {v!r}")
        tokens.append(v)
    return tokens


def period_stats_full(seq: list[int]) -> dict[str, Any]:
    """Scan periods 1..N//2 (catches both short <=128 and longer periodic loops)."""
    n = len(seq)
    if n < 3:
        return {"uniq": len(set(seq)), "period": None, "run": 0, "ratio": 0.0}
    max_p = max(1, n // 2)
    best_p: int | None = None
    best_run = 0
    best_ratio = 0.0
    for p in range(1, max_p + 1):
        run = longest = 0
        for i in range(p, n):
            if seq[i] == seq[i - p]:
                run += 1
                if run > longest:
                    longest = run
            else:
                run = 0
        ratio = longest / float(n - p)
        if longest > best_run or (longest == best_run and ratio > best_ratio):
            best_p, best_run, best_ratio = p, longest, ratio
    return {"uniq": len(set(seq)), "period": best_p, "run": best_run, "ratio": best_ratio}


def resolve_path(value: str, base_dir: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() or p.exists() else (base_dir / p)


def check_trace(trace_path: Path, required_patterns: list[str], forbidden_patterns: list[str], label: str) -> None:
    if not trace_path.is_file():
        raise ValueError(f"missing {label}: {trace_path}")
    text = trace_path.read_text(errors="replace")
    if not text.strip():
        raise ValueError(f"empty {label}: {trace_path}")
    if not required_patterns:
        raise ValueError(f"{label}: required_traces cannot be empty")
    for pat in required_patterns:
        if not re.search(pat, text):
            raise ValueError(f"{label}: missing required trace /{pat}/")
    for pat in forbidden_patterns:
        if re.search(pat, text):
            raise ValueError(f"{label}: forbidden trace matched /{pat}/")


def audit_arm(arm: dict[str, Any], base_dir: Path, th: Thresholds) -> tuple[bool, dict[str, Any], list[str]]:
    errors: list[str] = []
    name = arm.get("name", "<unnamed>")
    model = arm.get("model", "<unknown>")
    for req_key in ("name", "model", "vocab", "ref_logits", "cand_logits", "greedy_tokens", "trace_file", "required_traces"):
        if req_key not in arm:
            errors.append(f"missing required field '{req_key}'")
    if errors:
        return False, {"name": name, "model": model}, errors

    vocab = arm["vocab"]
    if isinstance(vocab, bool) or not isinstance(vocab, int) or vocab <= 0:
        return False, {"name": name, "model": model}, [f"invalid vocab: {vocab!r}"]

    metrics: dict[str, Any] = {}
    try:
        ref_path = resolve_path(str(arm["ref_logits"]), base_dir)
        cand_path = resolve_path(str(arm["cand_logits"]), base_dir)
        expected_samples = arm.get("expected_samples")
        metrics = compute_logits_metrics(ref_path, cand_path, vocab, expected_samples)
        if "compare_txt" in arm and arm["compare_txt"]:
            check_compare_txt(resolve_path(str(arm["compare_txt"]), base_dir), metrics)
        if metrics["mean_kl"] > th.max_mean_kl:
            errors.append(f"mean_kl {metrics['mean_kl']:.6f} > {th.max_mean_kl}")
        if metrics["max_kl"] > th.max_sample_kl:
            errors.append(f"max_kl {metrics['max_kl']:.6f} > {th.max_sample_kl}")
        if metrics["top1_match"] < th.min_top1_match:
            errors.append(f"top1_match {metrics['top1_match']:.4f} < {th.min_top1_match}")
    except Exception as exc:
        errors.append(f"logits: {exc}")

    greedy_stats: dict[str, Any] = {}
    try:
        tokens = load_tokens(arm["greedy_tokens"], base_dir)
        if len(tokens) != th.greedy_len:
            errors.append(f"greedy len {len(tokens)} != {th.greedy_len}")
        if any(t < 0 or t >= vocab for t in tokens):
            errors.append(f"greedy token out of [0, {vocab}) range")
        greedy_stats = period_stats_full(tokens)
        if greedy_stats["uniq"] < th.min_uniq:
            errors.append(f"greedy uniq {greedy_stats['uniq']} < {th.min_uniq}")
        if greedy_stats["ratio"] > th.max_period_ratio:
            errors.append(f"greedy period_ratio {greedy_stats['ratio']:.4f} > {th.max_period_ratio} (period={greedy_stats['period']})")
        if greedy_stats["run"] > th.max_period_run:
            errors.append(f"greedy max_run {greedy_stats['run']} > {th.max_period_run} (period={greedy_stats['period']})")
    except Exception as exc:
        errors.append(f"greedy: {exc}")

    try:
        req_traces = arm["required_traces"]
        if not isinstance(req_traces, list) or not all(isinstance(x, str) and x for x in req_traces):
            raise ValueError("required_traces must be a non-empty list of regex strings")
        forb = arm.get("forbidden_traces", list(DEFAULT_FORBIDDEN_TRACES))
        if not isinstance(forb, list) or not all(isinstance(x, str) for x in forb):
            raise ValueError("forbidden_traces must be a list of regex strings")
        check_trace(resolve_path(str(arm["trace_file"]), base_dir), req_traces, forb, "trace_file")
    except Exception as exc:
        errors.append(f"trace: {exc}")

    if "control_trace_file" in arm and arm["control_trace_file"]:
        try:
            ctrl_req = arm.get("control_required_traces", [r"no seams in this image"])
            ctrl_forb = arm.get("control_forbidden_traces", [r"compressed write\+", r"\[herd-hachi\]", r"\[herd-bfla\]", r"leapquant-v3:.*active", r"yarn-rope:"])
            check_trace(resolve_path(str(arm["control_trace_file"]), base_dir), ctrl_req, ctrl_forb, "control_trace_file")
        except Exception as exc:
            errors.append(f"control_trace: {exc}")

    if "control_tokens" in arm and arm["control_tokens"] is not None:
        try:
            ctrl_tokens = load_tokens(arm["control_tokens"], base_dir)
            if len(ctrl_tokens) != th.greedy_len:
                errors.append(f"control_tokens len {len(ctrl_tokens)} != {th.greedy_len}")
            if any(t < 0 or t >= vocab for t in ctrl_tokens):
                errors.append(f"control_tokens out of [0, {vocab}) range")
        except Exception as exc:
            errors.append(f"control_tokens: {exc}")

    summary = {
        "name": name,
        "model": model,
        "metrics": metrics,
        "greedy": greedy_stats,
    }
    return len(errors) == 0, summary, errors


def audit_guardrail(guard: dict[str, Any], base_dir: Path) -> tuple[bool, str, list[str]]:
    name = guard.get("name", "<unnamed-guardrail>")
    errors: list[str] = []
    if "expected_error" not in guard or not isinstance(guard["expected_error"], str) or not guard["expected_error"]:
        return False, name, ["guardrail missing non-empty expected_error"]

    stdout_text = ""
    stderr_text = ""
    rc: int | None = None

    if "cmd" in guard:
        cmd = guard["cmd"]
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            return False, name, ["guardrail cmd must be non-empty list[str]"]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
        extra_env = guard.get("env", {})
        if not isinstance(extra_env, dict):
            return False, name, ["guardrail env must be a dict"]
        env.update({str(k): str(v) for k, v in extra_env.items()})
        stdin_text = guard.get("stdin", "")
        proc = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, env=env, timeout=int(guard.get("timeout", 30)))
        rc = proc.returncode
        stdout_text = proc.stdout
        stderr_text = proc.stderr
    else:
        if "returncode" not in guard or "stderr_file" not in guard:
            return False, name, ["guardrail must specify either 'cmd' or ('returncode' + 'stderr_file')"]
        rc = guard["returncode"]
        if isinstance(rc, bool) or not isinstance(rc, int):
            return False, name, [f"invalid returncode: {rc!r}"]
        err_p = resolve_path(str(guard["stderr_file"]), base_dir)
        if not err_p.is_file():
            return False, name, [f"missing stderr_file: {err_p}"]
        stderr_text = err_p.read_text(errors="replace")
        if "stdout_file" in guard and guard["stdout_file"]:
            out_p = resolve_path(str(guard["stdout_file"]), base_dir)
            if not out_p.is_file():
                return False, name, [f"missing stdout_file: {out_p}"]
            stdout_text = out_p.read_text(errors="replace")

    if rc == 0:
        errors.append(f"guardrail returned 0 instead of failing closed")
    combined = stderr_text + "\n" + stdout_text
    if guard["expected_error"] not in combined:
        errors.append(f"missing expected_error {guard['expected_error']!r}")
    for pat in guard.get("forbidden_stdout", [r"^READY "]):
        if re.search(pat, stdout_text, re.M):
            errors.append(f"guardrail leaked forbidden stdout /{pat}/")
    for pat in guard.get("forbidden_stderr", [r"compressed write\+"]):
        if re.search(pat, stderr_text, re.M):
            errors.append(f"guardrail leaked forbidden stderr /{pat}/")
    return len(errors) == 0, name, errors


def audit_manifest(manifest_path: Path, th: Thresholds = Thresholds()) -> tuple[bool, dict[str, Any]]:
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("manifest root must be a JSON object")
    arms = data.get("arms")
    guardrails = data.get("guardrails", [])
    if not isinstance(arms, list) or not arms:
        raise ValueError("manifest requires a non-empty 'arms' list")
    if not isinstance(guardrails, list):
        raise ValueError("manifest 'guardrails' must be a list")
    if data.get("require_guardrails", False) and not guardrails:
        raise ValueError("manifest requires at least one guardrail when require_guardrails=true")

    base_dir = manifest_path.parent
    arm_results = []
    guard_results = []
    pass_count = 0
    fail_count = 0

    for arm in arms:
        ok, summary, errs = audit_arm(arm, base_dir, th)
        if ok:
            pass_count += 1
        else:
            fail_count += 1
        arm_results.append((ok, summary, errs))

    for guard in guardrails:
        ok, gname, errs = audit_guardrail(guard, base_dir)
        if ok:
            pass_count += 1
        else:
            fail_count += 1
        guard_results.append((ok, gname, errs))

    return fail_count == 0, {
        "pass": pass_count,
        "fail": fail_count,
        "arms": arm_results,
        "guardrails": guard_results,
    }


def write_logits_pair(directory: Path, name: str, ref_rows: list[list[float]], cand_rows: list[list[float]]) -> tuple[Path, Path]:
    ref_p = directory / f"{name}_ref.f32"
    cand_p = directory / f"{name}_cand.f32"
    arr_r = array.array("f", [v for row in ref_rows for v in row])
    arr_c = array.array("f", [v for row in cand_rows for v in row])
    with ref_p.open("wb") as f:
        arr_r.tofile(f)
    with cand_p.open("wb") as f:
        arr_c.tofile(f)
    return ref_p, cand_p


def make_healthy_row(vocab: int, top_idx: int, margin: float = 4.0) -> list[float]:
    row = [-margin + 0.01 * ((i * 7 + top_idx) % 13) for i in range(vocab)]
    row[top_idx] = 4.0
    row[(top_idx + 1) % vocab] = 2.5
    return row


def make_healthy_greedy(n: int = 512, vocab: int = 1024) -> list[int]:
    # Deterministic high-diversity pseudo-random sequence (>250 unique, no period run > 3)
    seq = []
    state = 0x13579BDF
    for _ in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        seq.append((state >> 16) % vocab)
    return seq


def run_self_test() -> int:
    vocab = 1024
    healthy_ref = [make_healthy_row(vocab, (i * 5 + 3) % vocab) for i in range(40)]
    healthy_tokens = make_healthy_greedy(512, vocab)

    def make_cand_for_target_kl(base_rows: list[list[float]], target_max_kl: float | None = None,
                                target_mean_kl: float | None = None, top1_flips: int = 0) -> list[list[float]]:
        rows = [list(r) for r in base_rows]
        for idx in range(top1_flips):
            top = rows[idx].index(max(rows[idx]))
            nxt = (top + 1) % vocab
            rows[idx][nxt] = rows[idx][top] + 0.05
        if target_max_kl is not None:
            # Binary search shift on the top logit of row 0 to hit exact KL
            top = rows[0].index(max(rows[0]))
            lo, hi = 0.0, 20.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                trial = list(rows[0])
                trial[top] -= mid
                # compute kl
                rm, cm = max(base_rows[0]), max(trial)
                rs = math.fsum(math.exp(x - rm) for x in base_rows[0])
                cs = math.fsum(math.exp(x - cm) for x in trial)
                kl = math.fsum(math.exp(rv - rm) / rs * ((rv - rm) - (cv - cm)) for rv, cv in zip(base_rows[0], trial)) + math.log(cs) - math.log(rs)
                if kl < target_max_kl:
                    lo = mid
                else:
                    hi = mid
            rows[0][top] -= 0.5 * (lo + hi)
        if target_mean_kl is not None:
            # Apply uniform shift on all 40 rows so mean_kl == target_mean_kl while max_kl stays well below 0.60
            lo, hi = 0.0, 10.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                trial = list(base_rows[0])
                top = trial.index(max(trial))
                trial[top] -= mid
                rm, cm = max(base_rows[0]), max(trial)
                rs = math.fsum(math.exp(x - rm) for x in base_rows[0])
                cs = math.fsum(math.exp(x - cm) for x in trial)
                kl = math.fsum(math.exp(rv - rm) / rs * ((rv - rm) - (cv - cm)) for rv, cv in zip(base_rows[0], trial)) + math.log(cs) - math.log(rs)
                if kl < target_mean_kl:
                    lo = mid
                else:
                    hi = mid
            delta = 0.5 * (lo + hi)
            for idx in range(len(rows)):
                top = rows[idx].index(max(rows[idx]))
                rows[idx][top] -= delta
        return rows

    with tempfile.TemporaryDirectory(prefix="herd-no-gross-self-") as tmp_str:
        tmp = Path(tmp_str)

        # Table of adversarial constrained combinatorial subsets:
        # (case_id, subset_label, builder_fn, expected_ok, expected_err_substr)
        def build_valid(case_dir: Path, mutator: Any = None) -> Path:
            ref_p, cand_p = write_logits_pair(case_dir, "arm", healthy_ref, [list(r) for r in healthy_ref])
            tok_p = case_dir / "greedy.txt"
            tok_p.write_text(",".join(map(str, healthy_tokens)) + "\n")
            ctrl_tok_p = case_dir / "ctrl_greedy.txt"
            ctrl_tok_p.write_text(",".join(map(str, healthy_tokens)) + "\n")
            trace_p = case_dir / "trace.log"
            trace_p.write_text("[herd] Qwen35 saw4k4v compressed write+decode rows=1\n")
            ctrl_trace_p = case_dir / "ctrl_trace.log"
            ctrl_trace_p.write_text("[herd] no seams in this image; nothing to install\n")
            guard_err = case_dir / "guard.err"
            guard_err.write_text("turboquant-kv: Qwen35 requires --kv q8_0\n")
            guard_out = case_dir / "guard.out"
            guard_out.write_text("")
            manifest: dict[str, Any] = {
                "require_guardrails": True,
                "arms": [{
                    "name": "arm0",
                    "model": "sage",
                    "vocab": vocab,
                    "ref_logits": str(ref_p),
                    "cand_logits": str(cand_p),
                    "expected_samples": 40,
                    "greedy_tokens": str(tok_p),
                    "trace_file": str(trace_p),
                    "required_traces": [r"Qwen35 saw4k4v compressed write\+"],
                    "control_trace_file": str(ctrl_trace_p),
                    "control_tokens": str(ctrl_tok_p),
                }],
                "guardrails": [{
                    "name": "non-q8-refusal",
                    "returncode": 1,
                    "stderr_file": str(guard_err),
                    "stdout_file": str(guard_out),
                    "expected_error": "Qwen35 requires --kv q8_0",
                }],
            }
            if mutator is not None:
                mutator(case_dir, manifest, ref_p, cand_p, tok_p, trace_p, ctrl_trace_p, guard_err, guard_out)
            mpath = case_dir / "manifest.json"
            mpath.write_text(json.dumps(manifest))
            return mpath

        def mut_boundary_pass(d, m, ref_p, cand_p, tok_p, tr, ctr, ge, go):
            # 6/40 flips => 34/40 = 0.85 exact boundary; max_kl ~ 0.59, mean_kl ~ 0.08
            cand = make_cand_for_target_kl(healthy_ref, target_max_kl=0.59, top1_flips=6)
            write_logits_pair(d, "arm", healthy_ref, cand)
            # Period-150 with 2 copies + unique tail: 35 tokens repeated? Keep uniq=100, run=64 boundary!
            seq = list(range(100)) * 4 + list(range(112))  # len 512, uniq 112 >= 100, period 100 -> run=300! No:
            # Make exact max_run=64 (<128, ratio=64/448=0.143) with uniq=448 >= 100
            seq = list(range(448)) + list(range(64))
            # Wait: range(64) at end matches range(448)[0:64] with period 448 (>256, not scanned)
            # For period p=64, repeat block of len 64 once => run=64, ratio=64/(512-64)=0.143 <= 0.35
            block = list(range(64))
            seq = block + block + list(range(100, 484))
            assert len(seq) == 512 and len(set(seq)) >= 100
            tok_p.write_text(",".join(map(str, seq)))

        def mut_max_kl_fail(d, m, ref_p, cand_p, *_):
            cand = make_cand_for_target_kl(healthy_ref, target_max_kl=0.61)
            write_logits_pair(d, "arm", healthy_ref, cand)

        def mut_mean_kl_fail(d, m, ref_p, cand_p, *_):
            cand = make_cand_for_target_kl(healthy_ref, target_mean_kl=0.11)
            write_logits_pair(d, "arm", healthy_ref, cand)

        def mut_top1_fail(d, m, ref_p, cand_p, *_):
            cand = make_cand_for_target_kl(healthy_ref, top1_flips=7)  # 33/40 = 0.825 < 0.85
            write_logits_pair(d, "arm", healthy_ref, cand)

        def mut_nan_logits(d, m, ref_p, cand_p, *_):
            cand = [list(r) for r in healthy_ref]
            cand[19][7] = float("nan")
            write_logits_pair(d, "arm", healthy_ref, cand)

        def mut_inf_ref(d, m, ref_p, cand_p, *_):
            ref = [list(r) for r in healthy_ref]
            ref[3][0] = float("inf")
            write_logits_pair(d, "arm", ref, healthy_ref)

        def mut_forged_compare(d, m, *_):
            cmp_p = d / "compare.txt"
            cmp_p.write_text(f"samples=40 vocab={vocab} mean_kl=0.5 max_kl=0.9 top1_match=0.5 (20/40)\n")
            m["arms"][0]["compare_txt"] = str(cmp_p)

        def mut_compare_shape_mismatch(d, m, *_):
            cmp_p = d / "compare.txt"
            cmp_p.write_text(f"samples=40 vocab={vocab + 1} mean_kl=0 max_kl=0 top1_match=1 (40/40)\n")
            m["arms"][0]["compare_txt"] = str(cmp_p)

        def mut_period55_collapse(d, m, ref_p, cand_p, tok_p, *_):
            # Classic period-55 collapse: uniq=47, ratio=1.0, run=457
            cycle = [i % 47 for i in range(55)]
            seq = (cycle * 10)[:512]
            tok_p.write_text(",".join(map(str, seq)))

        def mut_long_period160_collapse(d, m, ref_p, cand_p, tok_p, *_):
            # Adversarial period=160 > 128 loop with uniq=160 >= 100 to break max_p=128 naive checks!
            cycle = list(range(160))
            seq = (cycle * 4)[:512]
            tok_p.write_text(",".join(map(str, seq)))

        def mut_truncated_greedy(d, m, ref_p, cand_p, tok_p, *_):
            tok_p.write_text(",".join(map(str, healthy_tokens[:511])))

        def mut_missing_trace(d, m, ref_p, cand_p, tok_p, tr, *_):
            tr.write_text("[herd] no seams in this image; nothing to install\n")

        def mut_err_in_trace(d, m, ref_p, cand_p, tok_p, tr, *_):
            tr.write_text("[herd] Qwen35 saw4k4v compressed write+decode rows=1\nERR runtime failed\n")

        def mut_control_leak(d, m, ref_p, cand_p, tok_p, tr, ctr, *_):
            ctr.write_text("[herd] Qwen35 saw4k4v compressed write+decode rows=1\n")

        def mut_guardrail_bypass_rc0(d, m, ref_p, cand_p, tok_p, tr, ctr, ge, go):
            m["guardrails"] = [{
                "name": "live-bypass",
                "cmd": [sys.executable, "-c", "import sys; print('READY 512'); print('turboquant-kv: Qwen35 requires --kv q8_0', file=sys.stderr)"],
                "expected_error": "Qwen35 requires --kv q8_0",
            }]

        def mut_guardrail_live_pass(d, m, *_):
            m["guardrails"].append({
                "name": "live-refusal",
                "cmd": [sys.executable, "-c", "import os, sys; assert 'HERD_LEAP' not in os.environ or os.environ['HERD_LEAP']=='99'; print('bad HERD_LEAP', file=sys.stderr); sys.exit(2)"],
                "env": {"HERD_LEAP": "99"},
                "expected_error": "bad HERD_LEAP",
            })

        def mut_out_of_vocab_greedy(d, m, ref_p, cand_p, tok_p, *_):
            bad_seq = list(healthy_tokens)
            bad_seq[511] = vocab
            tok_p.write_text(",".join(map(str, bad_seq)))

        def mut_second_arm_fails_aggregation(d, m, *_):
            arm2 = dict(m["arms"][0], name="arm1-bad", greedy_tokens=str(d / "bad_greedy.txt"))
            (d / "bad_greedy.txt").write_text(",".join(["7"] * 512))
            m["arms"].append(arm2)

        cases = [
            ("01_clean_pass", "R1..R10 all nominal", None, True, None),
            ("02_exact_boundaries", "R3+R4+R6 boundary pass (kl=0.59, top1=34/40, run=64)", mut_boundary_pass, True, None),
            ("03_live_guardrail_pass", "R9 live subprocess refusal + env scrub", mut_guardrail_live_pass, True, None),
            ("04_max_kl_over", "R3 max_kl=0.61 > 0.60", mut_max_kl_fail, False, "max_kl"),
            ("05_mean_kl_over", "R3 mean_kl=0.11 > 0.10", mut_mean_kl_fail, False, "mean_kl"),
            ("06_top1_under", "R4 top1=33/40 < 0.85", mut_top1_fail, False, "top1_match"),
            ("07_nan_logits", "R2 NaN in candidate logits", mut_nan_logits, False, "non-finite"),
            ("08_inf_ref_logits", "R2 Inf in reference logits", mut_inf_ref, False, "non-finite"),
            ("09_forged_compare_txt", "R2 stale/forged compare.txt disagrees with raw", mut_forged_compare, False, "disagrees"),
            ("10_period55_collapse", "R6 period-55 greedy collapse (uniq=47, ratio=1.0)", mut_period55_collapse, False, "greedy uniq"),
            ("11_long_period160_loop", "R6 period-160 greedy loop (uniq=160, run=352)", mut_long_period160_collapse, False, "greedy period_ratio"),
            ("12_truncated_greedy", "R5 truncated greedy (<512 tokens)", mut_truncated_greedy, False, "greedy len 511"),
            ("13_missing_real_trace", "R7 missing required path trace", mut_missing_trace, False, "missing required trace"),
            ("14_err_in_trace", "R7 ERR line inside trace", mut_err_in_trace, False, "forbidden trace"),
            ("15_control_leak", "R8 none control leaked compressed write+", mut_control_leak, False, "control_trace"),
            ("16_guardrail_rc0_bypass", "R9 guardrail returned 0 + leaked READY", mut_guardrail_bypass_rc0, False, "returned 0"),
            ("17_multi_arm_aggregation", "R10 arm0 pass + arm1 fail must fail overall", mut_second_arm_fails_aggregation, False, "greedy uniq"),
            ("18_out_of_vocab_greedy", "R5 greedy token == vocab rejected", mut_out_of_vocab_greedy, False, "out of [0, 1024) range"),
            ("19_compare_shape_mismatch", "R2 compare.txt vocab mismatch rejected", mut_compare_shape_mismatch, False, "shape mismatch"),
        ]

        for cid, desc, mut, expect_ok, expect_err in cases:
            cdir = tmp / cid
            cdir.mkdir()
            mpath = build_valid(cdir, mut)
            ok, summary = audit_manifest(mpath)
            if ok != expect_ok:
                raise AssertionError(f"self-test {cid} ({desc}): expected ok={expect_ok}, got ok={ok}, summary={summary}")
            if not expect_ok and expect_err is not None:
                all_errs = " | ".join(
                    e for _, _, errs in summary["arms"] for e in errs
                ) + " | " + " | ".join(
                    e for _, _, errs in summary["guardrails"] for e in errs
                )
                if expect_err not in all_errs:
                    raise AssertionError(f"self-test {cid}: expected error {expect_err!r} in {all_errs!r}")
        print(f"NO_GROSS_ERROR_AUDIT_SELF_TEST_PASS cases={len(cases)}")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="run adversarial synthetic self-test suite (zero GPU)")
    mode.add_argument("--manifest", type=Path, help="audit manifest JSON file")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    try:
        ok, report = audit_manifest(args.manifest)
    except Exception as exc:
        print(f"AUDIT_ERROR: {exc}", file=sys.stderr)
        return 2
    print("| kind | name | model | status | detail |")
    print("|---|---|---|---|---|")
    for arm_ok, summary, errs in report["arms"]:
        m = summary.get("metrics", {})
        g = summary.get("greedy", {})
        detail = (
            f"mean_kl={m.get('mean_kl', float('nan')):.5f} max_kl={m.get('max_kl', float('nan')):.5f} "
            f"top1={m.get('matches', 0)}/{m.get('samples', 0)} "
            f"uniq={g.get('uniq', 0)} period={g.get('period')} run={g.get('run', 0)}"
        )
        if errs:
            detail += " | " + "; ".join(errs)
        print(f"| arm | {summary['name']} | {summary['model']} | {'PASS' if arm_ok else 'FAIL'} | {detail} |")
    for g_ok, gname, errs in report["guardrails"]:
        detail = "fail-closed OK" if g_ok else "; ".join(errs)
        print(f"| guardrail | {gname} | - | {'PASS' if g_ok else 'FAIL'} | {detail} |")
    print(f"SUMMARY pass={report['pass']} fail={report['fail']} status={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
