#!/usr/bin/env python3
"""Adversarial protocol verifier and runner for T-049 (Inkling 262136-token graph full-load)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

EXPECTED_MODEL = "/home/kunweiz/models/inkling2/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ2_S.gguf"
EXPECTED_PROMPT_SHA256 = "f514f7bd76e4870b6938ae729e49f4121091e9ce1d05fd58dd5630d8df8576b7"
EXPECTED_EXPERT_FNV = "906a6bf1d5843aa5"
EXPECTED_CONTEXT = 262144
EXPECTED_PROMPT_TOKENS = 262136
EXPECTED_GEN_TOKENS = 8
INKLING_VOCAB_SIZE = 200058

REQUIRED_ENV = {
    "STRATA_GPU_EXPERTS": "768",
    "HERD_MODULES": "turboquant-kv",
    "HERD_TQ_KV": "saw4k4v",
    "HERD_BFLA": "1",
    "HERD_HACHI": "1",
}

REQUIRED_FLAGS = {
    "--batch": "0",
    "--kv": "q8_0",
    "--max-context": str(EXPECTED_CONTEXT),
    "--model": EXPECTED_MODEL,
}

REQUIRED_VISITS: Tuple[Tuple[int, int], ...] = (
    (5, 5),
    (11, 11),
    (17, 17),
    (23, 23),
    (29, 11),
    (35, 17),
    (41, 11),
    (47, 17),
)

FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("oom", re.compile(r"CUDA_ERROR_OUT_OF_MEMORY|out of memory", re.IGNORECASE)),
    ("cumemcreate", re.compile(r"(?:cuMemCreate|hipMemCreate)\s+failed", re.IGNORECASE)),
    ("v2_rejected", re.compile(r"V2 callback rejected")),
    ("kv_full", re.compile(r"not enough VRAM|KvFull", re.IGNORECASE)),
)

TS_PREFIX_RE = re.compile(r"^\d+\s+(.*)$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SEAL_RE = re.compile(
    r"\[herd-hachi\]\s+Inkling seal rows=(\d+)\s+heads=(\d+)\s+rank=(\d+)\s+exact=(\d+)/(\d+)\s+mapped=(\d+)"
)
BFLA_VISIT_RE = re.compile(r"\[herd\]\s+BFLA CUDA V2 Inkling2 attention visit=(\d+)\s+layer=(\d+)")
HACHI_VISIT_RE = re.compile(r"\[herd\]\s+HachiWare CUDA V2 Inkling2 attention visit=(\d+)\s+layer=(\d+)")


@dataclass
class CheckReport:
    ok: bool
    failures: List[Tuple[str, str]] = field(default_factory=list)
    tokens: List[int] = field(default_factory=list)
    done_line: Optional[str] = None
    exit_code: Optional[int] = None
    max_pp: Tuple[int, int] = (0, 0)
    bfla_visits: List[Tuple[int, int]] = field(default_factory=list)
    hachi_visits: List[Tuple[int, int]] = field(default_factory=list)
    hachi_seals: List[Tuple[int, int, int, int]] = field(default_factory=list)
    ref_comparison: Optional[Dict[str, object]] = None

    def fail(self, code: str, msg: str) -> None:
        self.ok = False
        self.failures.append((code, msg))


def strip_optional_timestamp(line: str) -> str:
    s = line.strip()
    m = TS_PREFIX_RE.match(s)
    return m.group(1) if m else s


def parse_argv_flags(argv: Sequence[str]) -> Tuple[Dict[str, List[str]], set[str]]:
    values: Dict[str, List[str]] = {}
    bare: set[str] = set()
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                values.setdefault(k, []).append(v)
                bare.add(k)
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                values.setdefault(tok, []).append(argv[i + 1])
                bare.add(tok)
                i += 1
            else:
                bare.add(tok)
        i += 1
    return values, bare


def parse_raw_tokens(raw_text: str) -> List[int]:
    tokens: List[int] = []
    for line in raw_text.splitlines():
        body = strip_optional_timestamp(line)
        parts = body.split()
        if len(parts) == 2 and parts[0] == "T":
            tokens.append(int(parts[1]))
    return tokens


def load_ref_tokens(ref_dir: Path) -> List[int]:
    raw_path = ref_dir / "raw"
    if raw_path.is_file():
        toks = parse_raw_tokens(raw_path.read_text(encoding="utf-8", errors="replace"))
        if toks:
            return toks
    res_path = ref_dir / "result.json"
    if res_path.is_file():
        data = json.loads(res_path.read_text(encoding="utf-8"))
        out: List[int] = []
        for item in data.get("tokens", []):
            if isinstance(item, int):
                out.append(item)
            elif isinstance(item, str) and item.startswith("T "):
                out.append(int(item.split()[1]))
        return out
    raise FileNotFoundError(f"no raw or result.json tokens in reference dir: {ref_dir}")


def check_sha256_artifacts(target: Path, report: CheckReport) -> None:
    sha_file = target / "sha256"
    bin_sha = target / "bin.sha256"
    prompt_sha = target / "prompt.sha256"
    lines: List[str] = []
    if sha_file.is_file():
        lines.extend(l.strip() for l in sha_file.read_text(encoding="utf-8").splitlines() if l.strip())
    if bin_sha.is_file():
        lines.extend(l.strip() for l in bin_sha.read_text(encoding="utf-8").splitlines() if l.strip())
    if prompt_sha.is_file():
        lines.extend(l.strip() for l in prompt_sha.read_text(encoding="utf-8").splitlines() if l.strip())
    if not lines:
        report.fail("bad_sha256", "missing sha256 (or bin.sha256 + prompt.sha256)")
        return
    digests: List[Tuple[str, str]] = []
    for line in lines:
        parts = line.split(None, 1)
        if not parts or not SHA256_RE.match(parts[0]):
            report.fail("bad_sha256", f"malformed sha256 line: {line!r}")
            return
        digests.append((parts[0].lower(), parts[1].strip() if len(parts) > 1 else ""))
    if len(digests) < 2:
        report.fail("bad_sha256", f"expected at least 2 sha256 entries (binary + prompt), got {len(digests)}")
        return
    if not any(h == EXPECTED_PROMPT_SHA256 for h, _ in digests):
        report.fail(
            "bad_sha256",
            f"prompt sha256 {EXPECTED_PROMPT_SHA256} not found in {[h for h, _ in digests]}",
        )


def check_cmd_json(target: Path, report: CheckReport) -> None:
    cmd_path = target / "cmd.json"
    if not cmd_path.is_file():
        report.fail("missing_cmd_json", f"missing {cmd_path}")
        return
    try:
        data = json.loads(cmd_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.fail("bad_cmd_json", f"invalid JSON in {cmd_path}: {exc}")
        return
    argv = data.get("argv")
    env = data.get("env")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        report.fail("bad_cmd_json", "cmd.json missing non-empty string list 'argv'")
        return
    if not isinstance(env, dict):
        report.fail("bad_cmd_json", "cmd.json missing dict 'env'")
        return
    values, bare = parse_argv_flags(argv)
    if "--no-graphs" in bare or any(a == "--no-graphs" or a.startswith("--no-graphs=") for a in argv):
        report.fail("graph_disabled", "argv contains --no-graphs (graph mode must stay enabled)")
    if "--serve" not in bare:
        report.fail("missing_flag", "argv missing --serve")
    for flag, expected in REQUIRED_FLAGS.items():
        got = values.get(flag)
        if not got:
            report.fail("missing_flag", f"argv missing {flag} {expected}")
        elif got[-1] != expected:
            report.fail("flag_mismatch", f"argv {flag}={got[-1]!r}, expected {expected!r}")
    for key, expected in REQUIRED_ENV.items():
        got = env.get(key)
        if str(got) != expected:
            report.fail("env_mismatch", f"env {key}={got!r}, expected {expected!r}")
    if env.get("HERD_TURBOQUANT_DIAG_Q8") not in (None, "", "0"):
        report.fail("env_mismatch", f"forbidden diagnostic override HERD_TURBOQUANT_DIAG_Q8={env.get('HERD_TURBOQUANT_DIAG_Q8')!r}")


def check_exit_code(target: Path, report: CheckReport) -> None:
    ec_path = target / "exit_code"
    res_path = target / "result.json"
    from_file: Optional[int] = None
    from_json: Optional[int] = None
    if ec_path.is_file():
        raw = ec_path.read_text(encoding="utf-8").strip()
        try:
            from_file = int(raw)
        except ValueError:
            report.fail("bad_exit_code", f"non-integer exit_code: {raw!r}")
            return
    if res_path.is_file():
        try:
            data = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report.fail("bad_exit_code", f"invalid result.json: {exc}")
            return
        if "exit" in data:
            if not isinstance(data["exit"], int) or isinstance(data["exit"], bool):
                report.fail("bad_exit_code", f"non-integer result.json exit: {data['exit']!r}")
                return
            from_json = data["exit"]
    if from_file is None and from_json is None:
        report.fail("bad_exit_code", "missing both exit_code and result.json['exit']")
        return
    if from_file is not None and from_json is not None and from_file != from_json:
        report.fail("bad_exit_code", f"conflicting exit codes: exit_code={from_file} vs result.json={from_json}")
        return
    ec = from_file if from_file is not None else from_json
    report.exit_code = ec
    if ec != 0:
        report.fail("bad_exit_code", f"process exited with {ec}, expected natural exit 0")


def check_raw(target: Path, report: CheckReport) -> None:
    raw_path = target / "raw"
    if not raw_path.is_file():
        report.fail("missing_raw", f"missing {raw_path}")
        return
    text = raw_path.read_text(encoding="utf-8", errors="replace")
    ready_seen = False
    info_ok = False
    pp_complete = False
    last_pp_done = -1
    first_t_line = -1
    last_t_line = -1
    done_lines: List[Tuple[int, str]] = []
    tokens: List[int] = []

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        body = strip_optional_timestamp(raw_line)
        if not body:
            continue
        for tag, pat in FORBIDDEN_PATTERNS:
            if pat.search(body):
                report.fail("forbidden_error", f"raw:{lineno} matched {tag}: {body}")
        parts = body.split()
        head = parts[0]
        if head == "ERR":
            report.fail("forbidden_error", f"raw:{lineno} protocol error: {body}")
        elif head == "INFO":
            kv = dict(item.split("=", 1) for item in parts[1:] if "=" in item)
            if (
                kv.get("context") == str(EXPECTED_CONTEXT)
                and kv.get("expert_slots") == "768"
                and kv.get("batch_slots") == "0"
            ):
                info_ok = True
        elif head == "READY":
            if len(parts) >= 2 and parts[1] == str(EXPECTED_CONTEXT):
                ready_seen = True
        elif head == "PP":
            if not ready_seen:
                report.fail("protocol_order", f"raw:{lineno} PP before READY {EXPECTED_CONTEXT}")
            if first_t_line != -1 or done_lines:
                report.fail("protocol_order", f"raw:{lineno} PP after T/DONE")
            if len(parts) < 3:
                report.fail("incomplete_prefill", f"raw:{lineno} malformed PP: {body}")
                continue
            try:
                done_n = int(parts[1])
                total_n = int(parts[2])
            except ValueError:
                report.fail("incomplete_prefill", f"raw:{lineno} non-integer PP: {body}")
                continue
            if total_n != EXPECTED_PROMPT_TOKENS:
                report.fail("incomplete_prefill", f"raw:{lineno} PP total={total_n}, expected {EXPECTED_PROMPT_TOKENS}")
            if done_n < last_pp_done:
                report.fail("protocol_order", f"raw:{lineno} PP regressed {last_pp_done} -> {done_n}")
            last_pp_done = done_n
            report.max_pp = (done_n, total_n)
            if done_n == EXPECTED_PROMPT_TOKENS and total_n == EXPECTED_PROMPT_TOKENS:
                pp_complete = True
        elif head == "T":
            if not pp_complete:
                report.fail("protocol_order", f"raw:{lineno} token emitted before PP {EXPECTED_PROMPT_TOKENS} {EXPECTED_PROMPT_TOKENS}")
            if done_lines:
                report.fail("protocol_order", f"raw:{lineno} token emitted after DONE")
            if len(parts) != 2:
                report.fail("bad_tokens", f"raw:{lineno} malformed T line: {body}")
                continue
            try:
                tid = int(parts[1])
            except ValueError:
                report.fail("bad_tokens", f"raw:{lineno} non-integer token id: {body}")
                continue
            if tid < 0 or tid >= INKLING_VOCAB_SIZE:
                report.fail("bad_tokens", f"raw:{lineno} token id {tid} outside [0, {INKLING_VOCAB_SIZE})")
                continue
            if first_t_line == -1:
                first_t_line = lineno
            last_t_line = lineno
            tokens.append(tid)
        elif head == "DONE":
            done_lines.append((lineno, body))

    report.tokens = tokens
    if not ready_seen:
        report.fail("missing_ready", f"raw missing READY {EXPECTED_CONTEXT}")
    if not info_ok:
        report.fail("info_mismatch", "raw missing INFO with context=262144 expert_slots=768 batch_slots=0")
    if not pp_complete:
        report.fail(
            "incomplete_prefill",
            f"raw missing complete PP {EXPECTED_PROMPT_TOKENS} {EXPECTED_PROMPT_TOKENS} (last PP={report.max_pp})",
        )
    if len(tokens) != EXPECTED_GEN_TOKENS:
        report.fail("bad_tokens", f"expected exactly {EXPECTED_GEN_TOKENS} T lines, got {len(tokens)}")
    if len(done_lines) != 1:
        report.fail("missing_done", f"expected exactly 1 DONE line, got {len(done_lines)}")
    else:
        lineno, dline = done_lines[0]
        report.done_line = dline
        dparts = dline.split()
        if len(dparts) < 3 or dparts[1] != str(EXPECTED_GEN_TOKENS) or dparts[2] != str(EXPECTED_PROMPT_TOKENS):
            report.fail("missing_done", f"raw:{lineno} DONE must start with 'DONE {EXPECTED_GEN_TOKENS} {EXPECTED_PROMPT_TOKENS}', got: {dline}")
        if last_t_line != -1 and lineno <= last_t_line:
            report.fail("protocol_order", f"raw:{lineno} DONE appeared before last T line {last_t_line}")


def check_stderr(target: Path, report: CheckReport) -> None:
    err_path = target / "stderr"
    if not err_path.is_file():
        report.fail("missing_stderr", f"missing {err_path}")
        return
    text = err_path.read_text(encoding="utf-8", errors="replace")
    bfla: set[Tuple[int, int]] = set()
    hachi: set[Tuple[int, int]] = set()
    seals: List[Tuple[int, int, int, int]] = []
    clean_end = False
    expert_fnv_ok = False
    for lineno, line in enumerate(text.splitlines(), 1):
        for tag, pat in FORBIDDEN_PATTERNS:
            if pat.search(line):
                report.fail("forbidden_error", f"stderr:{lineno} matched {tag}: {line.strip()}")
        if re.match(r"^\s*ERR\s", line):
            report.fail("forbidden_error", f"stderr:{lineno} ERR line: {line.strip()}")
        if f"cache set 768 experts fnv {EXPECTED_EXPERT_FNV}" in line:
            expert_fnv_ok = True
        if "strata-poly: the engine ends (exit code 0)" in line:
            clean_end = True
        mb = BFLA_VISIT_RE.search(line)
        if mb:
            bfla.add((int(mb.group(1)), int(mb.group(2))))
        mh = HACHI_VISIT_RE.search(line)
        if mh:
            hachi.add((int(mh.group(1)), int(mh.group(2))))
        ms = SEAL_RE.search(line)
        if ms:
            seals.append((int(ms.group(1)), int(ms.group(2)), int(ms.group(3)), int(ms.group(6))))

    report.bfla_visits = sorted(bfla)
    report.hachi_visits = sorted(hachi)
    report.hachi_seals = seals
    if not expert_fnv_ok:
        report.fail("expert_mismatch", f"stderr missing frozen expert set fnv {EXPECTED_EXPERT_FNV}")
    missing_bfla = [v for v in REQUIRED_VISITS if v not in bfla]
    if missing_bfla:
        report.fail("missing_trace", f"stderr missing BFLA Inkling2 visits: {missing_bfla}")
    missing_hachi = [v for v in REQUIRED_VISITS if v not in hachi]
    if missing_hachi:
        report.fail("missing_trace", f"stderr missing HachiWare Inkling2 visits: {missing_hachi}")
    full_seals = [s for s in seals if s[0] == EXPECTED_PROMPT_TOKENS and s[1] == 8 and s[3] > 0]
    if len(full_seals) < len(REQUIRED_VISITS):
        report.fail(
            "missing_trace",
            f"stderr has only {len(full_seals)}/{len(REQUIRED_VISITS)} Hachi seals at rows={EXPECTED_PROMPT_TOKENS}",
        )
    if not clean_end:
        report.fail("missing_clean_end", "stderr missing 'strata-poly: the engine ends (exit code 0)'")


def check_dir(target: Path, ref_dir: Optional[Path] = None, require_ref_match: bool = False) -> CheckReport:
    report = CheckReport(ok=True)
    if not target.is_dir():
        report.fail("missing_dir", f"artifact directory does not exist: {target}")
        return report
    check_cmd_json(target, report)
    check_sha256_artifacts(target, report)
    check_exit_code(target, report)
    check_raw(target, report)
    check_stderr(target, report)
    if ref_dir is not None and report.tokens:
        ref_tokens = load_ref_tokens(ref_dir)
        diffs = [
            {"index": idx, "ref": r, "got": g}
            for idx, (r, g) in enumerate(zip(ref_tokens, report.tokens))
            if r != g
        ]
        exact = len(ref_tokens) == len(report.tokens) and not diffs
        report.ref_comparison = {
            "ref_dir": str(ref_dir),
            "ref_tokens": ref_tokens,
            "got_tokens": report.tokens,
            "exact_match": exact,
            "diffs": diffs,
        }
        if require_ref_match and not exact:
            report.fail("ref_mismatch", f"output tokens differ from {ref_dir}: {diffs}")
    return report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_protocol(out_dir: Path, cmd_json_path: Path, timeout_s: int) -> int:
    spec = json.loads(cmd_json_path.read_text(encoding="utf-8"))
    argv = list(spec["argv"])
    spec_env = dict(spec["env"])
    prompt_path = Path(spec["prompt"])
    bin_path = Path(argv[0])
    if not bin_path.is_file():
        raise FileNotFoundError(f"binary not found: {bin_path}")
    if not prompt_path.is_file():
        raise FileNotFoundError(f"prompt not found: {prompt_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cmd.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    bin_digest = sha256_file(bin_path)
    prompt_digest = sha256_file(prompt_path)
    (out_dir / "sha256").write_text(
        f"{bin_digest}  {bin_path}\n{prompt_digest}  {prompt_path}\n", encoding="utf-8"
    )
    prompt_ids = prompt_path.read_text(encoding="utf-8").strip()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERD_", "STRATA_"))}
    env.update(spec_env)

    raw_path = out_dir / "raw"
    err_path = out_dir / "stderr"
    started = time.monotonic()
    done_line: Optional[str] = None
    tokens: List[str] = []
    errors: List[str] = []
    ttft_s: Optional[float] = None
    with raw_path.open("w", encoding="utf-8") as raw_f, err_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        sent_gen = False
        sent_quit = False
        try:
            for line in proc.stdout:
                raw_f.write(line)
                raw_f.flush()
                body = strip_optional_timestamp(line)
                if not sent_gen and body.startswith(f"READY {EXPECTED_CONTEXT}"):
                    req_t0 = time.monotonic()
                    proc.stdin.write(f"GEN {EXPECTED_GEN_TOKENS} {prompt_ids}\n")
                    proc.stdin.flush()
                    sent_gen = True
                elif body.startswith("T "):
                    if ttft_s is None and sent_gen:
                        ttft_s = time.monotonic() - req_t0
                    tokens.append(body)
                elif body.startswith("DONE "):
                    done_line = body
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    sent_quit = True
                    break
                elif body.startswith("ERR "):
                    errors.append(body)
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    sent_quit = True
                    break
                if time.monotonic() - started > timeout_s:
                    raise TimeoutError(f"protocol run exceeded {timeout_s}s")
            if not sent_quit:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            rc = proc.wait(timeout=60)
        except Exception:
            proc.terminate()
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            raise
    elapsed = time.monotonic() - started
    (out_dir / "exit_code").write_text(f"{rc}\n", encoding="utf-8")
    (out_dir / "result.json").write_text(
        json.dumps(
            {
                "exit": rc,
                "done": done_line,
                "tokens": tokens,
                "errors": errors,
                "elapsed_s": elapsed,
                "ttft_s": ttft_s,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return rc


def _make_valid_dir(base: Path, *, with_timestamps: bool = False) -> None:
    base.mkdir(parents=True, exist_ok=True)
    cmd = {
        "argv": [
            "build/cuda-sm86/features/turboquant-kv/herd-cuda-turboquant-diagnostic",
            "--serve",
            "--model",
            EXPECTED_MODEL,
            "--max-context",
            str(EXPECTED_CONTEXT),
            "--batch",
            "0",
            "--prompt-batch",
            "128",
            "--kv",
            "q8_0",
            "--no-draft",
            "--lookup",
            "0",
            "--threads",
            "8",
            "--vram-reserve-mib",
            "768",
        ],
        "env": dict(REQUIRED_ENV, HERD_YARN_FACTOR="none", HERD_LEAP="0", HERD_SEAM_TRACE="1"),
        "prompt": "build/t027-ink-full-capacity-1796553972/prompt",
        "request": "GEN 8 <prompt>",
        "graph": "enabled (no --no-graphs)",
    }
    (base / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    (base / "sha256").write_text(
        f"{'a' * 64}  bin\n{EXPECTED_PROMPT_SHA256}  prompt\n", encoding="utf-8"
    )
    (base / "exit_code").write_text("0\n", encoding="utf-8")
    toks = [149879, 149876, 150757, 152439, 11, 149984, 149884, 149876]
    (base / "result.json").write_text(
        json.dumps({"exit": 0, "done": "DONE 8 262136 500000.0 700.0 length", "tokens": [f"T {t}" for t in toks]}),
        encoding="utf-8",
    )
    pfx = "1000000 " if with_timestamps else ""
    raw_lines = [
        f"{pfx}INFO context=262144 expert_slots=768 expert_cache_mib=1725 batch_slots=0",
        f"{pfx}READY 262144 stop",
        f"{pfx}RESUME 0",
        f"{pfx}PP 131072 262136 250000 524.3",
        f"{pfx}PP 262136 262136 500000 524.3",
        *[f"{pfx}T {t}" for t in toks],
        f"{pfx}DONE 8 262136 500000.0 700.0 length 0 0 0 740 3072 0 0 0.0 262136 0",
    ]
    (base / "raw").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    err_lines = [
        f"strata-poly: cache set 768 experts fnv {EXPECTED_EXPERT_FNV}",
        *[f"[herd] BFLA CUDA V2 Inkling2 attention visit={v} layer={l}" for v, l in REQUIRED_VISITS],
        *[
            f"[herd-hachi] Inkling seal rows=262136 heads=8 rank=96 exact=2090000/2097088 mapped=12582912\n"
            f"[herd] HachiWare CUDA V2 Inkling2 attention visit={v} layer={l}"
            for v, l in REQUIRED_VISITS
        ],
        "strata-poly: the engine ends (exit code 0)",
    ]
    (base / "stderr").write_text("\n".join(err_lines) + "\n", encoding="utf-8")


def run_self_test() -> None:
    """Table-driven constrained combinatorial self-test (zero GPU)."""
    def mutate_cmd(d: Path, fn) -> None:
        p = d / "cmd.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        fn(obj)
        p.write_text(json.dumps(obj), encoding="utf-8")

    def replace_in(d: Path, name: str, old: str, new: str) -> None:
        p = d / name
        p.write_text(p.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")

    cases = [
        ("S0_valid_plain", lambda d: None, True, set()),
        ("S0_valid_ts", lambda d: _make_valid_dir(d, with_timestamps=True), True, set()),
        ("S1_no_graphs", lambda d: mutate_cmd(d, lambda c: c["argv"].append("--no-graphs")), False, {"graph_disabled"}),
        (
            "S2_env_and_flag_tamper",
            lambda d: mutate_cmd(d, lambda c: (c["env"].update(HERD_HACHI="0"), c["argv"].extend(["--batch", "2"]))),
            False,
            {"env_mismatch", "flag_mismatch"},
        ),
        (
            "S3_pp_262135_no_done",
            lambda d: (
                replace_in(d, "raw", "PP 262136 262136", "PP 262135 262136"),
                replace_in(d, "raw", "DONE 8 262136 500000.0 700.0 length 0 0 0 740 3072 0 0 0.0 262136 0\n", ""),
            ),
            False,
            {"incomplete_prefill", "missing_done"},
        ),
        (
            "S4_seven_tokens_and_oob",
            lambda d: replace_in(d, "raw", "T 149876\nDONE", "T 999999\nDONE"),
            False,
            {"bad_tokens"},
        ),
        (
            "S5_oom_and_v2_reject_despite_done",
            lambda d: (d / "stderr").write_text(
                (d / "stderr").read_text(encoding="utf-8")
                + "\n[herd-vmm] cuMemCreate failed: driver=2 name=CUDA_ERROR_OUT_OF_MEMORY\n",
                encoding="utf-8",
            ),
            False,
            {"forbidden_error"},
        ),
        (
            "S6_missing_loop_visit_41",
            lambda d: replace_in(d, "stderr", "[herd] HachiWare CUDA V2 Inkling2 attention visit=41 layer=11\n", ""),
            False,
            {"missing_trace"},
        ),
        (
            "S7_sigterm_exit_and_mismatch",
            lambda d: (d / "exit_code").write_text("-15\n", encoding="utf-8"),
            False,
            {"bad_exit_code"},
        ),
        (
            "S8_missing_clean_end",
            lambda d: replace_in(d, "stderr", "strata-poly: the engine ends (exit code 0)\n", ""),
            False,
            {"missing_clean_end"},
        ),
        (
            "S9_protocol_order_t_before_pp",
            lambda d: replace_in(d, "raw", "PP 262136 262136 500000 524.3\nT 149879", "T 149879\nPP 262136 262136 500000 524.3"),
            False,
            {"protocol_order"},
        ),
        (
            "S10_prompt_sha_swapped",
            lambda d: (d / "sha256").write_text(f"{'a' * 64}  bin\n{'b' * 64}  prompt\n", encoding="utf-8"),
            False,
            {"bad_sha256"},
        ),
        (
            "S11_missing_exit_code",
            lambda d: ((d / "exit_code").unlink(), (d / "result.json").unlink()),
            False,
            {"bad_exit_code"},
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ref = root / "ref"
        _make_valid_dir(ref)
        for name, mutator, want_ok, want_codes in cases:
            case_dir = root / name
            _make_valid_dir(case_dir)
            mutator(case_dir)
            rep = check_dir(case_dir, ref_dir=ref)
            got_codes = {c for c, _ in rep.failures}
            assert rep.ok == want_ok, (name, rep.ok, rep.failures)
            assert want_codes.issubset(got_codes), (name, want_codes, got_codes)
        # Verify ref token diff reporting.
        diff_dir = root / "S12_ref_diff"
        _make_valid_dir(diff_dir)
        replace_in(diff_dir, "raw", "T 11\n", "T 42\n")
        rep_soft = check_dir(diff_dir, ref_dir=ref, require_ref_match=False)
        assert rep_soft.ok and rep_soft.ref_comparison and not rep_soft.ref_comparison["exact_match"]
        assert rep_soft.ref_comparison["diffs"] == [{"index": 4, "ref": 11, "got": 42}]
        rep_hard = check_dir(diff_dir, ref_dir=ref, require_ref_match=True)
        assert not rep_hard.ok and any(c == "ref_mismatch" for c, _ in rep_hard.failures)
    print(f"SELF-TEST PASS ({len(cases) + 1} combinatorial cases)")


def format_report(target: Path, rep: CheckReport) -> str:
    payload = {
        "dir": str(target),
        "status": "PASS" if rep.ok else "FAIL",
        "exit_code": rep.exit_code,
        "max_pp": list(rep.max_pp),
        "tokens": rep.tokens,
        "done": rep.done_line,
        "bfla_visits": len(rep.bfla_visits),
        "hachi_visits": len(rep.hachi_visits),
        "hachi_full_seals": sum(1 for s in rep.hachi_seals if s[0] == EXPECTED_PROMPT_TOKENS),
        "hachi_total_mapped_bytes": sum(s[3] for s in rep.hachi_seals if s[0] == EXPECTED_PROMPT_TOKENS),
        "ref_comparison": rep.ref_comparison,
        "failures": [{"code": c, "detail": m} for c, m in rep.failures],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="T-049 Inkling 262136-token graph full-load verifier/runner")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-dir", type=Path, help="Offline strict verification of an existing artifact dir")
    group.add_argument("--run", type=Path, help="Execute full protocol into out-dir and strictly verify")
    group.add_argument("--self-test", action="store_true", help="Run zero-GPU combinatorial self-tests")
    ap.add_argument("--cmd-json", type=Path, default=Path("build/t032-ink-full-graph/cmd.json"))
    ap.add_argument("--ref-dir", type=Path, default=None, help="Optional no-graph reference dir (e.g. build/t029-full-final)")
    ap.add_argument("--require-ref-match", action="store_true", help="Fail if 8 tokens differ from --ref-dir")
    ap.add_argument("--timeout", type=int, default=1800, help="Timeout in seconds for --run")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    target = args.check_dir or args.run
    assert target is not None
    if args.run is not None:
        run_protocol(args.run, args.cmd_json, args.timeout)
    rep = check_dir(target, ref_dir=args.ref_dir, require_ref_match=args.require_ref_match)
    print(format_report(target, rep))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
