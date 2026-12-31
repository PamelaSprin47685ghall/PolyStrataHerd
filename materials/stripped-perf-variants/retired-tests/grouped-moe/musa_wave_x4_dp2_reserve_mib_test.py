#!/usr/bin/env python3
"""Wave X4-C adversarial QA suite: Single-GPU 41L U3 / DP=2 reserve_mib & 0-BO-leak contract.

Ordered Requirements (N=5, preserving precedence & sequence):
  O1 (Default Safety Floor):
      Unset CLI (< 0) + unset ENV => res_mib == 2400 MiB (preserves cover(4096) / ensure_prompt /
      0-LMEM MUSA Graph headroom for dual-GPU & batch=2/4).
  O2 (256 MiB Minimum Floor, aligned with upstream `engine.cpp:2804`):
      Explicit CLI or ENV may lower reserve down to 256 MiB (enabling 384/256 MiB for single-GPU
      41L U3); no path may emit res_mib < 256 (off-by-one 255 clamps to 256 or fails closed,
      exact 256 takes effect as 256).
  O3 (Explicit Override, Consistent Precedence & Reentrancy Without 2400 Leakage):
      Explicit CLI (>= 0) or valid ENV must NOT be overridden by default 2400 via `max(..., 2400)`.
      Conflicting explicit CLI x ENV pairs must never leak 2400 and must obey ONE consistent policy
      across the entire matrix (ENV-wins, CLI-wins, or max(CLI, ENV)).
      Multiple engines in the same process with different `e->opt_.vram_reserve_mib` must never
      pollute each other via `static` caching of `res_mib` or `vram_reserve_mib`.
  O4 (Malformed / Empty / Whitespace / Suffix / Overflow ENV Hygiene & CLI Interaction):
      Empty (""), whitespace-only ("   ", "\t"), non-numeric ("abc"), negative ("-1", "-100"),
      trailing-suffix ("384mb", "1024mb", "4G"), or >INT_MAX overflowing ("4294967296",
      "4294967552", "4294968296", "99999999999999999999") ENV values must either fail-closed
      (rc != 0) or be ignored cleanly without:
        - clobbering default 2400 when CLI < 0 (e.g., `atoi("abc")=0 -> 256`!),
        - swallowing or overriding an explicit CLI (e.g., `cli=384 + env=""` -> 2400, or
          `cli=384 + env="1024mb"` -> 1024 via `max(atoi("1024mb"), 384)`!),
        - wrapping 64-bit `long` -> 32-bit `int` (`4294967552 -> 256`, `4294968296 -> 1000`!).
      Any negative CLI (e.g., -2, -100) must behave identically to -1 (unset).
  O5 (41L Single-GPU Budget Witness, Engine Propagation, 0-BO-Leak Destroy & Clean Upstream):
      - Single-GPU 41L U3 witness (MTT S80 16 GiB: free=12760 MiB, need=12303 MiB, scratch=64 MiB)
        fits with both (cli=-1, env="384") and (cli=384, env=UNSET).
      - `e->reserve_mib_ = res_mib;` propagates computed reserve to `Engine::mind_vram()`.
      - `herd_musa_pre_engine_destroy` runs all Step 2/3 BO cleanups unconditionally for single-GPU
        (`!sym_pp_is_ready() && !sym_tp2_is_ready() && !e->next_`), and guards `e->st_ = nullptr;`
        behind `s_sym_pp_ever_active`.
      - `third_party/upstream/` remains completely clean.

Algorithm G Coordinate Axes:
  - Axis A (`cli_reserve`):  {-100, -2, -1, 0, 128, 255, 256, 384, 512, 1024, 3000}
  - Axis B (`env_reserve`):  {UNSET, "", "   ", "\\t", "abc", "-1", "-100", "384mb", "1024mb",
                              "4G", "4294967296", "4294967552", "4294968296",
                              "99999999999999999999", "0", "128", "255", "256", "384",
                              "512", "1200", "3000"}
  - Axis C (`vram_profile`): {single_gpu_41l_u3 (free=12760, need=12303, scratch=64)}
  - Axis D (`destroy_topo`): {single_gpu_dp2 (!sym_pp_is_ready, !e->next_), dual_gpu_pp}
  - Axis E (`call_seq`):     {fresh_process, multi_engine_same_process (384 -> 1024 -> -1)}

Meta-QA (R4):
  - 3 heterogeneous compliant fixtures (inline env-first fail-closed, helper cli-first fallback,
    inline max(cli, env) ignore-bad-env) => 0 false positives.
  - 18 single-fault scalpel mutants => 100% killed by exact rule ID.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"
UPSTREAM_DIR = REPO_ROOT / "third_party/upstream"


# ---------------------------------------------------------------------------
# C++ Source Slicing Helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and line count."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(code: str, fn_name: str, full: bool = False) -> Optional[str]:
    """Extract `{ ... }` body (or full signature + body if full=True) of a C++ function."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        p_close = find_matching_delim(code, m.end() - 1, "(", ")")
        if p_close < 0:
            continue
        tail = code[p_close + 1 : p_close + 120]
        m_brace = re.match(r"^(?:\s*(?:const|noexcept|override|final))*\s*\{", tail)
        if not m_brace:
            continue
        b_open = p_close + 1 + m_brace.end() - 1
        b_close = find_matching_delim(code, b_open, "{", "}")
        if b_close <= b_open:
            continue
        if full:
            line_start = code.rfind("\n", 0, m.start()) + 1
            return code[line_start : b_close + 1]
        return code[b_open : b_close + 1]
    return None


@dataclass(frozen=True)
class ReserveExtraction:
    helper_src: Optional[str]
    block_src: str
    post_window: str


def extract_reserve_block(raw_src: str) -> Tuple[Optional[ReserveExtraction], Optional[str]]:
    """Extract live `res_mib` calculation block (and optional helper) + post-reserve window."""
    code = strip_cpp_comments(raw_src)
    m_res_shift = re.search(
        r"\bconst\s+size_t\s+reserve\s*=\s*size_t\s*\(\s*res_mib\s*\)\s*<<\s*20\s*;",
        code,
    )
    if not m_res_shift:
        return None, "Could not locate `const size_t reserve = size_t(res_mib) << 20;`"

    pre_start = max(0, m_res_shift.start() - 3500)
    pre_window = code[pre_start : m_res_shift.start()]
    m_meminfo = None
    for m in re.finditer(r"cudaMemGetInfo\s*\(\s*&free_b\s*,\s*&total_b\s*\)", pre_window):
        m_meminfo = m
    if m_meminfo is None:
        return None, "Could not locate `cudaMemGetInfo(&free_b, &total_b)` anchor above reserve calc"

    if_brace = pre_window.find("{", m_meminfo.end())
    if if_brace < 0:
        return None, "Malformed `if (cudaMemGetInfo...)` block above reserve calc"
    if_close = find_matching_delim(pre_window, if_brace, "{", "}")
    if if_close < 0:
        return None, "Unclosed `if (cudaMemGetInfo...)` block above reserve calc"

    block_src = pre_window[if_close + 1 :].strip()
    if "res_mib" not in block_src:
        return None, "Extracted reserve block does not define `res_mib`"

    helper_src: Optional[str] = None
    if "HERD_MUSA_U4_RESERVE_MIB" not in block_src:
        for m_call in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", block_src):
            cname = m_call.group(1)
            if cname in ("max", "min", "clamp", "atoi", "strtol", "getenv", "size_t", "int"):
                continue
            fdef = extract_function(code, cname, full=True)
            if fdef and "HERD_MUSA_U4_RESERVE_MIB" in fdef:
                helper_src = fdef
                break
        if helper_src is None:
            return None, "Reserve block neither reads HERD_MUSA_U4_RESERVE_MIB nor calls a helper that does"

    post_window = code[m_res_shift.end() : m_res_shift.end() + 3000]
    return ReserveExtraction(helper_src=helper_src, block_src=block_src, post_window=post_window), None


# ---------------------------------------------------------------------------
# R1 + R3 Static Auditors
# ---------------------------------------------------------------------------

def audit_r1_static_reserve(raw_src: str) -> List[Tuple[str, str]]:
    """Static source contract checks for O1/O2/O5 on reserve calculation & engine propagation."""
    errs: List[Tuple[str, str]] = []
    ext, err = extract_reserve_block(raw_src)
    if err or ext is None:
        return [("R1_EXTRACT_FAILED", err or "missing reserve block")]

    combined = (ext.helper_src or "") + "\n" + ext.block_src
    checks = (
        ("R1_MISSING_ENV_VAR", r"HERD_MUSA_U4_RESERVE_MIB", "Reserve calc must read `HERD_MUSA_U4_RESERVE_MIB`"),
        ("R1_MISSING_CLI_FIELD", r"\bvram_reserve_mib\b", "Reserve calc must read `vram_reserve_mib`"),
        ("R1_MISSING_DEFAULT_2400", r"\b2400\b", "Reserve calc lost default 2400 MiB safety floor"),
        ("R1_MISSING_FLOOR_256", r"\b256\b", "Reserve calc must align minimum floor to 256 MiB (engine.cpp:2804)"),
    )
    for rid, pat, msg in checks:
        if not re.search(pat, combined):
            errs.append((rid, msg))

    if re.search(r">=\s*512\b", combined):
        errs.append(("R1_LEGACY_512_FLOOR_PRESENT", "Legacy `>= 512` env clamp still present (drops 256/384!)"))

    if not re.search(
        r"\be->reserve_mib_\s*=\s*(?:(?:static_cast\s*<\s*int\s*>\s*|int\s*)\(\s*res_mib\s*\)|res_mib)\s*;",
        ext.post_window,
    ):
        errs.append(("R1_MISSING_ENGINE_RESERVE_STORE", "Missing `e->reserve_mib_ = res_mib;` propagation to Engine::mind_vram()"))

    return errs


def audit_r3_single_gpu_destroy(raw_src: str) -> List[Tuple[str, str]]:
    """Verify `herd_musa_pre_engine_destroy` releases all single-GPU BOs even when `!sym_pp_is_ready()`."""
    errs: List[Tuple[str, str]] = []
    code = strip_cpp_comments(raw_src)
    body = extract_function(code, "herd_musa_pre_engine_destroy", full=False)
    if body is None:
        return [("R3_DESTROY_MISSING", "Missing `herd_musa_pre_engine_destroy` definition")]

    p2p_spans: List[Tuple[int, int]] = []
    for m_if in re.finditer(r"\bif\s*\(", body):
        p_close = find_matching_delim(body, m_if.end() - 1, "(", ")")
        if p_close < 0:
            continue
        cond = body[m_if.end() : p_close]
        if re.search(r"\b(?:sym_pp_is_ready|sym_tp2_is_ready)\b|e->next_", cond):
            b_open = body.find("{", p_close)
            if b_open >= 0 and body[p_close + 1 : b_open].strip() == "":
                b_close = find_matching_delim(body, b_open, "{", "}")
                if b_close > b_open:
                    p2p_spans.append((b_open, b_close))

    def in_p2p_only(pos: int) -> bool:
        return any(lo <= pos <= hi for lo, hi in p2p_spans)

    required_cleanups = (
        ("g_draft_slots", r"\bg_draft_slots\b[\s\S]{0,250}\bcudaFree\s*\("),
        ("imma_release_u4_scratch", r"\bimma_release_u4_scratch\s*\("),
        ("imma_release_repack_scratch", r"\bimma_release_repack_scratch\s*\("),
        ("sym_pp_dev_embed_cleanup", r"\bsym_pp_dev_embed_cleanup\s*\("),
        ("cudaGraphExecDestroy", r"\bcudaGraphExecDestroy\s*\("),
        ("drop_recordings", r"e->drop_recordings\s*\("),
        ("trim_step_graphs", r"e->trim_step_graphs\s*\("),
    )
    for label, pat in required_cleanups:
        m = re.search(pat, body)
        if not m:
            errs.append(("R3_DESTROY_MISSING_CLEANUP", f"herd_musa_pre_engine_destroy missing `{label}` cleanup"))
        elif in_p2p_only(m.start()):
            errs.append((
                "R3_DESTROY_STEP3_GATED_ON_P2P",
                f"`{label}` is gated inside a P2P-only (`sym_pp_is_ready`/`e->next_`) branch!",
            ))

    m_st_null = re.search(r"\be->st_\s*=\s*nullptr\s*;", body)
    if m_st_null:
        pre = body[max(0, m_st_null.start() - 260) : m_st_null.start()]
        if "s_sym_pp_ever_active" not in pre:
            errs.append((
                "R3_DESTROY_UNCONDITIONAL_ST_NULL",
                "`e->st_ = nullptr;` is not guarded by `s_sym_pp_ever_active` (leaks stream in single-GPU DP=2!)",
            ))

    return errs


# ---------------------------------------------------------------------------
# R2 Real C++20 Extracted Harness (fork-isolated batch + multi-engine sequence)
# ---------------------------------------------------------------------------

HARNESS_TEMPLATE = r"""
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>

struct MockOpt {
    int vram_reserve_mib = -1;
};
struct MockEngine {
    MockOpt opt_;
    int device_ = 0;
    int reserve_mib_ = 0;
};

@HELPER_SRC@

static int eval_reserve_mib(int cli_reserve_mib) {
    MockEngine eng{};
    eng.opt_.vram_reserve_mib = cli_reserve_mib;
    MockEngine* e = &eng;
    size_t free_b = size_t(12760) << 20;
    size_t total_b = size_t(16384) << 20;
    (void)e;
    (void)free_b;
    (void)total_b;
    @BLOCK_SRC@
    return res_mib;
}

static std::string unescape_field(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char n = s[++i];
            if (n == 't') out.push_back('\t');
            else if (n == 'n') out.push_back('\n');
            else if (n == '\\') out.push_back('\\');
            else out.push_back(n);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

static void run_isolated_case(int idx, int cli, bool set_env, const std::string& env_val) {
    int fds[2];
    if (pipe(fds) != 0) _exit(99);
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        if (set_env) setenv("HERD_MUSA_U4_RESERVE_MIB", env_val.c_str(), 1);
        else unsetenv("HERD_MUSA_U4_RESERVE_MIB");
        const int res = eval_reserve_mib(cli);
        (void)write(fds[1], &res, sizeof(res));
        close(fds[1]);
        _exit(0);
    }
    close(fds[1]);
    int val = 0;
    const ssize_t got = read(fds[0], &val, sizeof(val));
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    int rc = 1;
    if (WIFEXITED(status)) rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) rc = -WTERMSIG(status);
    if (rc == 0 && got == ssize_t(sizeof(val))) {
        std::printf("ROW %d %d %d\n", idx, rc, val);
    } else {
        std::printf("ROW %d %d NONE\n", idx, rc);
    }
}

static void run_reentrancy_seq() {
    int fds[2];
    if (pipe(fds) != 0) _exit(99);
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        unsetenv("HERD_MUSA_U4_RESERVE_MIB");
        int vals[3];
        vals[0] = eval_reserve_mib(384);
        vals[1] = eval_reserve_mib(1024);
        vals[2] = eval_reserve_mib(-1);
        (void)write(fds[1], vals, sizeof(vals));
        close(fds[1]);
        _exit(0);
    }
    close(fds[1]);
    int vals[3] = {0, 0, 0};
    const ssize_t got = read(fds[0], vals, sizeof(vals));
    close(fds[0]);
    int status = 0;
    (void)waitpid(pid, &status, 0);
    int rc = 1;
    if (WIFEXITED(status)) rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) rc = -WTERMSIG(status);
    if (rc == 0 && got == ssize_t(sizeof(vals))) {
        std::printf("SEQ %d %d %d %d\n", rc, vals[0], vals[1], vals[2]);
    } else {
        std::printf("SEQ %d NONE NONE NONE\n", rc);
    }
}

int main() {
    char buf[4096];
    int idx = 0;
    while (std::fgets(buf, sizeof(buf), stdin) != nullptr) {
        size_t len = std::strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
            buf[--len] = '\0';
        }
        std::string line(buf, len);
        if (line == "__SEQ__") {
            run_reentrancy_seq();
            continue;
        }
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const int cli = std::atoi(line.substr(0, tab).c_str());
        const std::string raw_env = line.substr(tab + 1);
        if (raw_env == "__UNSET__") {
            run_isolated_case(idx++, cli, false, "");
        } else {
            run_isolated_case(idx++, cli, true, unescape_field(raw_env));
        }
    }
    return 0;
}
"""


def compile_reserve_harness(raw_src: str, workdir: Path) -> Tuple[Optional[Path], List[Tuple[str, str]]]:
    ext, err = extract_reserve_block(raw_src)
    if err or ext is None:
        return None, [("R2_EXTRACT_FAILED", err or "missing reserve block")]

    cpp_src = (
        HARNESS_TEMPLATE.replace("@HELPER_SRC@", ext.helper_src or "")
        .replace("@BLOCK_SRC@", ext.block_src)
    )
    cpp_path = workdir / "reserve_harness.cpp"
    bin_path = workdir / "reserve_harness"
    cpp_path.write_text(cpp_src, encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None, [("R2_COMPILE_FAILED", f"g++ failed (rc={proc.returncode}):\n{proc.stderr}")]
    return bin_path, []


def escape_env_field(env_val: Optional[str]) -> str:
    if env_val is None:
        return "__UNSET__"
    return env_val.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n")


def run_batch_probes(
    bin_path: Path, probes: Sequence[Tuple[int, Optional[str]]]
) -> Tuple[Dict[int, Tuple[int, Optional[int]]], Optional[Tuple[int, Optional[Tuple[int, int, int]]]]]:
    payload = "\n".join(f"{cli}\t{escape_env_field(env_v)}" for cli, env_v in probes) + "\n__SEQ__\n"
    proc = subprocess.run([str(bin_path)], input=payload, capture_output=True, text=True, check=True)
    results: Dict[int, Tuple[int, Optional[int]]] = {}
    seq_res: Optional[Tuple[int, Optional[Tuple[int, int, int]]]] = None
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] == "ROW":
            idx = int(parts[1])
            rc = int(parts[2])
            val = None if parts[3] == "NONE" else int(parts[3])
            results[idx] = (rc, val)
        elif len(parts) == 5 and parts[0] == "SEQ":
            rc = int(parts[1])
            if parts[2] == "NONE":
                seq_res = (rc, None)
            else:
                seq_res = (rc, (int(parts[2]), int(parts[3]), int(parts[4])))
    return results, seq_res


@dataclass(frozen=True)
class CctRow:
    """Compact Algorithm-G CCT row mapping (requirements, coordinates) -> observable outcome signature."""

    subset: str
    cli: int
    env: Optional[str]
    predicate: Callable[[int, Optional[int]], bool]
    rule_id: str
    expect_sig: str


def _exact(val: int) -> Callable[[int, Optional[int]], bool]:
    return lambda rc, got: rc == 0 and got == val


def _abort_or_in(allowed: Tuple[int, ...]) -> Callable[[int, Optional[int]], bool]:
    return lambda rc, got: (rc != 0) or (got in allowed)


# Compact parameterized CCT signature table covering physically meaningful subsets of 2^{O1..O5}:
CCT_SIGNATURE_TABLE: Sequence[CctRow] = (
    # Subset {O1}: Default safety floor & arbitrary negative CLI sentinel hygiene
    CctRow("{O1}", -1, None, _exact(2400), "R2_DEFAULT_NOT_2400", "rc=0, res=2400"),
    CctRow("{O1,O4}", -2, None, _exact(2400), "R2_NEGATIVE_CLI_TREATED_AS_SET", "rc=0, res=2400 (cli=-2 is unset)"),
    CctRow("{O1,O4}", -100, None, _exact(2400), "R2_NEGATIVE_CLI_TREATED_AS_SET", "rc=0, res=2400 (cli=-100 is unset)"),
    # Subset {O2,O3}: Explicit ENV valid range (including killer 256/384 dropped by legacy >=512)
    CctRow("{O2,O3}", -1, "256", _exact(256), "R2_ENV_384_OR_256_BROKEN", "rc=0, res=256"),
    CctRow("{O2,O3}", -1, "384", _exact(384), "R2_ENV_384_OR_256_BROKEN", "rc=0, res=384"),
    CctRow("{O2,O3}", -1, "512", _exact(512), "R2_ENV_VALID_BROKEN", "rc=0, res=512"),
    CctRow("{O2,O3}", -1, "1200", _exact(1200), "R2_ENV_VALID_BROKEN", "rc=0, res=1200"),
    CctRow("{O2,O3}", -1, "3000", _exact(3000), "R2_ENV_VALID_BROKEN", "rc=0, res=3000"),
    # Subset {O2,O3}: Explicit CLI floor + off-by-one + anti-2400-override
    CctRow("{O2,O3}", 0, None, _exact(256), "R2_CLI_FLOOR_BELOW_256", "rc=0, res=256"),
    CctRow("{O2,O3}", 128, None, _exact(256), "R2_CLI_FLOOR_BELOW_256", "rc=0, res=256"),
    CctRow("{O2,O3}", 255, None, _exact(256), "R2_CLI_FLOOR_BELOW_256", "rc=0, res=256 (off-by-one)"),
    CctRow("{O2,O3}", 256, None, _exact(256), "R2_CLI_256_BROKEN", "rc=0, res=256 (exact floor)"),
    CctRow("{O2,O3}", 384, None, _exact(384), "R2_CLI_LOW_OVERRIDDEN_BY_2400", "rc=0, res=384"),
    CctRow("{O2,O3}", 512, None, _exact(512), "R2_CLI_LOW_OVERRIDDEN_BY_2400", "rc=0, res=512"),
    CctRow("{O2,O3}", 1024, None, _exact(1024), "R2_CLI_LOW_OVERRIDDEN_BY_2400", "rc=0, res=1024"),
    CctRow("{O2,O3}", 3000, None, _exact(3000), "R2_CLI_HIGH_BROKEN", "rc=0, res=3000"),
    # Subset {O2,O3}: Dual-explicit equal coordinates (2400 must never leak in)
    CctRow("{O2,O3}", 256, "256", _exact(256), "R2_DUAL_EXPLICIT_LEAKS_2400", "rc=0, res=256"),
    CctRow("{O2,O3}", 384, "384", _exact(384), "R2_DUAL_EXPLICIT_LEAKS_2400", "rc=0, res=384"),
    CctRow("{O2,O3}", 512, "512", _exact(512), "R2_DUAL_EXPLICIT_LEAKS_2400", "rc=0, res=512"),
    CctRow("{O2,O3}", 3000, "3000", _exact(3000), "R2_DUAL_EXPLICIT_LEAKS_2400", "rc=0, res=3000"),
    # Subset {O2,O4}: Low numeric ENV (<256) must NEVER emit res_mib < 256
    CctRow("{O2,O4}", -1, "0", _abort_or_in((256, 2400)), "R2_ENV_BELOW_256", "abort or res in {256,2400}"),
    CctRow("{O2,O4}", -1, "128", _abort_or_in((256, 2400)), "R2_ENV_BELOW_256", "abort or res in {256,2400}"),
    CctRow("{O2,O4}", -1, "255", _abort_or_in((256, 2400)), "R2_ENV_BELOW_256", "abort or res in {256,2400}"),
    # Subset {O1,O4}: Empty / whitespace / malformed / negative / suffix / >INT_MAX overflow ENV
    CctRow("{O1,O4}", -1, "", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "   ", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (whitespace-only)"),
    CctRow("{O1,O4}", -1, "\t", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (tab-only)"),
    CctRow("{O1,O4}", -1, "abc", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "-1", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "-100", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "384mb", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "4G", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400"),
    CctRow("{O1,O4}", -1, "4294967296", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (no uint32 wrap)"),
    CctRow("{O1,O4}", -1, "4294967552", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (no 2^32+256->256)"),
    CctRow("{O1,O4}", -1, "4294968296", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (no 2^32+1000->1000)"),
    CctRow("{O1,O4}", -1, "99999999999999999999", _abort_or_in((2400,)), "R2_INVALID_ENV_CLOBBERS_DEFAULT", "abort or res=2400 (no ERANGE wrap)"),
    # Subset {O2,O3,O4}: High-hazard interaction! Explicit CLI + empty/whitespace/suffix/overflow ENV
    # Must NEVER silently swallow CLI (into 2400) NOR override CLI via `max(atoi("1024mb")=1024, 384)`!
    CctRow("{O2,O3,O4}", 384, "", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384 (empty env)"),
    CctRow("{O2,O3,O4}", 384, "   ", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384 (whitespace env)"),
    CctRow("{O2,O3,O4}", 384, "abc", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384"),
    CctRow("{O2,O3,O4}", 384, "-100", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384"),
    CctRow("{O2,O3,O4}", 384, "1024mb", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384 (no atoi('1024mb')=1024 override!)"),
    CctRow("{O2,O3,O4}", 384, "4G", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384"),
    CctRow("{O2,O3,O4}", 384, "4294968296", _abort_or_in((384,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=384 (no 2^32+1000=1000 override!)"),
    CctRow("{O2,O3,O4}", 0, "", _abort_or_in((256,)), "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI", "abort or res=256 (cli=0 clamped, not 2400)"),
)

CONFLICT_CLI_ENV_MATRIX: Sequence[Tuple[int, str]] = (
    (0, "384"),
    (255, "512"),
    (256, "1200"),
    (384, "512"),
    (384, "3000"),
    (512, "256"),
    (512, "384"),
    (1024, "384"),
    (3000, "256"),
    (3000, "512"),
)

BUDGET_41L_WITNESSES: Sequence[Tuple[int, Optional[str]]] = (
    (-1, "384"),
    (384, None),
)


def audit_r2_cpp20_cct_matrix(raw_src: str) -> List[Tuple[str, str]]:
    """Compile and execute the live C++20 reserve logic across the Algorithm-G CCT table."""
    errs: List[Tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="herd_qa_x4_res_") as td:
        bin_path, cerrs = compile_reserve_harness(raw_src, Path(td))
        if cerrs or bin_path is None:
            return cerrs

        # Batch all isolated probes into a single fork-isolated harness execution for speed.
        all_probes: List[Tuple[int, Optional[str]]] = (
            [(row.cli, row.env) for row in CCT_SIGNATURE_TABLE]
            + [(cli, env_s) for cli, env_s in CONFLICT_CLI_ENV_MATRIX]
            + list(BUDGET_41L_WITNESSES)
        )
        results, seq_res = run_batch_probes(bin_path, all_probes)

        # 1) Table-driven CCT signature evaluation
        n_table = len(CCT_SIGNATURE_TABLE)
        for idx, row in enumerate(CCT_SIGNATURE_TABLE):
            rc, got = results.get(idx, (-999, None))
            if not row.predicate(rc, got):
                errs.append((
                    row.rule_id,
                    f"{row.subset} cli={row.cli}, env={row.env!r} -> rc={rc}, got={got}, expected=[{row.expect_sig}]",
                ))

        # 2) Subset {O2,O3}: Conflicting explicit CLI x ENV precedence consistency check
        n_conflict = len(CONFLICT_CLI_ENV_MATRIX)
        policies_ok = {"env_wins": True, "cli_wins": True, "max_both": True}
        for j, (cli, env_s) in enumerate(CONFLICT_CLI_ENV_MATRIX):
            rc, got = results.get(n_table + j, (-999, None))
            c_eff = max(cli, 256)
            e_eff = max(int(env_s), 256)
            if rc != 0 or got not in (c_eff, e_eff):
                errs.append((
                    "R2_DUAL_EXPLICIT_LEAKS_2400",
                    f"{{O2,O3}} conflict cli={cli}, env={env_s!r} -> rc={rc}, got={got} not in {{{c_eff}, {e_eff}}}",
                ))
                policies_ok = {k: False for k in policies_ok}
                continue
            if got != e_eff:
                policies_ok["env_wins"] = False
            if got != c_eff:
                policies_ok["cli_wins"] = False
            if got != max(c_eff, e_eff):
                policies_ok["max_both"] = False
        if not any(policies_ok.values()):
            errs.append((
                "R2_INCONSISTENT_PRECEDENCE",
                "{O3} CLI vs ENV precedence inconsistent across conflict matrix (neither env-wins, cli-wins, nor max)",
            ))

        # 3) Subset {O3}: Same-process multi-engine reentrancy (384 -> 1024 -> -1 with env UNSET)
        if seq_res is None or seq_res[0] != 0 or seq_res[1] != (384, 1024, 2400):
            errs.append((
                "R2_STATIC_CACHE_POLLUTION",
                f"{{O3}} multi-engine same-process seq (384->1024->-1, env=UNSET) got={seq_res}, expected=(0, (384, 1024, 2400))",
            ))

        # 4) Subset {O2,O3,O5}: Real MTT S80 16 GiB 41L single-GPU U3 budget witness
        #    Measured 40L U3 free=808 MiB + 12,002 MiB exp_ -> pre-expert free_b ~= 12,760 MiB.
        #    41L U3 experts require 41 * 256 * 1,229,056 B = 12,302.56 MiB (+ 64 MiB own scratch).
        pre_expert_free_mib = 12760
        need_41l_u3_mib = 12303
        own_scratch_mib = 64
        base_budget = n_table + n_conflict
        for k, (cli, env_v) in enumerate(BUDGET_41L_WITNESSES):
            rc, res_mib = results.get(base_budget + k, (-999, None))
            if rc == 0 and res_mib is not None:
                budget_mib = pre_expert_free_mib - res_mib - own_scratch_mib
                if budget_mib < need_41l_u3_mib:
                    errs.append((
                        "R2_41L_SINGLE_GPU_BUDGET_FAIL",
                        f"{{O2,O3,O5}} 41L single-GPU U3 budget fail (cli={cli}, env={env_v!r}): "
                        f"res_mib={res_mib} -> budget={budget_mib} MiB < need={need_41l_u3_mib} MiB",
                    ))

    return errs


# ---------------------------------------------------------------------------
# R4 Meta-QA: 3 Heterogeneous Clean Fixtures + 18 Scalpel Mutants
# ---------------------------------------------------------------------------

DESTROY_CLEAN_SNIPPET = textwrap.dedent(r"""
    extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
        auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
        if (!e) return;
        static std::atomic<bool> s_sym_pp_ever_active{false};
        if (e->next_ && herd::grouped_moe::sym_pp_is_ready()) {
            s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
            if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
        }
        (void)cudaSetDevice(e->device_);
        e->drop_recordings();
        e->trim_step_graphs(0, true);
        for (void* g : e->graphs_) {
            if (g) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
        }
        for (int i = 0; i < 8; ++i) {
            if (g_draft_slots[i].eng == e) {
                if (g_draft_slots[i].dev_slots) (void)cudaFree(g_draft_slots[i].dev_slots);
                g_draft_slots[i].dev_slots = nullptr;
            }
        }
        gm::imma_release_u4_scratch(e->device_);
        gm::imma_release_repack_scratch(e->device_);
        gm::sym_pp_dev_embed_cleanup();
        if (skip_p2p_st_destroy && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {
            e->st_ = nullptr;
        }
    }
""")

# Style A: Inline, ENV-first, fail-closed on non-empty invalid ENV, empty ENV falls through to CLI/default
CLEAN_STYLE_A = textwrap.dedent(r"""
    static void musa_fill_expert_cache(MockEngine* e) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return;
        }
        int res_mib = 2400;
        if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB"); rv && rv[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(rv, &end, 10);
            if (errno != 0 || end == rv || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
                std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U4_RESERVE_MIB='%s'\n", rv);
                std::abort();
            }
            res_mib = std::max(int(parsed), 256);
        } else if (e->opt_.vram_reserve_mib >= 0) {
            res_mib = std::max(e->opt_.vram_reserve_mib, 256);
        }
        const size_t reserve = size_t(res_mib) << 20;
        (void)reserve;
        e->reserve_mib_ = res_mib;
    }
""") + DESTROY_CLEAN_SNIPPET

# Style B: Factored static helper, CLI-first, safe fallback on malformed/overflow ENV
CLEAN_STYLE_B = textwrap.dedent(r"""
    static int musa_compute_u4_reserve_mib(int cli_reserve_mib) noexcept {
        constexpr int kMinReserveMib = 256;
        constexpr int kDefaultReserveMib = 2400;
        if (cli_reserve_mib >= 0) {
            return std::max(cli_reserve_mib, kMinReserveMib);
        }
        if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB"); rv && rv[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(rv, &end, 10);
            if (errno == 0 && end != rv && *end == '\0' && parsed >= 0 && parsed <= INT_MAX) {
                return std::max(int(parsed), kMinReserveMib);
            }
            return kDefaultReserveMib;
        }
        return kDefaultReserveMib;
    }

    static void musa_fill_expert_cache(MockEngine* e) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return;
        }
        const int res_mib = musa_compute_u4_reserve_mib(e->opt_.vram_reserve_mib);
        const size_t reserve = size_t(res_mib) << 20;
        (void)reserve;
        e->reserve_mib_ = res_mib;
    }
""") + DESTROY_CLEAN_SNIPPET

# Style C: Inline, max(CLI, ENV) when both explicitly valid, ignore bad/empty ENV without swallowing CLI
CLEAN_STYLE_C = textwrap.dedent(r"""
    static void musa_fill_expert_cache(MockEngine* e) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return;
        }
        constexpr int kFloor = 256;
        constexpr int kDefault = 2400;
        int cli_res = (e->opt_.vram_reserve_mib >= 0) ? std::max(e->opt_.vram_reserve_mib, kFloor) : -1;
        int env_res = -1;
        if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB"); rv && rv[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(rv, &end, 10);
            if (errno == 0 && end != rv && *end == '\0' && parsed >= 0 && parsed <= INT_MAX) {
                env_res = std::max(int(parsed), kFloor);
            }
        }
        const int res_mib = (cli_res >= 0 && env_res >= 0) ? std::max(cli_res, env_res)
                          : (env_res >= 0)                 ? env_res
                          : (cli_res >= 0)                 ? cli_res
                                                           : kDefault;
        const size_t reserve = size_t(res_mib) << 20;
        (void)reserve;
        e->reserve_mib_ = res_mib;
    }
""") + DESTROY_CLEAN_SNIPPET


def full_audit(src: str) -> List[Tuple[str, str]]:
    return audit_r1_static_reserve(src) + audit_r2_cpp20_cct_matrix(src) + audit_r3_single_gpu_destroy(src)


def replace_once(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor matched {cnt} times (expected 1): {old!r}")
    return src.replace(old, new, 1)


# (mutant_id, base_fixture_name, old, new, expected_rule_id)
BASE_FIXTURES: Dict[str, str] = {
    "A": CLEAN_STYLE_A,
    "C": CLEAN_STYLE_C,
}

SCALPEL_MUTANTS: Sequence[Tuple[str, str, str, str, str]] = (
    (
        "M01_legacy_512_env_floor",
        "A",
        "res_mib = std::max(int(parsed), 256);",
        "if (parsed >= 512) res_mib = int(parsed);",
        "R1_LEGACY_512_FLOOR_PRESENT",
    ),
    (
        "M02_legacy_2400_max_override_cli",
        "A",
        "res_mib = std::max(e->opt_.vram_reserve_mib, 256);",
        "res_mib = std::max(e->opt_.vram_reserve_mib, 2400);",
        "R2_CLI_LOW_OVERRIDDEN_BY_2400",
    ),
    (
        "M03_default_dropped_below_2400",
        "A",
        "int res_mib = 2400;",
        "int res_mib = 512;",
        "R2_DEFAULT_NOT_2400",
    ),
    (
        "M04_cli_floor_below_256",
        "A",
        "res_mib = std::max(e->opt_.vram_reserve_mib, 256);",
        "res_mib = e->opt_.vram_reserve_mib;",
        "R2_CLI_FLOOR_BELOW_256",
    ),
    (
        "M05_cli_off_by_one_255_vs_256",
        "A",
        "res_mib = std::max(e->opt_.vram_reserve_mib, 256);",
        "res_mib = (e->opt_.vram_reserve_mib > 256) ? e->opt_.vram_reserve_mib : 2400;",
        "R2_CLI_256_BROKEN",
    ),
    (
        "M06_atoi_non_numeric_clobbers_default",
        "A",
        textwrap.dedent("""\
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(rv, &end, 10);
            if (errno != 0 || end == rv || *end != '\\0' || parsed < 0 || parsed > INT_MAX) {
                std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U4_RESERVE_MIB='%s'\\n", rv);
                std::abort();
            }
            res_mib = std::max(int(parsed), 256);""").replace("\n", "\n        "),
        "res_mib = std::max(std::atoi(rv), 256);",
        "R2_INVALID_ENV_CLOBBERS_DEFAULT",
    ),
    (
        "M07_env_allows_below_256",
        "A",
        "res_mib = std::max(int(parsed), 256);",
        "res_mib = int(parsed);",
        "R2_ENV_BELOW_256",
    ),
    (
        "M08_empty_env_swallows_explicit_cli",
        "A",
        textwrap.dedent("""\
            if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB"); rv && rv[0] != '\\0') {
                errno = 0;
                char* end = nullptr;
                const long parsed = std::strtol(rv, &end, 10);
                if (errno != 0 || end == rv || *end != '\\0' || parsed < 0 || parsed > INT_MAX) {
                    std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U4_RESERVE_MIB='%s'\\n", rv);
                    std::abort();
                }
                res_mib = std::max(int(parsed), 256);
            } else if (e->opt_.vram_reserve_mib >= 0) {""").replace("\n", "\n    "),
        textwrap.dedent("""\
            if (const char* rv = std::getenv("HERD_MUSA_U4_RESERVE_MIB")) {
                if (rv[0] != '\\0') {
                    errno = 0;
                    char* end = nullptr;
                    const long parsed = std::strtol(rv, &end, 10);
                    if (errno != 0 || end == rv || *end != '\\0' || parsed < 0 || parsed > INT_MAX) {
                        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_U4_RESERVE_MIB='%s'\\n", rv);
                        std::abort();
                    }
                    res_mib = std::max(int(parsed), 256);
                }
            } else if (e->opt_.vram_reserve_mib >= 0) {""").replace("\n", "\n    "),
        "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI",
    ),
    (
        "M09_32bit_overflow_truncates_env",
        "A",
        "if (errno != 0 || end == rv || *end != '\\0' || parsed < 0 || parsed > INT_MAX) {",
        "if (errno != 0 || end == rv || *end != '\\0' || parsed < 0) {",
        "R2_INVALID_ENV_CLOBBERS_DEFAULT",
    ),
    (
        "M10_fragile_cli_ne_minus_one",
        "A",
        "} else if (e->opt_.vram_reserve_mib >= 0) {",
        "} else if (e->opt_.vram_reserve_mib != -1) {",
        "R2_NEGATIVE_CLI_TREATED_AS_SET",
    ),
    (
        "M11_missing_engine_reserve_mib_store",
        "A",
        "e->reserve_mib_ = res_mib;",
        "// omitted e->reserve_mib_ update",
        "R1_MISSING_ENGINE_RESERVE_STORE",
    ),
    (
        "M12_bad_suffix_env_overrides_cli_via_max",
        "C",
        textwrap.dedent("""\
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(rv, &end, 10);
            if (errno == 0 && end != rv && *end == '\\0' && parsed >= 0 && parsed <= INT_MAX) {
                env_res = std::max(int(parsed), kFloor);
            }""").replace("\n", "\n        "),
        "env_res = std::max(std::atoi(rv), kFloor);",
        "R2_BAD_OR_EMPTY_ENV_SWALLOWS_CLI",
    ),
    (
        "M13_static_cache_cross_engine_pollution",
        "A",
        "} else if (e->opt_.vram_reserve_mib >= 0) {\n        res_mib = std::max(e->opt_.vram_reserve_mib, 256);\n    }",
        "} else if (e->opt_.vram_reserve_mib >= 0) {\n        static const int cached_cli = std::max(e->opt_.vram_reserve_mib, 256);\n        res_mib = cached_cli;\n    }",
        "R2_STATIC_CACHE_POLLUTION",
    ),
    (
        "M14_destroy_gates_step3_on_p2p",
        "A",
        "gm::imma_release_u4_scratch(e->device_);",
        "if (herd::grouped_moe::sym_pp_is_ready()) { gm::imma_release_u4_scratch(e->device_); }",
        "R3_DESTROY_STEP3_GATED_ON_P2P",
    ),
    (
        "M15_destroy_missing_dev_embed_cleanup",
        "A",
        "gm::sym_pp_dev_embed_cleanup();",
        "// removed dev_embed cleanup",
        "R3_DESTROY_MISSING_CLEANUP",
    ),
    (
        "M16_destroy_missing_u4_scratch",
        "A",
        "gm::imma_release_u4_scratch(e->device_);",
        "// removed u4 scratch cleanup",
        "R3_DESTROY_MISSING_CLEANUP",
    ),
    (
        "M17_destroy_missing_draft_slots",
        "A",
        "if (g_draft_slots[i].dev_slots) (void)cudaFree(g_draft_slots[i].dev_slots);",
        "// leaked draft slots",
        "R3_DESTROY_MISSING_CLEANUP",
    ),
    (
        "M18_destroy_unconditional_null_st",
        "A",
        "if (skip_p2p_st_destroy && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {\n        e->st_ = nullptr;\n    }",
        "e->st_ = nullptr;",
        "R3_DESTROY_UNCONDITIONAL_ST_NULL",
    ),
)


class TestWaveX4Dp2ReserveMib(unittest.TestCase):
    def test_r1_r2_live_seams_reserve_mib_and_41l_budget(self) -> None:
        src = SEAMS_CPP.read_text(encoding="utf-8")
        errs = audit_r1_static_reserve(src) + audit_r2_cpp20_cct_matrix(src)
        self.assertEqual(
            errs,
            [],
            "Live `seams.cpp` violated Wave X4-C reserve_mib / 41L single-GPU contract:\n"
            + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs),
        )

    def test_r3_live_single_gpu_destroy_0_bo_leak_and_clean_upstream(self) -> None:
        src = SEAMS_CPP.read_text(encoding="utf-8")
        errs = audit_r3_single_gpu_destroy(src)
        self.assertEqual(
            errs,
            [],
            "Live `seams.cpp` violated R3 single-GPU 0-BO-leak contract:\n"
            + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs),
        )
        proc = subprocess.run(
            ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "", f"third_party/upstream must remain clean, got:\n{proc.stdout}")

    def test_r4a_tri_style_clean_fixtures_zero_false_positives(self) -> None:
        fixtures = (
            ("StyleA_InlineEnvFirst_FailClosed", CLEAN_STYLE_A),
            ("StyleB_HelperCliFirst_Fallback", CLEAN_STYLE_B),
            ("StyleC_InlineMaxBoth_IgnoreBadEnv", CLEAN_STYLE_C),
        )
        for name, fixture in fixtures:
            with self.subTest(style=name):
                errs = full_audit(fixture)
                self.assertEqual(errs, [], f"Clean fixture {name} raised false positives: {errs}")

    def test_r4b_all_18_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        for mid, base_key, old, new, expected_rule in SCALPEL_MUTANTS:
            with self.subTest(mutant=mid):
                mutated = replace_once(BASE_FIXTURES[base_key], old, new)
                errs = full_audit(mutated)
                rule_ids = {rid for rid, _ in errs}
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"Mutant {mid} escaped expected rule {expected_rule}! Observed: {errs}",
                )


if __name__ == "__main__":
    unittest.main()
