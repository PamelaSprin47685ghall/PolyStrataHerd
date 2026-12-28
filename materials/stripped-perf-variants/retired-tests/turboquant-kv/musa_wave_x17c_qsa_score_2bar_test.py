#!/usr/bin/env python3
"""Wave X17-C Independent Adversarial QA Suite:
QSA 64T 2-Barrier Score Kernel + Graph-Safe Empty-CTA Early Exit.

Ordered Requirements (N = 4):
  R1_ENV_FAILCLOSED_CCT_QSA_SCORE_2BAR :
      HERD_MUSA_QSA_SCORE_2BAR unset/""/"1" -> true, "0" -> false,
      every invalid value -> SIGABRT with non-empty stderr.
  R2_SCORE_2BAR_64T_CONTRACT_SMEM_0SHFL_EARLY_EXIT :
      - Existing 256T q4_qsa_score_r2_musa_kernel stays intact (X1/X2/X8-A compat);
      - New q4_qsa_score_r2_64t_2bar_musa_kernel:
        __launch_bounds__(64, 4), 0 __shfl*/ballot/atomic, raw SMEM <= 2,048 B,
        total __syncthreads() <= 2 (no serial 4-head barrier loop),
        CTA-level Graph-safe `b_cta0 >= nv_max` early exit writing -INFINITY for
        both rows (guarded by has_t1) before any barrier;
      - q4_qsa_score_musa dispatches to new kernel under q4_qsa_score_2bar_enabled()
        with gx = (max_blocks + 1) / 2 and dim3(64), keeping old kernel in else.
  R3_CPP20_0ULP_EXACT_EQUIVALENCE_AND_EARLY_EXIT_ORACLE :
      Live extraction + cooperative ucontext CTA simulation (64T / 256T) comparing
      old vs new kernel across Algorithm-G CCT table:
      rows {2,3,4,5,8} x max_blocks {1,2,3,7,16,1024} x pos {0,3,15,2200}
      x at {nullptr, dynamic} x idx_block {1,4} x patterns {mixed, zero,
      negative-ReLU, NaN/Inf/extreme} with score_stride > max_blocks,
      bit-exact 0-ULP equality, -INFINITY sentinels, active-CTA 2 barriers vs
      early-exit CTA 0 barriers.
  R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS :
      10 single-fault mutants killed by their exact expected rule IDs.
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SAW4 = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x17c_qsa_score_2bar"
CACHE.mkdir(parents=True, exist_ok=True)

K_OLD = "q4_qsa_score_r2_musa_kernel"
K_NEW = "q4_qsa_score_r2_64t_2bar_musa_kernel"
K_DISPATCH = "q4_qsa_score_musa"
ENV_FN = "q4_qsa_score_2bar_enabled"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED_CCT_QSA_SCORE_2BAR",
    "R2_SCORE_2BAR_64T_CONTRACT_SMEM_0SHFL_EARLY_EXIT",
    "R3_CPP20_0ULP_EXACT_EQUIVALENCE_AND_EARLY_EXIT_ORACLE",
    "R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS",
)

SHFL_RE = re.compile(r"\b__shfl(?:_(?:down|up|xor))?(?:_sync)?\b")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\b")
ATOMIC_RE = re.compile(r"\batomic[A-Z]\w*\b")
SYNC_RE = re.compile(r"\b__syncthreads\s*\(\s*\)")


# =============================================================================
# 1. Comment / Preprocessor / Function Extraction Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    s = expr.strip()

    def repl_defined(m: re.Match) -> str:
        sym = m.group(1) or m.group(2)
        return "1" if defs.get(sym, 0) != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, defs: Dict[str, int]) -> str:
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, branch_taken, active)

    def active() -> bool:
        return all(f[2] for f in stack) if stack else True

    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", st)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw == "ifdef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) != 0
                    stack.append((active(), cond, active() and cond))
                    continue
                if kw == "ifndef":
                    sym = rest.split()[0] if rest.split() else ""
                    cond = defs.get(sym, 0) == 0
                    stack.append((active(), cond, active() and cond))
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, defs)
                    stack.append((active(), cond, active() and cond))
                    continue
                if kw == "elif" and stack:
                    p_act, taken, _ = stack.pop()
                    cond = (not taken) and _eval_pp_expr(rest, defs)
                    stack.append((p_act, taken or cond, p_act and cond))
                    continue
                if kw == "else" and stack:
                    p_act, taken, _ = stack.pop()
                    cond = not taken
                    stack.append((p_act, True, p_act and cond))
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    continue
        if active():
            out.append(line)
    return "".join(out)


def extract_function(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_up_to_open_brace, body_between_braces, full_text)."""
    m = re.search(r"\b" + re.escape(name) + r"\s*\(", src)
    if not m:
        return None
    # matching close paren of parameter list
    i = m.end() - 1
    depth = 0
    while i < len(src):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return None
    p_end = i
    # optional qualifiers (noexcept/const/__launch_bounds__) until '{' or ';'
    j = p_end + 1
    while j < len(src) and src[j] not in "{;":
        j += 1
    if j >= len(src) or src[j] != "{":
        return None
    b0 = j
    depth = 0
    k = b0
    while k < len(src):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    if depth != 0:
        return None
    pre = src[: m.start()]
    last_sep = max(pre.rfind(";"), pre.rfind("}"))
    start = last_sep + 1
    full = src[start : k + 1]
    hdr = src[start:b0]
    body = src[b0 + 1 : k]
    return hdr, body, full


def replace_function(src: str, name: str, new_full: str) -> Optional[str]:
    got = extract_function(src, name)
    if got is None:
        return None
    _, _, full = got
    return src.replace(full, new_full, 1)


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


# =============================================================================
# 2. R1: Env Fail-Closed Compile + Subprocess CCT
# =============================================================================

R1_COORDS: Sequence[Tuple[str, Optional[str], str]] = (
    ("unset", None, "true"),
    ("empty", "", "true"),
    ("one", "1", "true"),
    ("zero", "0", "false"),
    ("two", "2", "abort"),
    ("neg1", "-1", "abort"),
    ("true_word", "true", "abort"),
    ("leading_zero", "01", "abort"),
    ("trailing_space", "1 ", "abort"),
    ("alpha", "abc", "abort"),
)


def audit_r1_env_cct(musa_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(musa_src, ENV_FN)
    if fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{ENV_FN}() missing in saw4.hip MUSA view"))
        return errs

    hdr, body, full = fn
    # Extract a standalone definition (strip template/static if any, keep signature+body)
    def_text = full
    harness = f'''#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using namespace std;
{def_text}
int main() {{
    std::printf("%d\\n", q4_qsa_score_2bar_enabled() ? 1 : 0);
    return 0;
}}
'''
    exe = CACHE / "x17c_env_cct"
    cpp = CACHE / "x17c_env_cct.cpp"
    cpp.write_text(harness, encoding="utf-8")
    cp = subprocess.run(
        ["g++", "-std=c++20", "-O0", "-o", str(exe), str(cpp)],
        capture_output=True, text=True,
    )
    if cp.returncode != 0:
        errs.append(("R1_ENV_COMPILE_FAIL", cp.stderr.strip()[:500]))
        return errs

    for cname, val, expected in R1_COORDS:
        env = dict(os.environ)
        env.pop("HERD_MUSA_QSA_SCORE_2BAR", None)
        if val is not None:
            env["HERD_MUSA_QSA_SCORE_2BAR"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
        if expected == "abort":
            if r.returncode != -signal.SIGABRT:
                errs.append((
                    "R1_INVALID_NOT_ABORTED",
                    f"coord {cname} ({val!r}): expected SIGABRT, got rc={r.returncode}",
                ))
            if not r.stderr.strip():
                errs.append((
                    "R1_INVALID_NO_STDERR",
                    f"coord {cname} ({val!r}): expected non-empty stderr on abort",
                ))
        else:
            want = "1" if expected == "true" else "0"
            got = r.stdout.strip()
            if r.returncode != 0 or got != want:
                code = "R1_DEFAULT_MISMATCH" if cname in ("unset", "empty") else "R1_VALUE_MISMATCH"
                errs.append((
                    code,
                    f"coord {cname} ({val!r}): expected {want}, got rc={r.returncode} out={got!r}",
                ))
    return errs


# =============================================================================
# 3. R2: Static Contract, Exact SMEM Measurement & Dispatch Wiring
# =============================================================================

def measure_smem_bytes(body: str, tag: str) -> int:
    decls = re.findall(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\b[^;]+;", body)
    if not decls:
        return 0
    clean_decls = [re.sub(r"\b__shared__\b", "", d).strip() for d in decls]
    cpp = f"""#include <cstdint>
#include <cstdio>
struct S {{
{chr(10).join(clean_decls)}
}};
int main() {{ std::printf("%zu\\n", sizeof(S)); return 0; }}
"""
    src_p = CACHE / f"x17c_smem_{tag}.cpp"
    exe = CACHE / f"x17c_smem_{tag}"
    src_p.write_text(cpp, encoding="utf-8")
    cp = subprocess.run(
        ["g++", "-std=c++20", "-O0", "-o", str(exe), str(src_p)],
        capture_output=True, text=True,
    )
    if cp.returncode != 0:
        raise AssertionError(f"smem probe compile failed ({tag}): {cp.stderr.strip()[:300]}")
    out = subprocess.check_output([str(exe)], text=True).strip()
    return int(out)


def audit_r2_contract(musa_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # Existing 256T kernel must stay intact for X1/X2/X8-A compatibility
    old = extract_function(musa_src, K_OLD)
    if old is None:
        errs.append(("R2_OLD_KERNEL_MISSING", f"{K_OLD} missing"))
    else:
        ohdr, obody, _ = old
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", ohdr):
            errs.append(("R2_OLD_KERNEL_BROKEN", f"{K_OLD} lost __launch_bounds__(256, 4)"))
        if "s_red[2][8][32]" not in obody.replace(" ", ""):
            errs.append(("R2_OLD_KERNEL_BROKEN", f"{K_OLD} lost s_red[2][8][32]"))

    new_fn = extract_function(musa_src, K_NEW)
    if new_fn is None:
        errs.append(("R2_NEW_KERNEL_MISSING", f"{K_NEW} missing in saw4.hip MUSA view"))
    else:
        hdr, body, _ = new_fn
        if not re.search(r"__launch_bounds__\s*\(\s*64\s*,\s*4\s*\)", hdr):
            errs.append(("R2_LAUNCH_BOUNDS_WRONG", f"{K_NEW} must declare __launch_bounds__(64, 4)"))
        if SHFL_RE.search(body):
            errs.append(("R2_SHFL_FORBIDDEN", f"{K_NEW} uses forbidden __shfl*"))
        if BALLOT_RE.search(body):
            errs.append(("R2_BALLOT_FORBIDDEN", f"{K_NEW} uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(body):
            errs.append(("R2_ATOMIC_FORBIDDEN", f"{K_NEW} uses forbidden atomic*()"))

        # SMEM budget <= 2,048 B (g++ sizeof exact)
        try:
            smem_b = measure_smem_bytes(body, tag="new")
            if smem_b <= 0:
                errs.append(("R2_SMEM_MISSING", f"{K_NEW} missing __shared__ s_red declaration"))
            elif smem_b > 2048:
                errs.append(("R2_SMEM_EXCEEDED", f"{K_NEW} raw SMEM {smem_b} B > 2048 B"))
        except AssertionError as exc:
            errs.append(("R2_SMEM_PROBE_FAIL", str(exc)))

        # Barrier budget <= 2; no serial 4-head barrier loop
        syncs = list(SYNC_RE.finditer(body))
        if len(syncs) > 2:
            errs.append(("R2_TOO_MANY_BARRIERS", f"{K_NEW} has {len(syncs)} __syncthreads() (max 2)"))
        if re.search(r"for\s*\([^)]*\bh\s*=\s*0\b[^)]*\bh\s*<\s*4\b", body):
            errs.append(("R2_SERIAL_HLOOP", f"{K_NEW} still has serial 4-head barrier loop"))

        # CTA-level Graph-safe early exit before any barrier
        first_sync = syncs[0].start() if syncs else len(body)
        m_exit = re.search(r"if\s*\(\s*b_cta0\s*>=\s*nv_max\s*\)\s*\{", body)
        if not m_exit:
            errs.append(("R2_EARLY_EXIT_MISSING", f"{K_NEW} missing `if (b_cta0 >= nv_max)` early exit"))
        else:
            ob = m_exit.end() - 1
            cb = find_matching_brace(body, ob)
            if cb < 0:
                errs.append(("R2_EARLY_EXIT_MISSING", f"{K_NEW} early exit braces unbalanced"))
            else:
                if m_exit.start() >= first_sync:
                    errs.append(("R2_EARLY_EXIT_MISSING", f"{K_NEW} early exit must precede all barriers"))
                eblk = body[ob : cb + 1]
                if "return" not in eblk:
                    errs.append(("R2_EARLY_EXIT_MISSING", f"{K_NEW} early exit branch missing return"))
                if "-INFINITY" not in eblk:
                    errs.append(("R2_EARLY_EXIT_NOT_NEG_INF", f"{K_NEW} early exit must write -INFINITY"))
                if "has_t1" not in eblk:
                    errs.append(("R2_EARLY_EXIT_MISSING", f"{K_NEW} early exit must guard t1 write with has_t1"))

    # Dispatch in q4_qsa_score_musa
    disp = extract_function(musa_src, K_DISPATCH)
    if disp is None:
        errs.append(("R2_DISPATCH_MISSING", f"{K_DISPATCH} missing"))
    else:
        _, dbody, _ = disp
        if K_NEW not in dbody:
            errs.append(("R2_DISPATCH_NEW_MISSING", f"{K_DISPATCH} does not launch {K_NEW}"))
        if K_OLD not in dbody:
            errs.append(("R2_DISPATCH_OLD_MISSING", f"{K_DISPATCH} lost fallback launch of {K_OLD}"))
        if not re.search(r"\bq4_qsa_score_2bar_enabled\s*\(\s*\)", dbody):
            errs.append(("R2_DISPATCH_GATE_MISSING", f"{K_DISPATCH} missing q4_qsa_score_2bar_enabled() gate"))
        if not re.search(r"\(\s*max_blocks\s*\+\s*1[uU]?\s*\)\s*(?:/\s*2|>>\s*1)", dbody):
            errs.append(("R2_DISPATCH_GX_WRONG", f"{K_DISPATCH} must use gx=(max_blocks + 1)/2 for 64T kernel"))
        if not re.search(r"dim3\s*\(\s*64[uU]?\s*\)", dbody):
            errs.append(("R2_DISPATCH_DIM_WRONG", f"{K_DISPATCH} must launch 64T kernel with dim3(64)"))
    return errs


# =============================================================================
# 4. R3: C++20 Cooperative-Fiber 0-ULP Oracle (Real Extracted Kernel Code)
# =============================================================================

CPP_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <ucontext.h>
#include <vector>

struct alignas(16) float4 { float x, y, z, w; };

namespace herd { namespace musa_reduce {
inline float reduce32_sum_aligned_f4(const float* p32) {
    const float4* vp = reinterpret_cast<const float4*>(p32);
    const float4 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    const float4 b0 = vp[4], b1 = vp[5], b2 = vp[6], b3 = vp[7];
    const float u0 = (a0.x + b0.x) + (a2.x + b2.x);
    const float u1 = (a0.y + b0.y) + (a2.y + b2.y);
    const float u2 = (a0.z + b0.z) + (a2.z + b2.z);
    const float u3 = (a0.w + b0.w) + (a2.w + b2.w);
    const float u4 = (a1.x + b1.x) + (a3.x + b3.x);
    const float u5 = (a1.y + b1.y) + (a3.y + b3.y);
    const float u6 = (a1.z + b1.z) + (a3.z + b3.z);
    const float u7 = (a1.w + b1.w) + (a3.w + b3.w);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}
}}

struct SimIdx { int x = 0, y = 0, z = 0; };
static SimIdx threadIdx, blockIdx, blockDim;
static int g_cur_tid = -1;
static ucontext_t g_sched_ctx;

typedef void (*KernelFn)(const float*, const float*, float*, int, int, int, long long, int, const long long*);
static KernelFn g_fn = nullptr;
static const float* g_q = nullptr;
static const float* g_pool = nullptr;
static float* g_score = nullptr;
static int g_stride = 0, g_max_blocks = 0, g_idx_block = 0, g_rows = 0;
static long long g_pos = 0;
static const long long* g_at = nullptr;

struct Fiber {
    ucontext_t ctx;
    std::vector<char> stack;
    bool started = false;
    bool finished = false;
    bool at_barrier = false;
    int bars = 0;
};
static const int MAX_FIBERS = 256;
static const size_t STACK_SZ = 32768;
static Fiber g_fibers[MAX_FIBERS];
static int g_nthreads = 0;

static void fiber_entry(int tid) {
    g_cur_tid = tid;
    threadIdx.x = tid; threadIdx.y = 0; threadIdx.z = 0;
    g_fn(g_q, g_pool, g_score, g_stride, g_max_blocks, g_idx_block, g_pos, g_rows, g_at);
    g_fibers[tid].finished = true;
    swapcontext(&g_fibers[tid].ctx, &g_sched_ctx);
}

static inline void sim_sync() {
    const int tid = g_cur_tid;
    g_fibers[tid].bars++;
    g_fibers[tid].at_barrier = true;
    swapcontext(&g_fibers[tid].ctx, &g_sched_ctx);
}

static int run_cta(KernelFn fn, int nthreads, int bx, int by,
                   const float* q, const float* pool, float* score,
                   int stride, int max_blocks, int idx_block, long long pos, int rows,
                   const long long* at) {
    g_fn = fn; g_nthreads = nthreads;
    blockIdx.x = bx; blockIdx.y = by; blockIdx.z = 0;
    blockDim.x = nthreads; blockDim.y = 1; blockDim.z = 1;
    g_q = q; g_pool = pool; g_score = score; g_stride = stride;
    g_max_blocks = max_blocks; g_idx_block = idx_block; g_pos = pos;
    g_rows = rows; g_at = at;
    for (int i = 0; i < nthreads; ++i) {
        Fiber& f = g_fibers[i];
        f.finished = false; f.at_barrier = false; f.bars = 0;
        if (f.stack.size() < STACK_SZ) f.stack.resize(STACK_SZ);
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data();
        f.ctx.uc_stack.ss_size = f.stack.size();
        f.ctx.uc_link = &g_sched_ctx;
        makecontext(&f.ctx, reinterpret_cast<void (*)()>(fiber_entry), 1, i);
    }
    std::vector<int> run;
    for (int i = 0; i < nthreads; ++i) run.push_back(i);
    int iters = 0;
    while (!run.empty()) {
        for (int tid : run) {
            g_cur_tid = tid;
            threadIdx.x = tid; threadIdx.y = 0; threadIdx.z = 0;
            swapcontext(&g_sched_ctx, &g_fibers[tid].ctx);
        }
        int finished = 0;
        std::vector<int> waiting;
        for (int i = 0; i < nthreads; ++i) {
            if (g_fibers[i].finished) ++finished;
            else if (g_fibers[i].at_barrier) waiting.push_back(i);
            else return -1;
        }
        if (finished == nthreads) break;
        if (static_cast<int>(waiting.size()) != nthreads - finished) return -2;
        run.clear();
        for (int tid : waiting) {
            g_fibers[tid].at_barrier = false;
            run.push_back(tid);
        }
        if (++iters > 100000) return -3;
    }
    int bars = g_fibers[0].bars;
    for (int i = 1; i < nthreads; ++i) {
        if (g_fibers[i].bars != bars) return -4;
    }
    return bars;
}

static float pat_val(int idx, int seed, int pattern) {
    if (pattern == 0) {
        uint32_t h = static_cast<uint32_t>(idx) * 2654435761u ^ static_cast<uint32_t>(seed) * 40503u;
        return static_cast<float>(static_cast<int>(h & 0xffffu) - 32768) / 16384.0f;
    }
    if (pattern == 1) return 0.0f;
    if (pattern == 2) return -0.75f;  // negative dots -> ReLU clamps to +0.0f
    // pattern 3: NaN / Inf / subnormal / extreme mix
    switch (idx % 23) {
        case 0: return std::numeric_limits<float>::quiet_NaN();
        case 1: return std::numeric_limits<float>::infinity();
        case 2: return -std::numeric_limits<float>::infinity();
        case 3: return 1e30f;
        case 4: return -0.0f;
        case 5: return 1e-40f;
        case 6: return -1e-40f;
        case 7: return 0.0f;
        default: return static_cast<float>((idx % 13) - 6) * 0.25f;
    }
}

static inline bool is_canary(uint32_t u) { return u == 0x7fc0a5a5u; }

struct Case {
    int id;
    int rows;
    int max_blocks;
    int pos;
    int idx_block;
    int at_en;
    long long at_val;
    int pattern;
    int stride_extra;
};

int main() {
    static const Case cases[] = {
        // id, rows, max_blocks, pos, idx_block, at_en, at_val, pattern, stride_extra
        { 0, 2,    1,    0, 4, 0,   0, 0, 0},  // minimal boundary
        { 1, 2,    2,    3, 4, 0,   0, 0, 3},  // early-exit + stride > max_blocks
        { 2, 3,    3,   15, 4, 0,   0, 0, 0},  // odd rows (has_t1 false), nv=4>max_blocks
        { 3, 4,    7,   15, 4, 0,   0, 0, 3},  // max_blocks=7 (64T gx=4, odd), nv=4
        { 4, 5,   16, 2200, 4, 0,   0, 0, 0},  // odd rows, p_base=2200 -> nv=550 > max_blocks
        { 5, 8,   16,   15, 4, 0,   0, 1, 0},  // rows=8, all-zero pattern
        { 6, 8, 1024, 2200, 4, 0,   0, 0, 3},  // b2_2200 scale (nv≈550, 462 early-exit CTAs)
        { 7, 2,   16,    0, 4, 0,   0, 0, 0},  // nv_max=0: ALL CTAs early exit (0 barriers)
        { 8, 4,    2,    3, 1, 0,   0, 2, 0},  // idx_block=1, negative ReLU clamp
        { 9, 2,   16,   15, 4, 1,   3, 0, 3},  // at overrides pos (at=3 -> nv=1)
        {10, 4,   16, 2200, 4, 1,   7, 0, 0},  // at overrides large pos (at=7 -> nv=2)
        {11, 8, 1024,  100, 4, 1,2200, 0, 3},  // at overrides small pos with large 2200
        {12, 5,    1,   15, 4, 0,   0, 3, 0},  // NaN/extreme pattern, max_blocks=1
        {13, 8,   16, 2200, 4, 0,   0, 3, 3},  // NaN/extreme + all valid + stride extra
        {14, 2,    3,   15, 4, 0,   0, 3, 0},  // NaN/extreme + early-exit tail CTA
        {15, 8, 1024,    0, 4, 0,   0, 2, 3},  // rows=8, nv0=0..nv7=2 boundary crossings
    };
    const size_t canary_bytes = 0x7fc0a5a5u;
    int failures = 0;

    for (const Case& c : cases) {
        int stride = c.max_blocks + c.stride_extra;
        int p_base = c.at_en ? static_cast<int>(c.at_val) : c.pos;
        // Compute max needed nv to size idx_pool safely (we fill max_blocks blocks).
        size_t q_n = static_cast<size_t>(c.rows) * 512u + 16u;
        size_t p_n = static_cast<size_t>(c.max_blocks) * 128u + 16u;
        std::vector<float> q_buf(q_n), p_buf(p_n);
        float* q = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(q_buf.data()) + 15u) & ~uintptr_t(15u));
        float* pool = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(p_buf.data()) + 15u) & ~uintptr_t(15u));
        for (int i = 0; i < c.rows * 512; ++i) {
            if (c.pattern == 2) q[i] = 0.5f;
            else q[i] = pat_val(i, c.id * 7 + 1, c.pattern);
        }
        for (int i = 0; i < c.max_blocks * 128; ++i) {
            if (c.pattern == 2) pool[i] = -0.5f;
            else pool[i] = pat_val(i, c.id * 13 + 5, c.pattern);
        }
        size_t score_n = static_cast<size_t>(c.rows) * static_cast<size_t>(stride) + 16u;
        std::vector<uint32_t> score_old(score_n), score_new(score_n);
        for (size_t i = 0; i < score_n; ++i) { score_old[i] = 0x7fc0a5a5u; score_new[i] = 0x7fc0a5a5u; }
        long long at_storage[1] = {c.at_val};
        const long long* at_ptr = c.at_en ? at_storage : nullptr;

        auto nv_of = [&](int t) -> int {
            return (p_base + t + 1) / c.idx_block;
        };
        std::vector<std::vector<int>> ran_blocks((c.rows + 1) / 2);

        for (int by = 0; by * 2 < c.rows; ++by) {
            int t0 = by * 2;
            int t1 = t0 + 1;
            bool has_t1 = (t1 < c.rows);
            int nv0 = nv_of(t0);
            int nv1 = has_t1 ? nv_of(t1) : 0;
            int nv_max = (nv1 > nv0) ? nv1 : nv0;
            std::vector<int> bs;
            auto add_b = [&](int b) {
                if (b < 0 || b >= c.max_blocks) return;
                if (std::find(bs.begin(), bs.end(), b) == bs.end()) bs.push_back(b);
            };
            add_b(0); add_b(1); add_b(2); add_b(3); add_b(7);
            add_b(c.max_blocks - 1);
            add_b(nv0 - 1); add_b(nv0);
            add_b(nv1 - 1); add_b(nv1);
            add_b(nv_max - 1); add_b(nv_max);
            int early_bx = (nv_max + 1) / 2;
            add_b(early_bx * 2);
            add_b(early_bx * 2 + 1);
            if (c.max_blocks > 16) { add_b(c.max_blocks / 2); add_b(c.max_blocks - 2); }

            std::vector<int> old_bxs, new_bxs;
            auto add_old = [&](int obx) {
                if (obx < 0 || obx > (c.max_blocks - 1) / 8) return;
                if (std::find(old_bxs.begin(), old_bxs.end(), obx) == old_bxs.end()) old_bxs.push_back(obx);
            };
            auto add_new = [&](int nbx) {
                if (nbx < 0 || nbx > (c.max_blocks - 1) / 2) return;
                if (std::find(new_bxs.begin(), new_bxs.end(), nbx) == new_bxs.end()) new_bxs.push_back(nbx);
            };
            // Fixed-point closure: run every old/new CTA whose block range overlaps selected blocks,
            // and include every block those CTAs write, so full-buffer comparison is symmetric.
            bool changed = true;
            for (int b : bs) { add_old(b / 8); add_new(b / 2); }
            while (changed) {
                changed = false;
                for (int obx : old_bxs) {
                    for (int k = 0; k < 8; ++k) {
                        int b = obx * 8 + k;
                        if (b < c.max_blocks) {
                            if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); changed = true; }
                            add_new(b / 2);
                        }
                    }
                }
                for (int nbx : new_bxs) {
                    for (int k = 0; k < 2; ++k) {
                        int b = nbx * 2 + k;
                        if (b < c.max_blocks) {
                            if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); changed = true; }
                            add_old(b / 8);
                        }
                    }
                }
            }
            for (int obx : old_bxs) {
                int bars = run_cta(q4_qsa_score_r2_musa_kernel, 256, obx, by,
                                   q, pool, reinterpret_cast<float*>(score_old.data()),
                                   stride, c.max_blocks, c.idx_block, c.pos, c.rows, at_ptr);
                if (bars < 0) {
                    std::printf("CASE %d ERR old_cta_b%d_by%d scheduler=%d\n", c.id, obx, by, bars);
                    ++failures;
                }
            }
            for (int nbx : new_bxs) {
                int bars = run_cta(q4_qsa_score_r2_64t_2bar_musa_kernel, 64, nbx, by,
                                   q, pool, reinterpret_cast<float*>(score_new.data()),
                                   stride, c.max_blocks, c.idx_block, c.pos, c.rows, at_ptr);
                bool expect_early = (2 * nbx >= nv_max);
                if (expect_early) {
                    if (bars != 0) {
                        std::printf("CASE %d ERR early_cta_b%d_by%d bars=%d (expected 0)\n", c.id, nbx, by, bars);
                        ++failures;
                    }
                } else {
                    if (bars != 2) {
                        std::printf("CASE %d ERR active_cta_b%d_by%d bars=%d (expected 2)\n", c.id, nbx, by, bars);
                        ++failures;
                    }
                }
            }
            for (int b : bs) {
                auto& rb = ran_blocks[by];
                if (std::find(rb.begin(), rb.end(), b) == rb.end()) rb.push_back(b);
            }
        }

        // Full buffer bit-exact comparison (only selected blocks differ from canary in both).
        for (int t = 0; t < c.rows; ++t) {
            for (int b = 0; b < c.max_blocks; ++b) {
                size_t idx = static_cast<size_t>(t) * static_cast<size_t>(stride) + static_cast<size_t>(b);
                if (score_old[idx] != score_new[idx]) {
                    std::printf("CASE %d ERR mismatch t=%d b=%d old=0x%08x new=0x%08x\n",
                                c.id, t, b, score_old[idx], score_new[idx]);
                    ++failures;
                    break;
                }
                const auto& rb = ran_blocks[t / 2];
                if (std::find(rb.begin(), rb.end(), b) == rb.end()) continue;
                int nv_t = nv_of(t);
                if (b >= nv_t) {
                    // Both kernels must write -INFINITY for invalid in-bounds blocks.
                    const uint32_t neg_inf = 0xff800000u;
                    if (score_old[idx] != neg_inf) {
                        std::printf("CASE %d ERR old_not_neginf t=%d b=%d val=0x%08x nv=%d\n",
                                    c.id, t, b, score_old[idx], nv_t);
                        ++failures;
                        break;
                    }
                } else if (is_canary(score_old[idx])) {
                    std::printf("CASE %d ERR canary_unwritten t=%d b=%d\n", c.id, t, b);
                    ++failures;
                    break;
                }
            }
        }
        // Check that no out-of-bounds block was written (canary remains at b==max_blocks if stride extra).
        if (c.stride_extra > 0) {
            for (int t = 0; t < c.rows; ++t) {
                size_t idx = static_cast<size_t>(t) * static_cast<size_t>(stride) + static_cast<size_t>(c.max_blocks);
                if (score_old[idx] != 0x7fc0a5a5u || score_new[idx] != 0x7fc0a5a5u) {
                    std::printf("CASE %d ERR stride_overwrite t=%d\n", c.id, t);
                    ++failures;
                }
            }
        }
    }
    std::printf("TOTAL_FAILURES %d\n", failures);
    return failures == 0 ? 0 : 1;
}
'''


def transform_kernel_for_host(full_text: str) -> str:
    """Turn extracted __global__ kernel source into a normal C++20 function."""
    txt = re.sub(r"\b__global__\s+", "", full_text)
    txt = re.sub(r"\b__launch_bounds__\s*\([^)]*\)\s*", "", txt)
    txt = re.sub(r"\b__shared__\b", "static", txt)
    txt = re.sub(r"\b__syncthreads\s*\(\s*\)", "sim_sync()", txt)
    txt = re.sub(r"\b__device__\s+", "", txt)
    txt = re.sub(r"\b__forceinline__\s+", "", txt)
    txt = re.sub(r"\s+__restrict__\b", "", txt)
    return txt


def run_r3_oracle(musa_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    old_fn = extract_function(musa_src, K_OLD)
    new_fn = extract_function(musa_src, K_NEW)
    if old_fn is None:
        return [("R3_OLD_KERNEL_MISSING", f"{K_OLD} missing")]
    if new_fn is None:
        return [("R3_NEW_KERNEL_MISSING", f"{K_NEW} missing")]

    old_host = transform_kernel_for_host(old_fn[2])
    new_host = transform_kernel_for_host(new_fn[2])
    support, main_tail = CPP_PRELUDE.split("int main() {", 1)
    cpp = support + "\n" + old_host + "\n" + new_host + "\nint main() {" + main_tail
    src_p = CACHE / "x17c_oracle.cpp"
    exe = CACHE / "x17c_oracle"
    src_p.write_text(cpp, encoding="utf-8")
    cp = subprocess.run(
        ["g++", "-std=c++20", "-O0", "-w", "-o", str(exe), str(src_p)],
        capture_output=True, text=True,
    )
    if cp.returncode != 0:
        return [("R3_HARNESS_COMPILE_FAIL", cp.stderr.strip()[:600])]
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if run.returncode != 0:
        lines = [ln for ln in run.stdout.splitlines() if "ERR" in ln or "TOTAL" in ln]
        msg = "\n".join(lines[:8]) if lines else run.stderr.strip()[:600]
        errs.append(("R3_ORACLE_FAILED", msg))
    return errs


# =============================================================================
# 5. R4: 10 Single-Fault Mutants
# =============================================================================

def _mut_func(musa_src: str, fname: str, body_fn) -> Optional[str]:
    fn = extract_function(musa_src, fname)
    if fn is None:
        return None
    hdr, body, full = fn
    nb = body_fn(body)
    if nb == body:
        return None
    return musa_src.replace(full, hdr + "{" + nb + "}", 1)


def run_10_mutants(musa_src: str) -> List[str]:
    fails: List[str] = []

    def check(name: str, mutated: Optional[str], errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        if mutated is None:
            fails.append(f"MUTANT {name}: MUTATION_FAILED_TO_APPLY")
            return
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    # M01: env default true -> false
    m1 = _mut_func(musa_src, ENV_FN, lambda b: b.replace("return true;", "return false;", 1))
    check("M01_ENV_DEFAULT_FALSE", m1, audit_r1_env_cct(m1 or ""), "R1_DEFAULT_MISMATCH")

    # M02: invalid env accepted instead of abort
    m2 = _mut_func(musa_src, ENV_FN, lambda b: re.sub(r"(?:std::)?abort\s*\(\s*\)\s*;", "return true;", b, count=1))
    check("M02_INVALID_NOT_ABORTED", m2, audit_r1_env_cct(m2 or ""), "R1_INVALID_NOT_ABORTED")

    # M03: inject third __syncthreads()
    m3 = _mut_func(musa_src, K_NEW, lambda b: b + "\n    __syncthreads();\n")
    check("M03_THIRD_BARRIER", m3, audit_r2_contract(m3 or ""), "R2_TOO_MANY_BARRIERS")

    # M04: inject __shfl_xor_sync
    m4 = _mut_func(
        musa_src, K_NEW,
        lambda b: "    float _m = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_m;\n" + b,
    )
    check("M04_INJECT_SHFL", m4, audit_r2_contract(m4 or ""), "R2_SHFL_FORBIDDEN")

    # M05: SMEM bloat s_red[2][2][4][32] -> [2][2][8][32] (4 KiB > 2 KiB)
    def _bloat(b: str) -> str:
        return re.sub(
            r"s_red\s*\[\s*2\s*\]\s*\[\s*2\s*\]\s*\[\s*4\s*\]\s*\[\s*32\s*\]",
            "s_red[2][2][8][32]", b, count=1,
        )

    m5 = _mut_func(musa_src, K_NEW, _bloat)
    check("M05_SMEM_BLOAT", m5, audit_r2_contract(m5 or ""), "R2_SMEM_EXCEEDED")

    # M06: drop early-exit block entirely
    def _drop_early(b: str) -> str:
        m = re.search(r"if\s*\(\s*b_cta0\s*>=\s*nv_max\s*\)\s*\{", b)
        if not m:
            return b
        ob = m.end() - 1
        cb = find_matching_brace(b, ob)
        if cb < 0:
            return b
        return b[: m.start()] + "/* dropped early exit */" + b[cb + 1 :]

    m6 = _mut_func(musa_src, K_NEW, _drop_early)
    check("M06_DROP_EARLY_EXIT", m6, audit_r2_contract(m6 or ""), "R2_EARLY_EXIT_MISSING")

    # M07: early exit writes 0.0f instead of -INFINITY
    def _early_zero(b: str) -> str:
        m = re.search(r"if\s*\(\s*b_cta0\s*>=\s*nv_max\s*\)\s*\{", b)
        if not m:
            return b
        ob = m.end() - 1
        cb = find_matching_brace(b, ob)
        if cb < 0:
            return b
        blk = b[ob : cb + 1].replace("-INFINITY", "0.0f")
        return b[:ob] + blk + b[cb + 1 :]

    m7 = _mut_func(musa_src, K_NEW, _early_zero)
    check("M07_EARLY_EXIT_NOT_NEG_INF", m7, audit_r2_contract(m7 or ""), "R2_EARLY_EXIT_NOT_NEG_INF")

    # M08: dispatch gx uses (max_blocks + 7) / 8 instead of (max_blocks + 1) / 2
    def _gx_wrong(b: str) -> str:
        return re.sub(
            r"\(\s*max_blocks\s*\+\s*1[uU]?\s*\)\s*(?:/\s*2|>>\s*1)",
            "(max_blocks + 7) / 8", b, count=1,
        )

    m8 = _mut_func(musa_src, K_DISPATCH, _gx_wrong)
    check("M08_DISPATCH_GX_WRONG", m8, audit_r2_contract(m8 or ""), "R2_DISPATCH_GX_WRONG")

    # M09: dispatch uses dim3(256) for 64T kernel
    def _dim256(b: str) -> str:
        return re.sub(r"dim3\s*\(\s*64[uU]?\s*\)", "dim3(256)", b, count=1)

    m9 = _mut_func(musa_src, K_DISPATCH, _dim256)
    check("M09_DISPATCH_DIM256", m9, audit_r2_contract(m9 or ""), "R2_DISPATCH_DIM_WRONG")

    # M10: drop env gate in dispatch
    m10 = _mut_func(
        musa_src, K_DISPATCH,
        lambda b: re.sub(r"\bq4_qsa_score_2bar_enabled\s*\(\s*\)", "true", b, count=1),
    )
    check("M10_DROP_ENV_GATE", m10, audit_r2_contract(m10 or ""), "R2_DISPATCH_GATE_MISSING")

    return fails


def _load_musa_view() -> str:
    raw = SAW4.read_text(encoding="utf-8")
    clean = strip_comments(raw)
    return preprocess_view(clean, {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210})


class TestWaveX17CQsaScore2Bar(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.musa = _load_musa_view()

    def test_r1_env_failclosed_cct(self) -> None:
        errs = audit_r1_env_cct(self.musa)
        self.assertEqual(errs, [], f"R1 failed: {errs}")

    def test_r2_64t_2bar_contract(self) -> None:
        errs = audit_r2_contract(self.musa)
        self.assertEqual(errs, [], f"R2 failed: {errs}")

    def test_r3_cpp20_0ulp_oracle(self) -> None:
        self.assertEqual(audit_r1_env_cct(self.musa), [], "R1 must be green before R3")
        self.assertEqual(audit_r2_contract(self.musa), [], "R2 must be green before R3")
        errs = run_r3_oracle(self.musa)
        self.assertEqual(errs, [], f"R3 failed: {errs}")

    def test_r4_10_single_fault_mutants(self) -> None:
        live = audit_r1_env_cct(self.musa) + audit_r2_contract(self.musa)
        self.assertEqual(live, [], f"R4 blocked by live RED in R1/R2: {live}")
        fails = run_10_mutants(self.musa)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
