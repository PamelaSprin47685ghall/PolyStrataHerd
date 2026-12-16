#!/usr/bin/env python3
"""Wave X17-B Independent Adversarial TDD RED Test Suite.

Ordered Requirement List (N = 4):
  R1_ENV_FAILCLOSED_CCT_GDN_AND_WO_SLC
  R2_GDN_PROJ_SLC_DIRECT_0BARRIER_AND_0ULP_ORACLE
  R3_GDN_WO_PERHEAD128_SLC_DIRECT_0BARRIER_AND_0ULP_ORACLE
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted C++20 harnesses + independent C++20
uint32 __dp4a / fmaf 0-ULP oracles + subprocess CCT for both env vars +
12 surgical single-fault mutants). Never touches remote GPU or source files.
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"


# =============================================================================
# Source parsing & compilation helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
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
        out.append(c)
        i += 1
    return "".join(out)


def mask_source(src: str) -> str:
    """Replace comments and string/char literal contents with spaces preserving length/newlines."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
            continue
        if c in ("",):
            pass
        if c in ('"', "'"):
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\":
                    out[i] = " "
                    if i + 1 < n:
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == q:
                    out[i] = " "
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, oc: str = "{", cc: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        if src[i] == oc:
            depth += 1
        elif src[i] == cc:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_body_spans(src: str, name: str) -> List[Tuple[int, int]]:
    """Return list of (brace_open, brace_close) spans for function definitions `name(...) ... { ... }`."""
    masked = mask_source(src)
    spans: List[Tuple[int, int]] = []
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(masked):
        paren = masked.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(masked, paren, "(", ")")
        if pclose < 0:
            continue
        j = pclose + 1
        # Allow trailing qualifiers (const / noexcept / override / final / noexcept(...))
        while j < len(masked) and masked[j].isspace():
            j += 1
        matched_qual = True
        while matched_qual and j < len(masked):
            matched_qual = False
            qm = re.match(r"(?:const|noexcept|override|final|volatile)\b", masked[j:])
            if qm:
                j += qm.end()
                while j < len(masked) and masked[j].isspace():
                    j += 1
                if j < len(masked) and masked[j] == "(":
                    c2 = find_matching(masked, j, "(", ")")
                    if c2 > 0:
                        j = c2 + 1
                        while j < len(masked) and masked[j].isspace():
                            j += 1
                matched_qual = True
        if j < len(masked) and masked[j] == "{":
            bend = find_matching(masked, j, "{", "}")
            if bend > 0:
                spans.append((j, bend))
    return spans


def extract_decl_clean(src: str, name: str) -> Optional[str]:
    """Extract full declaration text (clean comments stripped) for the first definition of `name`."""
    clean = strip_comments(src)
    spans = find_body_spans(clean, name)
    if not spans:
        return None
    bo, bc = spans[0]
    # Locate last `name(` before body open, then walk back to start of declaration line(s).
    matches = list(re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean[:bo]))
    if not matches:
        return None
    name_start = matches[-1].start()
    line_start = clean.rfind("\n", 0, name_start) + 1
    start = line_start
    # Walk up across qualifier/template lines.
    while start > 0:
        prev_end = start - 1
        prev_start = clean.rfind("\n", 0, prev_end) + 1
        prev_line = clean[prev_start:prev_end].strip()
        if (
            prev_line.startswith("template")
            or prev_line.startswith("__global__")
            or prev_line.startswith("__device__")
            or prev_line.startswith("inline")
            or prev_line.startswith("static")
            or prev_line.startswith("__forceinline__")
            or prev_line.startswith("__launch_bounds__")
        ):
            start = prev_start
            continue
        break
    return clean[start : bc + 1]


def extract_shared_decls(fn_text: str) -> List[str]:
    """Extract all `__shared__ ... ;` declarations inside a kernel text (brace/paren aware)."""
    decls: List[str] = []
    i = 0
    n = len(fn_text)
    while True:
        p = fn_text.find("__shared__", i)
        if p < 0:
            break
        # Include immediately preceding alignas(...) if present.
        start = p
        pre = fn_text[max(0, p - 64) : p]
        am = re.search(r"alignas\s*\([^)]*\)\s*$", pre)
        if am:
            start = max(0, p - 64) + am.start()
        depth_brace = 0
        depth_paren = 0
        j = p + len("__shared__")
        while j < n:
            ch = fn_text[j]
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                if depth_brace == 0:
                    break
                depth_brace -= 1
            elif ch == "(":
                depth_paren += 1
            elif ch == ")":
                if depth_paren > 0:
                    depth_paren -= 1
            elif ch == ";" and depth_brace == 0 and depth_paren == 0:
                decl = fn_text[start : j + 1]
                decl = decl.replace("__shared__", "").replace("__device__", "")
                decls.append(decl.strip())
                i = j + 1
                break
            j += 1
        else:
            break
    return decls


def measure_smem_gdn_slc(slc_fn: str) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    decls = extract_shared_decls(slc_fn)
    if not decls:
        return None, "no __shared__ declarations extracted"
    joined = "\n".join(decls)
    joined = re.sub(r"\bkStride\b", "((R == 4) ? 128 : 64)", joined)
    joined = re.sub(r"\bkPasses\b", "((R == 4) ? 4 : 8)", joined)
    joined = re.sub(r"\bk_p\b", "((R == 4) ? 4 : 2)", joined)
    joined = re.sub(r"\bkBaLanes\b", "((R == 4) ? 32 : 16)", joined)
    code = f"""#include <cstdint>
#include <cstdio>
template <int R> struct Holder {{
{joined}
}};
int main() {{
    std::printf("%zu %zu\\n", sizeof(Holder<4>), sizeof(Holder<8>));
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "smem.cpp"
        exe = pathlib.Path(td) / "smem"
        cpp.write_text(code)
        p = subprocess.run(["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if p.returncode != 0:
            return None, p.stderr
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            return None, r.stderr
        parts = r.stdout.split()
        return (int(parts[0]), int(parts[1])), None


def measure_smem_wo_slc(slc_fn: str) -> Tuple[Optional[Tuple[int, int, int]], Optional[str]]:
    decls = extract_shared_decls(slc_fn)
    if not decls:
        return None, "no __shared__ declarations extracted"
    joined = "\n".join(decls)
    joined = re.sub(r"\bkStride\b", "((R == 2) ? 256 : ((R == 4) ? 128 : 64))", joined)
    joined = re.sub(r"\bk_p\b", "((R == 2) ? 8 : ((R == 4) ? 4 : 2))", joined)
    code = f"""#include <cstdint>
#include <cstdio>
template <int R> struct Holder {{
{joined}
}};
int main() {{
    std::printf("%zu %zu %zu\\n", sizeof(Holder<2>), sizeof(Holder<4>), sizeof(Holder<8>));
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "smem.cpp"
        exe = pathlib.Path(td) / "smem"
        cpp.write_text(code)
        p = subprocess.run(["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if p.returncode != 0:
            return None, p.stderr
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            return None, r.stderr
        parts = r.stdout.split()
        return (int(parts[0]), int(parts[1]), int(parts[2])), None


def has_syncthreads_in_k_loop(fn_text: str) -> bool:
    masked = mask_source(fn_text)
    for m in re.finditer(r"\bfor\s*\(", masked):
        paren = masked.find("(", m.start())
        pclose = find_matching(masked, paren, "(", ")")
        if pclose < 0:
            continue
        hdr = masked[paren + 1 : pclose]
        j = pclose + 1
        while j < len(masked) and masked[j].isspace():
            j += 1
        if j < len(masked) and masked[j] == "{":
            bend = find_matching(masked, j, "{", "}")
            if bend < 0:
                continue
            body = masked[j : bend + 1]
            if re.search(r"\b(kt|p|pass|kp|tile)\b", hdr) and re.search(r"\b__syncthreads\b", body):
                return True
    return False


# =============================================================================
# R1: Env fail-closed CCT
# =============================================================================

def run_env_cct(fn_src: Optional[str], fn_name: str, env_key: str) -> List[Tuple[str, str]]:
    if fn_src is None:
        return [("R1_ENV_FN_MISSING", f"{fn_name} missing")]
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "cct.cpp"
        exe = pathlib.Path(td) / "cct"
        cpp.write_text(
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
            + fn_src
            + f"\nint main() {{\n    bool r = {fn_name}();\n"
              '    std::printf("%s\\n", r ? "TRUE" : "FALSE");\n'
              "    return r ? 0 : 1;\n}\n"
        )
        p = subprocess.run(["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)], capture_output=True, text=True)
        if p.returncode != 0:
            return [("R1_ENV_COMPILE_FAILED", f"{fn_name} failed to compile: {p.stderr[:400]}")]
        errs: List[Tuple[str, str]] = []
        coords: List[Tuple[str, Optional[str], Optional[bool]]] = [
            ("unset", None, False),
            ("empty", "", False),
            ("one", "1", True),
            ("zero", "0", False),
            ("invalid_2", "2", None),
            ("invalid_-1", "-1", None),
            ("invalid_true", "true", None),
            ("invalid_01", "01", None),
            ("invalid_1space", "1 ", None),
            ("invalid_abc", "abc", None),
        ]
        for label, val, want in coords:
            env = os.environ.copy()
            env.pop(env_key, None)
            if val is not None:
                env[env_key] = val
            proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
            if want is None:
                aborted = proc.returncode == -signal.SIGABRT or proc.returncode == 134 or proc.returncode == -6
                if not aborted:
                    errs.append((
                        "R1_ENV_INVALID_NOT_ABORTED",
                        f"{env_key}={val!r}: expected SIGABRT, got rc={proc.returncode} out={proc.stdout.strip()!r}",
                    ))
                elif not proc.stderr.strip():
                    errs.append((
                        "R1_ENV_INVALID_NO_STDERR",
                        f"{env_key}={val!r}: aborted without diagnostic stderr",
                    ))
            elif want:
                if proc.returncode != 0 or proc.stdout.strip() != "TRUE":
                    errs.append((
                        "R1_ENV_DEFAULT_MISMATCH",
                        f"{env_key}={val!r}: expected TRUE(rc=0), got rc={proc.returncode} out={proc.stdout.strip()!r}",
                    ))
            else:
                if proc.returncode != 1 or proc.stdout.strip() != "FALSE":
                    errs.append((
                        "R1_ENV_DEFAULT_MISMATCH",
                        f"{env_key}={val!r}: expected FALSE(rc=1), got rc={proc.returncode} out={proc.stdout.strip()!r}",
                    ))
        return errs


# =============================================================================
# Independent C++20 0-ULP numerical oracles
# =============================================================================

GDN_ORACLE_CPP = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline uint32_t dp4a_u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    }
    return s;
}
struct U4 { uint32_t x, y, z, w; };
static inline uint32_t next_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

template <int R>
static void run_orig(const std::vector<std::vector<uint32_t>>& memx, int rows,
                     const std::vector<U4>& w16, int k4,
                     uint32_t* acc_out) {
    constexpr int kStride = (R == 4) ? 128 : 64;
    constexpr int kPasses = (R == 4) ? 4 : 8;
    constexpr int k_p = 16 / kPasses;
    uint32_t sx[512];
    uint32_t acc[R] = {};
    auto dp_word = [&](uint32_t ww, int ko) {
        uint32_t lo = ww & 0x0F0F0F0Fu;
        uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        for (int r = 0; r < R; ++r) {
            acc[r] = dp4a_u(lo, sx[r * kStride + ko], acc[r]);
            acc[r] = dp4a_u(hi, sx[r * kStride + ko + 4], acc[r]);
        }
    };
    for (int p = 0; p < kPasses; ++p) {
        for (int r = 0; r < R; ++r) {
            for (int wi = 0; wi < kStride; ++wi) {
                sx[r * kStride + wi] = (r < rows) ? memx[r][p * kStride + wi] : 0x80808080u;
            }
        }
        for (int kt = 0; kt < k_p; ++kt) {
            const U4& wc = w16[p * k_p + kt];
            int ko = kt * 32 + k4;
            dp_word(wc.x, ko + 0);
            dp_word(wc.y, ko + 8);
            dp_word(wc.z, ko + 16);
            dp_word(wc.w, ko + 24);
        }
    }
    for (int r = 0; r < R; ++r) acc_out[r] = acc[r];
}

template <int R>
static void run_slc(const std::vector<std::vector<uint32_t>>& memx, int rows,
                    const std::vector<U4>& w16, int k4,
                    uint32_t* acc_out, bool use_guard) {
    uint32_t acc[R] = {};
    auto rd = [&](int r, int idx) -> uint32_t {
        if (use_guard) return (r < rows) ? memx[r][idx] : 0x80808080u;
        return memx[r][idx];
    };
    auto dp_word = [&](uint32_t ww, int ko) {
        uint32_t lo = ww & 0x0F0F0F0Fu;
        uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        for (int r = 0; r < R; ++r) {
            acc[r] = dp4a_u(lo, rd(r, ko), acc[r]);
            acc[r] = dp4a_u(hi, rd(r, ko + 4), acc[r]);
        }
    };
    for (int kt = 0; kt < 16; ++kt) {
        const U4& wc = w16[kt];
        int ko = kt * 32 + k4;
        dp_word(wc.x, ko + 0);
        dp_word(wc.y, ko + 8);
        dp_word(wc.z, ko + 16);
        dp_word(wc.w, ko + 24);
    }
    for (int r = 0; r < R; ++r) acc_out[r] = acc[r];
}

template <int R>
static void run_orig_ba(const std::vector<std::vector<uint32_t>>& memx, int rows,
                        const std::vector<U4>& ba_seq, int sub_k, int k4,
                        uint32_t* ba_out) {
    constexpr int kStride = (R == 4) ? 128 : 64;
    constexpr int kPasses = (R == 4) ? 4 : 8;
    uint32_t sx[512];
    uint32_t ba[R] = {};
    auto dp_ba_word = [&](uint32_t ww, int ko) {
        for (int r = 0; r < R; ++r) ba[r] = dp4a_u(ww, sx[r * kStride + ko], ba[r]);
    };
    for (int p = 0; p < kPasses; ++p) {
        for (int r = 0; r < R; ++r) {
            for (int wi = 0; wi < kStride; ++wi) {
                sx[r * kStride + wi] = (r < rows) ? memx[r][p * kStride + wi] : 0x80808080u;
            }
        }
        const U4& bw = ba_seq[p];
        int ko = sub_k * 16 + k4;
        dp_ba_word(bw.x, ko + 0);
        dp_ba_word(bw.y, ko + 4);
        dp_ba_word(bw.z, ko + 8);
        dp_ba_word(bw.w, ko + 12);
    }
    for (int r = 0; r < R; ++r) ba_out[r] = ba[r];
}

template <int R>
static void run_slc_ba(const std::vector<std::vector<uint32_t>>& memx, int rows,
                       const std::vector<U4>& ba_seq, int sub_k, int k4,
                       uint32_t* ba_out, bool use_guard) {
    constexpr int kPasses = (R == 4) ? 4 : 8;
    constexpr int kBaP = 32 / kPasses;
    uint32_t ba[R] = {};
    auto rd = [&](int r, int idx) -> uint32_t {
        if (use_guard) return (r < rows) ? memx[r][idx] : 0x80808080u;
        return memx[r][idx];
    };
    auto dp_ba_word = [&](uint32_t ww, int idx) {
        for (int r = 0; r < R; ++r) ba[r] = dp4a_u(ww, rd(r, idx), ba[r]);
    };
    for (int p = 0; p < kPasses; ++p) {
        const U4& bw = ba_seq[p];
        int ko = p * kBaP * 16 + sub_k * 16 + k4;
        dp_ba_word(bw.x, ko + 0);
        dp_ba_word(bw.y, ko + 4);
        dp_ba_word(bw.z, ko + 8);
        dp_ba_word(bw.w, ko + 12);
    }
    for (int r = 0; r < R; ++r) ba_out[r] = ba[r];
}

template <int R>
static bool test_r(int rows, int& checked, int& guard_kills) {
    std::vector<std::vector<uint32_t>> memx(8, std::vector<uint32_t>(512));
    uint32_t seed = 1234567u + (uint32_t)R * 97u + (uint32_t)rows * 13u;
    for (int r = 0; r < 8; ++r) {
        for (int i = 0; i < 512; ++i) memx[r][i] = next_u32(seed);
    }
    for (int k4 = 0; k4 < 4; ++k4) {
        std::vector<U4> w16(16);
        for (int i = 0; i < 16; ++i) w16[i] = {next_u32(seed), next_u32(seed), next_u32(seed), next_u32(seed)};
        uint32_t a_orig[8] = {}, a_slc[8] = {}, a_noguard[8] = {};
        run_orig<R>(memx, rows, w16, k4, a_orig);
        run_slc<R>(memx, rows, w16, k4, a_slc, true);
        run_slc<R>(memx, rows, w16, k4, a_noguard, false);
        for (int r = 0; r < R; ++r) {
            if (a_orig[r] != a_slc[r]) return false;
            if (r >= rows && a_orig[r] != a_noguard[r]) ++guard_kills;
        }
        ++checked;
        // ba lanes
        constexpr int kPasses = (R == 4) ? 4 : 8;
        constexpr int kBaP = 32 / kPasses;
        for (int sub_k = 0; sub_k < kBaP; ++sub_k) {
            std::vector<U4> ba_seq(kPasses);
            for (int p = 0; p < kPasses; ++p) {
                ba_seq[p] = {next_u32(seed), next_u32(seed), next_u32(seed), next_u32(seed)};
            }
            uint32_t b_orig[8] = {}, b_slc[8] = {}, b_noguard[8] = {};
            run_orig_ba<R>(memx, rows, ba_seq, sub_k, k4, b_orig);
            run_slc_ba<R>(memx, rows, ba_seq, sub_k, k4, b_slc, true);
            run_slc_ba<R>(memx, rows, ba_seq, sub_k, k4, b_noguard, false);
            for (int r = 0; r < R; ++r) {
                if (b_orig[r] != b_slc[r]) return false;
                if (r >= rows && b_orig[r] != b_noguard[r]) ++guard_kills;
            }
            ++checked;
        }
    }
    return true;
}

int main() {
    int checked = 0, guard_kills = 0;
    const int rows_list[] = {2, 3, 4, 5, 7, 8};
    for (int rows : rows_list) {
        if (rows <= 4) {
            if (!test_r<4>(rows, checked, guard_kills)) {
                std::printf("FAIL R=4 rows=%d\n", rows);
                return 1;
            }
        }
        if (!test_r<8>(rows, checked, guard_kills)) {
            std::printf("FAIL R=8 rows=%d\n", rows);
            return 1;
        }
    }
    if (checked < 100) {
        std::printf("FAIL too few checked=%d\n", checked);
        return 2;
    }
    if (guard_kills == 0) {
        std::printf("FAIL guard sensitivity not exercised\n");
        return 3;
    }
    std::printf("GDN_ORACLE_OK checked=%d guard_kills=%d\n", checked, guard_kills);
    return 0;
}
'''

WO_ORACLE_CPP = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline uint32_t dp4a_u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    }
    return s;
}
struct U4 { uint32_t x, y, z, w; };
static inline uint32_t next_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
static inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

template <int R>
static void run_orig(const std::vector<std::vector<uint32_t>>& memx, int rows, int n_in,
                     const std::vector<U4>& w_seq, int tid,
                     const std::vector<std::vector<float>>& h_scale,
                     const std::vector<std::vector<int32_t>>& h_bias,
                     float& out_facc0, float& out_facc1, bool use_guard) {
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5;
    const int k_sub = tid >> 5;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;
    const int k4 = tid & 3;
    const int ku32 = n_in >> 2;
    const int n_passes = ku32 / kStride;
    const int k128_c = n_in >> 7;

    uint32_t sx[512];
    float s_hsc[16];
    int32_t s_hbi[16];
    auto load_chunk = [&](int p) {
        for (int r = 0; r < R; ++r) {
            for (int wi = 0; wi < kStride; ++wi) {
                const int idx = p * kStride + wi;
                if (r < rows) sx[r * kStride + wi] = memx[r][idx];
                else if (use_guard) sx[r * kStride + wi] = 0x80808080u;
                else sx[r * kStride + wi] = memx[r][idx];
            }
        }
        for (int l = 0; l < 16; ++l) {
            const int ri = l / k_p;
            const int kt_i = l & (k_p - 1);
            if (ri < rows) {
                s_hsc[l] = h_scale[ri][p * k_p + kt_i];
                s_hbi[l] = h_bias[ri][p * k_p + kt_i];
            } else {
                s_hsc[l] = 0.0f;
                s_hbi[l] = 0;
            }
        }
    };
    float facc0 = 0.0f, facc1 = 0.0f;
    const int xp0_off = r_base * kStride + kt * 32 + k4;
    const int s_i0 = r_base * k_p + kt;
    load_chunk(0);
    for (int p = 0; p < n_passes; ++p) {
        const U4& wv = w_seq[p];
        uint32_t dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = dp4a_u(lo, 0x01010101u, wsu_g);
            wsu_g = dp4a_u(hi, 0x01010101u, wsu_g);
            dot0 = dp4a_u(lo, sx[xp0_off + off], dot0);
            dot0 = dp4a_u(hi, sx[xp0_off + off + 4], dot0);
            dot1 = dp4a_u(lo, sx[xp0_off + kStride + off], dot1);
            dot1 = dp4a_u(hi, sx[xp0_off + kStride + off + 4], dot1);
        };
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        const uint32_t wsu7 = wsu_g << 7;
        const bool is_k4_0 = (k4 == 0);
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
        facc0 = std::fmaf(float(c0), s_hsc[s_i0], facc0);
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? s_hbi[s_i0 + k_p] : 0);
        facc1 = std::fmaf(float(c1), s_hsc[s_i0 + k_p], facc1);
        if (p + 1 < n_passes) load_chunk(p + 1);
    }
    out_facc0 = facc0;
    out_facc1 = facc1;
    (void)k128_c;
}

template <int R>
static void run_slc(const std::vector<std::vector<uint32_t>>& memx, int rows, int n_in,
                    const std::vector<U4>& w_seq, int tid,
                    const std::vector<std::vector<float>>& h_scale,
                    const std::vector<std::vector<int32_t>>& h_bias,
                    float& out_facc0, float& out_facc1, bool use_guard) {
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5;
    const int k_sub = tid >> 5;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;
    const int k4 = tid & 3;
    const int ku32 = n_in >> 2;
    const int n_passes = ku32 / kStride;

    auto rd_x = [&](int r, int idx) -> uint32_t {
        if (use_guard) return (r < rows) ? memx[r][idx] : 0x80808080u;
        return memx[r][idx];
    };
    auto rd_sc = [&](int r, int gidx) -> float {
        if (use_guard) return (r < rows) ? h_scale[r][gidx] : 0.0f;
        return h_scale[r][gidx];
    };
    auto rd_bi = [&](int r, int gidx) -> int32_t {
        if (use_guard) return (r < rows) ? h_bias[r][gidx] : 0;
        return h_bias[r][gidx];
    };

    float facc0 = 0.0f, facc1 = 0.0f;
    const int s_i0 = r_base * k_p + kt;
    for (int p = 0; p < n_passes; ++p) {
        const U4& wv = w_seq[p];
        uint32_t dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        const int base_off = p * kStride + kt * 32 + k4;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = dp4a_u(lo, 0x01010101u, wsu_g);
            wsu_g = dp4a_u(hi, 0x01010101u, wsu_g);
            dot0 = dp4a_u(lo, rd_x(r_base, base_off + off), dot0);
            dot0 = dp4a_u(hi, rd_x(r_base, base_off + off + 4), dot0);
            dot1 = dp4a_u(lo, rd_x(r_base + 1, base_off + off), dot1);
            dot1 = dp4a_u(hi, rd_x(r_base + 1, base_off + off + 4), dot1);
        };
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        const uint32_t wsu7 = wsu_g << 7;
        const bool is_k4_0 = (k4 == 0);
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? rd_bi(r_base, p * k_p + kt) : 0);
        facc0 = std::fmaf(float(c0), rd_sc(r_base, p * k_p + kt), facc0);
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? rd_bi(r_base + 1, p * k_p + kt) : 0);
        facc1 = std::fmaf(float(c1), rd_sc(r_base + 1, p * k_p + kt), facc1);
    }
    out_facc0 = facc0;
    out_facc1 = facc1;
    (void)s_i0;
}

template <int R>
static bool check_case(int rows, int n_in, int& checked, int& guard_kills) {
    const int k128 = n_in >> 7;
    std::vector<std::vector<uint32_t>> memx(8, std::vector<uint32_t>(n_in >> 2));
    std::vector<std::vector<float>> h_scale(8, std::vector<float>(k128));
    std::vector<std::vector<int32_t>> h_bias(8, std::vector<int32_t>(k128));
    uint32_t seed = 0x9e3779b9u ^ ((uint32_t)R << 16) ^ ((uint32_t)rows << 8) ^ (uint32_t)n_in;
    for (int r = 0; r < 8; ++r) {
        for (auto& v : memx[r]) v = next_u32(seed);
        for (int i = 0; i < k128; ++i) {
            h_scale[r][i] = float(int32_t(next_u32(seed) % 2001) - 1000) * 0.001f;
            h_bias[r][i] = int32_t(next_u32(seed) % 401) - 200;
        }
    }
    const int ku32 = n_in >> 2;
    const int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    const int n_passes = ku32 / kStride;
    for (int tid = 0; tid < 256; ++tid) {
        std::vector<U4> w_seq(n_passes);
        for (int p = 0; p < n_passes; ++p) {
            w_seq[p] = {next_u32(seed), next_u32(seed), next_u32(seed), next_u32(seed)};
        }
        float o0 = 0.0f, o1 = 0.0f, s0 = 0.0f, s1 = 0.0f, ng0 = 0.0f, ng1 = 0.0f;
        run_orig<R>(memx, rows, n_in, w_seq, tid, h_scale, h_bias, o0, o1, true);
        run_slc<R>(memx, rows, n_in, w_seq, tid, h_scale, h_bias, s0, s1, true);
        run_slc<R>(memx, rows, n_in, w_seq, tid, h_scale, h_bias, ng0, ng1, false);
        if (fbits(o0) != fbits(s0) || fbits(o1) != fbits(s1)) {
            std::printf("MISMATCH R=%d rows=%d n_in=%d tid=%d orig=(%08x,%08x) slc=(%08x,%08x)\n",
                        R, rows, n_in, tid, fbits(o0), fbits(o1), fbits(s0), fbits(s1));
            return false;
        }
        if (fbits(o0) != fbits(ng0) || fbits(o1) != fbits(ng1)) ++guard_kills;
        ++checked;
    }
    return true;
}

int main() {
    int checked = 0, guard_kills = 0;
    const int rows_list[] = {1, 2, 3, 4, 5, 7, 8};
    for (int n_in : {2048, 4096}) {
        for (int rows : rows_list) {
            if (!check_case<2>(rows, n_in, checked, guard_kills)) return 1;
            if (rows <= 4) {
                if (!check_case<4>(rows, n_in, checked, guard_kills)) return 1;
            }
            if (!check_case<8>(rows, n_in, checked, guard_kills)) return 1;
        }
    }
    if (checked < 1000) {
        std::printf("FAIL too few checked=%d\n", checked);
        return 2;
    }
    if (guard_kills == 0) {
        std::printf("FAIL guard sensitivity not exercised\n");
        return 3;
    }
    std::printf("WO_ORACLE_OK checked=%d guard_kills=%d\n", checked, guard_kills);
    return 0;
}
'''


def run_cpp_oracle(code: str, expect_prefix: str) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "oracle.cpp"
        exe = pathlib.Path(td) / "oracle"
        cpp.write_text(code)
        p = subprocess.run(
            ["g++", "-std=c++20", "-O1", "-ffp-contract=off", "-fno-fast-math", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return False, f"compile failed: {p.stderr[:600]}"
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.returncode != 0 or not r.stdout.strip().startswith(expect_prefix):
            return False, f"rc={r.returncode} out={r.stdout.strip()!r} err={r.stderr.strip()[:400]!r}"
        return True, r.stdout.strip()


# =============================================================================
# Static auditors
# =============================================================================

def audit_r2_gdn_slc(gdn_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    orig = extract_decl_clean(gdn_src, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel")
    if orig is None:
        errs.append(("R2_GDN_ORIG_KERNEL_MISSING", "original seqs4_rN_kernel missing"))
    slc = extract_decl_clean(gdn_src, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel")
    if slc is None:
        errs.append(("R2_GDN_SLC_KERNEL_MISSING", "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel missing"))
        return errs
    header = slc.split("{", 1)[0]
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        errs.append(("R2_GDN_SLC_LAUNCH_BOUNDS_MISSING", "SLC GDN kernel must declare __launch_bounds__(256, 4)"))
    if not (re.search(r"\bR\s*==\s*4\b", slc) and re.search(r"\bR\s*==\s*8\b", slc)):
        errs.append(("R2_GDN_SLC_TEMPLATE_R_MISSING", "SLC GDN kernel must support R in {4, 8}"))
    if "load_chunk" in slc:
        errs.append(("R2_GDN_SLC_LOAD_CHUNK_PRESENT", "SLC GDN kernel must not use load_chunk"))
    if has_syncthreads_in_k_loop(slc):
        errs.append(("R2_GDN_SLC_LOOP_BARRIER", "SLC GDN kernel must have 0 __syncthreads() inside K loop"))
    if "__shfl" in slc:
        errs.append(("R2_GDN_SLC_SHFL", "SLC GDN kernel must be 0-__shfl"))
    sm, sm_err = measure_smem_gdn_slc(slc)
    if sm is None:
        errs.append(("R2_GDN_SLC_SMEM_HARNESS_FAIL", f"SMEM sizeof harness failed: {sm_err}"))
    else:
        for r_val, sz in ((4, sm[0]), (8, sm[1])):
            if sz > 2048:
                errs.append(("R2_GDN_SLC_SMEM_EXCEEDS", f"SLC GDN R={r_val} raw SMEM {sz} B > 2048 B"))
    dispatch = extract_decl_clean(gdn_src, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4")
    if (
        dispatch is None
        or "imma_musa_gdn_slc_direct_enabled" not in dispatch
        or "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel" not in dispatch
    ):
        errs.append(("R2_GDN_SLC_DISPATCH_MISSING",
                     "imma_mixed2_u4u8_prequant_gdn_conv_seqs4 must gate SLC launch on imma_musa_gdn_slc_direct_enabled()"))
    if not re.search(r"<\s*rows\b", slc) or "0x80808080" not in slc.lower():
        errs.append(("R2_GDN_SLC_OOB_GUARD_MISSING",
                     "SLC GDN kernel must preserve `ri < rows` 0x80808080u OOB row guard"))
    return errs


def audit_r3_wo_slc(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    orig = extract_decl_clean(u4_src, "imma_u4_c64_perhead128_256cta_rN_kernel")
    if orig is None:
        errs.append(("R3_WO_ORIG_KERNEL_MISSING", "original perhead128_256cta_rN_kernel missing"))
    slc = extract_decl_clean(u4_src, "imma_u4_c64_perhead128_256cta_slc_rN_kernel")
    if slc is None:
        errs.append(("R3_WO_SLC_KERNEL_MISSING", "imma_u4_c64_perhead128_256cta_slc_rN_kernel missing"))
        return errs
    header = slc.split("{", 1)[0]
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        errs.append(("R3_WO_SLC_LAUNCH_BOUNDS_MISSING", "SLC WO kernel must declare __launch_bounds__(256, 4)"))
    if not all(re.search(rf"\bR\s*==\s*{r}\b", slc) for r in (2, 4, 8)):
        errs.append(("R3_WO_SLC_TEMPLATE_R_MISSING", "SLC WO kernel must support R in {2, 4, 8}"))
    if "load_chunk" in slc:
        errs.append(("R3_WO_SLC_LOAD_CHUNK_PRESENT", "SLC WO kernel must not use load_chunk"))
    if re.search(r"\bs_hsc\b", slc) or re.search(r"\bs_hbi\b", slc):
        errs.append(("R3_WO_SLC_SMEM_ARRAY_PRESENT", "SLC WO kernel must not declare/use s_hsc/s_hbi SMEM arrays"))
    if has_syncthreads_in_k_loop(slc):
        errs.append(("R3_WO_SLC_LOOP_BARRIER", "SLC WO kernel must have 0 __syncthreads() inside K loop"))
    if "__shfl" in slc:
        errs.append(("R3_WO_SLC_SHFL", "SLC WO kernel must be 0-__shfl"))
    sm, sm_err = measure_smem_wo_slc(slc)
    if sm is None:
        errs.append(("R3_WO_SMEM_HARNESS_FAIL", f"SMEM sizeof harness failed: {sm_err}"))
    else:
        for r_val, sz in ((2, sm[0]), (4, sm[1]), (8, sm[2])):
            if sz > 2064:
                errs.append(("R3_WO_SMEM_EXCEEDS", f"SLC WO R={r_val} raw SMEM {sz} B > 2064 B"))
    dispatch = extract_decl_clean(u4_src, "imma_u4_dense_decode_perhead128")
    if (
        dispatch is None
        or "imma_musa_wo_slc_direct_enabled" not in dispatch
        or "imma_u4_c64_perhead128_256cta_slc_rN_kernel" not in dispatch
    ):
        errs.append(("R3_WO_SLC_DISPATCH_MISSING",
                     "imma_u4_dense_decode_perhead128 must gate SLC launch on imma_musa_wo_slc_direct_enabled()"))
    if not re.search(r"<\s*(?:cur_)?rows\b", slc) or "0x80808080" not in slc.lower():
        errs.append(("R3_WO_SLC_OOB_GUARD_MISSING",
                     "SLC WO kernel must preserve `r_base + 1 < cur_rows/rows` 0x80808080u OOB guard"))
    return errs


# =============================================================================
# Mutant helpers (operate on raw source via comment/string-masked body spans)
# =============================================================================

def raw_body_slice(src: str, name: str) -> Optional[Tuple[int, int]]:
    spans = find_body_spans(src, name)
    if not spans:
        return None
    return spans[0]


def inject_after_body_brace(src: str, name: str, injection: str) -> Optional[str]:
    sp = raw_body_slice(src, name)
    if sp is None:
        return None
    bo, _ = sp
    return src[: bo + 1] + "\n    " + injection + "\n" + src[bo + 1 :]


def inject_k_loop_barrier(src: str, name: str) -> Optional[str]:
    sp = raw_body_slice(src, name)
    if sp is None:
        return None
    bo, bc = sp
    body = src[bo : bc + 1]
    m = re.search(r"for\s*\([^)]*\b(?:kt|p|pass|kp|tile)\b[^)]*\)\s*\{", body)
    if not m:
        return None
    ins = src[: bo + m.end()] + " __syncthreads(); " + src[bo + m.end() :]
    return ins


def replace_in_body(src: str, name: str, old: str, new: str, count: int = 0) -> Optional[str]:
    sp = raw_body_slice(src, name)
    if sp is None:
        return None
    bo, bc = sp
    body = src[bo : bc + 1]
    if old not in body:
        return None
    if count <= 0:
        new_body = body.replace(old, new)
    else:
        new_body = body.replace(old, new, count)
    if new_body == body:
        return None
    return src[:bo] + new_body + src[bc + 1 :]


def mutate_env_default_off(src: str, fn_name: str) -> Optional[str]:
    sp = raw_body_slice(src, fn_name)
    if sp is None:
        return None
    bo, bc = sp
    body = src[bo : bc + 1]
    # Flip unset/empty default branch (`return false;` -> `return true;`) so accidental default-ON is killed!
    m = re.search(r"(if\s*\([^)]*\)\s*(?:\{\s*)?)return\s+false\s*;", body)
    if not m:
        m = re.search(r"return\s+false\s*;", body)
        if not m:
            return None
        new_body = body[: m.start()] + "return true;" + body[m.end() :]
    else:
        new_body = body[: m.start()] + m.group(1) + "return true;" + body[m.end() :]
    return src[:bo] + new_body + src[bc + 1 :]


def mutate_env_invalid_no_abort(src: str, fn_name: str) -> Optional[str]:
    sp = raw_body_slice(src, fn_name)
    if sp is None:
        return None
    bo, bc = sp
    body = src[bo : bc + 1]
    m = re.search(r"(?:std::)?abort\s*\(\s*\)\s*;", body)
    if not m:
        return None
    new_body = body[: m.start()] + "return true;" + body[m.end() :]
    return src[:bo] + new_body + src[bc + 1 :]


def mutate_oob_guard(src: str, fn_name: str, pattern: str) -> Optional[str]:
    sp = raw_body_slice(src, fn_name)
    if sp is None:
        return None
    bo, bc = sp
    body = src[bo : bc + 1]
    new_body, n = re.subn(pattern, "< 1000000", body)
    if n == 0:
        return None
    return src[:bo] + new_body + src[bc + 1 :]


# =============================================================================
# Adversarial 12 single-fault mutants (return list of failure strings)
# =============================================================================

def run_12_mutants(gdn_src: str, u4_src: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    gdn_enabled_fn = "imma_musa_gdn_slc_direct_enabled"
    wo_enabled_fn = "imma_musa_wo_slc_direct_enabled"
    gdn_slc_kernel = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel"
    wo_slc_kernel = "imma_u4_c64_perhead128_256cta_slc_rN_kernel"

    # M01: GDN env default switched to false
    m1 = mutate_env_default_off(gdn_src, gdn_enabled_fn)
    if m1 is None or m1 == gdn_src:
        fails.append("M01_MUTATION_FAILED_TO_APPLY")
    else:
        fn = extract_decl_clean(m1, gdn_enabled_fn)
        expect_code("M01_GDN_ENV_DEFAULT_FALSE",
                    run_env_cct(fn, gdn_enabled_fn, "HERD_MUSA_GDN_SLC_DIRECT"),
                    "R1_ENV_DEFAULT_MISMATCH")

    # M02: GDN env invalid accepted (abort -> return true)
    m2 = mutate_env_invalid_no_abort(gdn_src, gdn_enabled_fn)
    if m2 is None or m2 == gdn_src:
        fails.append("M02_MUTATION_FAILED_TO_APPLY")
    else:
        fn = extract_decl_clean(m2, gdn_enabled_fn)
        expect_code("M02_GDN_ENV_INVALID_ACCEPTED",
                    run_env_cct(fn, gdn_enabled_fn, "HERD_MUSA_GDN_SLC_DIRECT"),
                    "R1_ENV_INVALID_NOT_ABORTED")

    # M03: GDN proj SLC K-loop re-adds __syncthreads()
    m3 = inject_k_loop_barrier(gdn_src, gdn_slc_kernel)
    if m3 is None or m3 == gdn_src:
        fails.append("M03_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M03_GDN_SLC_KLOOP_BARRIER", audit_r2_gdn_slc(m3), "R2_GDN_SLC_LOOP_BARRIER")

    # M04: GDN proj SLC injects __shfl
    m4 = inject_after_body_brace(
        gdn_src, gdn_slc_kernel,
        "float _mut_shfl = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_mut_shfl;",
    )
    if m4 is None or m4 == gdn_src:
        fails.append("M04_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M04_GDN_SLC_SHFL", audit_r2_gdn_slc(m4), "R2_GDN_SLC_SHFL")

    # M05: GDN proj SLC dispatch removed
    m5 = replace_in_body(gdn_src, "imma_mixed2_u4u8_prequant_gdn_conv_seqs4",
                         "imma_musa_gdn_slc_direct_enabled()", "false")
    if m5 is None or m5 == gdn_src:
        fails.append("M05_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M05_GDN_SLC_DISPATCH_REMOVED", audit_r2_gdn_slc(m5), "R2_GDN_SLC_DISPATCH_MISSING")

    # M06: GDN proj SLC OOB row guard removed (`< rows` -> `< 1000000`)
    m6 = mutate_oob_guard(gdn_src, gdn_slc_kernel, r"<\s*rows\b")
    if m6 is None or m6 == gdn_src:
        fails.append("M06_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M06_GDN_SLC_NO_OOB_GUARD", audit_r2_gdn_slc(m6), "R2_GDN_SLC_OOB_GUARD_MISSING")

    # M07: WO SLC K-loop re-adds __syncthreads()
    m7 = inject_k_loop_barrier(u4_src, wo_slc_kernel)
    if m7 is None or m7 == u4_src:
        fails.append("M07_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M07_WO_SLC_KLOOP_BARRIER", audit_r3_wo_slc(m7), "R3_WO_SLC_LOOP_BARRIER")

    # M08: WO SLC re-adds s_hsc SMEM array
    m8 = inject_after_body_brace(u4_src, wo_slc_kernel, "__shared__ float s_hsc[16];")
    if m8 is None or m8 == u4_src:
        fails.append("M08_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M08_WO_SLC_SHSC_SMEM", audit_r3_wo_slc(m8), "R3_WO_SLC_SMEM_ARRAY_PRESENT")

    # M09: WO SLC injects __shfl
    m9 = inject_after_body_brace(
        u4_src, wo_slc_kernel,
        "float _mut_shfl = __shfl_xor_sync(0xffffffffu, 1.0f, 1); (void)_mut_shfl;",
    )
    if m9 is None or m9 == u4_src:
        fails.append("M09_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M09_WO_SLC_SHFL", audit_r3_wo_slc(m9), "R3_WO_SLC_SHFL")

    # M10: WO SLC dispatch removed
    m10 = replace_in_body(u4_src, "imma_u4_dense_decode_perhead128",
                          "imma_musa_wo_slc_direct_enabled()", "false")
    if m10 is None or m10 == u4_src:
        fails.append("M10_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M10_WO_SLC_DISPATCH_REMOVED", audit_r3_wo_slc(m10), "R3_WO_SLC_DISPATCH_MISSING")

    # M11: WO SLC OOB row guard removed
    m11 = mutate_oob_guard(u4_src, wo_slc_kernel, r"<\s*(?:cur_)?rows\b")
    if m11 is None or m11 == u4_src:
        fails.append("M11_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M11_WO_SLC_NO_OOB_GUARD", audit_r3_wo_slc(m11), "R3_WO_SLC_OOB_GUARD_MISSING")

    # M12: WO SLC SMEM bloated > 2500 B (adds 1024 B)
    m12 = inject_after_body_brace(u4_src, wo_slc_kernel, "__shared__ uint32_t s_bloat[256];")
    if m12 is None or m12 == u4_src:
        fails.append("M12_MUTATION_FAILED_TO_APPLY")
    else:
        expect_code("M12_WO_SMEM_BLOAT", audit_r3_wo_slc(m12), "R3_WO_SMEM_EXCEEDS")

    return fails


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveX17bGdnSlcDirect(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_src = GDN_HIP.read_text(encoding="utf-8")
        cls.u4_src = U4_HIP.read_text(encoding="utf-8")

    def test_r1_env_failclosed_cct_gdn_and_wo_slc(self) -> None:
        gdn_fn = extract_decl_clean(self.gdn_src, "imma_musa_gdn_slc_direct_enabled")
        wo_fn = extract_decl_clean(self.u4_src, "imma_musa_wo_slc_direct_enabled")
        errs = (
            run_env_cct(gdn_fn, "imma_musa_gdn_slc_direct_enabled", "HERD_MUSA_GDN_SLC_DIRECT")
            + run_env_cct(wo_fn, "imma_musa_wo_slc_direct_enabled", "HERD_MUSA_WO_SLC_DIRECT")
        )
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_gdn_proj_slc_direct_0barrier_and_0ulp_oracle(self) -> None:
        errs = audit_r2_gdn_slc(self.gdn_src)
        if not errs:
            ok, msg = run_cpp_oracle(GDN_ORACLE_CPP, "GDN_ORACLE_OK")
            self.assertTrue(ok, f"R2 C++20 GDN proj 0-ULP oracle failed: {msg}")
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_wo_perhead128_slc_direct_0barrier_and_0ulp_oracle(self) -> None:
        errs = audit_r3_wo_slc(self.u4_src)
        if not errs:
            ok, msg = run_cpp_oracle(WO_ORACLE_CPP, "WO_ORACLE_OK")
            self.assertTrue(ok, f"R3 C++20 WO perhead128 0-ULP oracle failed: {msg}")
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        pre = (
            run_env_cct(extract_decl_clean(self.gdn_src, "imma_musa_gdn_slc_direct_enabled"),
                        "imma_musa_gdn_slc_direct_enabled", "HERD_MUSA_GDN_SLC_DIRECT")
            + run_env_cct(extract_decl_clean(self.u4_src, "imma_musa_wo_slc_direct_enabled"),
                          "imma_musa_wo_slc_direct_enabled", "HERD_MUSA_WO_SLC_DIRECT")
            + audit_r2_gdn_slc(self.gdn_src)
            + audit_r3_wo_slc(self.u4_src)
        )
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_12_mutants(self.gdn_src, self.u4_src)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
