#!/usr/bin/env python3
"""Wave X32-B adversarial QA: 4-Cluster pre-sync overlap Router (`V=50 -> 28`) + default-ON toggle.

Contract:
  - imma_u8_router_shgate_preq_r4_kernel<bool SHGATE_BF16>:
      __launch_bounds__(256, 4), single __shared__ union <= 2048 B, 0 __shfl*,
      0 ballot/all/any, 0 atomics, 0 inline asm, 0 local stack arrays,
      Phase 1 4-pass streaming WITHOUT cross-dp4a double-buffer (`wv_nxt` forbidden,
      pre-loop `uint4 wv = wp[...]` forbidden): loads `const uint4 wv_pref =
      wp[(size_t(p) * 8u + size_t(k_sub)) * 256u]` AFTER `sm.sx` writes and BEFORE
      the first `__syncthreads()` so the global load overlaps the CTA barrier
      (V=28 raw 4-Cluster), with exact 16 `__dp4a(wv_pref.*, xp0[...], acc*)` order
      and loop-tail WAR `if (p + 1 < 4) { __syncthreads(); }`.
  - musa_router_preq_4c_enabled():
      fail-closed HERD_MUSA_ROUTER_PREQ_4C; DEFAULT ON:
      unset / "" / "1" -> true, "0" -> false, anything else -> abort + stderr var name.
  - imma_u8_router_and_shgate: rows in 1..16, n_in==2048, scratch-checked,
      gated branch (rows > 1 && musa_router_preq_4c_enabled()) that runs
      imma_quant_compact_u8 then launches preq kernel grid
      dim3(grid_x, (rows+3)/4) x 256T for <true>/<false>, fills out_cx,
      while preserving all legacy inline_r1/fast_rN/inline_rN paths.

Pure CPU (static audit + raw-SMEM g++ compile + subprocess env CCT +
256-fiber ucontext C++20 UBSan bit-exact oracle + single-fault mutants).
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x32b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_NAME = "imma_u8_router_shgate_preq_r4_kernel"
ENV_FN_NAME = "musa_router_preq_4c_enabled"
HOST_FN_NAME = "imma_u8_router_and_shgate"
ENV_VAR = "HERD_MUSA_ROUTER_PREQ_4C"


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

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


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1:]
        mb = re.match(
            r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?(?:->\s*[^{;]+)?\{",
            tail,
        )
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        return line_start, rb + 1, src[line_start:rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


def extract_template_fn(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(
        r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*"
        r"[^{;]*\b" + re.escape(name) + r"\s*\("
    )
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = match_delim(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = match_delim(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart:bend + 1]
    return None


def extract_shared_decls(func_src: str) -> List[str]:
    decls: List[str] = []
    clean = strip_comments(func_src)
    pos = 0
    while True:
        idx = clean.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        n = len(clean)
        while i < n:
            c = clean[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    ch = clean[i]
                    i += 1
                    if ch == "\\" and i < n:
                        i += 1
                    elif ch == q:
                        break
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i < n:
            decls.append(clean[idx:i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = text[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c in "([{<":
            depth += 1
        elif c in ")]}>":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        i += 1
    parts.append(text[start:].strip())
    return parts


def compile_cached_cpp(code: str, tag: str, flags: List[str],
                       libs: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    libs = libs or []
    h = hashlib.sha256((tag + "\n" + " ".join(flags) + "\n" + " ".join(libs) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code, encoding="utf-8")
        cmd = ["g++", "-std=c++20", *flags, str(cpp), "-o", str(exe), *libs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:3000]}"
    return exe, ""


def measure_raw_smem(fn_src: str, tag: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(fn_src)
    if not decls:
        return None, "no __shared__ declarations found"
    lines: List[str] = []
    for d in decls:
        d2 = re.sub(r"^__shared__\s*", "", d).strip()
        d2 = re.sub(r"\b(?:volatile|__restrict__)\b", "", d2)
        lines.append("    " + d2)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "struct SmemLayout {\n" + "\n".join(lines) + "\n};\n"
        "int main() { std::printf(\"SMEM=%zu\\n\", sizeof(SmemLayout)); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, f"x32b_smem_{tag}", ["-O0"])
    if exe is None:
        return None, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, f"smem probe rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"
    return int(m.group(1)), ""


# ---------------------------------------------------------------------------
# Kernel parameter role mapping
# ---------------------------------------------------------------------------

ROLES = (
    "w64", "w_shgate", "w_scales", "w_sums", "xn_f32", "x_u32",
    "x_scales", "x_sums", "rl_out", "sg_out", "router_scale", "n_expert", "rows",
)


def map_kernel_params(kernel_src: str) -> Optional[Dict[str, str]]:
    m = re.search(rf"\b{re.escape(KERNEL_NAME)}\s*\(", kernel_src)
    if not m:
        return None
    lp = m.end() - 1
    rp = match_delim(kernel_src, lp, "(", ")")
    if rp < 0:
        return None
    raw_params = split_top_level(kernel_src[lp + 1:rp], ",")
    roles: Dict[str, str] = {}
    for p in raw_params:
        p0 = split_top_level(p, "=")[0].strip()
        if not p0:
            continue
        mm = re.search(r"([A-Za-z_]\w*)\s*$", p0)
        if not mm:
            return None
        name = mm.group(1)
        nm = name.lower()
        typ = p0[:mm.start()].lower()
        role: Optional[str] = None
        if "shgate" in nm or "sh_gate" in nm:
            role = "w_shgate"
        elif "w64" in nm or "w_u4" in nm or ("uint4" in typ and "*" in typ):
            role = "w64"
        elif "w_scale" in nm or nm in ("wsc", "wscale", "w_sc"):
            role = "w_scales"
        elif "w_sum" in nm or nm in ("wsu", "wsum"):
            role = "w_sums"
        elif "xn" in nm or "x_f32" in nm or "x_fp32" in nm:
            role = "xn_f32"
        elif "x_u32" in nm or nm in ("xu", "xu32"):
            role = "x_u32"
        elif "x_scale" in nm or nm in ("xsc", "xscale", "x_sc"):
            role = "x_scales"
        elif "x_sum" in nm or nm in ("xsu", "xsum"):
            role = "x_sums"
        elif "rl" in nm or "logit" in nm:
            role = "rl_out"
        elif "sg" in nm or "sh_gate_out" in nm:
            role = "sg_out"
        elif "router_scale" in nm or nm in ("rscale", "scale"):
            role = "router_scale"
        elif "n_expert" in nm or "n_out" in nm or nm in ("nexpert", "nexp"):
            role = "n_expert"
        elif "rows" in nm or nm in ("n_rows", "rem"):
            role = "rows"
        elif "void" in typ and "*" in typ:
            role = "w_shgate"
        if role is None or role in roles:
            return None
        roles[role] = name
    if any(r not in roles for r in ROLES):
        return None
    return roles


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

EXPECTED_DP4A: List[Tuple[str, str, str]] = [
    ("wv_pref.x", "xp0[0]", "acc0"),
    ("wv_pref.y", "xp0[4]", "acc0"),
    ("wv_pref.z", "xp0[8]", "acc0"),
    ("wv_pref.w", "xp0[12]", "acc0"),
    ("wv_pref.x", "xp0[128]", "acc1"),
    ("wv_pref.y", "xp0[132]", "acc1"),
    ("wv_pref.z", "xp0[136]", "acc1"),
    ("wv_pref.w", "xp0[140]", "acc1"),
    ("wv_pref.x", "xp0[256]", "acc2"),
    ("wv_pref.y", "xp0[260]", "acc2"),
    ("wv_pref.z", "xp0[264]", "acc2"),
    ("wv_pref.w", "xp0[268]", "acc2"),
    ("wv_pref.x", "xp0[384]", "acc3"),
    ("wv_pref.y", "xp0[388]", "acc3"),
    ("wv_pref.z", "xp0[392]", "acc3"),
    ("wv_pref.w", "xp0[396]", "acc3"),
]

PREF_LINE_RE = re.compile(
    r"const\s+uint4\s+wv_pref\s*=\s*wp\s*\[\s*\(\s*size_t\s*\(\s*p\s*\)\s*\*\s*8u\s*"
    r"\+\s*size_t\s*\(\s*k_sub\s*\)\s*\)\s*\*\s*256u\s*\]\s*;"
)


def _find_preq_branch(host: str) -> Optional[Tuple[str, str]]:
    for m in re.finditer(r"\bif\s*\(", host):
        lp = m.end() - 1
        rp = match_delim(host, lp, "(", ")")
        if rp < 0:
            continue
        cond = host[lp + 1:rp]
        if "musa_router_preq_4c_enabled" not in cond:
            continue
        j = rp + 1
        while j < len(host) and host[j].isspace():
            j += 1
        if j >= len(host) or host[j] != "{":
            continue
        rb = match_delim(host, j, "{", "}")
        if rb < 0:
            continue
        return cond, host[j:rb + 1]
    m = re.search(r"\b([A-Za-z_]\w*)\s*=\s*musa_router_preq_4c_enabled\s*\(\s*\)", host)
    if m:
        var = re.escape(m.group(1))
        for im in re.finditer(r"\bif\s*\(", host):
            lp = im.end() - 1
            rp = match_delim(host, lp, "(", ")")
            if rp < 0:
                continue
            cond = host[lp + 1:rp]
            if not re.search(rf"\b{var}\b", cond):
                continue
            j = rp + 1
            while j < len(host) and host[j].isspace():
                j += 1
            if j >= len(host) or host[j] != "{":
                continue
            rb = match_delim(host, j, "{", "}")
            if rb < 0:
                continue
            block = host[j:rb + 1]
            if "imma_u8_router_shgate_preq_r4_kernel" in block:
                return cond, block
    return None


def audit_r1(src: str, check_smem_compile: bool = True) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    clean = strip_comments(src)
    k = extract_template_fn(clean, KERNEL_NAME)
    if k is None:
        add("R1_KERNEL_MISSING", f"missing template kernel {KERNEL_NAME}")
    else:
        head = k.split(KERNEL_NAME, 1)[0]
        if not re.search(r"template\s*<\s*bool\s+SHGATE_BF16\s*>", head):
            add("R1_TEMPLATE_SIGNATURE_BAD", "kernel must be template <bool SHGATE_BF16>")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", head):
            add("R1_LAUNCH_BOUNDS_BAD", "kernel must declare __launch_bounds__(256, 4)")
        if re.search(r"\b__shfl", k):
            add("R1_SHFL_FORBIDDEN", "kernel must not use __shfl*")
        if re.search(r"\b__(?:ballot|all|any)_sync\b", k):
            add("R1_BALLOT_FORBIDDEN", "kernel must not use __ballot_sync/__all_sync/__any_sync")
        if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", k):
            add("R1_ATOMIC_FORBIDDEN", "kernel must not use atomics")
        if re.search(r"\basm\b", k):
            add("R1_INLINE_ASM_FORBIDDEN", "kernel must not use inline asm (pure C++ reaches V=28 4-Cluster)")
        decls = extract_shared_decls(k)
        if len(decls) != 1 or "union" not in decls[0]:
            add("R1_UNION_SMEM_BAD", f"kernel must declare one __shared__ union (found {len(decls)} decls)")
        if decls:
            for field in ("sg", "sx", "sr"):
                if not re.search(rf"\b{field}\b", decls[0]):
                    add("R1_UNION_FIELD_MISSING", f"shared union missing member '{field}'")
        if not re.search(r"static_assert\s*\(\s*sizeof\s*\([^)]*\)\s*<=\s*2048\b", k):
            add("R1_SMEM_STATIC_ASSERT_MISSING", "kernel must static_assert sizeof(sm) <= 2048")
        k_no_shared = k.replace(decls[0], "") if decls else k
        if re.search(
            r"\b(?:float|int|uint32_t|unsigned(?:\s+int)?|uint4|float4)\s+[A-Za-z_]\w*\s*\[[^\]]*\]\s*(?:=|;)",
            k_no_shared,
        ):
            add("R1_LOCAL_ARRAY_FORBIDDEN", "kernel must not declare local stack arrays")
        roles = map_kernel_params(k)
        if roles is None:
            add("R1_KERNEL_PARAMS_BAD", "kernel params must map to the 13 contract roles with unique names")
        if "imma_block_sum_f_256_smem" not in k:
            add("R1_SH_GATE_SMEM_REDUCE_MISSING", "Phase 0 must call imma_block_sum_f_256_smem")
        elif extract_function(clean, "imma_block_sum_f_256_smem") is None:
            add("R1_SH_GATE_HELPER_MISSING", "imma_block_sum_f_256_smem definition missing")
        if not re.search(r"if\s*\(\s*blk\s*<\s*(?:rows|rem)\s*\)", k):
            add("R1_SH_GATE_BLK_DIST_MISSING", "Phase 0 must distribute sh_gate with if (blk < rows)")
        if "0x80808080u" not in k:
            add("R1_PADDING_MISSING", "out-of-range rows must be padded with 0x80808080u")
        if "2048u * 16384u" not in k and "33554432u" not in k:
            add("R1_DEQUANT_CONST_BAD", "kernel must use dequant term 2048u * 16384u")
        if len(re.findall(r"__syncthreads\s*\(\s*\)", k)) < 5:
            add("R1_SYNC_COUNT_LOW", "kernel must contain >= 5 __syncthreads() barriers")
        idx_sum = k.find("imma_block_sum_f_256_smem")
        idx_sx = k.find("sm.sx", idx_sum) if idx_sum >= 0 else -1
        if idx_sum >= 0 and idx_sx > idx_sum:
            span = k[idx_sum:idx_sx]
            if "__syncthreads" not in span:
                add("R1_PHASE0_SYNC_MISSING", "missing __syncthreads() before reusing union as sm.sx")

        # ---- Wave X32-B 4-Cluster pre-sync overlap Phase 1 contract ----
        if "wv_nxt" in k:
            add("R1_LEGACY_WV_NXT_FORBIDDEN",
                "cross-dp4a double-buffer wv_nxt must be removed to reach V=28 4-Cluster")
        loop_m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*4\s*;\s*\+\+p\s*\)\s*\{", k)
        if loop_m is None:
            add("R1_LOOP_P_MISSING", "missing for (int p = 0; p < 4; ++p) loop in Phase 1")
        else:
            pre = k[:loop_m.start()]
            if re.search(r"\buint4\s+(?!\*)\w+\s*=\s*wp\s*\[", pre):
                add("R1_PRELOOP_WV_FORBIDDEN",
                    "pre-loop uint4 wv = wp[...] must be removed (load only once per pass pre-sync)")
            lb = loop_m.end() - 1
            rb = match_delim(k, lb, "{", "}")
            p_loop = k[lb:rb + 1] if rb > lb else ""
            decl_m = re.search(r"const\s+uint4\s+wv_pref\s*=\s*([^;]+);", p_loop)
            if decl_m is None:
                add("R1_WV_PREF_MISSING",
                    "kernel must declare `const uint4 wv_pref = wp[...]` inside Phase 1 loop")
            else:
                if not PREF_LINE_RE.search(p_loop):
                    add("R1_PREFETCH_INDEX_BAD",
                        "wv_pref load must index wp[(size_t(p) * 8u + size_t(k_sub)) * 256u]")
                syncs = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)", p_loop)]
                dp_first = p_loop.find("__dp4a")
                first_sync = syncs[0] if syncs else -1
                if first_sync < 0 or decl_m.start() > first_sync:
                    add("R1_PREFETCH_AFTER_SYNC",
                        "wv_pref load must execute BEFORE the first __syncthreads() to overlap barrier latency")
                before_decl = p_loop[:decl_m.start()]
                if not re.search(r"if\s*\(\s*q_row\s*<\s*rows\s*\)", before_decl) or "0x80808080u" not in before_decl:
                    add("R1_PREFETCH_ORDER_BAD",
                        "wv_pref load must come after the sm.sx staging (if q_row < rows) {..} else {..} block")
                if not syncs or (dp_first >= 0 and syncs[0] > dp_first):
                    add("R1_LOOP_RAW_SYNC_MISSING",
                        "missing __syncthreads() between sm.sx writes and __dp4a reads")
                last_dp_end = p_loop.rfind("__dp4a")
                if last_dp_end >= 0:
                    semi = p_loop.find(";", last_dp_end)
                    last_dp_end = semi + 1 if semi >= 0 else last_dp_end
                war = re.search(
                    r"if\s*\(\s*p\s*\+\s*1\s*<\s*4\s*\)\s*\{\s*__syncthreads\s*\(\s*\)\s*;\s*\}",
                    p_loop,
                )
                if war is None or last_dp_end < 0 or war.start() < last_dp_end:
                    add("R1_LOOP_WAR_SYNC_MISSING",
                        "missing loop-tail WAR `if (p + 1 < 4) { __syncthreads(); }` after __dp4a")
            calls = [
                (a.strip(), b.strip(), c.strip())
                for a, b, c in re.findall(
                    r"__dp4a\s*\(\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^)]+?)\s*\)", k
                )
            ]
            if calls != EXPECTED_DP4A:
                add("R1_DP4A_SEQUENCE_BAD",
                    f"expected exact 16 __dp4a(wv_pref.*, xp0[...], acc*) calls, got {len(calls)}")

        if check_smem_compile:
            smem, serr = measure_raw_smem(k, "kernel")
            if smem is None:
                add("R1_SMEM_COMPILE_FAIL", f"raw SMEM compile failed: {serr}")
            elif smem > 2048:
                add("R1_SMEM_EXCEEDS_2048", f"raw SMEM {smem} B > 2048 B")

    env = extract_function(clean, ENV_FN_NAME)
    if env is None:
        add("R1_ENV_FN_MISSING", f"missing {ENV_FN_NAME}")
    else:
        if ENV_VAR not in env or not re.search(
            rf"getenv\s*\(\s*[\"']{re.escape(ENV_VAR)}[\"']\s*\)", env
        ):
            add("R1_ENV_VAR_MISSING", f"{ENV_FN_NAME} must read {ENV_VAR} via getenv")
        if "getenv" not in env:
            add("R1_ENV_GETENV_MISSING", "env fn must call getenv")
        if not re.search(r"\babort\s*\(\s*\)", env):
            add("R1_ENV_ABORT_MISSING", "env fn must call abort() on invalid values")
        if not re.search(r"!\s*v\b|v\s*==\s*(?:nullptr|NULL)\b", env):
            add("R1_ENV_NULL_CHECK_MISSING", "env fn must handle null getenv result")
        if re.search(r"!\s*v\b[^;]*return\s+false", env):
            add("R1_ENV_DEFAULT_TRUE_MISSING", "unset/empty env must default to TRUE (ON)")
        if not re.search(r"(?:!\s*v\b[^;]*return\s+true)|(?:v\s*\[\s*0\s*\]\s*==\s*'\\0'[^;]*return\s+true)", env):
            add("R1_ENV_DEFAULT_TRUE_MISSING", "env fn must return true for unset/empty")
        if not re.search(r"['\"]0['\"][^;]*return\s+false", env):
            add("R1_ENV_ZERO_FALSE_MISSING", "env fn must return false for '0'")
        if not re.search(r"['\"]1['\"][^;]*return\s+true", env):
            add("R1_ENV_ONE_TRUE_MISSING", "env fn must return true for '1'")
        if not (("stderr" in env) and ("fprintf" in env or "fputs" in env or "printf" in env)):
            add("R1_ENV_STDERR_DIAG_MISSING", "env fn must print diagnostic to stderr")

    host = extract_function(clean, HOST_FN_NAME)
    if host is None:
        add("R1_HOST_FN_MISSING", f"missing {HOST_FN_NAME}")
    else:
        if not re.search(r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*16", host):
            add("R1_HOST_ROWS_GUARD_BAD", "host must preserve rows >= 1 && rows <= 16 gate")
        if "w_router.n_in == 2048" not in host:
            add("R1_HOST_NIN_GATE_MISSING", "host must keep w_router.n_in == 2048 gate")
        if "HERD_MUSA_ROUTER_FAST" not in host:
            add("R1_LEGACY_ROUTER_FAST_ENV_MISSING", "host must preserve HERD_MUSA_ROUTER_FAST env")
        if not re.search(r"imma_u8_router_shgate_inline_r1_kernel\s*<\s*true\s*>", host):
            add("R1_LEGACY_INLINE_R1_MISSING", "host must preserve inline_r1 kernel launch")
        for tf in ("true", "false"):
            if not re.search(rf"imma_u8_router_shgate_fast_rN_kernel\s*<\s*{tf}\s*,\s*4\s*>", host):
                add("R1_LEGACY_FAST_R4_MISSING", f"host must preserve fast_rN<{tf},4> launch")
            if not re.search(rf"imma_u8_router_shgate_inline_rN_kernel\s*<\s*{tf}\s*,\s*4\s*>", host):
                add("R1_LEGACY_INLINE_R4_MISSING", f"host must preserve inline_rN<{tf},4> launch")
            if not re.search(rf"imma_u8_router_shgate_fast_rN_kernel\s*<\s*{tf}\s*,\s*2\s*>", host):
                add("R1_LEGACY_FAST_R2_MISSING", f"host must preserve fast_rN<{tf},2> launch")
            if not re.search(rf"imma_u8_router_shgate_inline_rN_kernel\s*<\s*{tf}\s*,\s*2\s*>", host):
                add("R1_LEGACY_INLINE_R2_MISSING", f"host must preserve inline_rN<{tf},2> launch")
        if "musa_router_preq_4c_enabled" not in host:
            add("R1_HOST_ENV_GATE_MISSING", "host must call musa_router_preq_4c_enabled()")
        else:
            res = _find_preq_branch(host)
            if res is None:
                add("R1_HOST_BRANCH_MISSING", "host must gate preq path in an if (...) branch")
            else:
                cond, block = res
                if not re.search(r"rows\s*>\s*1|rows\s*>=\s*2", cond):
                    add("R1_HOST_ROWS_GT1_MISSING", "preq branch must guard rows > 1")
                idx_q = block.find("imma_quant_compact_u8")
                if idx_q < 0:
                    add("R1_HOST_QUANT_MISSING", "preq branch must call imma_quant_compact_u8")
                if "out_cx" not in block:
                    add("R1_HOST_OUT_CX_MISSING", "preq branch must fill out_cx")
                idx_first_launch = min(
                    [x for x in (block.find(f"{KERNEL_NAME}<true>"), block.find(f"{KERNEL_NAME}<false>")) if x >= 0]
                    or [-1]
                )
                if idx_q >= 0 and idx_first_launch >= 0 and idx_q > idx_first_launch:
                    add("R1_HOST_QUANT_ORDER_BAD", "imma_quant_compact_u8 must be called before preq launches")
                for tf in ("true", "false"):
                    m = re.search(
                        rf"{KERNEL_NAME}\s*<\s*{tf}\s*>\s*<<<([^>]*)>>>", block
                    )
                    if not m:
                        add(f"R1_HOST_KERNEL_{tf.upper()}_LAUNCH_MISSING",
                            f"preq branch missing {KERNEL_NAME}<{tf}> launch")
                        continue
                    cfg = m.group(1)
                    grid_ok = bool(re.search(
                        r"dim3\s*\(\s*grid_x\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)",
                        cfg,
                    ))
                    if not grid_ok and re.search(r"\brgrid\b", cfg):
                        grid_ok = bool(re.search(
                            r"dim3\s+rgrid\s*\(\s*grid_x\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)",
                            host,
                        ))
                    if not grid_ok:
                        add("R1_HOST_GRID_BAD", f"preq<{tf}> grid must be dim3(grid_x, (rows+3)/4)")
                    if not re.search(r",\s*256\s*,", cfg):
                        add("R1_HOST_BLOCK_BAD", f"preq<{tf}> launch must use 256 threads")
    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT (default ON)
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text(encoding="utf-8"))
    fn = extract_function(clean, ENV_FN_NAME)
    if fn is None:
        return False, f"R2_ENV_FN_MISSING: {ENV_FN_NAME} not found in imma_repack.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + f"\nint main() {{ std::printf(\"%d\\n\", {ENV_FN_NAME}() ? 1 : 0); return 0; }}\n"
    )
    exe, err = compile_cached_cpp(code, "x32b_env_cct", ["-O0"])
    if exe is None:
        return False, f"R2_ENV_COMPILE_FAIL: {err}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "1"),
        ("", "1"),
        ("1", "1"),
        ("0", "0"),
        ("2", None),
        ("-1", None),
        ("true", None),
        ("yes", None),
        ("01", None),
        ("1 ", None),
        ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop(ENV_VAR, None)
        if val is not None:
            env[ENV_VAR] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != expect:
                return False, (
                    f"valid env {val!r} expected {expect}, got rc={r.returncode} "
                    f"stdout={r.stdout!r} stderr={r.stderr!r}"
                )
        else:
            if r.returncode == 0:
                return False, f"invalid env {val!r} must abort (rc=0 stdout={r.stdout!r})"
            if ENV_VAR not in r.stderr:
                return False, f"invalid env {val!r} stderr missing {ENV_VAR}: {r.stderr!r}"
    return True, f"{len(cases)}/{len(cases)} fail-closed default-ON env cases OK"


# ---------------------------------------------------------------------------
# R3 256-fiber ucontext C++20 UBSan 0-ULP oracle (bit-exact memcmp)
# ---------------------------------------------------------------------------

FIBER_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <stdint.h>
#include <cstddef>
#include <stddef.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <vector>
#include <random>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <functional>
#include <ucontext.h>
#include <unistd.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

using std::min;
using std::max;
using std::size_t;
using std::fmaf;

struct alignas(16) float4 { float x = 0, y = 0, z = 0, w = 0; };
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
struct alignas(16) uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }

static inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyintf(x)); }
static inline float __uint_as_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    }
    return s;
}

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CtaRuntime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackBytes = 256u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kThreads]{};
    int cur_tid = -1;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_sync_rounds = 0;
    int write_buf = 0;
    uint32_t shfl_buf[2][kThreads]{};
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

    void yield_to_main(const char* why) {
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure(why);
        }
    }
    void barrier() {
        ++arrived_in_epoch;
        yield_to_main("swapcontext_failed_at_barrier");
    }
    uint32_t shfl_xor_u32(uint32_t v, int laneMask) {
        const int wb = write_buf;
        shfl_buf[wb][cur_tid] = v;
        ++arrived_in_epoch;
        yield_to_main("swapcontext_failed_at_shfl");
        return shfl_buf[wb][cur_tid ^ laneMask];
    }
    float shfl_xor_f32(float v, int laneMask) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const uint32_t got = shfl_xor_u32(bits, laneMask);
        float out = 0.0f;
        std::memcpy(&out, &got, 4);
        return out;
    }
    static void fiber_trampoline() {
        auto* rt = g_cta;
        try {
            rt->body();
        } catch (...) {
            if (!rt->err) rt->err = std::current_exception();
        }
        rt->finished[rt->cur_tid] = true;
        ++rt->finished_count;
        setcontext(&rt->main_ctx);
    }
    int run(dim3 bidx, std::function<void()> fn) {
        blockIdx = bidx;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_sync_rounds = 0;
        write_buf = 0;
        for (int t = 0; t < kThreads; ++t) finished[t] = false;
        for (int t = 0; t < kThreads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        while (finished_count < kThreads) {
            const int active_start = kThreads - finished_count;
            arrived_in_epoch = 0;
            for (int t = 0; t < kThreads; ++t) {
                if (finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    g_cta = nullptr;
                    throw FiberFailure("kernel_exception");
                }
            }
            if (finished_count == kThreads) break;
            const int finished_during = active_start - (kThreads - finished_count);
            if (finished_during != 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != active_start) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            write_buf ^= 1;
            ++total_sync_rounds;
        }
        g_cta = nullptr;
        return total_sync_rounds;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;

static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }
static inline float __shfl_xor_sync(unsigned, float v, int laneMask) {
    return CtaRuntime::g_cta->shfl_xor_f32(v, laneMask);
}
static inline uint32_t __shfl_xor_sync(unsigned, uint32_t v, int laneMask) {
    return CtaRuntime::g_cta->shfl_xor_u32(v, laneMask);
}

template <typename T>
struct AlignedArray {
    T* p_ = nullptr;
    size_t n_ = 0;
    explicit AlignedArray(size_t n) : n_(n) {
        size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        if (posix_memalign(reinterpret_cast<void**>(&p_), 64, bytes) != 0) throw std::bad_alloc();
        std::memset(p_, 0, bytes);
    }
    ~AlignedArray() { std::free(p_); }
    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t size() const { return n_; }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }
};
'''

ORACLE_BODY = r'''
static inline size_t w_u4_index(int mr, int k4, int kt) {
    const int blk = mr >> 3;
    const int e = mr & 7;
    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const size_t lane32 = size_t(e * 4 + k4);
    return size_t(b64) * 8192u + size_t(sub16) * 64u + size_t(sub8) * 32u + lane32 + size_t(kt) * 256u;
}

static void compute_ref_weight_sums(const uint4* w64, int n_expert, uint32_t* w_sums) {
    for (int mr = 0; mr < n_expert; ++mr) {
        uint32_t s = 0u;
        for (int kt = 0; kt < 32; ++kt) {
            for (int k4 = 0; k4 < 4; ++k4) {
                const uint4 w = w64[w_u4_index(mr, k4, kt)];
                const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                for (int q = 0; q < 4; ++q) {
                    for (int b = 0; b < 4; ++b) {
                        s += (ws[q] >> (8 * b)) & 0xffu;
                    }
                }
            }
        }
        w_sums[mr] = s;
    }
}

static uint32_t ref_dot_expert_row(const uint4* w64, const uint32_t* x_u32_row, int mr) {
    uint32_t d = 0u;
    for (int kt = 0; kt < 32; ++kt) {
        for (int k4 = 0; k4 < 4; ++k4) {
            const uint4 w = w64[w_u4_index(mr, k4, kt)];
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            for (int q = 0; q < 4; ++q) {
                const uint32_t xword = x_u32_row[size_t(kt) * 16u + size_t(k4) + size_t(q) * 4u];
                d = __dp4a(ws[q], xword, d);
            }
        }
    }
    return d;
}

static inline float ref_g4_sum(const float* p, int j) {
    return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
}

static inline float ref_tree32_sum(const float* p) {
    const float e0 = ref_g4_sum(p, 0) + ref_g4_sum(p, 4);
    const float e1 = ref_g4_sum(p, 2) + ref_g4_sum(p, 6);
    const float even = e0 + e1;
    const float o0 = ref_g4_sum(p, 1) + ref_g4_sum(p, 5);
    const float o1 = ref_g4_sum(p, 3) + ref_g4_sum(p, 7);
    return even + (o0 + o1);
}

static float ref_shgate_row(const float* xn_row, const void* w_shg, int bf16) {
    float accs[256];
    const float4* x4 = reinterpret_cast<const float4*>(xn_row);
    for (int tid = 0; tid < 256; ++tid) {
        float acc = 0.0f;
        if (bf16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shg)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = std::fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = std::fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = std::fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = std::fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = std::fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = std::fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = std::fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = std::fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shg);
            const float4 wa = w4[tid];
            const float4 wb = w4[256 + tid];
            const float4 xa = x4[tid];
            const float4 xb = x4[256 + tid];
            acc = std::fmaf(wa.x, xa.x, 0.0f);
            acc = std::fmaf(wa.y, xa.y, acc);
            acc = std::fmaf(wa.z, xa.z, acc);
            acc = std::fmaf(wa.w, xa.w, acc);
            acc = std::fmaf(wb.x, xb.x, acc);
            acc = std::fmaf(wb.y, xb.y, acc);
            acc = std::fmaf(wb.z, xb.z, acc);
            acc = std::fmaf(wb.w, xb.w, acc);
        }
        accs[tid] = acc;
    }
    float sw8[8];
    for (int g = 0; g < 8; ++g) sw8[g] = ref_tree32_sum(accs + g * 32);
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

static void quantize_row_ref(const float* src, uint32_t* dst_u32, float& out_scale, uint32_t& out_sum) {
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t lsum = 0u;
    if (amax > 0.0f) {
        for (int j = 0; j < 512; ++j) {
            uint32_t word = 0u;
            for (int b = 0; b < 4; ++b) {
                int q = __float2int_rn(src[j * 4 + b] * inv);
                q = max(-127, min(127, q));
                const uint32_t u = uint32_t(q + 128);
                lsum += u;
                word |= (u << (8 * b));
            }
            dst_u32[j] = word;
        }
    } else {
        for (int j = 0; j < 512; ++j) dst_u32[j] = 0x80808080u;
        lsum = 2048u * 128u;
    }
    out_scale = scale;
    out_sum = lsum;
}

struct CaseCfg {
    const char* name;
    bool bf16;
    int rows;
    int n_expert;
    int pattern;  // 0=random, 1=zeros, 2=big/cancel, 3=mismatch xn vs xq, 4=alternating zero rows
    uint32_t seed;
};

static void fill_xn_ref(float* x, int rows, int pattern, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 2048; ++i) {
            float v = 0.0f;
            if (pattern == 1) {
                v = 0.0f;
            } else if (pattern == 2) {
                if (r == 0) v = (i % 2 == 0) ? 1.0e4f : -1.0e4f;
                else if (r == 1) v = (i % 5 == 0) ? 1.0e-4f : ((i % 5 == 1) ? -1.0e-4f : 3.0f);
                else v = dist(rng) * ((i & 7) == 0 ? 1.0e3f : 1.0f);
            } else if (pattern == 4) {
                v = ((r & 1) == 0) ? 0.0f : dist(rng);
            } else {
                v = dist(rng);
            }
            x[size_t(r) * 2048u + size_t(i)] = v;
        }
    }
}

static int run_case_ref(const CaseCfg& cfg, CtaRuntime& rt) {
    const int rows = cfg.rows;
    const int n_expert = cfg.n_expert;
    const int grid_rows = ((rows + 3) / 4) * 4;
    const int gx = n_expert / 8;
    const int gy = (rows + 3) / 4;

    AlignedArray<float> xn{size_t(rows) * 2048u};
    fill_xn_ref(xn.data(), rows, cfg.pattern, cfg.seed);

    AlignedArray<float> xq_src{size_t(rows) * 2048u};
    if (cfg.pattern == 3) fill_xn_ref(xq_src.data(), rows, 0, cfg.seed ^ 0x9e3779b9u);
    const float* quant_src = (cfg.pattern == 3) ? xq_src.data() : xn.data();

    AlignedArray<uint32_t> x_u32{size_t(rows) * 512u};
    AlignedArray<float> x_scales{size_t(rows) + 16u};
    AlignedArray<uint32_t> x_sums{size_t(rows) + 16u};
    for (int r = 0; r < rows; ++r) {
        float sc = 0.0f;
        uint32_t su = 0u;
        quantize_row_ref(quant_src + size_t(r) * 2048u, x_u32.data() + size_t(r) * 512u, sc, su);
        x_scales[r] = sc;
        x_sums[r] = su;
    }
    for (int r = rows; r < rows + 16; ++r) {
        x_scales[r] = 0.25f;
        x_sums[r] = 0xdeadbeefu;
    }

    const size_t n_w_u4 = size_t(128) * size_t(n_expert);
    AlignedArray<uint4> w64{n_w_u4};
    std::mt19937 wrng(cfg.seed ^ 0x1234567u);
    for (size_t i = 0; i < n_w_u4; ++i) {
        w64[i] = uint4{uint32_t(wrng()), uint32_t(wrng()), uint32_t(wrng()), uint32_t(wrng())};
    }
    AlignedArray<uint32_t> w_sums{size_t(n_expert)};
    compute_ref_weight_sums(w64.data(), n_expert, w_sums.data());
    AlignedArray<float> w_scales{size_t(n_expert)};
    std::uniform_real_distribution<float> sd(0.005f, 0.05f);
    for (int i = 0; i < n_expert; ++i) w_scales[i] = sd(wrng);
    const float router_scale = 1.37f;

    AlignedArray<uint16_t> w_shg_bf16{size_t(2048)};
    AlignedArray<float> w_shg_f32{size_t(2048)};
    if (cfg.bf16) {
        std::mt19937 srng(cfg.seed ^ 0x55555555u);
        for (int i = 0; i < 2048; ++i) {
            const uint32_t exp = 120u + (srng() % 20u);
            const uint16_t bits = uint16_t(((srng() & 0x8000u) | (exp << 7) | (srng() & 0x7fu)));
            w_shg_bf16[i] = bits;
        }
    } else {
        std::mt19937 srng(cfg.seed ^ 0x77777777u);
        std::uniform_real_distribution<float> sd2(-1.0f, 1.0f);
        for (int i = 0; i < 2048; ++i) w_shg_f32[i] = sd2(srng);
    }
    const void* w_shgate = cfg.bf16 ? static_cast<const void*>(w_shg_bf16.data())
                                    : static_cast<const void*>(w_shg_f32.data());

    const uint32_t kRlSentinel = 0x7fc0deadu;
    const uint32_t kSgSentinel = 0x7fc0beefu;
    AlignedArray<uint32_t> rl_buf{size_t(grid_rows) * size_t(n_expert) + 32u};
    for (size_t i = 0; i < rl_buf.size(); ++i) rl_buf[i] = kRlSentinel;
    AlignedArray<uint32_t> sg_buf{size_t(grid_rows) + 32u};
    for (size_t i = 0; i < sg_buf.size(); ++i) sg_buf[i] = kSgSentinel;

    std::vector<uint32_t> ref_rl((size_t(rows) * size_t(n_expert)));
    std::vector<uint32_t> ref_sg((size_t(rows)));
    for (int r = 0; r < rows; ++r) {
        const float sgv = ref_shgate_row(xn.data() + size_t(r) * 2048u, w_shgate, cfg.bf16 ? 1 : 0);
        uint32_t sgb = 0u;
        std::memcpy(&sgb, &sgv, 4);
        ref_sg[r] = sgb;
        for (int mr = 0; mr < n_expert; ++mr) {
            const uint32_t d = ref_dot_expert_row(w64.data(), x_u32.data() + size_t(r) * 512u, mr);
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const float xsc = x_scales[r];
            const uint32_t xsu = x_sums[r];
            const int32_t qi = static_cast<int32_t>(d - ((wsu + xsu) << 7) + 2048u * 16384u);
            const float val = static_cast<float>(qi) * (ws * xsc);
            uint32_t vb = 0u;
            std::memcpy(&vb, &val, 4);
            ref_rl[size_t(r) * size_t(n_expert) + size_t(mr)] = vb;
        }
    }

    for (int by = 0; by < gy; ++by) {
        for (int bx = 0; bx < gx; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                if (cfg.bf16) {
                    imma_u8_router_shgate_preq_r4_kernel<true>(__KERNEL_ARGS__);
                } else {
                    imma_u8_router_shgate_preq_r4_kernel<false>(__KERNEL_ARGS__);
                }
            });
        }
    }

    int fails = 0;
    auto fail = [&](const char* what, size_t idx, uint32_t got, uint32_t expect) {
        if (fails < 60) {
            std::printf("FAIL %s %s idx=%zu got=%08x expect=%08x\n", cfg.name, what, idx, got, expect);
        }
        ++fails;
    };
    for (size_t i = 0; i < sg_buf.size(); ++i) {
        const uint32_t expect = (i < size_t(rows)) ? ref_sg[i] : kSgSentinel;
        if (sg_buf[i] != expect) fail("sg", i, sg_buf[i], expect);
    }
    for (size_t i = 0; i < rl_buf.size(); ++i) {
        uint32_t expect;
        if (i < size_t(rows) * size_t(n_expert)) expect = ref_rl[i];
        else expect = kRlSentinel;
        if (rl_buf[i] != expect) fail("rl", i, rl_buf[i], expect);
    }
    if (fails == 0) {
        std::printf("CASE_OK %s bf16=%d rows=%d n_exp=%d pat=%d\n",
                    cfg.name, cfg.bf16 ? 1 : 0, rows, n_expert, cfg.pattern);
    }
    return fails;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    CtaRuntime rt;
    int fails = 0;
    try {
        const CaseCfg cases[] = {
            {"c01_bf16_r2_e64_rand",   true,   2,  64, 0, 0x1101u},
            {"c02_f32_r3_e128_rand",   false,  3, 128, 0, 0x2202u},
            {"c03_bf16_r4_e192_rand",  true,   4, 192, 0, 0x3303u},
            {"c04_f32_r5_e256_rand",   false,  5, 256, 0, 0x4404u},
            {"c05_bf16_r8_e256_rand",  true,   8, 256, 0, 0x5505u},
            {"c06_f32_r9_e128_zero",   false,  9, 128, 1, 0x6606u},
            {"c07_bf16_r13_e256_big",  true,  13, 256, 2, 0x7707u},
            {"c08_f32_r16_e256_rand",  false, 16, 256, 0, 0x8808u},
            {"c09_bf16_r16_e64_zero",  true,  16,  64, 1, 0x9909u},
            {"c10_f32_r5_e128_big",    false,  5, 128, 2, 0xAA0Au},
            {"c11_bf16_r3_e64_rand",   true,   3,  64, 0, 0xBB0Bu},
            {"c12_f32_r12_e192_rand",  false, 12, 192, 0, 0xCC0Cu},
            {"c13_bf16_r7_e256_mism",  true,   7, 256, 3, 0xDD0Du},
            {"c14_f32_r16_e128_zero",  false, 16, 128, 1, 0xEE0Eu},
            {"c15_bf16_r4_e128_alt0",  true,   4, 128, 4, 0xFF0Fu},
            {"c16_f32_r9_e64_big",     false,  9,  64, 2, 0x1A1Au},
        };
        for (const auto& c : cases) fails += run_case_ref(c, rt);
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) {
        std::printf("X32B_ORACLE_OK cases=16\n");
    }
    return fails == 0 ? 0 : 1;
}
'''


def parse_ordered_args(kernel_src: str) -> Optional[List[str]]:
    m = re.search(rf"\b{re.escape(KERNEL_NAME)}\s*\(", kernel_src)
    if not m:
        return None
    lp = m.end() - 1
    rp = match_delim(kernel_src, lp, "(", ")")
    if rp < 0:
        return None
    params = split_top_level(kernel_src[lp + 1:rp], ",")
    names = []
    for p in params:
        p0 = split_top_level(p, "=")[0].strip()
        mm = re.search(r"([A-Za-z_]\w*)\s*$", p0)
        if not mm:
            return None
        names.append(mm.group(1))
    roles = map_kernel_params(kernel_src)
    if roles is None:
        return None
    inv = {v: k for k, v in roles.items()}
    out = []
    for nm in names:
        role = inv.get(nm)
        if role is None:
            return None
        out.append({
            "w64": "w64.data()",
            "w_shgate": "w_shgate",
            "w_scales": "w_scales.data()",
            "w_sums": "w_sums.data()",
            "xn_f32": "xn.data()",
            "x_u32": "x_u32.data()",
            "x_scales": "x_scales.data()",
            "x_sums": "x_sums.data()",
            "rl_out": "reinterpret_cast<float*>(rl_buf.data())",
            "sg_out": "reinterpret_cast<float*>(sg_buf.data())",
            "router_scale": "router_scale",
            "n_expert": "n_expert",
            "rows": "rows",
        }[role])
    return out


def run_r3_oracle() -> Tuple[Optional[pathlib.Path], str, str]:
    clean = strip_comments(HIP.read_text(encoding="utf-8"))
    kernel = extract_template_fn(clean, KERNEL_NAME)
    if kernel is None:
        return None, "", f"R3_KERNEL_MISSING: {KERNEL_NAME} not found in imma_repack.hip"
    tree = extract_function(clean, "imma_tree32_sum_f")
    if tree is None:
        return None, "", "R3_HELPER_MISSING: imma_tree32_sum_f not found"
    bsum = extract_function(clean, "imma_block_sum_f_256_smem")
    if bsum is None:
        return None, "", "R3_HELPER_MISSING: imma_block_sum_f_256_smem not found"
    args = parse_ordered_args(kernel)
    if args is None:
        return None, "", "R3_KERNEL_PARAMS_BAD: cannot map kernel params to oracle args"
    body = ORACLE_BODY.replace("__KERNEL_ARGS__", ", ".join(args))
    code = (FIBER_PRELUDE + "\n// === EXTRACTED LIVE HELPERS + KERNEL ===\n"
            + tree + "\n\n" + bsum + "\n\n" + kernel + "\n\n" + body)
    exe, err = compile_cached_cpp(
        code,
        "x32b_oracle",
        ["-O1", "-fno-strict-aliasing", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
        ["-lm"],
    )
    if exe is None:
        return None, "", f"R3_ORACLE_COMPILE_FAIL: {err}"
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}"
    return exe, out, ""


# ---------------------------------------------------------------------------
# R4 single-fault mutants on canonical contract fixture (pre-sync + default ON)
# ---------------------------------------------------------------------------

CLEAN_FIXTURE = r'''
__device__ __forceinline__ float imma_tree32_sum_f(const float* p) {
    auto g4 = [p](int j) -> float {
        return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
    };
    const float e0 = g4(0) + g4(4);
    const float e1 = g4(2) + g4(6);
    const float even = e0 + e1;
    const float o0 = g4(1) + g4(5);
    const float o1 = g4(3) + g4(7);
    return even + (o0 + o1);
}

__device__ __forceinline__ float imma_block_sum_f_256_smem(float v, float* s256, float* sw8) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if (tid < 8) sw8[tid] = imma_tree32_sum_f(s256 + tid * 32);
    __syncthreads();
    return ((sw8[0] + sw8[1]) + (sw8[2] + sw8[3])) + ((sw8[4] + sw8[5]) + (sw8[6] + sw8[7]));
}

template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_preq_r4_kernel(
    const uint4* __restrict__ w64,
    const float* __restrict__ w_scales,
    const uint32_t* __restrict__ w_sums,
    const void* __restrict__ w_shgate,
    const float* __restrict__ xn_f32,
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    float* __restrict__ rl_out,
    float* __restrict__ sg_out,
    float router_scale,
    int n_expert,
    int rows) {
    const int row_base = int(blockIdx.y) * 4;
    const int rem = min(4, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    x_u32 += size_t(row_base) * 512u;
    x_scales += row_base;
    x_sums += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;

    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
        unsigned int sr[4][64];
    } sm;
    static_assert(sizeof(sm) <= 2048, "router preq smem must fit 4-Cluster budget");

    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float acc = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            acc = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            acc = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, acc);
            acc = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, acc);
            acc = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, acc);
            acc = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc);
            acc = fmaf(wa.z, xa.z, acc);
            acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc);
            acc = fmaf(wb.y, xb.y, acc);
            acc = fmaf(wb.z, xb.z, acc);
            acc = fmaf(wb.w, xb.w, acc);
        }
        const float tot = imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8);
        if (tid == 0) sg_out[blk] = tot;
    }
    __syncthreads();

    const int b64 = blk >> 3;
    const int sub16 = (blk >> 1) & 3;
    const int sub8 = blk & 1;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    const int q_row = tid >> 6;
    const int q_lt = tid & 63;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        if (q_row < rows) {
            sm.sx[q_row * 128 + q_lt]      = x_u32[size_t(q_row) * 512u + size_t(p) * 128u + size_t(q_lt)];
            sm.sx[q_row * 128 + 64 + q_lt] = x_u32[size_t(q_row) * 512u + size_t(p) * 128u + size_t(64 + q_lt)];
        } else {
            sm.sx[q_row * 128 + q_lt]      = 0x80808080u;
            sm.sx[q_row * 128 + 64 + q_lt] = 0x80808080u;
        }
        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];
        __syncthreads();
        const uint32_t* xp0 = sm.sx + k_sub * 16 + k4;
        acc0 = __dp4a(wv_pref.x, xp0[0],   acc0); acc0 = __dp4a(wv_pref.y, xp0[4],   acc0);
        acc0 = __dp4a(wv_pref.z, xp0[8],   acc0); acc0 = __dp4a(wv_pref.w, xp0[12],  acc0);
        acc1 = __dp4a(wv_pref.x, xp0[128], acc1); acc1 = __dp4a(wv_pref.y, xp0[132], acc1);
        acc1 = __dp4a(wv_pref.z, xp0[136], acc1); acc1 = __dp4a(wv_pref.w, xp0[140], acc1);
        acc2 = __dp4a(wv_pref.x, xp0[256], acc2); acc2 = __dp4a(wv_pref.y, xp0[260], acc2);
        acc2 = __dp4a(wv_pref.z, xp0[264], acc2); acc2 = __dp4a(wv_pref.w, xp0[268], acc2);
        acc3 = __dp4a(wv_pref.x, xp0[384], acc3); acc3 = __dp4a(wv_pref.y, xp0[388], acc3);
        acc3 = __dp4a(wv_pref.z, xp0[392], acc3); acc3 = __dp4a(wv_pref.w, xp0[396], acc3);
        if (p + 1 < 4) {
            __syncthreads();
        }
    }
    __syncthreads();

    sm.sx[tid] = acc0;
    sm.sx[256 + tid] = acc1;
    __syncthreads();
    unsigned int r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (k4 == 0) {
        r0 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r1 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads();
    sm.sx[tid] = acc2;
    sm.sx[256 + tid] = acc3;
    __syncthreads();
    if (k4 == 0) {
        r2 = (sm.sx[tid] + sm.sx[tid + 1]) + (sm.sx[tid + 2] + sm.sx[tid + 3]);
        r3 = (sm.sx[256 + tid] + sm.sx[256 + tid + 1]) + (sm.sx[256 + tid + 2] + sm.sx[256 + tid + 3]);
    }
    __syncthreads();
    if (k4 == 0) {
        const int rslot = k_sub * 8 + (lane32 >> 2);
        sm.sr[0][rslot] = r0;
        sm.sr[1][rslot] = r1;
        sm.sr[2][rslot] = r2;
        sm.sr[3][rslot] = r3;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[0][tid] + sm.sr[0][8 + tid] + sm.sr[0][16 + tid] + sm.sr[0][24 + tid]
                              + sm.sr[0][32 + tid] + sm.sr[0][40 + tid] + sm.sr[0][48 + tid] + sm.sr[0][56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[1][tid] + sm.sr[1][8 + tid] + sm.sr[1][16 + tid] + sm.sr[1][24 + tid]
                                  + sm.sr[1][32 + tid] + sm.sr[1][40 + tid] + sm.sr[1][48 + tid] + sm.sr[1][56 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            }
            if (2 < rows) {
                const uint32_t d2 = sm.sr[2][tid] + sm.sr[2][8 + tid] + sm.sr[2][16 + tid] + sm.sr[2][24 + tid]
                                  + sm.sr[2][32 + tid] + sm.sr[2][40 + tid] + sm.sr[2][48 + tid] + sm.sr[2][56 + tid];
                rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + x_sums[2]) << 7) + 2048u * 16384u)) * (ws * x_scales[2]);
            }
            if (3 < rows) {
                const uint32_t d3 = sm.sr[3][tid] + sm.sr[3][8 + tid] + sm.sr[3][16 + tid] + sm.sr[3][24 + tid]
                                  + sm.sr[3][32 + tid] + sm.sr[3][40 + tid] + sm.sr[3][48 + tid] + sm.sr[3][56 + tid];
                rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + x_sums[3]) << 7) + 2048u * 16384u)) * (ws * x_scales[3]);
            }
        }
    }
}

static inline bool musa_router_preq_4c_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_PREQ_4C");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "grouped-moe: invalid HERD_MUSA_ROUTER_PREQ_4C='%s' (expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx) {
    if (rows < 1 || rows > 32 || (w_router.n_out & 31) != 0 || (w_router.n_in & 15) != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);
    static const bool router_fast = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST='%s'\n", v);
        std::abort();
    }();
    if (rows >= 1 && rows <= 16 && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            auto* sb = static_cast<uint8_t*>(x_scratch);
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);
            if (rows == 1) {
                if (shgate_bf16) {
                    imma_u8_router_shgate_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                } else {
                    imma_u8_router_shgate_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out);
                }
            } else if (rows > 1 && musa_router_preq_4c_enabled()) {
                ImmaCompactX qcx{};
                if (!imma_quant_compact_u8(xn, nullptr, 2048, rows, x_scratch, x_scratch_bytes, stream, &qcx)) return false;
                if (shgate_bf16) {
                    imma_u8_router_shgate_preq_r4_kernel<true><<<dim3(grid_x, unsigned((rows + 3) / 4)), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, qcx.x_u32, qcx.x_scales, qcx.x_sums,
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_preq_r4_kernel<false><<<dim3(grid_x, unsigned((rows + 3) / 4)), 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, qcx.x_u32, qcx.x_scales, qcx.x_sums,
                        rl_out, sg_out, router_scale, w_router.n_out, rows);
                }
                if (out_cx) *out_cx = qcx;
                return true;
            } else if (rows == 2) {
                if (router_fast) {
                    if (shgate_bf16) {
                        imma_u8_router_shgate_fast_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows);
                    } else {
                        imma_u8_router_shgate_fast_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows);
                    }
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            } else {
                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
                if (router_fast) {
                    if (shgate_bf16) {
                        imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows);
                    } else {
                        imma_u8_router_shgate_fast_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                            w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                            router_scale, w_router.n_out, rows);
                    }
                } else if (shgate_bf16) {
                    imma_u8_router_shgate_inline_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                } else {
                    imma_u8_router_shgate_inline_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            }
            if (out_cx) {
                out_cx->x_u32 = xu;
                out_cx->x_scales = xsc;
                out_cx->x_sums = xsu;
                out_cx->n_in = 2048;
                out_cx->rows = rows;
            }
            return true;
        }
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, w_router.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx))
        return false;
    const dim3 grid(unsigned((w_router.n_out >> 5) + 1), unsigned(rows));
    if (shgate_bf16) {
        imma_u8_router_shgate_kernel<true><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    } else {
        imma_u8_router_shgate_kernel<false><<<grid, 128, 0, s>>>(
            w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
            w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    }
    if (out_cx) *out_cx = cx;
    return true;
}
'''

CLEAN_FIXTURE = strip_comments(CLEAN_FIXTURE)


def _mutate_fn(src: str, fn_name: str, old: str, new: str, count: int = 1) -> Optional[str]:
    fn = extract_function(src, fn_name)
    if fn is None or old not in fn:
        return None
    new_fn = fn.replace(old, new, count)
    if new_fn == fn:
        return None
    return src.replace(fn, new_fn, 1)


def _mutate_kernel(src: str, old: str, new: str, count: int = 1) -> Optional[str]:
    k = extract_template_fn(src, KERNEL_NAME)
    if k is None or old not in k:
        return None
    new_k = k.replace(old, new, count)
    if new_k == k:
        return None
    return src.replace(k, new_k, 1)


def build_mutants(clean_src: str) -> List[Tuple[str, str, str]]:
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, mutated: Optional[str], expected: str) -> None:
        if mutated is None or mutated == clean_src:
            raise AssertionError(f"mutant {name}: anchor not found")
        muts.append((name, mutated, expected))

    # ---- kernel template / attributes / forbidden ops ----
    add("M01_TEMPLATE_INT_PARAM",
        _mutate_kernel(clean_src, "template <bool SHGATE_BF16>", "template <int SHGATE_BF16>"),
        "R1_TEMPLATE_SIGNATURE_BAD")
    add("M02_LB_256_2",
        _mutate_kernel(clean_src, "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
        "R1_LAUNCH_BOUNDS_BAD")
    add("M03_INJECT_SHFL",
        _mutate_kernel(clean_src, "const int k4 = tid & 3;",
                       "const int k4 = tid & 3;\n    float _bad_shfl = __shfl_xor_sync(0xffffffffu, 0.0f, 1); (void)_bad_shfl;"),
        "R1_SHFL_FORBIDDEN")
    add("M04_INJECT_BALLOT",
        _mutate_kernel(clean_src, "const int k4 = tid & 3;",
                       "const int k4 = tid & 3;\n    unsigned _bad_bal = __ballot_sync(0xffffffffu, tid < 8); (void)_bad_bal;"),
        "R1_BALLOT_FORBIDDEN")
    add("M05_INJECT_ATOMIC",
        _mutate_kernel(clean_src, "const int k4 = tid & 3;",
                       "const int k4 = tid & 3;\n    atomicAdd(&sg_out[0], 1.0f);"),
        "R1_ATOMIC_FORBIDDEN")
    add("M06_INJECT_INLINE_ASM",
        _mutate_kernel(clean_src, "const int k4 = tid & 3;",
                       "const int k4 = tid & 3;\n    asm volatile(\"\" ::: \"memory\");"),
        "R1_INLINE_ASM_FORBIDDEN")

    union_decl = """    __shared__ union {
        struct { float s256[256]; float sw8[8]; } sg;
        uint32_t sx[512];
        unsigned int sr[4][64];
    } sm;"""
    split_decl = """    __shared__ float s256[256];
    __shared__ float sw8[8];
    __shared__ uint32_t sx[512];
    __shared__ unsigned int sr[4][64];"""
    add("M07_UNION_SPLIT",
        _mutate_kernel(clean_src, union_decl, split_decl),
        "R1_UNION_SMEM_BAD")
    add("M08_SMEM_OVER_2048",
        _mutate_kernel(_mutate_kernel(clean_src, "uint32_t sx[512];", "uint32_t sx[600];") or "",
                       "sizeof(sm) <= 2048", "sizeof(sm) <= 4096"),
        "R1_SMEM_EXCEEDS_2048")
    add("M09_DROP_STATIC_ASSERT",
        _mutate_kernel(clean_src,
                       'static_assert(sizeof(sm) <= 2048, "router preq smem must fit 4-Cluster budget");',
                       ""),
        "R1_SMEM_STATIC_ASSERT_MISSING")
    add("M10_LOCAL_ARRAY",
        _mutate_kernel(clean_src, "const int k4 = tid & 3;",
                       "const int k4 = tid & 3;\n    float _bad_local[4]; _bad_local[0] = 0.0f; (void)_bad_local;"),
        "R1_LOCAL_ARRAY_FORBIDDEN")
    add("M11_DROP_SH_GATE_SMEM",
        _mutate_kernel(clean_src,
                       "imma_block_sum_f_256_smem(acc, sm.sg.s256, sm.sg.sw8)",
                       "imma_block_sum_f_256_shfl(acc, sm.sg.sw8)"),
        "R1_SH_GATE_SMEM_REDUCE_MISSING")
    add("M12_BLK_EQ_0",
        _mutate_kernel(clean_src, "if (blk < rows) {", "if (blk == 0) {"),
        "R1_SH_GATE_BLK_DIST_MISSING")
    add("M13_DROP_PADDING",
        _mutate_kernel(clean_src, "0x80808080u", "0u", count=4),
        "R1_PADDING_MISSING")
    add("M14_DEQUANT_CONST_BAD",
        _mutate_kernel(clean_src, "2048u * 16384u", "2048u * 8192u", count=4),
        "R1_DEQUANT_CONST_BAD")
    add("M15_DROP_X_SCALES_PARAM",
        _mutate_kernel(clean_src, "    const float* __restrict__ x_scales,\n", ""),
        "R1_KERNEL_PARAMS_BAD")
    add("M16_ALL_SYNCS_GONE",
        clean_src.replace("__syncthreads();", ";"),
        "R1_SYNC_COUNT_LOW")
    add("M17_UNION_SR_RENAMED",
        _mutate_kernel(clean_src, "unsigned int sr[4][64];", "unsigned int sr_bad[4][64];"),
        "R1_UNION_FIELD_MISSING")
    add("M18_PHASE0_SYNC_GONE",
        _mutate_kernel(clean_src, "        if (tid == 0) sg_out[blk] = tot;\n    }\n    __syncthreads();",
                       "        if (tid == 0) sg_out[blk] = tot;\n    }\n"),
        "R1_PHASE0_SYNC_MISSING")

    # ---- Wave X32-B 4-Cluster pre-sync Phase 1 mutants ----
    add("M19_PRELOOP_WV_FORBIDDEN",
        _mutate_kernel(clean_src, "#pragma unroll 1\n    for (int p = 0; p < 4; ++p) {",
                       "    uint4 wv = wp[size_t(k_sub) * 256u];\n#pragma unroll 1\n    for (int p = 0; p < 4; ++p) {"),
        "R1_PRELOOP_WV_FORBIDDEN")
    add("M20_RESTORE_DOUBLE_BUFFER",
        _mutate_kernel(clean_src,
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];",
                       "        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);\n"
                       "        if (p + 1 < 4) wv_nxt = wp[(size_t(p + 1) * 8u + size_t(k_sub)) * 256u];"),
        "R1_LEGACY_WV_NXT_FORBIDDEN")
    add("M21_DROP_DP4A_PREF_PREFIX",
        _mutate_kernel(clean_src, "const uint4 wv_pref = wp[", "const uint4 wv_cur = wp["),
        "R1_WV_PREF_MISSING")
    add("M22_WRONG_PREF_INDEX",
        _mutate_kernel(clean_src,
                       "wp[(size_t(p) * 8u + size_t(k_sub)) * 256u]",
                       "wp[(size_t(p) * 4u + size_t(k_sub)) * 256u]"),
        "R1_PREFETCH_INDEX_BAD")
    add("M23_LOAD_AFTER_SYNC",
        _mutate_kernel(clean_src,
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];\n        __syncthreads();",
                       "        __syncthreads();\n"
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];"),
        "R1_PREFETCH_AFTER_SYNC")
    add("M24_LOAD_BEFORE_STAGING",
        _mutate_kernel(clean_src,
                       "    for (int p = 0; p < 4; ++p) {\n        if (q_row < rows) {",
                       "    for (int p = 0; p < 4; ++p) {\n"
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];\n"
                       "        if (q_row < rows) {"),
        "R1_PREFETCH_ORDER_BAD")
    add("M25_DP4A_OFFSET_WRONG",
        _mutate_kernel(clean_src, "acc0 = __dp4a(wv_pref.w, xp0[12],  acc0);",
                       "acc0 = __dp4a(wv_pref.w, xp0[13],  acc0);"),
        "R1_DP4A_SEQUENCE_BAD")
    add("M26_DROP_LOOP_WAR_SYNC",
        _mutate_kernel(clean_src,
                       "        if (p + 1 < 4) {\n            __syncthreads();\n        }",
                       ""),
        "R1_LOOP_WAR_SYNC_MISSING")
    add("M27_LOOP_WAR_COND_WRONG",
        _mutate_kernel(clean_src,
                       "        if (p + 1 < 4) {\n            __syncthreads();\n        }",
                       "        if (p + 1 < 3) {\n            __syncthreads();\n        }"),
        "R1_LOOP_WAR_SYNC_MISSING")
    add("M28_DROP_LOOP_RAW_SYNC",
        _mutate_kernel(clean_src,
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];\n        __syncthreads();",
                       "        const uint4 wv_pref = wp[(size_t(p) * 8u + size_t(k_sub)) * 256u];"),
        "R1_LOOP_RAW_SYNC_MISSING")
    add("M29_WV_NXT_RENAME",
        clean_src.replace("wv_pref", "wv_nxt"),
        "R1_LEGACY_WV_NXT_FORBIDDEN")

    # ---- env function (default ON + fail closed) ----
    add("M30_ENV_VAR_WRONG",
        _mutate_fn(clean_src, ENV_FN_NAME, f'"{ENV_VAR}"', '"HERD_WRONG_ENV"', count=2),
        "R1_ENV_VAR_MISSING")
    add("M31_ENV_DEFAULT_FALSE",
        _mutate_fn(clean_src, ENV_FN_NAME,
                   "if (!v || v[0] == '\\0') return true;",
                   "if (!v || v[0] == '\\0') return false;"),
        "R1_ENV_DEFAULT_TRUE_MISSING")
    add("M32_ENV_ZERO_RETURNS_TRUE",
        _mutate_fn(clean_src, ENV_FN_NAME,
                   "if (v[0] == '0' && v[1] == '\\0') return false;",
                   "if (v[0] == '0' && v[1] == '\\0') return true;"),
        "R1_ENV_ZERO_FALSE_MISSING")
    add("M33_ENV_ONE_MISSING",
        _mutate_fn(clean_src, ENV_FN_NAME,
                   "if (v[0] == '1' && v[1] == '\\0') return true;",
                   "if (v[0] == '9' && v[1] == '\\0') return true;"),
        "R1_ENV_ONE_TRUE_MISSING")
    add("M34_ENV_NO_ABORT",
        _mutate_fn(clean_src, ENV_FN_NAME, "        std::abort();\n", ""),
        "R1_ENV_ABORT_MISSING")
    add("M35_ENV_NO_STDERR",
        _mutate_fn(clean_src, ENV_FN_NAME, "std::fprintf(stderr,", "std::fprintf(stdout,"),
        "R1_ENV_STDERR_DIAG_MISSING")

    # ---- host dispatch ----
    add("M36_HOST_DROP_ENV_CALL",
        _mutate_fn(clean_src, HOST_FN_NAME, "musa_router_preq_4c_enabled()", "true"),
        "R1_HOST_ENV_GATE_MISSING")
    add("M37_HOST_DROP_QUANT",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "if (!imma_quant_compact_u8(xn, nullptr, 2048, rows, x_scratch, x_scratch_bytes, stream, &qcx)) return false;",
                   "ImmaCompactX qcx{};"),
        "R1_HOST_QUANT_MISSING")
    add("M38_HOST_DROP_TRUE_LAUNCH",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "imma_u8_router_shgate_preq_r4_kernel<true>",
                   "imma_u8_router_shgate_preq_r4_kernel_BAD"),
        "R1_HOST_KERNEL_TRUE_LAUNCH_MISSING")
    add("M39_HOST_DROP_FALSE_LAUNCH",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "imma_u8_router_shgate_preq_r4_kernel<false>",
                   "imma_u8_router_shgate_preq_r4_kernel_BAD"),
        "R1_HOST_KERNEL_FALSE_LAUNCH_MISSING")
    add("M40_HOST_GRID_WRONG",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "dim3(grid_x, unsigned((rows + 3) / 4))", "dim3(grid_x, 1u)"),
        "R1_HOST_GRID_BAD")
    add("M41_HOST_BLOCK_WRONG",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "unsigned((rows + 3) / 4)), 256, 0, s>>>",
                   "unsigned((rows + 3) / 4)), 128, 0, s>>>"),
        "R1_HOST_BLOCK_BAD")
    add("M42_HOST_DROP_OUT_CX",
        _mutate_fn(clean_src, HOST_FN_NAME, "if (out_cx) *out_cx = qcx;", ""),
        "R1_HOST_OUT_CX_MISSING")
    add("M43_HOST_LEGACY_FAST_R4_BROKEN",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "imma_u8_router_shgate_fast_rN_kernel<true, 4>",
                   "imma_u8_router_shgate_fast_rN_kernel<true, 2>"),
        "R1_LEGACY_FAST_R4_MISSING")
    add("M44_HOST_LEGACY_INLINE_R1_BROKEN",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "imma_u8_router_shgate_inline_r1_kernel<true>",
                   "imma_u8_router_shgate_inline_r1_kernel_BAD"),
        "R1_LEGACY_INLINE_R1_MISSING")
    add("M45_HOST_DROP_ROWS_GT1",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "rows > 1 && musa_router_preq_4c_enabled()",
                   "musa_router_preq_4c_enabled()"),
        "R1_HOST_ROWS_GT1_MISSING")
    add("M46_HOST_LEGACY_FAST_R2_BROKEN",
        _mutate_fn(clean_src, HOST_FN_NAME,
                   "imma_u8_router_shgate_fast_rN_kernel<false, 2>",
                   "imma_u8_router_shgate_fast_rN_kernel<false, 4>"),
        "R1_LEGACY_FAST_R2_MISSING")
    return muts


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWaveX32BRouterPreq4CDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = HIP.read_text(encoding="utf-8")

    def test_r1_live_static_contract(self) -> None:
        errs = audit_r1(self.hip_src, check_smem_compile=True)
        if errs:
            msg = "\n".join(f"  {rid}: {detail}" for rid, detail in errs)
            self.fail(f"R1 static contract violations on live imma_repack.hip ({len(errs)}):\n{msg}")

    def test_r2_env_default_on_fail_closed_cct(self) -> None:
        ok, msg = run_env_cct()
        self.assertTrue(ok, msg)

    def test_r3_fiber_0ulp_oracle_presync_load(self) -> None:
        exe, out, err = run_r3_oracle()
        if err:
            self.fail(err)
        self.assertIsNotNone(exe, f"oracle did not build:\n{out}\n{err}")
        self.assertIn("X32B_ORACLE_OK", out, f"oracle run failed:\n{out}")
        self.assertTrue(out.startswith("rc=0"), f"oracle nonzero rc:\n{out}")

    def test_r4_single_fault_mutants_killed(self) -> None:
        clean_errs = audit_r1(CLEAN_FIXTURE, check_smem_compile=False)
        self.assertEqual(clean_errs, [], f"clean canonical fixture must pass audit: {clean_errs}")
        muts = build_mutants(CLEAN_FIXTURE)
        self.assertGreaterEqual(len(muts), 30)
        escaped = []
        for name, mutated, expected in muts:
            need_smem = name == "M08_SMEM_OVER_2048"
            ids = [rid for rid, _ in audit_r1(mutated, check_smem_compile=need_smem)]
            if expected not in ids:
                escaped.append((name, expected, ids[:8]))
        self.assertEqual(escaped, [], f"mutants escaped audit ({len(escaped)}): {escaped}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
