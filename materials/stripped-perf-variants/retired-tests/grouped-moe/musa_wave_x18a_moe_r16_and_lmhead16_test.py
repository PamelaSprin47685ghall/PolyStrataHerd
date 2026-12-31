"""Wave X18-A Independent Adversarial TDD RED Test Suite.

Ordered Requirement List (N = 4):
  R1_MOE_R16_DEDUP_GU_DOWN_SMEM_AND_128BIT_UB_FREE_CONTRACT
  R2_U3_LMHEAD_ARGMAX_ROWS16_AND_R8_GRIDY2_DISPATCH
  R3_CPP20_128BIT_DEDUP_PACK_UNPACK_AND_R16_DISPATCH_ORACLE
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

CCT coordinates (Algorithm G axes):
  - Kernel axis: legacy R4/8 untouched vs new dedicated R16 GU/DOWN
  - SMEM axis: ids[128] in union + separate s_sel, raw total <=2240 B (GU) / <=1800 B (DOWN)
  - Pack axis: 128-bit dst_lo/hi (GU also tok_lo/hi), no raw (cnt*8)/(off*8) 64-bit shifts
  - Scratch axis: imma_moe_h_preq_scratch >=128 KiB, U3 lm_head rows 9..16 scratch <=917504 B
  - Dispatch axis: use_dedup n<=16 -> imma_launch_moe_dedup_r16; U3 lm_head rows>8 -> r8 grid.y=2 (never 4-pass split4)

Pure CPU (g++ -std=c++20 real-extracted C++20 helpers with UBSan + g++ sizeof SMEM harness +
12 surgical single-fault mutants). Never touches remote GPU, never modifies source files.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Callable, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x18a_qa_cache"

LEGACY_GU = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
LEGACY_DN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
GU16 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
DN16 = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
LAUNCH16 = "imma_launch_moe_dedup_r16"
LMHEAD = "imma_u3_lmhead_argmax"
LMHEAD_R8 = "imma_u3_g256_dense_r8_argmax_kernel"
PACK_PUT = "u4_r16_pack_put"
PACK_GET = "u4_r16_pack_get16"

GU_SMEM_BUDGET = 2240
DN_SMEM_BUDGET = 1800


# =============================================================================
# Source parsing helpers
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


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i


def extract_plain_fn(clean: str, name: str) -> Optional[str]:
    """Extract `... name(...) [noexcept] { ... }` full definition including return type."""
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1:]
        mm = re.match(r"\s*(?:noexcept\s*)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        return clean[st:bend + 1]
    return None


def extract_template_fn(clean: str, name: str) -> Optional[str]:
    """Extract `template <...> ... name(...) { ... }` full definition."""
    pat = re.compile(
        r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*"
        r"[^{;]*\b" + re.escape(name) + r"\s*\("
    )
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart:bend + 1]
    return None


def extract_global_fn(clean: str, name: str) -> Optional[str]:
    """Extract non-template `__global__ ... name(...) { ... }` full definition."""
    for m in re.finditer(r"\b__global__\b", clean):
        brace = clean.find("{", m.start())
        if brace < 0:
            break
        header = clean[m.start():brace]
        if ";" in header:
            continue
        if not re.search(r"\b" + re.escape(name) + r"\s*\(", header):
            continue
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[m.start():bend + 1]
    return None


def extract_kernel_any(clean: str, name: str) -> Optional[str]:
    return extract_template_fn(clean, name) or extract_global_fn(clean, name)


def list_shared_decl_spans(kernel_body: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    idx = 0
    n = len(kernel_body)
    while True:
        m = re.search(r"\b__shared__\b", kernel_body[idx:])
        if not m:
            break
        start = idx + m.start()
        j = start + len("__shared__")
        depth = 0
        while j < n:
            c = kernel_body[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            j += 1
        if j < n and kernel_body[j] == ";":
            spans.append((start, j + 1))
            idx = j + 1
        else:
            break
    return spans


def extract_shared_decls_from_kernel(kernel_body: str) -> List[str]:
    return [kernel_body[a:b] for a, b in list_shared_decl_spans(kernel_body)]


def shared_var_name(decl: str) -> Optional[str]:
    s = re.sub(r"\b__shared__\b", " ", decl).strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    shell_chars: List[str] = []
    depth = 0
    for ch in s:
        if ch == "{":
            depth += 1
            shell_chars.append(" ")
            continue
        if ch == "}":
            depth -= 1
            shell_chars.append(" ")
            continue
        if depth == 0:
            shell_chars.append(ch)
    shell = "".join(shell_chars)
    shell = re.sub(r"\balignas\s*\([^)]*\)", " ", shell)
    if "[" in shell:
        pre = shell.split("[", 1)[0]
        ids = re.findall(r"[A-Za-z_]\w*", pre)
        nm = ids[-1] if ids else None
    else:
        ids = re.findall(r"[A-Za-z_]\w*", shell)
        nm = ids[-1] if ids else None
    if nm in {None, "struct", "union", "class", "enum", "const", "unsigned", "int", "float"}:
        return None
    return nm


# =============================================================================
# C++ compile/run helpers
# =============================================================================

def compile_cpp(source: str, tag: str, extra_flags: Optional[Sequence[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    fl = list(extra_flags or [])
    key = hashlib.sha256(("|".join([tag, " ".join(fl), source])).encode()).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exe = _CACHE_DIR / f"{tag}_{key}"
    if exe.exists():
        return exe, ""
    src_file = _CACHE_DIR / f"{tag}_{key}.cpp"
    src_file.write_text(source)
    cmd = ["g++", "-std=c++20", "-O2", *fl, str(src_file), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr
    return exe, ""


SMEM_HARNESS_TEMPLATE = r"""
#include <cstdint>
#include <cstddef>
#include <cstdio>
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::int32_t;
using std::uint64_t;
using std::size_t;

union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };
constexpr int kSubR = 2;
constexpr int kSxWords = 512;
constexpr int kMaxSlots = 128;

int main() {
__DECLS__
    unsigned long long total = 0;
__SUMS__
    std::printf("SMEM_TOTAL %llu\n", total);
    return 0;
}
"""


def build_smem_harness(decls: List[str]) -> Tuple[Optional[str], str]:
    names: List[str] = []
    cleaned: List[str] = []
    for d in decls:
        nm = shared_var_name(d)
        if not nm:
            return None, f"cannot determine variable name in declaration: {d[:120]}"
        names.append(nm)
        cleaned.append("    " + re.sub(r"\b__shared__\b", " ", d).strip())
    decls_cpp = "\n".join(cleaned)
    sums = "\n".join(
        f'    total += sizeof({nm}); std::printf("SMEM_VAR {nm} %zu\\n", sizeof({nm}));'
        for nm in names
    )
    cpp = SMEM_HARNESS_TEMPLATE.replace("__DECLS__", decls_cpp).replace("__SUMS__", sums)
    return cpp, ""


# =============================================================================
# R1 audit: MoE R16 dedup GU/DOWN + preq scratch 128 KiB + dispatch
# =============================================================================

def _check_r16_kernel(kbody: str, tag: str, errs: List[Tuple[str, str]]) -> None:
    is_gu = (tag == "GU")
    budget = GU_SMEM_BUDGET if is_gu else DN_SMEM_BUDGET
    key = f"R1_{tag}_R16"
    buf_name = "sx" if is_gu else "sh"

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kbody):
        errs.append((f"{key}_LAUNCH_BOUNDS_MISSING", f"{tag} R16 kernel must declare __launch_bounds__(256, 4)"))

    km = re.search(r"kMaxSlots\s*=\s*(128u?|16u?\s*\*\s*8u?|kR\s*\*\s*8u?)\b", kbody)
    if not km:
        errs.append((f"{key}_KMAXSLOTS_128_MISSING", f"{tag} R16 kernel must set kMaxSlots = 128"))
    elif km.group(1).startswith("kR") and not re.search(r"kR\s*=\s*16\b", kbody):
        errs.append((f"{key}_KMAXSLOTS_128_MISSING", f"{tag} R16 kernel kMaxSlots = kR * 8 without kR = 16"))

    decls = extract_shared_decls_from_kernel(kbody)
    if not decls:
        errs.append((f"{key}_SMEM_DECLS_MISSING", f"no __shared__ declarations found in {tag} R16 kernel"))
    else:
        ids_in_union = False
        standalone_ids = False
        s_sel_separate = False
        for d in decls:
            has_ids = bool(re.search(r"\bids\s*\[", d))
            has_union = bool(re.search(r"\bunion\b", d))
            has_buf = bool(re.search(r"\b" + buf_name + r"\s*\[", d))
            if has_ids:
                if has_union and has_buf:
                    ids_in_union = True
                else:
                    standalone_ids = True
            if re.search(r"\bs_sel\b", d) and not has_ids and not has_union:
                s_sel_separate = True
        if standalone_ids or not ids_in_union:
            errs.append((f"{key}_IDS_NOT_IN_UNION",
                         f"{tag} R16 `ids[128]` must be merged inside the `{buf_name}` union (not a standalone array)"))
        if not re.search(r"\bids\s*\[\s*(?:kMaxSlots|128)\s*\]", kbody):
            errs.append((f"{key}_IDS_NOT_IN_UNION", f"{tag} R16 union must declare `ids[kMaxSlots]` (128 entries)"))
        if not s_sel_separate:
            errs.append((f"{key}_SEL_NOT_SEPARATE",
                         f"{tag} R16 missing separate `__shared__ struct ... s_sel` declaration"))

        cpp, cerr = build_smem_harness(decls)
        if cpp is None:
            errs.append((f"{key}_SMEM_HARNESS_FAILED", cerr))
        else:
            exe, gerr = compile_cpp(cpp, f"x18a_smem_{tag.lower()}")
            if exe is None:
                errs.append((f"{key}_SMEM_HARNESS_FAILED", f"g++ sizeof harness failed: {gerr[:600]}"))
            else:
                r = subprocess.run([str(exe)], capture_output=True, text=True)
                if r.returncode != 0:
                    errs.append((f"{key}_SMEM_HARNESS_FAILED",
                                 f"harness rc={r.returncode}: {r.stderr[:300]}"))
                else:
                    mt = re.search(r"SMEM_TOTAL\s+(\d+)", r.stdout)
                    if not mt:
                        errs.append((f"{key}_SMEM_HARNESS_FAILED", f"missing SMEM_TOTAL: {r.stdout[:200]}"))
                    else:
                        total = int(mt.group(1))
                        if total > budget:
                            errs.append((f"{key}_SMEM_OVER_BUDGET",
                                         f"{tag} R16 raw SMEM total={total} B > budget {budget} B "
                                         f"({r.stdout.strip()[:200]})"))

    if re.search(r"__shfl_", kbody):
        errs.append((f"{key}_SHFL_FORBIDDEN", f"{tag} R16 kernel must be 0-__shfl"))

    if is_gu and "sigmoidf_fast" not in kbody:
        errs.append((f"{key}_SIGMOIDF_FAST_MISSING", "GU R16 kernel must use SFU sigmoidf_fast"))

    for nm in ("dst_lo", "dst_hi"):
        if not re.search(r"\buint64_t\b[^;]*\b" + nm + r"\b", kbody):
            errs.append((f"{key}_128BIT_PACK_MISSING", f"{tag} R16 kernel missing uint64_t {nm}"))
    if is_gu:
        for nm in ("tok_lo", "tok_hi"):
            if not re.search(r"\buint64_t\b[^;]*\b" + nm + r"\b", kbody):
                errs.append((f"{key}_128BIT_PACK_MISSING", f"GU R16 kernel missing uint64_t {nm}"))
    if re.search(r"\bdst_pack\b", kbody):
        errs.append((f"{key}_64BIT_PACK_FORBIDDEN", f"{tag} R16 kernel still uses single 64-bit dst_pack"))
    if is_gu and re.search(r"\btok_pack\b", kbody):
        errs.append((f"{key}_64BIT_PACK_FORBIDDEN", "GU R16 kernel still uses single 64-bit tok_pack"))

    for pat, desc in [
        (r"<<\s*\(\s*cnt\s*\*\s*8\s*\)", "<< (cnt * 8)"),
        (r">>\s*\(\s*cnt\s*\*\s*8\s*\)", ">> (cnt * 8)"),
        (r"<<\s*\(\s*off\s*\*\s*8\s*\)", "<< (off * 8)"),
        (r">>\s*\(\s*off\s*\*\s*8\s*\)", ">> (off * 8)"),
    ]:
        if re.search(pat, kbody):
            errs.append((f"{key}_UNGUARDED_SHIFT",
                         f"{tag} R16 kernel contains unguarded 64-bit shift `{desc}` (cnt/off >= 8 is C++ UB)"))
            break


def audit_r1(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)

    # --- Legacy R4/8 GU kernel must remain untouched ---
    leg_gu = extract_template_fn(clean, LEGACY_GU)
    if leg_gu is None:
        errs.append(("R1_LEGACY_GU_KERNEL_MISSING", f"{LEGACY_GU} not found"))
    else:
        if not re.search(r"static_assert\s*\(\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)", leg_gu):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_GU} lost `static_assert(R == 4 || R == 8)`"))
        if not re.search(r"kMaxSlots\s*=\s*R\s*\*\s*8", leg_gu):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_GU} lost `kMaxSlots = R * 8`"))
        if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*s_ti_u\s*\)\s*==", leg_gu):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_GU} lost `static_assert(sizeof(s_ti_u) == ...)`"))

    # --- Legacy R4/8 DOWN kernel must remain untouched ---
    leg_dn = extract_template_fn(clean, LEGACY_DN)
    if leg_dn is None:
        errs.append(("R1_LEGACY_DOWN_KERNEL_MISSING", f"{LEGACY_DN} not found"))
    else:
        if not re.search(r"static_assert\s*\(\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)", leg_dn):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_DN} lost `static_assert(R == 4 || R == 8)`"))
        if not re.search(r"kMaxSlots\s*=\s*R\s*\*\s*8", leg_dn):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_DN} lost `kMaxSlots = R * 8`"))
        if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*s_ti_u\s*\)\s*==", leg_dn):
            errs.append(("R1_LEGACY_RN_STATIC_ASSERT_CHANGED",
                         f"legacy {LEGACY_DN} lost `static_assert(sizeof(s_ti_u) == ...)`"))

    # --- New dedicated R16 GU/DOWN kernels ---
    gu16 = extract_template_fn(clean, GU16)
    if gu16 is None:
        errs.append(("R1_GU_R16_KERNEL_MISSING", f"{GU16} not found"))
    else:
        _check_r16_kernel(gu16, "GU", errs)

    dn16 = extract_template_fn(clean, DN16)
    if dn16 is None:
        errs.append(("R1_DOWN_R16_KERNEL_MISSING", f"{DN16} not found"))
    else:
        _check_r16_kernel(dn16, "DOWN", errs)

    # --- imma_moe_h_preq_scratch must grow to >= 128 KiB (n=16 => tot_h=144 rows x 520 B = 74,880 B) ---
    preq = extract_plain_fn(clean, "imma_moe_h_preq_scratch")
    if preq is None:
        errs.append(("R1_PREQ_BUF_MISSING", "imma_moe_h_preq_scratch not found"))
    else:
        bad64 = re.search(r"size_t\s*\(\s*64\s*\)\s*<<\s*10", preq)
        has128 = re.search(
            r"(?:size_t\s*\(\s*128\s*\)\s*(?:<<\s*10|\*\s*1024)|128u?\s*\*\s*1024u?|size_t\s*\(\s*131072\s*\)|131072)",
            preq)
        if bad64 or not has128:
            errs.append(("R1_PREQ_BUF_TOO_SMALL",
                         "imma_moe_h_preq_scratch must allocate >= 128 KiB (found 64 KiB allocation)"
                         if bad64 else
                         "imma_moe_h_preq_scratch missing >=128 KiB cudaMalloc size expression"))

    # --- imma_u4_moe_decode: use_dedup relaxed to n <= 16 and dispatches R16 ---
    dec = extract_plain_fn(clean, "imma_u4_moe_decode")
    if dec is None:
        errs.append(("R1_MOE_DECODE_MISSING", "imma_u4_moe_decode not found"))
    else:
        md = re.search(r"\bbool\s+use_dedup\s*=\s*([^;]+);", dec)
        if md is None:
            errs.append(("R1_USE_DEDUP_N16_MISSING", "use_dedup assignment not found in imma_u4_moe_decode"))
        elif not re.search(r"n\s*<=\s*16\b", md.group(1)):
            errs.append(("R1_USE_DEDUP_N16_MISSING",
                         f"use_dedup must be relaxed to n <= 16; got `{' '.join(md.group(1).split())[:140]}`"))
        if not re.search(r"\b" + re.escape(LAUNCH16) + r"\s*\(", dec):
            errs.append(("R1_R16_DISPATCH_MISSING",
                         "imma_u4_moe_decode must dispatch n > 8 to imma_launch_moe_dedup_r16(...)"))

    # --- imma_launch_moe_dedup_r16 launcher completeness ---
    launcher = extract_template_fn(clean, LAUNCH16) or extract_plain_fn(clean, LAUNCH16)
    if launcher is None:
        errs.append(("R1_R16_LAUNCHER_MISSING", f"{LAUNCH16} implementation not found"))
    else:
        for needle, desc in [
            ("imma_u4_route_top8_batch_kernel", "inline route top-8 launch"),
            (GU16, "GU R16 kernel launch"),
            ("imma_u4_quant_h512_batch_kernel", "h512 prequant launch"),
            (DN16, "DOWN R16 kernel launch"),
        ]:
            if needle not in launcher:
                errs.append(("R1_R16_LAUNCHER_INCOMPLETE",
                             f"{LAUNCH16} missing {desc} (`{needle}`)"))

    return errs


# =============================================================================
# R2 audit: U3 lm_head rows <= 16 + r8 grid.y=2 (2-pass, never 4-pass split4)
# =============================================================================

def _cond_gates_rows_le_8(lm: str, cond: str) -> bool:
    if re.search(r"rows\s*<=\s*8\b", cond):
        return True
    # Follow simple local bool variable assignments (e.g. `const bool use_split4 = rows <= 4 || (rows <= 8 && ...)`).
    for idm in re.finditer(r"\b[A-Za-z_]\w*\b", cond):
        var = idm.group(0)
        if var in {"rows", "true", "false", "if", "return"}:
            continue
        am = re.search(r"\b" + re.escape(var) + r"\s*=\s*([^;]+);", lm)
        if am and re.search(r"rows\s*<=\s*8\b", am.group(1)):
            return True
    return False


def _find_if_condition_before(src: str, pos: int) -> Optional[str]:
    best: Optional[str] = None
    for im in re.finditer(r"\bif\s*\(", src[:pos]):
        op = src.find("(", im.start())
        if op < 0:
            continue
        cp = find_matching(src, op, "(", ")")
        if cp < 0 or cp >= pos:
            continue
        if re.fullmatch(r"\s*\{?\s*", src[cp + 1:pos]):
            best = src[op + 1:cp]
    if best is not None:
        return best
    # Wave X25-B nested layout: `if (rows <= 4 || split4) { if (rows > 4 && swizzle) { ... } else { rN<4> } }`
    for im in re.finditer(r"\bif\s*\(", src[:pos]):
        op = src.find("(", im.start())
        if op < 0:
            continue
        cp = find_matching(src, op, "(", ")")
        if cp < 0 or cp >= pos:
            continue
        ob = src.find("{", cp + 1)
        if ob < 0 or ob >= pos:
            continue
        cb = find_matching(src, ob, "{", "}")
        if cb > pos and re.search(r"\belse\s*\{\s*$", src[ob + 1:pos]):
            best = src[op + 1:cp]
    return best


def audit_r2(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)
    lm = extract_plain_fn(clean, LMHEAD)
    if lm is None:
        errs.append(("R2_LMHEAD_FN_MISSING", f"{LMHEAD} not found"))
        return errs

    # 1. Guard must accept rows 1..16 (not 1..8).
    mg = re.search(r"rows\s*<\s*1\s*\|\|\s*rows\s*>\s*(\d+)", lm)
    if not mg:
        errs.append(("R2_LMHEAD_ROWS16_MISSING", "could not find `rows < 1 || rows > N` guard in imma_u3_lmhead_argmax"))
    elif int(mg.group(1)) != 16:
        errs.append(("R2_LMHEAD_ROWS16_MISSING",
                     f"imma_u3_lmhead_argmax still caps rows at {mg.group(1)} (expected 16): `{mg.group(0)}`"))

    # 2. Wave X19-C update: real S80 ELF proved r8_argmax is V=129 (0.5-Cluster, ~9.5ms at rows=16)
    # while rN<4> split4 is V=62/64 (2-Cluster, ~2.2ms). Thus rN<4> now handles rows<=16 when split4
    # is enabled, and r8_argmax grid.y=(rows+7)/8 stays the else-branch when split4 is disabled.
    m4list = list(re.finditer(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>", lm))
    if not m4list:
        errs.append(("R2_LMHEAD_ROWS16_SPLIT4_MISROUTE",
                     "fallback rN<4> kernel launch missing from imma_u3_lmhead_argmax"))
    else:
        cond = _find_if_condition_before(lm, m4list[-1].start())
        if cond is None:
            errs.append(("R2_LMHEAD_ROWS16_SPLIT4_MISROUTE",
                         "could not find gating `if (...)` directly before rN<4> (split4) launch"))
        elif not (_cond_gates_rows_le_8(lm, cond) or
                  re.search(r"rows\s*<=\s*4\s*\|\|\s*imma_musa_u3_lmhead_r8_split4_enabled\s*\(\s*\)", cond)):
            errs.append(("R2_LMHEAD_ROWS16_SPLIT4_MISROUTE",
                         f"rN<4> (split4) gate must check rows<=4 || split4_enabled (or rows<=8); got `{' '.join(cond.split())[:140]}`"))

    r8launch = re.search(
        r"imma_u3_g256_dense_r8_argmax_kernel\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*"
        r"unsigned\s*\(\s*\(\s*rows\s*\+\s*7\s*\)\s*/\s*8\s*\)\s*\)", lm)
    if not r8launch:
        r8launch = re.search(
            r"imma_u3_g256_dense_r8_argmax_kernel\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*blocks\s*\)\s*,\s*"
            r"unsigned\s*\(\s*\(\s*rows\s*\+\s*7\s*\)\s*>>\s*3\s*\)\s*\)", lm)
    if not r8launch:
        errs.append(("R2_LMHEAD_ROWS16_R8_GRIDY2_MISSING",
                     "missing imma_u3_g256_dense_r8_argmax_kernel launch with grid.y=(rows+7)/8"))
    elif m4list and r8launch.start() < m4list[-1].start():
        errs.append(("R2_LMHEAD_ROWS16_R8_GRIDY2_MISSING",
                     "r8_argmax (2-pass) launch must be the else-branch after rN<4> fallback"))

    # Existing 5..8 fast branches must stay gated to rows <= 8 (must not swallow 9..16 with incompatible kernels).
    if not re.search(r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*imma_musa_u3_lmhead_r8_32row_enabled", lm):
        errs.append(("R2_LMHEAD_R8_FAST_BRANCH_GUARD_CHANGED",
                     "r8_32row fast branch must stay gated to rows in [5..8]"))
    if not re.search(r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*imma_musa_u3_lmhead_r8_16row_enabled", lm):
        errs.append(("R2_LMHEAD_R8_FAST_BRANCH_GUARD_CHANGED",
                     "r8_16row fast branch must stay gated to rows in [5..8]"))

    # 3. r8 kernel must slice rows by blockIdx.y * 8 (grid.y=2 valid for rows 9..16).
    r8k = extract_global_fn(clean, LMHEAD_R8)
    if r8k is None:
        errs.append(("R2_R8_KERNEL_MISSING", f"{LMHEAD_R8} not found"))
    else:
        if "blockIdx.y" not in r8k or not re.search(r"total_rows\s*-\s*row_base", r8k):
            errs.append(("R2_R8_KERNEL_GRIDY_MISSING",
                         f"{LMHEAD_R8} must slice rows via blockIdx.y*8 with rem=min(8, total_rows-row_base)"))

    # 4. Scratch arithmetic oracle: work scratch = 1 MiB - 128 KiB = 917,504 B; rows 16 x n_out 248320 <= bound.
    def align16(x: int) -> int:
        return (x + 15) & ~15

    work_scratch = (1 << 20) - (128 << 10)
    if work_scratch != 917504:
        errs.append(("R2_SCRATCH_CONST_MISMATCH", f"work scratch arithmetic changed: {work_scratch}"))
    n_out = 248320
    n_in = 2048
    blocks = (n_out + 63) // 64
    for rows in range(1, 17):
        x_need = align16(rows * n_in) + align16(rows * 4) + align16(rows * 4)
        b_m = align16(rows * blocks * 4)
        b_i = align16(rows * blocks * 4)
        b_s = align16(rows * blocks * 4)
        tot = x_need + b_m + b_i + b_s
        if tot > work_scratch:
            errs.append(("R2_SCRATCH_BUDGET_EXCEEDED",
                         f"rows={rows} needs {tot} B > work scratch {work_scratch} B"))
    if not re.search(r"x_need\s*==\s*0\s*\|\|\s*x_need\s*\+\s*b_m\s*\+\s*b_i\s*\+\s*b_s\s*>\s*scratch_bytes", lm):
        errs.append(("R2_SCRATCH_GUARD_MISSING",
                     "imma_u3_lmhead_argmax missing `x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes` guard"))

    return errs


# =============================================================================
# R3: C++20 UBSan oracle for 128-bit pack/unpack + routing dedup scenarios
# =============================================================================

ORACLE_TEMPLATE = r"""
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include <utility>

#define __device__
#define __forceinline__ inline

using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::int32_t;
using std::uint64_t;

__HELPERS__

static inline void qa_put(uint64_t& lo, uint64_t& hi, int pos, uint64_t val) {
    __PUT_CALL__;
}
static inline uint32_t qa_get16(uint64_t lo, uint64_t hi, int off) {
    return uint32_t(__GET_CALL__);
}

static bool g_ok = true;
static int g_checks = 0;

static void check_eq(uint64_t got, uint64_t exp, const char* what) {
    ++g_checks;
    if (got != exp) {
        if (g_ok) std::printf("MISMATCH %s got=%llu exp=%llu\n", what,
                              (unsigned long long)got, (unsigned long long)exp);
        g_ok = false;
    }
}

static void verify_pairs(const std::vector<std::pair<int,int>>& v) {
    const int cnt = int(v.size());
    if (cnt < 1 || cnt > 16) { std::printf("BAD_CNT %d\n", cnt); g_ok = false; return; }
    uint64_t dlo = 0, dhi = 0, tlo = 0, thi = 0;
    qa_put(dlo, dhi, 0, uint64_t(v[0].first));
    qa_put(tlo, thi, 0, uint64_t(v[0].second));
    for (int c = 1; c < cnt; ++c) {
        qa_put(dlo, dhi, c, uint64_t(v[size_t(c)].first));
        qa_put(tlo, thi, c, uint64_t(v[size_t(c)].second));
    }
    if (cnt <= 8) {
        check_eq(dhi, 0ULL, "dst_hi_zero_le8");
        check_eq(thi, 0ULL, "tok_hi_zero_le8");
    }
    for (int off = 0; off < cnt; off += 2) {
        const uint32_t ds = qa_get16(dlo, dhi, off);
        const uint32_t ts = qa_get16(tlo, thi, off);
        check_eq(ds & 0xFFu, uint64_t(v[size_t(off)].first), "dst0");
        check_eq(ts & 0xFFu, uint64_t(v[size_t(off)].second), "tok0");
        if (off + 1 < cnt) {
            check_eq((ds >> 8) & 0xFFu, uint64_t(v[size_t(off + 1)].first), "dst1");
            check_eq((ts >> 8) & 0xFFu, uint64_t(v[size_t(off + 1)].second), "tok1");
        }
    }
}

static void ref_dedup(const std::vector<int>& ids, int n, int n_exp,
                      std::vector<std::vector<std::pair<int,int>>>& out) {
    out.assign(size_t(n_exp), {});
    for (int e = 0; e < n_exp; ++e) {
        int a = -1;
        for (int i = 0; i < n * 8; ++i) {
            if (ids[size_t(i)] == e) { a = i; break; }
        }
        if (a < 0) continue;
        int tok = a / 8;
        out[size_t(e)].push_back({a, tok});
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (ids[size_t(tn * 8 + s)] == e) {
                    out[size_t(e)].push_back({tn * 8 + s, tn});
                    break;
                }
            }
        }
    }
}

int main() {
    // Axis A: n in {9,12,15,16} x worst-case hot expert (cnt == n) + within-token duplicate routing.
    for (int n : {9, 12, 15, 16}) {
        for (int dup = 0; dup < 2; ++dup) {
            std::vector<int> ids(size_t(n * 8));
            for (int t = 0; t < n; ++t) {
                for (int s = 0; s < 8; ++s) {
                    ids[size_t(t * 8 + s)] = (dup && s == 5) ? (s - 2) : s;
                }
            }
            std::vector<std::vector<std::pair<int,int>>> out;
            ref_dedup(ids, n, 16, out);
            for (int e = 0; e < 16; ++e) {
                if (!out[size_t(e)].empty()) verify_pairs(out[size_t(e)]);
            }
            if (!dup) {
                for (int e = 0; e < 8; ++e) check_eq(out[size_t(e)].size(), uint64_t(n), "hot_expert_cnt");
            }
        }
        // Axis B: pseudo-random 64-expert routing, 25 trials.
        std::mt19937 rng(20261215u + unsigned(n));
        for (int trial = 0; trial < 25; ++trial) {
            std::vector<int> ids(size_t(n * 8));
            for (int i = 0; i < n * 8; ++i) ids[size_t(i)] = int(rng() % 64u);
            std::vector<std::vector<std::pair<int,int>>> out;
            ref_dedup(ids, n, 64, out);
            for (int e = 0; e < 64; ++e) {
                if (!out[size_t(e)].empty()) verify_pairs(out[size_t(e)]);
            }
        }
        // Axis C: shared expert split slots: sh_slots=(n+1)>>1, r0=2*by, cnt=min(2, n-r0).
        const int sh_slots = (n + 1) >> 1;
        for (int by = 0; by < sh_slots; ++by) {
            const int r0 = by * 2;
            const int cnt = (n - r0 < 2) ? (n - r0) : 2;
            std::vector<std::pair<int,int>> v;
            v.push_back({r0, r0});
            if (cnt >= 2) v.push_back({r0 + 1, r0 + 1});
            verify_pairs(v);
        }
    }
    // Axis D: explicit cnt coverage {1,2,7,8,9,15,16}.
    for (int cnt : {1, 2, 7, 8, 9, 15, 16}) {
        std::vector<std::pair<int,int>> v;
        for (int c = 0; c < cnt; ++c) v.push_back({(c * 3 + 1) % 127, c % 16});
        verify_pairs(v);
    }
    if (!g_ok) { std::printf("ORACLE_FAIL checks=%d\n", g_checks); return 1; }
    std::printf("ORACLE_OK checks=%d\n", g_checks);
    return 0;
}
"""


def audit_r3(raw_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_src)
    put_fn = extract_template_fn(clean, PACK_PUT) or extract_plain_fn(clean, PACK_PUT)
    get_fn = extract_template_fn(clean, PACK_GET) or extract_plain_fn(clean, PACK_GET)
    if put_fn is None or get_fn is None:
        missing = [n for n, f in ((PACK_PUT, put_fn), (PACK_GET, get_fn)) if f is None]
        errs.append(("R3_HELPER_EXTRACT_FAILED",
                     f"missing 128-bit pack/unpack helper function(s) in source: {missing}"))
        return errs

    sig_put = put_fn.split("{", 1)[0]
    sig_get = get_fn.split("{", 1)[0]
    put_ptr = bool(re.search(r"uint64_t\s*\*", sig_put))
    get_ptr = bool(re.search(r"uint64_t\s*\*", sig_get))
    put_call = "u4_r16_pack_put(&lo, &hi, pos, val)" if put_ptr else "u4_r16_pack_put(lo, hi, pos, val)"
    get_call = "u4_r16_pack_get16(&lo, &hi, off)" if get_ptr else "u4_r16_pack_get16(lo, hi, off)"

    helpers = put_fn + "\n\n" + get_fn + "\n"
    cpp = (ORACLE_TEMPLATE
           .replace("__HELPERS__", helpers)
           .replace("__PUT_CALL__", put_call)
           .replace("__GET_CALL__", get_call))

    ubsan_flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    exe, cerr = compile_cpp(cpp, "x18a_r3_oracle_ubsan", ubsan_flags)
    ubsan_on = exe is not None
    if exe is None:
        exe, cerr = compile_cpp(cpp, "x18a_r3_oracle_plain", [])
        if exe is None:
            errs.append(("R3_ORACLE_COMPILE_FAILED", f"g++ failed: {cerr[:600]}"))
            return errs

    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        errs.append(("R3_ORACLE_FAILED",
                     f"rc={r.returncode} ubsan={ubsan_on} stdout={r.stdout[:400]!r} stderr={r.stderr[:400]!r}"))
    return errs


# =============================================================================
# R4: 12 adversarial single-fault mutants
# =============================================================================

def mutate_kernel(src: str, name: str, fn: Callable[[str], Optional[str]]) -> Optional[str]:
    k = extract_template_fn(src, name) or extract_global_fn(src, name)
    if k is None:
        return None
    nk = fn(k)
    if nk is None or nk == k:
        return None
    return src.replace(k, nk, 1)


def _inject_after_brace(k: str, snippet: str) -> Optional[str]:
    b = k.find("{")
    if b < 0:
        return None
    return k[:b + 1] + "\n    " + snippet + "\n" + k[b + 1:]


def _inject_shared_bloat(k: str) -> Optional[str]:
    spans = list_shared_decl_spans(k)
    if not spans:
        return None
    pos = spans[-1][1]
    return k[:pos] + "\n    __shared__ int32_t ids_bloat_qa[kMaxSlots];\n" + k[pos:]


def mut_preq_buf_64k(src: str) -> Optional[str]:
    preq = extract_plain_fn(src, "imma_moe_h_preq_scratch")
    if preq is None:
        return None
    np = re.sub(r"size_t\s*\(\s*128\s*\)\s*<<\s*10", "size_t(64) << 10", preq, count=1)
    if np == preq:
        np = re.sub(r"size_t\s*\(\s*128\s*\)\s*\*\s*1024", "size_t(64) << 10", preq, count=1)
    if np == preq:
        np = re.sub(r"128u?\s*\*\s*1024u?", "size_t(64) << 10", preq, count=1)
    if np == preq:
        return None
    return src.replace(preq, np, 1)


def mut_gu_smem_bloat(src: str) -> Optional[str]:
    return mutate_kernel(src, GU16, _inject_shared_bloat)


def mut_dn_smem_bloat(src: str) -> Optional[str]:
    return mutate_kernel(src, DN16, _inject_shared_bloat)


def mut_gu_shfl(src: str) -> Optional[str]:
    return mutate_kernel(
        src, GU16,
        lambda k: _inject_after_brace(
            k, "{ volatile unsigned _qa_shfl = __shfl_xor_sync(0xffffffffu, 0u, 1u); (void)_qa_shfl; }"))


def mut_dn_shfl(src: str) -> Optional[str]:
    return mutate_kernel(
        src, DN16,
        lambda k: _inject_after_brace(
            k, "{ volatile unsigned _qa_shfl = __shfl_xor_sync(0xffffffffu, 0u, 1u); (void)_qa_shfl; }"))


def mut_gu_shift_cnt(src: str) -> Optional[str]:
    return mutate_kernel(
        src, GU16,
        lambda k: _inject_after_brace(k, "{ uint64_t _qa_shift = dst_lo << (cnt * 8); (void)_qa_shift; }"))


def mut_dn_shift_off(src: str) -> Optional[str]:
    return mutate_kernel(
        src, DN16,
        lambda k: _inject_after_brace(k, "{ uint64_t _qa_shift = dst_lo >> (off * 8); (void)_qa_shift; }"))


def mut_use_dedup_n8(src: str) -> Optional[str]:
    dec = extract_plain_fn(src, "imma_u4_moe_decode")
    if dec is None:
        return None
    m = re.search(r"\bbool\s+use_dedup\s*=\s*[^;]+;", dec)
    if not m:
        return None
    stmt = m.group(0)
    if not re.search(r"n\s*<=\s*16\b", stmt):
        return None
    nstmt = re.sub(r"n\s*<=\s*16\b", "n <= 8", stmt, count=1)
    ndec = dec[:m.start()] + nstmt + dec[m.end():]
    return src.replace(dec, ndec, 1)


def mut_dispatch_missing(src: str) -> Optional[str]:
    dec = extract_plain_fn(src, "imma_u4_moe_decode")
    if dec is None or not re.search(r"\b" + re.escape(LAUNCH16) + r"\s*\(", dec):
        return None
    ndec = re.sub(r"\b" + re.escape(LAUNCH16) + r"\s*\(",
                  "imma_launch_moe_dedup_r16_disabled(", dec, count=1)
    return src.replace(dec, ndec, 1)


def mut_legacy_static_assert(src: str) -> Optional[str]:
    def f(k: str) -> Optional[str]:
        nk = re.sub(r"static_assert\s*\(\s*R\s*==\s*4\s*\|\|\s*R\s*==\s*8\s*\)",
                    "static_assert(R == 4)", k, count=1)
        return nk if nk != k else None
    return mutate_kernel(src, LEGACY_GU, f)


def mut_lmhead_rows8_guard(src: str) -> Optional[str]:
    lm = extract_plain_fn(src, LMHEAD)
    if lm is None:
        return None
    nlm = re.sub(r"rows\s*>\s*16\b", "rows > 8", lm, count=1)
    if nlm == lm:
        return None
    return src.replace(lm, nlm, 1)


def mut_lmhead_split4_misroute(src: str) -> Optional[str]:
    lm = extract_plain_fn(src, LMHEAD)
    if lm is None:
        return None
    m = re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>", lm)
    if not m:
        return None
    cond = _find_if_condition_before(lm, m.start())
    if cond is None:
        return None
    # Locate the exact condition span in lm by searching backward from m.start().
    pos = lm.rfind(cond, 0, m.start())
    if pos < 0:
        return None
    nlm = lm[:pos] + "rows <= 16" + lm[pos + len(cond):]
    return src.replace(lm, nlm, 1)


MUTANT_SPECS: List[Tuple[str, Callable[[str], Optional[str]], str, Callable[[str], List[Tuple[str, str]]]]] = [
    ("M01_PREQ_BUF_BACK_TO_64K", mut_preq_buf_64k, "R1_PREQ_BUF_TOO_SMALL", audit_r1),
    ("M02_GU_R16_SMEM_BLOAT_IDS_OUTSIDE_UNION", mut_gu_smem_bloat, "R1_GU_R16_SMEM_OVER_BUDGET", audit_r1),
    ("M03_DOWN_R16_SMEM_BLOAT", mut_dn_smem_bloat, "R1_DOWN_R16_SMEM_OVER_BUDGET", audit_r1),
    ("M04_GU_R16_INJECT_SHFL", mut_gu_shfl, "R1_GU_R16_SHFL_FORBIDDEN", audit_r1),
    ("M05_DOWN_R16_INJECT_SHFL", mut_dn_shfl, "R1_DOWN_R16_SHFL_FORBIDDEN", audit_r1),
    ("M06_GU_R16_64BIT_SHIFT_CNT8", mut_gu_shift_cnt, "R1_GU_R16_UNGUARDED_SHIFT", audit_r1),
    ("M07_DOWN_R16_64BIT_SHIFT_OFF8", mut_dn_shift_off, "R1_DOWN_R16_UNGUARDED_SHIFT", audit_r1),
    ("M08_USE_DEDUP_BACK_TO_N8", mut_use_dedup_n8, "R1_USE_DEDUP_N16_MISSING", audit_r1),
    ("M09_R16_DISPATCH_REMOVED", mut_dispatch_missing, "R1_R16_DISPATCH_MISSING", audit_r1),
    ("M10_LEGACY_RN_STATIC_ASSERT_CORRUPT", mut_legacy_static_assert, "R1_LEGACY_RN_STATIC_ASSERT_CHANGED", audit_r1),
    ("M11_LMHEAD_ROWS8_GUARD_BACK", mut_lmhead_rows8_guard, "R2_LMHEAD_ROWS16_MISSING", audit_r2),
    ("M12_LMHEAD_ROWS16_SPLIT4_MISROUTE", mut_lmhead_split4_misroute, "R2_LMHEAD_ROWS16_SPLIT4_MISROUTE", audit_r2),
]


# =============================================================================
# Test cases
# =============================================================================

class TestWaveX18aMoeR16AndLmhead16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = U4_HIP.read_text()

    def test_r1_moe_r16_dedup_contract(self) -> None:
        errs = audit_r1(self.raw)
        if errs:
            self.fail("R1 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r2_u3_lmhead_rows16_contract(self) -> None:
        errs = audit_r2(self.raw)
        if errs:
            self.fail("R2 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r3_cpp20_128bit_oracle(self) -> None:
        errs = audit_r3(self.raw)
        if errs:
            self.fail("R3 failures:\n" + "\n".join(f"  [{rid}] {msg}" for rid, msg in errs))

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        live_r1 = audit_r1(self.raw)
        live_r2 = audit_r2(self.raw)
        if live_r1 or live_r2:
            self.fail(
                "R4 precondition failed: live source must pass R1+R2 before mutant audit; live errors:\n"
                + "\n".join(f"  [{rid}] {msg}" for rid, msg in (live_r1 + live_r2)[:20])
            )
        base = strip_comments(self.raw)
        survivors: List[str] = []
        for name, mut_fn, expected_rid, audit_fn in MUTANT_SPECS:
            mutated = mut_fn(base)
            if mutated is None or mutated == base:
                survivors.append(f"{name}: mutation not applicable (anchor missing / source shape changed)")
                continue
            errs = audit_fn(mutated)
            rids = {rid for rid, _ in errs}
            if expected_rid not in rids:
                survivors.append(
                    f"{name}: expected rule `{expected_rid}` not triggered; got={sorted(rids)}"
                )
        if survivors:
            self.fail("Mutant kill failures:\n" + "\n".join("  " + s for s in survivors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
