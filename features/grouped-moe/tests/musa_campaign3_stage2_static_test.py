#!/usr/bin/env python3
"""Static contract audit for Campaign 3 Stage 2 MUSA sibling-tree & LMHead Top-4 kernels.

Audits 4 items strictly read-only across:
  1. features/grouped-moe/src/imma_u4_experts.hip
  2. features/grouped-moe/src/imma_repack.hip
  3. features/leapquant-v3/src/gdn_leap.hip & features/leapquant-v3/src/seams_qwen4.cpp
  4. features/turboquant-kv/src/qsa_fp16_musa.hip & features/turboquant-kv/src/seams_cuda.cpp

Runs all checks and prints a full PASS/FAIL matrix with file:line citations before exiting.
"""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

from dataclasses import dataclass
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]

IMMA_U4_EXPERTS = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
IMMA_REPACK = REPO_ROOT / "features/grouped-moe/src/imma_repack.hip"
GDN_LEAP = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_QWEN4 = REPO_ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
QSA_FP16 = REPO_ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
SEAMS_CUDA = REPO_ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

SHFL_RE = re.compile(r"\b__shfl\w*")
SHFL_DOWN_RE = re.compile(r"\b__shfl_down\w*")
ATOMIC_RE = re.compile(r"\batomic\w*")

@dataclass
class CheckResult:
    item: str
    name: str
    passed: bool
    detail: str

class AuditRunner:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []
        self._cache: dict[Path, str] = {}

    def load(self, path: Path) -> str:
        if path not in self._cache:
            self._cache[path] = expand_local_includes(path)
        return self._cache[path]

    def record(self, item: str, name: str, passed: bool, detail: str) -> None:
        self.results.append(CheckResult(item=item, name=name, passed=passed, detail=detail))

    def check(self, item: str, name: str, cond: bool, detail: str) -> None:
        self.record(item, name, bool(cond), detail)

def line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1

def strip_comments_preserve_lines(code: str) -> str:
    """Strip C/C++ comments while preserving newlines so line offsets remain exact."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_str: str | None = None
    while i < n:
        ch = code[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)

def extract_function_block(text: str, signature_regex: str) -> tuple[str, int, int] | None:
    """Return (raw_block, start_line, end_line) for the first function matching signature_regex."""
    m = re.search(signature_regex, text, re.MULTILINE | re.DOTALL)
    if not m:
        return None
    start_idx = m.start()
    brace_idx = text.find("{", m.end() - 1)
    if brace_idx == -1:
        return None
    clean = strip_comments_preserve_lines(text[brace_idx:])
    depth = 0
    end_rel = -1
    for j, ch in enumerate(clean):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_rel = j
                break
    if end_rel == -1:
        return None
    end_idx = brace_idx + end_rel + 1
    return text[start_idx:end_idx], line_of(text, start_idx), line_of(text, end_idx - 1)

def find_pattern_lines(block: str, start_line: int, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    clean = strip_comments_preserve_lines(block)
    hits: list[tuple[int, str]] = []
    for offset, line in enumerate(clean.splitlines()):
        for m in pattern.finditer(line):
            hits.append((start_line + offset, m.group(0)))
    return hits

def audit_kernel_hygiene(
    runner: AuditRunner,
    item: str,
    rel_path: str,
    kernel_name: str,
    text: str,
    sig_regex: str,
    require_launch_bounds: bool = True,
    allow_shfl_xor: bool = False,
) -> tuple[str, int, int] | None:
    found = extract_function_block(text, sig_regex)
    if found is None:
        runner.record(item, f"{kernel_name}:exists", False, f"not found in {rel_path}")
        return None
    block, sline, eline = found
    runner.record(item, f"{kernel_name}:exists", True, f"{rel_path}:{sline}-{eline}")

    header = block.split("{", 1)[0]
    if require_launch_bounds:
        has_lb = "__launch_bounds__" in header
        runner.record(
            item,
            f"{kernel_name}:launch_bounds",
            has_lb,
            f"{rel_path}:{sline} {'has __launch_bounds__' if has_lb else 'MISSING __launch_bounds__'}",
        )

    shfl_hits = find_pattern_lines(block, sline, SHFL_RE)
    if allow_shfl_xor:
        bad_shfl = [(ln, tok) for ln, tok in shfl_hits if tok != "__shfl_xor_sync"]
        down_hits = find_pattern_lines(block, sline, SHFL_DOWN_RE)
        if bad_shfl or down_hits:
            sample = ", ".join(f"L{ln}:{tok}" for ln, tok in (bad_shfl + down_hits)[:8])
            runner.record(
                item,
                f"{kernel_name}:zero_shfl",
                False,
                f"{rel_path}:{sline}-{eline} has disallowed __shfl calls: {sample}",
            )
        else:
            runner.record(
                item,
                f"{kernel_name}:zero_shfl",
                True,
                f"{rel_path}:{sline}-{eline} 0 disallowed __shfl (waived {len(shfl_hits)} __shfl_xor_sync for 0-ULP parity)",
            )
    elif shfl_hits:
        sample = ", ".join(f"L{ln}:{tok}" for ln, tok in shfl_hits[:8])
        more = f" (+{len(shfl_hits) - 8} more)" if len(shfl_hits) > 8 else ""
        runner.record(
            item,
            f"{kernel_name}:zero_shfl",
            False,
            f"{rel_path}:{sline}-{eline} has {len(shfl_hits)} __shfl calls: {sample}{more}",
        )
    else:
        runner.record(item, f"{kernel_name}:zero_shfl", True, f"{rel_path}:{sline}-{eline} 0 __shfl")

    atom_hits = find_pattern_lines(block, sline, ATOMIC_RE)
    if atom_hits:
        sample = ", ".join(f"L{ln}:{tok}" for ln, tok in atom_hits[:8])
        runner.record(
            item,
            f"{kernel_name}:zero_atomic",
            False,
            f"{rel_path}:{sline}-{eline} has {len(atom_hits)} atomic calls: {sample}",
        )
    else:
        runner.record(item, f"{kernel_name}:zero_atomic", True, f"{rel_path}:{sline}-{eline} 0 atomic")

    return block, sline, eline

def audit_item1_lmhead_top4(runner: AuditRunner) -> None:
    item = "Item1:imma_u4_experts"
    rel = "features/grouped-moe/src/imma_u4_experts.hip"
    text = runner.load(IMMA_U4_EXPERTS)

    audit_kernel_hygiene(
        runner,
        item,
        rel,
        "imma_u3_g256_dense_r1_persist128_top4_kernel",
        text,
        r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s*imma_u3_g256_dense_r1_persist128_top4_kernel\s*\(",
    )
    audit_kernel_hygiene(
        runner,
        item,
        rel,
        "imma_u3_argmax_top4_final_kernel",
        text,
        r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s*imma_u3_argmax_top4_final_kernel\s*\(",
    )

    host_fn = extract_function_block(text, r"bool\s+imma_u3_lmhead_argmax_top4\s*\(")
    if host_fn is None:
        runner.record(item, "imma_u3_lmhead_argmax_top4:exists", False, f"not found in {rel}")
    else:
        block, sline, eline = host_fn
        calls_both = (
            "imma_u3_g256_dense_r1_persist128_top4_kernel<<<" in block
            and "imma_u3_argmax_top4_final_kernel<<<" in block
        )
        runner.record(
            item,
            "imma_u3_lmhead_argmax_top4:exists_and_launches",
            calls_both,
            f"{rel}:{sline}-{eline} launches both top4 kernels={calls_both}",
        )

    orig_fn = extract_function_block(
        text,
        r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s*imma_u3_g256_dense_r1_persist128_argmax_kernel\s*\(",
    )
    if orig_fn is None:
        runner.record(
            item,
            "imma_u3_g256_dense_r1_persist128_argmax_kernel:untouched",
            False,
            f"original argmax kernel missing in {rel}",
        )
    else:
        oblock, osline, oeline = orig_fn
        oheader = oblock.split("{", 1)[0]
        clean_oblock = strip_comments_preserve_lines(oblock)
        untouched = (
            "top4" not in clean_oblock.lower()
            and "bmax" in oheader
            and "bidx" in oheader
            and "bsum" in oheader
            and "out_top4" not in oheader
        )
        runner.record(
            item,
            "imma_u3_g256_dense_r1_persist128_argmax_kernel:untouched",
            untouched,
            f"{rel}:{osline}-{oeline} original scalar argmax signature/body intact={untouched}",
        )

def audit_item2_imma_repack(runner: AuditRunner) -> None:
    item = "Item2:imma_repack"
    rel = "features/grouped-moe/src/imma_repack.hip"
    text = runner.load(IMMA_REPACK)

    audit_kernel_hygiene(
        runner,
        item,
        rel,
        "imma_mixed2_gdn_conv_gates_sibling_rN_kernel",
        text,
        r"template\s*<[^>]*>\s*__global__\s+void\s+__launch_bounds__\([^)]*\)\s*imma_mixed2_gdn_conv_gates_sibling_rN_kernel\s*\(",
        allow_shfl_xor=True,
    )
    audit_kernel_hygiene(
        runner,
        item,
        rel,
        "imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel",
        text,
        r"template\s*<[^>]*>\s*__global__\s+void\s+__launch_bounds__\([^)]*\)\s*imma_mixed2_u4u8_prequant_gdn_conv_sibling_rN_kernel\s*\(",
    )

    state_struct = extract_function_block(text, r"struct\s+ImmaGdnConvSiblingTreeArmState\b")
    default_off = False
    state_loc = "not found"
    if state_struct is not None:
        sblock, sline, eline = state_struct
        state_loc = f"{rel}:{sline}-{eline}"
        default_off = (
            "bool armed = false;" in sblock
            and "int rows = 0;" in sblock
            and "thread_local ImmaGdnConvSiblingTreeArmState g_imma_gdn_conv_sibling_tree_arm{};" in text
        )
    runner.record(
        item,
        "gdn_conv_sibling_tree:default_off",
        default_off,
        f"{state_loc} armed=false, rows=0 default-initialized={default_off}",
    )

    arm_fn = extract_function_block(text, r'extern\s+"C"[^;{]*\bherd_imma_gdn_conv_sibling_tree_arm\s*\(')
    if arm_fn is None:
        runner.record(item, "herd_imma_gdn_conv_sibling_tree_arm:exists_fail_closed", False, f"not found in {rel}")
    else:
        ablock, sline, eline = arm_fn
        fail_closed = (
            "rows != 3 && rows != 4" in ablock
            and "armed = false;" in ablock
            and "rows = 0;" in ablock
            and "return false;" in ablock
        )
        runner.record(
            item,
            "herd_imma_gdn_conv_sibling_tree_arm:exists_fail_closed",
            fail_closed,
            f"{rel}:{sline}-{eline} rejects invalid rows & clears arm state={fail_closed}",
        )

    disarm_fn = extract_function_block(text, r'extern\s+"C"[^;{]*\bherd_imma_gdn_conv_sibling_tree_disarm\s*\(')
    if disarm_fn is None:
        runner.record(item, "herd_imma_gdn_conv_sibling_tree_disarm:exists", False, f"not found in {rel}")
    else:
        dblock, sline, eline = disarm_fn
        clears = "armed = false;" in dblock and "rows = 0;" in dblock
        runner.record(
            item,
            "herd_imma_gdn_conv_sibling_tree_disarm:exists",
            clears,
            f"{rel}:{sline}-{eline} clears armed & rows={clears}",
        )

def audit_item3_leapquant_v3(runner: AuditRunner) -> None:
    item = "Item3:leapquant_v3"
    rel_hip = "features/leapquant-v3/src/gdn_leap.hip"
    rel_cpp = "features/leapquant-v3/src/seams_qwen4.cpp"
    hip_text = runner.load(GDN_LEAP)
    cpp_text = runner.load(SEAMS_QWEN4)

    audit_kernel_hygiene(
        runner,
        item,
        rel_hip,
        "leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel",
        hip_text,
        r"template\s*<[^>]*>\s*__global__\s+void\s+__launch_bounds__\([^)]*\)\s*leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel\s*\(",
        allow_shfl_xor=True,
    )
    audit_kernel_hygiene(
        runner,
        item,
        rel_hip,
        "leap_q4_ple_conv_res_sibling_bar_safe_kernel",
        hip_text,
        r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s*leap_q4_ple_conv_res_sibling_bar_safe_kernel\s*\(",
    )

    state_struct = extract_function_block(cpp_text, r"struct\s+Q4RecSiblingTreeState\b")
    default_off = False
    state_loc = "not found"
    if state_struct is not None:
        sblock, sline, eline = state_struct
        state_loc = f"{rel_cpp}:{sline}-{eline}"
        default_off = (
            "const void* engine = nullptr;" in sblock
            and "int rows = 0;" in sblock
            and "thread_local Q4RecSiblingTreeState g_q4_rec_sibling_tree{};" in cpp_text
        )
    runner.record(
        item,
        "q4_rec_sibling_tree:default_off",
        default_off,
        f"{state_loc} engine=nullptr, rows=0 default-initialized={default_off}",
    )

    arm_fn = extract_function_block(cpp_text, r'extern\s+"C"[^;{]*\bherd_q4_rec_sibling_tree_arm\s*\(')
    if arm_fn is None:
        runner.record(item, "herd_q4_rec_sibling_tree_arm:exists_fail_closed", False, f"not found in {rel_cpp}")
    else:
        ablock, sline, eline = arm_fn
        fail_closed = (
            "engine == nullptr" in ablock
            and "rows != 3 && rows != 4" in ablock
            and "g_q4_rec_sibling_tree = {};" in ablock
            and "return false;" in ablock
        )
        runner.record(
            item,
            "herd_q4_rec_sibling_tree_arm:exists_fail_closed",
            fail_closed,
            f"{rel_cpp}:{sline}-{eline} rejects null engine/invalid rows & resets state={fail_closed}",
        )

    disarm_fn = extract_function_block(cpp_text, r'extern\s+"C"[^;{]*\bherd_q4_rec_sibling_tree_disarm\s*\(')
    if disarm_fn is None:
        runner.record(item, "herd_q4_rec_sibling_tree_disarm:exists", False, f"not found in {rel_cpp}")
    else:
        dblock, sline, eline = disarm_fn
        clears = "g_q4_rec_sibling_tree = {};" in dblock
        runner.record(
            item,
            "herd_q4_rec_sibling_tree_disarm:exists",
            clears,
            f"{rel_cpp}:{sline}-{eline} clears state={clears}",
        )

def audit_item4_turboquant_kv(runner: AuditRunner) -> None:
    item = "Item4:turboquant_kv"
    rel_hip = "features/turboquant-kv/src/qsa_fp16_musa.hip"
    rel_cpp = "features/turboquant-kv/src/seams_cuda.cpp"
    hip_text = runner.load(QSA_FP16)
    cpp_text = runner.load(SEAMS_CUDA)

    # 4a. compact_kv_fp16_sibling_tree_musa_kernel + host wrapper support hit_branch in {1, 2, 3}
    ck = extract_function_block(
        hip_text,
        r"__global__\s+void\s+__launch_bounds__\([^)]*\)\s*compact_kv_fp16_sibling_tree_musa_kernel\s*\(",
    )
    if ck is None:
        runner.record(item, "compact_kv_fp16_sibling_tree_musa_kernel:hit_branch_123", False, f"not found in {rel_hip}")
    else:
        cblock, sline, eline = ck
        ok_kernel = (
            "base_pos + static_cast<long long>(hit_branch)" in cblock
            and "if (hit_branch >= 2)" in cblock
            and "dst_pos % idx_block == idx_block - 1" in cblock
        )
        runner.record(
            item,
            "compact_kv_fp16_sibling_tree_musa_kernel:hit_branch_123",
            ok_kernel,
            f"{rel_hip}:{sline}-{eline} copies KV/ring on hit_branch>=2 and pools for {{1,2,3}}={ok_kernel}",
        )

    cw = extract_function_block(hip_text, r"void\s+compact_kv_fp16_sibling_tree_musa\s*\(")
    if cw is None:
        runner.record(item, "compact_kv_fp16_sibling_tree_musa:wrapper_guard_123", False, f"not found in {rel_hip}")
    else:
        wblock, sline, eline = cw
        ok_wrap = "hit_branch < 1 || hit_branch > 3" in wblock and "std::abort();" in wblock
        runner.record(
            item,
            "compact_kv_fp16_sibling_tree_musa:wrapper_guard_123",
            ok_wrap,
            f"{rel_hip}:{sline}-{eline} allows hit_branch in {{1,2,3}} and aborts otherwise={ok_wrap}",
        )

    # 4b. q4_prep_fp16_sibling_tree_musa_kernel writes idx_raw_ring for r > 0
    pk = extract_function_block(
        hip_text,
        r"template\s*<[^>]*>\s*__global__\s+void\s+__launch_bounds__\([^)]*\)\s*q4_prep_fp16_sibling_tree_musa_kernel\s*\(",
    )
    if pk is None:
        runner.record(item, "q4_prep_fp16_sibling_tree_musa_kernel:idx_raw_ring_r_gt_0", False, f"not found in {rel_hip}")
    else:
        pblock, sline, eline = pk
        ok_ring = (
            "if (r == 0)" in pblock
            and "else if (idx_raw_ring && idx_block <= (kIdxRing - 4))" in pblock
            and "base_slot + static_cast<long long>(r)" in pblock
            and "idx_raw_ring[size_t(dst_slot & (kIdxRing - 1)) * kIdxDim + size_t(itid)]" in pblock
        )
        runner.record(
            item,
            "q4_prep_fp16_sibling_tree_musa_kernel:idx_raw_ring_r_gt_0",
            ok_ring,
            f"{rel_hip}:{sline}-{eline} writes idx_raw_ring for r>0 with kIdxRing-4 guard={ok_ring}",
        )

    # 4c. seams_cuda.cpp uses e->seq_buf(seq, ...) for idx_raw_ring and idx_pool in prep and compact_kv
    prep_c = extract_function_block(cpp_text, r'extern\s+"C"[^;{]*\bherd_q4_fp16_sibling_tree_prep\s*\(')
    if prep_c is None:
        runner.record(item, "seams_cuda:prep_seq_buf_idx", False, f"herd_q4_fp16_sibling_tree_prep not found in {rel_cpp}")
    else:
        pblock, sline, eline = prep_c
        ok_prep = (
            "e->seq_buf(seq, b.idx_raw_ring)" in pblock
            and "e->seq_buf(seq, b.idx_pool)" in pblock
        )
        runner.record(
            item,
            "seams_cuda:prep_seq_buf_idx",
            ok_prep,
            f"{rel_cpp}:{sline}-{eline} uses e->seq_buf(seq, b.idx_raw_ring/idx_pool)={ok_prep}",
        )

    compact_c = extract_function_block(cpp_text, r'extern\s+"C"[^;{]*\bherd_q4_fp16_sibling_tree_compact_kv\s*\(')
    if compact_c is None:
        runner.record(item, "seams_cuda:compact_kv_seq_buf_idx_and_123", False, f"herd_q4_fp16_sibling_tree_compact_kv not found in {rel_cpp}")
    else:
        cblock, sline, eline = compact_c
        ok_compact = (
            "hit_branch < 1 || hit_branch > 3" in cblock
            and "e->seq_buf(seq, b.idx_raw_ring)" in cblock
            and "e->seq_buf(seq, b.idx_pool)" in cblock
        )
        runner.record(
            item,
            "seams_cuda:compact_kv_seq_buf_idx_and_123",
            ok_compact,
            f"{rel_cpp}:{sline}-{eline} guards hit_branch in {{1,2,3}} & uses e->seq_buf(seq, ...)={ok_compact}",
        )

def main() -> int:
    runner = AuditRunner()
    audit_item1_lmhead_top4(runner)
    audit_item2_imma_repack(runner)
    audit_item3_leapquant_v3(runner)
    audit_item4_turboquant_kv(runner)

    failed = [r for r in runner.results if not r.passed]
    passed = [r for r in runner.results if r.passed]

    for r in runner.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.item} :: {r.name} -- {r.detail}")

    print(f"\nSUMMARY: {len(passed)} passed, {len(failed)} failed, {len(runner.results)} total")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
