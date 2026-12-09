#!/usr/bin/env python3
"""Wave 7 adversarial audit for MUSA Split-K dense SGEMM & superblock-coalesced routed MoE prefill."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def preprocess_conditional(text: str, defines: set[str]) -> str:
    out: list[str] = []
    stack: list[tuple[bool, bool, bool]] = []

    def eval_expr(expr: str) -> bool:
        e = re.sub(r"//.*", "", expr)
        e = re.sub(r"/\*.*?\*/", "", e).strip()
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if (m.group(1) or m.group(2)) in defines else "False",
            e,
        )
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"):
            e = re.sub(rf"\b{sym}\b", "True" if sym in defines else "False", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return True

    for line in text.splitlines():
        s = line.strip()
        parent_active = all(a for _, a, _ in stack)
        if s.startswith("#ifdef "):
            cond = s.split()[1] in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#ifndef "):
            cond = s.split()[1] not in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#if "):
            cond = eval_expr(s[4:])
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#elif "):
            p_act, _, taken = stack.pop()
            cond = (not taken) and eval_expr(s[6:])
            stack.append((p_act, p_act and cond, taken or cond))
        elif s.startswith("#else"):
            p_act, _, taken = stack.pop()
            stack.append((p_act, p_act and (not taken), True))
        elif s.startswith("#endif"):
            stack.pop()
        elif parent_active:
            out.append(line)
    require(not stack, "unbalanced #if/#endif directives")
    return "\n".join(out)


def extract_function_body(text: str, sig_prefix: str) -> str:
    idx = text.find(sig_prefix)
    require(idx >= 0, f"function not found: {sig_prefix}")
    brace = text.find("{", idx)
    require(brace >= 0, f"missing opening brace for {sig_prefix}")
    depth = 0
    for pos in range(brace, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace : pos + 1]
    raise AssertionError(f"unbalanced braces in {sig_prefix}")


def test_musa_splitk_dense_sgemm() -> None:
    raw = (ROOT / "features/grouped-moe/src/prefill.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})

    sgemm_body = re.sub(r"//.*", "", extract_function_body(musa, "bool musa_dense_sgemm("))
    require("mublasSgemmStridedBatched(" in sgemm_body,
            "MUSA musa_dense_sgemm must use mublasSgemmStridedBatched for Split-K tall-K shapes like hc_down_inject")
    require("reduce_splitk_kernel" in sgemm_body,
            "MUSA musa_dense_sgemm must launch reduce_splitk_kernel after Split-K batched SGEMM")
    require("k >= 4096" in sgemm_body,
            "MUSA musa_dense_sgemm Split-K trigger must cover k >= 4096 (hc_down_inject k=8192)")
    require("kMaxScratchBytes" in sgemm_body and "partial_elems" in sgemm_body,
            "MUSA musa_dense_sgemm must account for Split-K partial_elems inside kMaxScratchBytes guard")
    require("k % (split_k * 32)" in sgemm_body or "k % (32 * 32)" in sgemm_body,
            "MUSA musa_dense_sgemm must check K divisibility by split_k * 32")

    red_body = re.sub(r"//.*", "", extract_function_body(musa, "void reduce_splitk_kernel("))
    require("ld" in red_body,
            "reduce_splitk_kernel must support general ld >= n rather than assuming ld == n")
    print("PASS: prefill.hip MUSA Split-K hc_down_inject audit")


def test_musa_routed_superblock_prefill() -> None:
    raw = (ROOT / "features/grouped-moe/src/prefill.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})

    sb_body = re.sub(r"//.*", "", extract_function_body(musa, "routed_superblock_prefill("))
    require("Tile<" not in sb_body,
            "routed_superblock_prefill must keep weights in registers (zero weight SMEM Tile<>)")
    require("kb += 8" in sb_body,
            "routed_superblock_prefill must step by full 8-part (256-elem) superblock for coalesced DRAM reads")
    require("sx[8][2][Rows]" in sb_body,
            "routed_superblock_prefill must use compact sx[8][2][Rows] SMEM so IQ2_S (8 KiB grid) fits 2 CTAs/MP")
    require("from" in sb_body and "offsets" in sb_body and "id < 0" in sb_body,
            "routed_superblock_prefill must handle from, offsets, and negative ids[] sentinel")
    require("n0 + cw < n" in sb_body and "n0 + cw + 16 < n" in sb_body,
            "routed_superblock_prefill must guard both column lanes (cw and cw+16) against ragged n")
    require("dot16(" in sb_body and "dot(" in sb_body,
            "routed_superblock_prefill must support both SplitScale (IQ2_XS/IQ2_S) and single-scale (IQ3_XXS/IQ3_S)")
    require("__shfl_xor_sync" in sb_body,
            "routed_superblock_prefill must fold 8-lane superblock partials via warp shuffle")

    launch_sb = re.sub(r"//.*", "", extract_function_body(musa, "bool launch_superblock("))
    require("matrices > 65535 / chunks" in launch_sb,
            "launch_superblock must guard grid.y = matrices * chunks against 16-bit overflow")

    dispatch = re.sub(r"//.*", "", extract_function_body(musa, "bool prefill_i8("))
    require("bounds" in dispatch and "launch_superblock<17, 16>" in dispatch and
            "launch_superblock<18, 16>" in dispatch and "launch_superblock<21, 16>" in dispatch and
            "launch_superblock<22, 16>" in dispatch,
            "MUSA prefill_i8 must route bounds!=nullptr IQ2/IQ3 (17,18,21,22) to launch_superblock<T, 16>")
    # Preserve dense fallback compatibility with Wave 4 audit
    require("LAUNCH(17, 32)" in dispatch and "LAUNCH(22, 32)" in dispatch,
            "MUSA prefill_i8 must preserve LAUNCH(17/22, 32) for non-routed bounds==nullptr path")

    # HIP & pure CUDA isolation
    hip = preprocess_conditional(raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})
    require("mublas" not in hip and "routed_superblock_prefill" not in hip,
            "HIP prefill.hip must not include MUSA-only mublas or routed_superblock_prefill")
    print("PASS: prefill.hip MUSA routed_superblock_prefill & isolation audit")


if __name__ == "__main__":
    test_musa_splitk_dense_sgemm()
    test_musa_routed_superblock_prefill()
    print("ALL WAVE7 MUSA PREFILL AUDITS PASSED")
