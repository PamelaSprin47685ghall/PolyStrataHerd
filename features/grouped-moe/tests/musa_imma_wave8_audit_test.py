#!/usr/bin/env python3
"""Wave 8 adversarial audit for MUSA MTT S80 (mp_21) IMMA UINT8 (49.09 TOPS) Tensor Core prefill."""

from __future__ import annotations

from pathlib import Path
import random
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


def test_python_bit_exact_identities() -> None:
    """Verify all 4 lossless UINT8-IMMA signed/asymmetric dot-product identities bit-for-bit."""
    rng = random.Random(20261209)
    for _ in range(64):
        xs = [rng.randint(-128, 127) for _ in range(32)]
        xu = [x ^ 0x80 for x in xs]
        # Note: in unsigned arithmetic x_u = (x_s & 0xFF) ^ 0x80 = x_s + 128
        xu = [(x & 0xFF) ^ 0x80 for x in xs]
        assert all(u == s + 128 for u, s in zip(xu, xs))

        # 1. Signed 32-elem (Q8_0 / IQ3_XXS / IQ3_S)
        ws = [rng.randint(-128, 127) for _ in range(32)]
        wu = [(w & 0xFF) ^ 0x80 for w in ws]
        c_u = sum(a * b for a, b in zip(wu, xu))
        dot_imma = c_u + 128 * 128 * 32 - ((sum(wu) + sum(xu)) << 7)
        dot_ref = sum(a * b for a, b in zip(ws, xs))
        require(dot_imma == dot_ref, f"signed32 mismatch: {dot_imma} != {dot_ref}")

        # 2. Signed 16-elem split (IQ2_XS / IQ2_S)
        for h in (0, 1):
            ws_h, xs_h = ws[16 * h : 16 * (h + 1)], xs[16 * h : 16 * (h + 1)]
            wu_h, xu_h = wu[16 * h : 16 * (h + 1)], xu[16 * h : 16 * (h + 1)]
            c_u16 = sum(a * b for a, b in zip(wu_h, xu_h))
            dot16 = c_u16 + 128 * 128 * 16 - ((sum(wu_h) + sum(xu_h)) << 7)
            ref16 = sum(a * b for a, b in zip(ws_h, xs_h))
            require(dot16 == ref16, f"signed16 mismatch: {dot16} != {ref16}")

        # 3. Unsigned [0..31] (Q4_K / Q5_K has_min)
        wq_u = [rng.randint(0, 31) for _ in range(32)]
        c_q45 = sum(a * b for a, b in zip(wq_u, xu))
        dot_q45 = c_q45 - (sum(wq_u) << 7)
        ref_q45 = sum(a * b for a, b in zip(wq_u, xs))
        require(dot_q45 == ref_q45, f"q4k/q5k mismatch: {dot_q45} != {ref_q45}")

        # 4. Q6_K [0..63] minus 32, 16-elem split
        wq6 = [rng.randint(0, 63) for _ in range(16)]
        c_q6 = sum(a * b for a, b in zip(wq6, xu[:16]))
        dot_q6 = c_q6 + 32 * 128 * 16 - (sum(wq6) << 7) - (sum(xu[:16]) << 5)
        ref_q6 = sum((a - 32) * b for a, b in zip(wq6, xs[:16]))
        require(dot_q6 == ref_q6, f"q6k mismatch: {dot_q6} != {ref_q6}")
    print("PASS: all 4 lossless UINT8-IMMA identities verified BIT-EXACT")


def test_musa_imma_prefill_contract() -> None:
    raw = (ROOT / "features/grouped-moe/src/prefill.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})
    hip = preprocess_conditional(raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})
    cuda = preprocess_conditional(raw, {"__CUDACC__"})

    # Platform isolation: <mma.h> and imma_prefill strictly MUSA-only
    require("#include <mma.h>" in musa, "MUSA prefill.hip must include <mma.h>")
    for label, text in (("HIP", hip), ("CUDA", cuda)):
        require("<mma.h>" not in text and "imma_prefill" not in text and "mtmusa::wmma" not in text,
                f"{label} prefill.hip must NOT include MUSA <mma.h> or imma_prefill")

    # Kernel structure audit
    kernel = re.sub(r"//.*", "", extract_function_body(musa, "imma_prefill("))
    require("mtmusa::wmma::fragment<mtmusa::wmma::matrix_a, 32, 8, 16, unsigned char" in kernel or
            "wmma::fragment<wmma::matrix_a, 32, 8, 16, unsigned char" in kernel,
            "imma_prefill must use 32x8x16 unsigned char IMMA fragments")
    require("wmma::mma_sync(" in kernel, "imma_prefill must invoke wmma::mma_sync")
    require("wmma::store_matrix_sync" not in kernel,
            "imma_prefill must use direct QY1 register epilogue (ZERO C SMEM store_matrix_sync)")
    require("__shfl_xor_sync" not in kernel,
            "imma_prefill must avoid expensive MUSA __shfl_xor_sync in inner load/sum path")
    require("0x80808080u" in kernel and "0x00FF00FFu" in kernel,
            "imma_prefill must use XOR 0x80 + SIMD 0x00FF00FFu unsigned byte-sum")
    require("128 * 128 * 32" in kernel and "128 * 128 * 16" in kernel and "32 * 128 * 16" in kernel,
            "imma_prefill must encode exact bias constants for signed32, split16, and Q6_K")
    require("nt * 8 >= count" in kernel or "nt * 8 >= active_n" in kernel,
            "imma_prefill must early-break empty N-tiles for small count")
    require("from" in kernel and "offsets" in kernel and "id < 0" in kernel,
            "imma_prefill must support from, offsets, and negative ids[] sentinel")
    require("uint64_t sGrid64" in kernel,
            "imma_prefill must use 64-bit sGrid64 loads for IQ2_XS/IQ2_S to halve SMEM bank traffic")

    # Guard against grid.y 16-bit overflow
    launch_fn = re.sub(r"//.*", "", extract_function_body(musa, "bool launch_imma("))
    require("matrices > 65535 / chunks" in launch_fn,
            "launch_imma must guard matrices * chunks against 16-bit grid.y overflow")

    # Dispatch audit in prefill_i8
    dispatch = re.sub(r"//.*", "", extract_function_body(musa, "bool prefill_i8("))
    require("launch_imma<" in dispatch, "prefill_i8 must dispatch to launch_imma on MUSA")
    for t in (8, 12, 13):
        require(f"launch_imma<{t}, 64, 1, 2>" in dispatch,
                f"prefill_i8 must route dense Type {t} to 2-wave 64x64 zero-idle IMMA")
    for t in (8, 12, 13, 14, 17, 18, 21, 22):
        require(f"launch_imma<{t}, 32, 2, 1>" in dispatch,
                f"prefill_i8 must route MoE / general Type {t} to 2-wave 64x32 zero-idle IMMA")
    # Tall-K hc_down_inject (k >= 4096 && n*rows <= 65536) and dense Q6_K must stay on Split-K / musa_dense_sgemm
    require("musa_dense_sgemm(" in dispatch,
            "prefill_i8 must keep musa_dense_sgemm for tall-K Split-K and dense Q6_K")
    print("PASS: prefill.hip MUSA Wave 8 IMMA UINT8 contract & isolation audit")


if __name__ == "__main__":
    test_python_bit_exact_identities()
    test_musa_imma_prefill_contract()
    print("ALL WAVE8 MUSA IMMA AUDITS PASSED")
