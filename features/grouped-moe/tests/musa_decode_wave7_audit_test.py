#!/usr/bin/env python3
"""Wave 7 adversarial audit for MUSA fused routed gate/up, rows==1 128-lane decode, and zero-fence GR down."""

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
        for sym in (
            "__CUDACC__",
            "__HIPCC__",
            "__MUSA_BUILD__",
            "__HIP_PLATFORM_AMD__",
            "STRATA_USE_HIP",
            "STRATA_GPU_METAL",
        ):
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


def test_grouped_hip_musa_fused_routed_and_gr_down() -> None:
    from seams_loader import expand_local_includes
    grouped_raw = expand_local_includes(ROOT / "features/grouped-moe/src/grouped.hip")
    hpp_raw = (ROOT / "features/grouped-moe/src/grouped.hpp").read_text(encoding="utf-8")

    # 1. MUSA grouped.hip exposes fused routed gate/up and has zero RDNA2 "+v" inline asm
    musa = preprocess_conditional(grouped_raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    for sym in (
        "bool routed_gate_up_supported(",
        "bool mixed_gate_up_supported(",
        "void routed_gate_up_q8(",
        "void mixed_gate_up_q8(",
    ):
        require(sym in musa, f"MUSA grouped.hip must compile {sym}")
    require('"+v"' not in musa,
            "MUSA grouped.hip must NOT contain RDNA2 inline asm '+v' constraint (must guard under __HIP_PLATFORM_AMD__)")

    # 2. Zero-fence q4_gr_down_nofence contract
    require("bool q4_gr_down_nofence(" in hpp_raw, "grouped.hpp must declare q4_gr_down_nofence")
    gr_down_kern = re.sub(r"//.*", "", extract_function_body(musa, "q4_gr_down_q8_nofence_kernel("))
    require("__threadfence" not in gr_down_kern, "q4_gr_down_q8_nofence_kernel must have ZERO __threadfence")
    require("atomicAdd" not in gr_down_kern, "q4_gr_down_q8_nofence_kernel must have ZERO atomicAdd")
    require("device::quantize(" in gr_down_kern,
            "q4_gr_down_q8_nofence_kernel must reuse epilogue.cuh device::quantize for exact Q8_1 ds.y")

    gr_down_host = re.sub(r"//.*", "", extract_function_body(musa, "bool q4_gr_down_nofence("))
    require("w_type != 8" in gr_down_host, "q4_gr_down_nofence must reject non-Q8_0 weights")
    require("rows < 1 || rows > 8" in gr_down_host, "q4_gr_down_nofence must bound rows in [1, 8]")
    require("hc_dim % 32" in gr_down_host and "hc_lr % 32" in gr_down_host,
            "q4_gr_down_nofence must validate hc_dim and hc_lr alignment")

    # 3. HIP preserves RDNA2 inline asm & existing paths
    hip = preprocess_conditional(grouped_raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})
    require('"+v"' in hip, "HIP grouped.hip must preserve RDNA2 inline asm barrier in Q2_K path")
    print("PASS: grouped.hip MUSA fused routed & zero-fence q4_gr_down_nofence audit")


def test_seams_musa_decode_and_cuda_isolation() -> None:
    from seams_loader import load_grouped_moe_seams_sources
    raw = load_grouped_moe_seams_sources(ROOT / "features/grouped-moe/src/seams.cpp")

    # 1. MUSA seams.cpp
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    moe_card = re.sub(r"//.*", "", extract_function_body(musa, "bool moe_card("))
    require("native_scalar = false" in moe_card,
            "MUSA moe_card must set native_scalar = false so rows==1 enters 128-lane kernels")
    require("current.fused_layer = &layer" in moe_card,
            "MUSA moe_card must enable fused gate/up/SwiGLU/Q8_1 path")
    require("routed_gate_up_supported(" in moe_card and "mixed_gate_up_supported(" in moe_card,
            "MUSA moe_card must probe routed_gate_up_supported / mixed_gate_up_supported")

    routed_fn = re.sub(r"//.*", "", extract_function_body(musa, "bool routed("))
    require("gm::routed_gate_up_q8(" in routed_fn and "gm::mixed_gate_up_q8(" in routed_fn,
            "MUSA routed seam must launch gm::routed_gate_up_q8 / gm::mixed_gate_up_q8")
    require("cohort->gate_up_fused = true" in routed_fn,
            "MUSA routed seam must set cohort->gate_up_fused = true")

    swiglu_q8 = re.sub(r"//.*", "", extract_function_body(musa, "void swiglu_q8_rows("))
    require("c->gate_up_fused" in swiglu_q8,
            "MUSA swiglu_q8_rows must skip redundant SwiGLU+Q8 when c->gate_up_fused is set")

    dense_ok = re.sub(r"//.*", "", extract_function_body(musa, "bool dense_ok("))
    require("rows >= 1" in dense_ok, "MUSA dense_ok must allow Q8_0 rows >= 1 (128-lane warp)")

    lin_raw = re.sub(r"//.*", "", extract_function_body(musa, "void lin_raw("))
    require("rows <= 8" not in lin_raw,
            "MUSA lin_raw must route Q8_0 rows 1..16 to 128-thread batched_q8 rather than bx=32 stock")

    lin_pair = re.sub(r"//.*", "", extract_function_body(musa, "void lin_pair("))
    require("rows > 8" not in lin_pair,
            "MUSA lin_pair must route Q8_0 rows 1..16 to 128-thread batched_q8 pair")

    gr_finish = re.sub(r"//.*", "", extract_function_body(musa, "void q4_gr_finish("))
    require("gm::q4_gr_down_nofence(" in gr_finish,
            "MUSA q4_gr_finish must prefer single-kernel zero-fence gm::q4_gr_down_nofence")

    # 2. Pure CUDA isolation (RTX 3070 Ti zero regression!)
    cuda = preprocess_conditional(raw, {"__CUDACC__"})
    cuda_moe = re.sub(r"//.*", "", extract_function_body(cuda, "bool moe_card("))
    require("native_scalar = rows == 1" in cuda_moe, "pure CUDA moe_card must keep native_scalar = rows == 1")
    require("current.fused_layer" not in cuda_moe, "pure CUDA moe_card must not enable HIP/MUSA fused_layer")
    cuda_dense = re.sub(r"//.*", "", extract_function_body(cuda, "bool dense_ok("))
    require("rows >= 2" in cuda_dense, "pure CUDA dense_ok must preserve rows >= 2")
    cuda_lin = re.sub(r"//.*", "", extract_function_body(cuda, "void lin_raw("))
    require("rows <= 8" in cuda_lin, "pure CUDA lin_raw must preserve Q8_0 rows <= 8 stock path")
    cuda_pair = re.sub(r"//.*", "", extract_function_body(cuda, "void lin_pair("))
    require("rows > 8" in cuda_pair, "pure CUDA lin_pair must preserve Q8_0 rows > 8 threshold")
    print("PASS: seams.cpp MUSA decode fusion & pure CUDA zero-regression audit")


if __name__ == "__main__":
    test_grouped_hip_musa_fused_routed_and_gr_down()
    test_seams_musa_decode_and_cuda_isolation()
    print("ALL WAVE7 MUSA DECODE AUDITS PASSED")
