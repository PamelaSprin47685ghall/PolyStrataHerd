#!/usr/bin/env python3
"""Adversarial math & hardware-contract tests for Wave B: MTT S80 UINT8 IMMA offline repack."""

from __future__ import annotations
import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes

import math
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
        e = expr.strip()
        e = re.sub(r"//.*", "", e)
        e = re.sub(r"/\*.*?\*/", "", e)
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if (m.group(1) or m.group(2)) in defines else "False",
            e,
        )
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"):
            e = re.sub(rf"\b{sym}\b", "True" if sym in defines else "False", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return True

    for line in text.splitlines():
        s = line.strip()
        parent_active = all(a for _, a, _ in stack)
        if s.startswith("#ifdef "):
            sym = s.split()[1]
            cond = sym in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#ifndef "):
            sym = s.split()[1]
            cond = sym not in defines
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
            cond = not taken
            stack.append((p_act, p_act and cond, True))
        elif s.startswith("#endif"):
            if stack:
                stack.pop()
        else:
            if parent_active:
                out.append(line)
    return "\n".join(out)


def quantize_group_u8(vals: list[float]) -> tuple[list[int], float, int]:
    """Per-256 symmetric UINT8 quantization with +128 offset and exact w_sum/x_sum."""
    require(len(vals) == 256, "group size must be 256")
    max_abs = max(abs(v) for v in vals)
    if max_abs == 0.0:
        qs = [128] * 256
        return qs, 0.0, 256 * 128
    scale = max_abs / 127.0
    inv = 1.0 / scale
    qs: list[int] = []
    s = 0
    for v in vals:
        q = int(round(v * inv))
        if q < -127:
            q = -127
        elif q > 127:
            q = 127
        u = q + 128
        require(1 <= u <= 255, f"quantized u8 out of [1,255]: {u}")
        qs.append(u)
        s += u
    return qs, scale, s


def imma_dot_group(w_vals: list[float], x_vals: list[float]) -> tuple[float, int, int]:
    wq, ws, wsum = quantize_group_u8(w_vals)
    xq, xs, xsum = quantize_group_u8(x_vals)
    # Exact signed dot from centered codes
    signed_exact = sum((w - 128) * (x - 128) for w, x in zip(wq, xq))
    # Unsigned IMMA dot + bias cancellation identity
    u8_raw = sum(w * x for w, x in zip(wq, xq))
    require(0 <= u8_raw <= 256 * 255 * 255 < (1 << 31), f"INT32 overflow risk: {u8_raw}")
    u8_canceled = u8_raw - 128 * (wsum + xsum) + 256 * 16384
    require(
        u8_canceled == signed_exact,
        f"UINT8 IMMA bias cancellation mismatch: {u8_canceled} != {signed_exact}",
    )
    out = float(u8_canceled) * (ws * xs)
    require(math.isfinite(out), f"non-finite output: {out}")
    return out, u8_raw, u8_canceled


def test_imma_u8_bias_identity_and_adversarial_accuracy() -> None:
    rng = random.Random(20261209)

    # 1. All-zero weights & inputs (zero division / NaN guard)
    z = [0.0] * 256
    rand_x = [rng.gauss(0.0, 1.0) for _ in range(256)]
    for w, x in ((z, z), (z, rand_x), (rand_x, z)):
        out, _, canceled = imma_dot_group(w, x)
        require(out == 0.0 and canceled == 0, f"zero vector produced non-zero {out}, {canceled}")

    # 2. Extreme values: all +max, all -max, alternating checkerboard, single giant outlier
    extremes = [
        ([1e3] * 256, [1e3] * 256),
        ([-1e3] * 256, [1e3] * 256),
        ([1e2 if i % 2 == 0 else -1e2 for i in range(256)], [-50.0 if i % 2 == 0 else 50.0 for i in range(256)]),
        ([1e4] + [1e-3 * rng.gauss(0.0, 1.0) for _ in range(255)], [1.0] + [rng.gauss(0.0, 1.0) for _ in range(255)]),
    ]
    for w, x in extremes:
        imma_dot_group(w, x)

    # 3. Multi-group Qwen4 realistic K dimensions: 256, 512, 2048, 8192, 12288
    for k in (256, 512, 2048, 8192, 12288):
        n_rows = 8
        x = [rng.gauss(0.0, 0.8) for _ in range(k)]
        ref_y: list[float] = []
        imma_y: list[float] = []
        for _ in range(n_rows):
            w = [rng.gauss(0.0, 0.05) for _ in range(k)]
            ref = sum(a * b for a, b in zip(w, x))
            acc = 0.0
            for g in range(0, k, 256):
                val, _, _ = imma_dot_group(w[g : g + 256], x[g : g + 256])
                acc += val
            ref_y.append(ref)
            imma_y.append(acc)
        dot_ry = sum(a * b for a, b in zip(ref_y, imma_y))
        norm_r = math.sqrt(sum(a * a for a in ref_y))
        norm_i = math.sqrt(sum(a * a for a in imma_y))
        cos = dot_ry / (norm_r * norm_i + 1e-12)
        rel_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref_y, imma_y))) / (norm_r + 1e-12)
        require(cos >= 0.999, f"K={k} cosine too low: {cos:.6f}")
        require(rel_l2 < 0.03, f"K={k} relative L2 error too high: {rel_l2:.6f}")
    print("PASS: per-K256 UINT8 IMMA exact bias cancellation & Qwen4-dimension accuracy")


def test_contig64_bijection_mapping() -> None:
    """Verify Contig64 weight layout is an exact bijection over [0, n_out * n_in) with zero overlap."""
    for n_out, n_in in ((64, 256), (128, 512), (192, 256)):
        k64 = n_in // 64
        seen: set[int] = set()
        for r in range(n_out):
            b64 = r >> 6
            sub = (r >> 4) & 3
            r16 = r & 15
            for c in range(n_in):
                kt = c >> 6
                ks = (c >> 4) & 3
                k4 = (c >> 2) & 3
                lane = (r16 << 2) | k4
                u4_idx = ((b64 * k64 + kt) * 4 + sub) * 64 + lane
                byte_off = u4_idx * 16 + ks * 4 + (c & 3)
                require(0 <= byte_off < n_out * n_in, f"out-of-range Contig64 offset: {byte_off}")
                require(byte_off not in seen, f"duplicate Contig64 offset at ({r},{c}) -> {byte_off}")
                seen.add(byte_off)
        require(len(seen) == n_out * n_in, f"incomplete bijection: {len(seen)} != {n_out * n_in}")
    print("PASS: Contig64 weight layout exact bijection & zero-overlap check")


def check_imma_repack_sources(hpp_text: str, hip_text: str) -> None:
    require("ImmaU8Meta" in hpp_text, "imma_repack.hpp must define ImmaU8Meta")
    require("imma_u8_bytes(" in hpp_text, "imma_repack.hpp must declare imma_u8_bytes(int n_in, int n_out)")
    require("imma_register_u8(" in hpp_text and "imma_lookup_u8(" in hpp_text,
            "imma_repack.hpp must declare imma_register_u8 and imma_lookup_u8")

    # MUSA branch must invoke genuine mp_21 hardware IMMA instructions for both Decode and Prefill
    musa = preprocess_conditional(hip_text, {"__CUDACC__", "__MUSA_BUILD__"})
    musa_code = re.sub(r"//.*", "", musa)
    has_raw_imma = "__musa_imma_m16n8k16_mma(" in musa_code
    has_wmma_imma = ("mtmusa::wmma" in musa_code and "mma_sync(" in musa_code and "unsigned char" in musa_code)
    require(has_raw_imma or has_wmma_imma,
            "MUSA imma_repack.hip must invoke mp_21 hardware IMMA (__musa_imma_m16n8k16_mma or mtmusa::wmma::mma_sync)")
    require("imma_u8_decode" in musa_code and "imma_u8_prefill" in musa_code,
            "MUSA imma_repack.hip must implement both Decode and Prefill IMMA kernels")
    require("__activemask(" not in musa_code,
            "MUSA imma_repack.hip must NEVER call __activemask()")
    # Allow ONLY capture-guarded one-time per-device persistent scratch helper paired with imma_release_repack_scratch
    allowed_scratch_helpers = ("imma_repack_gdn_cx_scratch",)
    musa_no_scratch = musa_code
    for hname in allowed_scratch_helpers:
        m_h = re.search(rf"static\s+uint8_t\s*\*\s*{hname}\s*\([^)]*\)[^;{{]*\{{", musa_no_scratch)
        if m_h:
            depth = 0
            end_i = m_h.end()
            for j in range(m_h.end() - 1, len(musa_no_scratch)):
                if musa_no_scratch[j] == "{":
                    depth += 1
                elif musa_no_scratch[j] == "}":
                    depth -= 1
                    if depth == 0:
                        end_i = j + 1
                        break
            hblk = musa_no_scratch[m_h.start():end_i]
            require("cudaStreamIsCapturing" in hblk,
                    f"CAPTURE-SAFETY VIOLATION: {hname} must guard cudaMalloc with cudaStreamIsCapturing")
            musa_no_scratch = musa_no_scratch[:m_h.start()] + musa_no_scratch[end_i:]
    require("cudaMalloc(" not in musa_no_scratch and "musaMalloc(" not in musa_no_scratch,
            "MUSA imma_repack.hip decode/prefill runtime kernels must NOT call cudaMalloc/musaMalloc")
    if "cudaMalloc(" in musa_code:
        require("imma_release_repack_scratch(" in hpp_text and "imma_release_repack_scratch(" in musa_code,
                "MYSTERY-2 VIOLATION: persistent scratch helper must have symmetric imma_release_repack_scratch teardown")
    require("uint4" in musa_code,
            "MUSA imma_repack.hip must use 128-bit uint4 coalesced loads")

    # Pure CUDA and HIP must compile out all MUSA wmma/imma kernels cleanly
    for label, defs in (("CUDA", {"__CUDACC__"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"})):
        other = preprocess_conditional(hip_text, defs)
        other_code = re.sub(r"//.*", "", other)
        require("mtmusa::wmma" not in other_code, f"{label} build leaked mtmusa::wmma!")
        require("__musa_imma_" not in other_code, f"{label} build leaked __musa_imma_* intrinsic!")
        require("mma_sync(" not in other_code, f"{label} build leaked MUSA mma_sync!")


def test_self_adversarial_negatives() -> None:
    bad_hpp = "struct ImmaU8Meta {}; size_t imma_u8_bytes(int, int); void imma_register_u8(); void imma_lookup_u8();"
    # 1. Missing __MUSA_BUILD__ guard -> CUDA leak caught
    bad_hip_leak = "void f() { __musa_imma_m16n8k16_mma(0); uint4 v; /* imma_u8_decode imma_u8_prefill */ }"
    caught = False
    try:
        check_imma_repack_sources(bad_hpp, bad_hip_leak)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: CUDA __musa_imma_ leak was NOT caught!")

    # 2. __activemask inside MUSA guard caught
    bad_hip_mask = "#if defined(__MUSA_BUILD__)\nvoid imma_u8_decode() { __musa_imma_m16n8k16_mma(0); uint4 v; __activemask(); }\nvoid imma_u8_prefill() {}\n#endif"
    caught = False
    try:
        check_imma_repack_sources(bad_hpp, bad_hip_mask)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: __activemask() in MUSA kernel was NOT caught!")

    # 3. Direct cudaMalloc outside allowed scratch helper caught
    bad_hip_malloc = "#if defined(__MUSA_BUILD__)\nvoid imma_u8_decode() { __musa_imma_m16n8k16_mma(0); uint4 v; void* p; cudaMalloc(&p, 64); }\nvoid imma_u8_prefill() {}\n#endif"
    caught = False
    try:
        check_imma_repack_sources(bad_hpp, bad_hip_malloc)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: hot-path cudaMalloc in MUSA kernel was NOT caught!")

    # 4. Scratch helper without cudaStreamIsCapturing caught
    bad_hip_nocap = "#if defined(__MUSA_BUILD__)\nstatic uint8_t* imma_repack_gdn_cx_scratch(int d, cudaStream_t s) { void* p; cudaMalloc(&p, 64); return (uint8_t*)p; }\nvoid imma_release_repack_scratch(int d) {}\nvoid imma_u8_decode() { __musa_imma_m16n8k16_mma(0); uint4 v; }\nvoid imma_u8_prefill() {}\n#endif"
    bad_hpp_rel = bad_hpp + " void imma_release_repack_scratch(int);"
    caught = False
    try:
        check_imma_repack_sources(bad_hpp_rel, bad_hip_nocap)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: unguarded scratch cudaMalloc was NOT caught!")

    # 5. Capture-guarded scratch helper without symmetric imma_release_repack_scratch caught
    bad_hip_norel = "#if defined(__MUSA_BUILD__)\nstatic uint8_t* imma_repack_gdn_cx_scratch(int d, cudaStream_t s) { cudaStreamIsCapturing(s, 0); void* p; cudaMalloc(&p, 64); return (uint8_t*)p; }\nvoid imma_u8_decode() { __musa_imma_m16n8k16_mma(0); uint4 v; }\nvoid imma_u8_prefill() {}\n#endif"
    caught = False
    try:
        check_imma_repack_sources(bad_hpp, bad_hip_norel)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: missing symmetric imma_release_repack_scratch was NOT caught!")
    print("PASS: self-test adversarial negative checks")


def test_imma_repack_files_present_and_valid() -> None:
    hpp_path = ROOT / "features/grouped-moe/src/imma_repack.hpp"
    hip_path = ROOT / "features/grouped-moe/src/imma_repack.hip"
    require(hpp_path.exists(), f"missing {hpp_path}")
    require(hip_path.exists(), f"missing {hip_path}")
    check_imma_repack_sources(hpp_path.read_text(encoding="utf-8"), expand_local_includes(hip_path))
    print("PASS: imma_repack.hpp & imma_repack.hip MUSA IMMA contract & CUDA/HIP isolation")


if __name__ == "__main__":
    test_imma_u8_bias_identity_and_adversarial_accuracy()
    test_contig64_bijection_mapping()
    test_self_adversarial_negatives()
    test_imma_repack_files_present_and_valid()
    print("ALL WAVE B IMMA REPACK MATH & CONTRACT TESTS PASSED")
