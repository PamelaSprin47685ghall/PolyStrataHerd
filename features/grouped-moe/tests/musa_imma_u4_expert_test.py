#!/usr/bin/env python3
"""Adversarial math, bijection, & isolation tests for Wave C: MTT S80 U4 Contig64 IMMA Experts."""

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


def quantize_group_u4(vals: list[float]) -> tuple[list[int], float, int]:
    """Per-256 LS-optimal MSE-clipped UINT4 quantization with +8 offset: q in [-8, +7] -> u = q + 8 in [0, 15]."""
    require(len(vals) == 256, "group size must be 256")
    max_abs = max(abs(v) for v in vals)
    if max_abs == 0.0:
        return [8] * 256, 0.0, 256 * 8
    best_mse = 1e30
    best: tuple[list[int], float, int] | None = None
    for c in (1.0, 0.88, 0.78, 0.70):
        sc0 = (max_abs * c) / 7.5
        inv = 1.0 / sc0
        qs_i = [max(-8, min(7, int(round(v * inv)))) for v in vals]
        qq = sum(q * q for q in qs_i)
        if qq == 0:
            continue
        sc = sum(v * q for v, q in zip(vals, qs_i)) / qq
        mse = sum((v - q * sc) ** 2 for v, q in zip(vals, qs_i))
        if mse < best_mse:
            best_mse = mse
            us = [q + 8 for q in qs_i]
            s = sum(us)
            require(all(0 <= u <= 15 for u in us), "u4 out of [0, 15]")
            require(0 <= s <= 256 * 15 < 65536, f"u4 wsum overflow: {s}")
            best = (us, sc, s)
    require(best is not None, "LS-optimal U4 search failed")
    return best


def quantize_group_u8(vals: list[float]) -> tuple[list[int], float, int]:
    """Per-256 symmetric UINT8 activation quantization with +128 offset."""
    require(len(vals) == 256, "group size must be 256")
    max_abs = max(abs(v) for v in vals)
    if max_abs == 0.0:
        return [128] * 256, 0.0, 256 * 128
    scale = max_abs / 127.0
    inv = 1.0 / scale
    qs: list[int] = []
    s = 0
    for v in vals:
        q = int(round(v * inv))
        q = -127 if q < -127 else (127 if q > 127 else q)
        u = q + 128
        qs.append(u)
        s += u
    return qs, scale, s


def imma_u4_u8_dot_group(w_vals: list[float], x_vals: list[float]) -> tuple[float, int, int]:
    wq, ws, wsum = quantize_group_u4(w_vals)
    xq, xs, xsum = quantize_group_u8(x_vals)
    signed_exact = sum((w - 8) * (x - 128) for w, x in zip(wq, xq))
    raw_u8_imma = sum(w * x for w, x in zip(wq, xq))
    require(0 <= raw_u8_imma <= 256 * 15 * 255 < (1 << 31), f"INT32 overflow: {raw_u8_imma}")
    canceled = raw_u8_imma - (wsum << 7) - (xsum << 3) + (256 << 10)
    require(
        canceled == signed_exact,
        f"U4xU8 IMMA bias cancellation mismatch: {canceled} != {signed_exact}",
    )
    out = float(canceled) * (ws * xs)
    require(math.isfinite(out), f"non-finite output: {out}")
    return out, raw_u8_imma, canceled


def test_u4_u8_bias_identity_and_qwen4_expert_accuracy() -> None:
    rng = random.Random(2026120902)
    z = [0.0] * 256
    rx = [rng.gauss(0.0, 1.0) for _ in range(256)]
    for w, x in ((z, z), (z, rx), (rx, z)):
        out, _, c = imma_u4_u8_dot_group(w, x)
        require(out == 0.0 and c == 0, f"zero vector failed: {out}, {c}")

    for w, x in (
        ([1e3] * 256, [1e3] * 256),
        ([-1e3] * 256, [1e3] * 256),
        ([10.0 if i % 2 == 0 else -10.0 for i in range(256)], [-2.0 if i % 2 == 0 else 2.0 for i in range(256)]),
        ([500.0] + [0.01 * rng.gauss(0.0, 1.0) for _ in range(255)], [1.0] + [rng.gauss(0.0, 1.0) for _ in range(255)]),
    ):
        imma_u4_u8_dot_group(w, x)

    # Qwen4 expert shapes: gate/up K=2048, down K=512
    for k in (512, 2048):
        n_rows = 16
        x = [rng.gauss(0.0, 0.8) for _ in range(k)]
        ref_y, got_y = [], []
        for _ in range(n_rows):
            w = [rng.gauss(0.0, 0.05) for _ in range(k)]
            ref = sum(a * b for a, b in zip(w, x))
            acc = 0.0
            for g in range(0, k, 256):
                v, _, _ = imma_u4_u8_dot_group(w[g : g + 256], x[g : g + 256])
                acc += v
            ref_y.append(ref)
            got_y.append(acc)
        dot = sum(a * b for a, b in zip(ref_y, got_y))
        nr = math.sqrt(sum(a * a for a in ref_y))
        ng = math.sqrt(sum(a * a for a in got_y))
        cos = dot / (nr * ng + 1e-12)
        require(cos >= 0.990, f"U4 expert K={k} cosine too low: {cos:.6f}")
    print("PASS: Per-256 U4xU8 exact bias cancellation & Qwen4 expert accuracy (cos >= 0.990)")


def test_u4_contig64_nibble_bijection_and_unpack() -> None:
    """Verify U4 Contig64 nibble packing is an exact bijection and in-register mask/shift recovers all 8 K-steps."""
    rng = random.Random(12345)
    for n_out, n_in in ((64, 256), (128, 512)):
        k128 = n_in // 128
        total_u32 = (n_out * n_in) // 8
        buf_u32 = [0] * total_u32
        mat = [[rng.randint(1, 15) for _ in range(n_in)] for _ in range(n_out)]

        # Pack into U4 Contig64 layout
        for r in range(n_out):
            b64 = r >> 6
            sub = (r >> 4) & 3
            r16 = r & 15
            for kt in range(k128):
                tile_u4_base = ((b64 * k128 + kt) * 4 + sub) * 64
                for k4 in range(4):
                    lane = (r16 << 2) | k4
                    u32_base = (tile_u4_base + lane) * 4
                    for p in range(4):  # 4 pairs of 16-K steps = 128 K!
                        w_word = 0
                        for byte_i in range(4):
                            lo = mat[r][kt * 128 + (2 * p + 0) * 16 + k4 * 4 + byte_i]
                            hi = mat[r][kt * 128 + (2 * p + 1) * 16 + k4 * 4 + byte_i]
                            w_word |= ((lo & 0xF) | ((hi & 0xF) << 4)) << (8 * byte_i)
                        buf_u32[u32_base + p] = w_word

        # Verify in-register unpack matches every single (r, c)
        for r in range(n_out):
            b64 = r >> 6
            sub = (r >> 4) & 3
            r16 = r & 15
            for kt in range(k128):
                tile_u4_base = ((b64 * k128 + kt) * 4 + sub) * 64
                for k4 in range(4):
                    lane = (r16 << 2) | k4
                    u32_base = (tile_u4_base + lane) * 4
                    for p in range(4):
                        word = buf_u32[u32_base + p]
                        a_even = word & 0x0F0F0F0F
                        a_odd = (word >> 4) & 0x0F0F0F0F
                        for byte_i in range(4):
                            got_even = (a_even >> (8 * byte_i)) & 0xFF
                            got_odd = (a_odd >> (8 * byte_i)) & 0xFF
                            exp_even = mat[r][kt * 128 + (2 * p + 0) * 16 + k4 * 4 + byte_i]
                            exp_odd = mat[r][kt * 128 + (2 * p + 1) * 16 + k4 * 4 + byte_i]
                            require(got_even == exp_even and got_odd == exp_odd,
                                    f"unpack mismatch at r={r}, kt={kt}, p={p}, k4={k4}, b={byte_i}")
    print("PASS: U4 Contig64 nibble packing bijection & 0x0F0F0F0F in-register unpack")


def check_u4_expert_sources(hpp_text: str, hip_text: str) -> None:
    require("ImmaU4ExpertLayer" in hpp_text, "imma_u4_experts.hpp must define ImmaU4ExpertLayer")
    require("imma_u4_bytes(" in hpp_text, "imma_u4_experts.hpp must declare imma_u4_bytes")
    require("imma_u4_moe_decode(" in hpp_text and "imma_u4_moe_prefill(" in hpp_text,
            "imma_u4_experts.hpp must declare both Decode and Prefill MoE entrypoints")

    musa = preprocess_conditional(hip_text, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    musa_code = re.sub(r"//.*", "", musa)
    require("__musa_imma_m16n8k16_mma(" in musa_code, "MUSA U4 experts must invoke __musa_imma_m16n8k16_mma")
    require("0x0F0F0F0Fu" in musa_code or "0x0f0f0f0fu" in musa_code,
            "MUSA U4 experts must perform in-register 0x0F0F0F0F nibble unpacking")
    require("uint4" in musa_code, "MUSA U4 experts must use 128-bit uint4 coalesced loads")
    require("__activemask(" not in musa_code, "MUSA U4 experts must NEVER call __activemask()")
    # Allow ONLY capture-guarded one-time per-device persistent scratch helpers paired with imma_release_u4_scratch
    allowed_scratch_helpers = ("imma_moe_h_preq_scratch", "imma_gdn_scale_cx_scratch", "imma_u3_r8_16row_scratch")
    musa_no_scratch = musa_code
    for hname in allowed_scratch_helpers:
        m_h = re.search(rf"static\s+uint8_t\s*\*\s*{hname}\s*\([^)]*\)[^;{{]*\{{", musa_no_scratch)
        if m_h:
            depth = 0
            end_i = m_h.end() - 1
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
            "ZERO-DUPLICATE/ZERO-ALLOC VIOLATION: imma_u4_experts.hip hot/launch paths must NEVER call cudaMalloc/musaMalloc")
    if "cudaMalloc(" in musa_code:
        require("imma_release_u4_scratch(" in hpp_text and "imma_release_u4_scratch(" in musa_code,
                "MYSTERY-2 VIOLATION: persistent scratch helpers must have symmetric imma_release_u4_scratch teardown")

    for label, defs in (("CUDA", {"__CUDACC__"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"})):
        other = preprocess_conditional(hip_text, defs)
        other_code = re.sub(r"//.*", "", other)
        require("__musa_imma_" not in other_code, f"{label} build leaked __musa_imma_*!")


def check_seams_u4_experts(seams_text: str) -> None:
    fill_sym = '"_ZN6strata4poly6Engine17fill_expert_cacheEv"'
    musa = preprocess_conditional(seams_text, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    musa_code = re.sub(r"//.*", "", musa)
    require(fill_sym in musa_code, "MUSA seams.cpp must register Engine::fill_expert_cache Dobby seam")
    require("musa_fill_expert_cache" in musa_code, "MUSA seams.cpp must define musa_fill_expert_cache")
    require("freeze_experts_ = true" in musa_code and "freeze_experts_asked_ = true" in musa_code,
            "musa_fill_expert_cache must freeze experts to prevent eviction/mixing")
    require("imma_u4_moe_decode(" in musa_code and "imma_u4_moe_prefill(" in musa_code,
            "MUSA seams.cpp must wire both imma_u4_moe_decode and imma_u4_moe_prefill")

    for label, defs in (("CUDA", {"__CUDACC__"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"})):
        other = preprocess_conditional(seams_text, defs)
        other_code = re.sub(r"//.*", "", other)
        require(fill_sym not in other_code, f"{label} build leaked Engine::fill_expert_cache seam!")
        if label == "CUDA":
                    require("imma_lookup_u4_experts" not in other_code and "imma_lookup_u4_dense" not in other_code,
                    f"{label} build leaked MUSA U4 IMMA lookups!")


if __name__ == "__main__":
    test_u4_u8_bias_identity_and_qwen4_expert_accuracy()
    test_u4_contig64_nibble_bijection_and_unpack()
    hpp = ROOT / "features/grouped-moe/src/imma_u4_experts.hpp"
    hip = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
    from seams_loader import load_grouped_moe_seams_sources
    seams = ROOT / "features/grouped-moe/src/seams.cpp"
    if hpp.exists() and hip.exists():
        check_u4_expert_sources(hpp.read_text(encoding="utf-8"), expand_local_includes(hip))
        check_seams_u4_experts(load_grouped_moe_seams_sources(seams))
        print("PASS: imma_u4_experts.{hpp,hip} & seams.cpp MUSA contract + CUDA/HIP isolation")
        print("ALL WAVE C U4 EXPERT IMMA TESTS PASSED")
    else:
        raise SystemExit("RED (expected before implementation): imma_u4_experts.{hpp,hip} not yet created")
