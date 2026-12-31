#!/usr/bin/env python3
"""Wave 7 adversarial static & algorithmic audit for MUSA SAW4 regQ decode & fused KV store."""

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
            "HERD_TURBOQUANT_TEST_DIAGNOSTICS",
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


def test_attention_overhaul_musa_regq_and_merge() -> None:
    path = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
    raw = expand_local_includes(path)

    # 1. MUSA build: ov_saw_regq_scan defined and wired into all 3 skinny entrypoints
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})
    regq_body = extract_function_body(musa, "ov_saw_regq_scan(")
    regq_code = re.sub(r"//.*", "", regq_body)
    require("ov_saw_dot8" not in regq_code, "ov_saw_regq_scan must NEVER call scalar ov_saw_dot8")
    require(
        ("float4 qr[4]" in regq_code)
        or ("q4_scaled" in regq_code and "OvSawQ16" in regq_code and "ov_saw_quant_q128_u16_pair" in regq_code),
        "ov_saw_regq_scan must pin Q in thread registers (float4 qr[4] or on-demand q4_scaled + OvSawQ16 dp4a pair)",
    )
    require("sk[Tile][8]" in regq_code or "sk[32][8]" in regq_code or "sk[SubTile][8]" in regq_code,
            "ov_saw_regq_scan must use single shared uint4 sk[Tile|SubTile|32][8] buffer reused for K and V")
    require("values[" not in regq_code and "q[8]" not in regq_code,
            "ov_saw_regq_scan must NOT allocate separate values[32][8] or q[8][8][8] SMEM (keep SMEM <= 6 KiB)")
    require("Selected" in regq_code and "-INFINITY" in regq_code,
            "ov_saw_regq_scan must handle Selected kp < 0 sentinel cleanly")
    require("main_heads" in regq_code and "tail" in regq_code,
            "ov_saw_regq_scan must preserve overflow tail/main_heads routing")
    require(("__shfl_xor" in regq_code and ", 16)" in regq_code) or
            ("base16 + l16 + 8" in regq_code and "__shfl" not in regq_code),
            "ov_saw_regq_scan must reduce 16-lane per-head dot product (via 16-lane SMEM tree or shfl_xor)")

    for fn in ("ov_saw_skinny(", "ov_saw_selected(", "ov_saw_skinny_seqs("):
        body = re.sub(r"//.*", "", extract_function_body(musa, fn))
        require("ov_saw_regq_scan<" in body, f"MUSA {fn} must dispatch to ov_saw_regq_scan")
        require("ov_saw_skinny_scan<" not in body, f"MUSA {fn} must NOT fall into scalar ov_saw_dot8 skinny_scan")

    merge_seqs = re.sub(r"//.*", "", extract_function_body(musa, "ov_saw_skinny_merge_seqs("))
    require("split_count >= 8" in merge_seqs or "ov_saw_skinny_merge_row<4, Workers>" in merge_seqs,
            "MUSA ov_saw_skinny_merge_seqs must engage 4-part/2-worker merge (at split_count >= 8 or unconditionally)")
    launch_seqs = re.sub(r"//.*", "", extract_function_body(musa, "ov_launch_saw_seqs("))
    require("ov_saw_skinny_merge_seqs<Rows, 2><<<merge, 128" in launch_seqs,
            "MUSA ov_launch_saw_seqs must launch merge with 128 threads (Workers=2, zero wasted lanes)")

    # 2. Pure CUDA & HIP isolation
    cuda = preprocess_conditional(raw, {"__CUDACC__"})
    require("ov_saw_regq_scan(" not in cuda, "pure CUDA build must not compile MUSA-only ov_saw_regq_scan")
    hip = preprocess_conditional(raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})
    require("ov_saw_pack_seqs<<<" in hip, "HIP build must retain ov_saw_pack_seqs fast path")
    require("ov_saw_regq_scan(" not in hip, "HIP build must keep RDNA2 v_dot8_i32_i4 skinny scan")
    print("PASS: attention_overhaul.hip MUSA regQ & 128-thread merge audit")


def test_saw4_fused_kv_store_musa() -> None:
    hdr = (ROOT / "features/turboquant-kv/include/saw4_gpu.hpp").read_text(encoding="utf-8")
    hip_src = expand_local_includes(ROOT / "features/turboquant-kv/src/saw4.hip")
    seams = expand_local_includes(ROOT / "features/turboquant-kv/src/seams_cuda.cpp")

    musa_hdr = preprocess_conditional(hdr, {"__CUDACC__", "__MUSA_BUILD__"})
    require("store_kv_rows_device(" in musa_hdr, "saw4_gpu.hpp must expose store_kv_rows_device on MUSA")
    require("store_kv_rows(" in musa_hdr, "saw4_gpu.hpp must expose store_kv_rows on MUSA")

    musa_src = preprocess_conditional(hip_src, {"__CUDACC__", "__MUSA_BUILD__"})
    require("void store_kv_rows_device(" in musa_src, "saw4.hip must define store_kv_rows_device on MUSA")
    require("void store_kv_rows(" in musa_src, "saw4.hip must define store_kv_rows on MUSA")

    musa_seams = preprocess_conditional(seams, {"__CUDACC__", "__MUSA_BUILD__"})
    q4rows = re.sub(r"//.*", "", extract_function_body(musa_seams, "void q4rows("))
    require("herd::saw4::store_kv_rows_device(" in q4rows,
            "MUSA seams_cuda.cpp q4rows graph path must fuse K+V via store_kv_rows_device")
    require("herd::saw4::store_kv_rows(" in q4rows,
            "MUSA seams_cuda.cpp q4rows non-graph path must fuse K+V via store_kv_rows")
    require("saw4::store_key_rows(" not in q4rows and "saw4::store_value_rows(" not in q4rows,
            "MUSA seams_cuda.cpp q4rows must not split K/V into two SAW4 encode launches")
    print("PASS: saw4 fused KV store MUSA audit")


def test_regq_algorithm_numerical_equivalence() -> None:
    """Adversarial numerical simulation of 8-head x 16-lane regQ scan across ragged & Selected shapes."""
    rng = random.Random(20261209)

    def s4_nib(v: int) -> int:
        n = v & 0xF
        return n - ((n & 8) << 1)

    for n_keys, selected in ((1, False), (31, False), (32, False), (33, False), (65, True), (1280, False)):
        q = [[rng.uniform(-1.5, 1.5) for _ in range(256)] for _ in range(8)]
        scale = 1.0 / math.sqrt(256.0)
        # Pack K and V as signed 4-bit nibbles [-7..7] with 2 scales per 256-dim row
        k_words = []
        k_scales = []
        v_words = []
        v_scales = []
        for _ in range(n_keys):
            kw, vw = [], []
            for _w in range(32):
                a, b = 0, 0
                for d in range(8):
                    kn = rng.randint(-7, 7)
                    vn = rng.randint(-7, 7)
                    a |= (kn & 0xF) << (4 * d)
                    b |= (vn & 0xF) << (4 * d)
                kw.append(a)
                vw.append(b)
            k_words.append(kw)
            v_words.append(vw)
            k_scales.append((rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)))
            v_scales.append((rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)))

        sel_ids = None
        if selected:
            sel_ids = [i if (i % 7 != 0) else -1 for i in range(n_keys)]

        # Reference FP32 attention
        ref_out = [[0.0] * 256 for _ in range(8)]
        for h in range(8):
            scores = []
            for i in range(n_keys):
                if selected and sel_ids[i] < 0:
                    scores.append(-math.inf)
                    continue
                row = sel_ids[i] if selected else i
                s_lo, s_hi = 0.0, 0.0
                for w_idx in range(32):
                    w = k_words[row][w_idx]
                    for d in range(8):
                        dim = w_idx * 8 + d
                        prod = float(s4_nib(w >> (4 * d))) * q[h][dim]
                        if dim < 128:
                            s_lo += prod
                        else:
                            s_hi += prod
                scores.append((s_lo * k_scales[row][0] + s_hi * k_scales[row][1]) * scale)
            mx = max(scores)
            probs = [0.0 if mx == -math.inf or s == -math.inf else math.exp(s - mx) for s in scores]
            denom = sum(probs)
            for i, p in enumerate(probs):
                if p == 0.0:
                    continue
                row = sel_ids[i] if selected else i
                for w_idx in range(32):
                    w = v_words[row][w_idx]
                    for d in range(8):
                        dim = w_idx * 8 + d
                        sc = v_scales[row][0] if dim < 128 else v_scales[row][1]
                        ref_out[h][dim] += (p / denom) * float(s4_nib(w >> (4 * d))) * sc

        # Simulated ov_saw_regq_scan (32-key tiles, online softmax, 16-lane per-head sum with pre-scaled qr)
        top = [-math.inf] * 8
        s_sum = [0.0] * 8
        acc = [[0.0] * 256 for _ in range(8)]
        qr = [[q[h][d] * scale for d in range(256)] for h in range(8)]
        for base in range(0, n_keys, 32):
            cnt = min(32, n_keys - base)
            tile_scores = [[-math.inf] * 8 for _ in range(cnt)]
            for i in range(cnt):
                kp = sel_ids[base + i] if selected else (base + i)
                if selected and kp < 0:
                    continue
                for h in range(8):
                    lane_partials = []
                    for l16 in range(16):
                        w0 = k_words[kp][l16 * 2]
                        w1 = k_words[kp][l16 * 2 + 1]
                        dsum = 0.0
                        for dd in range(8):
                            dsum += float(s4_nib(w0 >> (4 * dd))) * qr[h][l16 * 16 + dd]
                        for dd in range(8):
                            dsum += float(s4_nib(w1 >> (4 * dd))) * qr[h][l16 * 16 + 8 + dd]
                        dsum *= k_scales[kp][l16 >> 3]
                        lane_partials.append(dsum)
                    tile_scores[i][h] = sum(lane_partials)
            for h in range(8):
                peak = max([top[h]] + [tile_scores[i][h] for i in range(cnt)])
                factor = 1.0 if peak == -math.inf else math.exp(top[h] - peak)
                probs = [0.0 if peak == -math.inf or tile_scores[i][h] == -math.inf else math.exp(tile_scores[i][h] - peak) for i in range(cnt)]
                s_sum[h] = s_sum[h] * factor + sum(probs)
                top[h] = peak
                for dim in range(256):
                    acc[h][dim] *= factor
                for i in range(cnt):
                    kp = sel_ids[base + i] if selected else (base + i)
                    if selected and kp < 0:
                        continue
                    for w_idx in range(32):
                        w = v_words[kp][w_idx]
                        for d in range(8):
                            dim = w_idx * 8 + d
                            sc = v_scales[kp][0] if dim < 128 else v_scales[kp][1]
                            acc[h][dim] += probs[i] * float(s4_nib(w >> (4 * d))) * sc

        max_err = 0.0
        for h in range(8):
            for dim in range(256):
                got = acc[h][dim] / s_sum[h] if s_sum[h] > 0 else 0.0
                max_err = max(max_err, abs(got - ref_out[h][dim]))
        require(max_err < 1e-5, f"regQ numerical mismatch for n={n_keys} sel={selected}: max_err={max_err}")
    print("PASS: ov_saw_regq_scan numerical equivalence across ragged & Selected shapes")


if __name__ == "__main__":
    test_attention_overhaul_musa_regq_and_merge()
    test_saw4_fused_kv_store_musa()
    test_regq_algorithm_numerical_equivalence()
    print("ALL WAVE7 MUSA SAW4 AUDITS PASSED")
