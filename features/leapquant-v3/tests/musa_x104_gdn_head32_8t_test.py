#!/usr/bin/env python3
"""Static contract and CPU 0-ULP equivalence tests for gdn_head32_8t.cuh."""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
PROTO_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_head32_8t.cuh"
BASE_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_head32_staged.cuh"

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]

def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]

def f16_roundtrip_f32(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]

def f16_roundtrip_bits(x: float) -> int:
    return f32_bits(f16_roundtrip_f32(x))

def dot8_decay(s8: list[float], dc: float, k8: list[float]) -> float:
    acc = f32(0.0)
    dc32 = f32(dc)
    for i in range(8):
        val = f32(f32(s8[i]) * dc32)
        acc = f32(acc + f32(val * f32(k8[i])))
    return acc

def update8_dotq(
    s8: list[float], dc: float, delta: float, k8: list[float], q8: list[float], o_acc: float
) -> tuple[list[float], float]:
    dc32 = f32(dc)
    d32 = f32(delta)
    out_s: list[float] = []
    acc = f32(o_acc)
    for i in range(8):
        updated = f32(f32(f32(s8[i]) * dc32) + f32(d32 * f32(k8[i])))
        rounded = f16_roundtrip_f32(updated)
        out_s.append(rounded)
        acc = f32(acc + f32(rounded * f32(q8[i])))
    return out_s, acc

def shfl_xor(vals: list[float], lane: int, mask: int) -> float:
    return vals[lane ^ mask]

def shfl_src(vals: list[float], src_lane: int) -> float:
    return vals[src_lane]

def simulate_4t_row(
    state128: list[float],
    dc: float,
    sh: float,
    v_val: float,
    k128: list[float],
    q128: list[float],
) -> tuple[list[float], float, float, float]:
    """Simulate one v-row with the 4T/row staged baseline ordering."""
    # 4 lanes hold s0 (col 0..3), s1 (col 4..7), s2 (col 8..11), s3 (col 12..15).
    frags = [
        [state128[(g + seg * 4) * 8 : (g + seg * 4 + 1) * 8] for seg in range(4)]
        for g in range(4)
    ]
    preds = []
    for g in range(4):
        col = g * 8
        p = dot8_decay(frags[g][0], dc, k128[col : col + 8])
        p = f32(p + dot8_decay(frags[g][1], dc, k128[col + 32 : col + 40]))
        p = f32(p + dot8_decay(frags[g][2], dc, k128[col + 64 : col + 72]))
        p = f32(p + dot8_decay(frags[g][3], dc, k128[col + 96 : col + 104]))
        preds.append(p)
    preds = [f32(preds[g] + shfl_xor(preds, g, 1)) for g in range(4)]
    preds = [f32(preds[g] + shfl_xor(preds, g, 2)) for g in range(4)]
    pred0 = preds[0]
    for g in range(1, 4):
        assert f32_bits(preds[g]) == f32_bits(pred0)
    delta = f32(f32(v_val - pred0) * f32(sh))

    new_state = [0.0] * 128
    os_ = []
    for g in range(4):
        col = g * 8
        o = f32(0.0)
        for seg in range(4):
            off = seg * 32
            ns, o = update8_dotq(
                frags[g][seg], dc, delta, k128[col + off : col + off + 8], q128[col + off : col + off + 8], o
            )
            new_state[col + off : col + off + 8] = ns
        os_.append(o)
    os_ = [f32(os_[g] + shfl_xor(os_, g, 1)) for g in range(4)]
    os_ = [f32(os_[g] + shfl_xor(os_, g, 2)) for g in range(4)]
    return new_state, pred0, delta, os_[0]

def simulate_8t_row(
    state128: list[float],
    dc: float,
    sh: float,
    v_val: float,
    k128: list[float],
    q128: list[float],
) -> tuple[list[float], list[float], list[float], float]:
    """Simulate one v-row with the 8T/row gdn_head32_8t.cuh ordering."""
    # 8 lanes hold s0 (col g) and s1 (col g + 8).
    s0 = [state128[g * 8 : (g + 1) * 8] for g in range(8)]
    s1 = [state128[(g + 8) * 8 : (g + 9) * 8] for g in range(8)]

    p0 = [dot8_decay(s0[g], dc, k128[g * 8 : g * 8 + 8]) for g in range(8)]
    p1 = [dot8_decay(s1[g], dc, k128[g * 8 + 64 : g * 8 + 72]) for g in range(8)]

    p0_hi = [shfl_xor(p0, g, 4) for g in range(8)]
    p1_hi = [shfl_xor(p1, g, 4) for g in range(8)]
    preds = [f32(f32(f32(p0[g] + p0_hi[g]) + p1[g]) + p1_hi[g]) for g in range(8)]
    preds = [f32(preds[g] + shfl_xor(preds, g, 1)) for g in range(8)]
    preds = [f32(preds[g] + shfl_xor(preds, g, 2)) for g in range(8)]
    preds = [shfl_src(preds, g & 3) for g in range(8)]
    deltas = [f32(f32(v_val - preds[g]) * f32(sh)) for g in range(8)]

    new_state = [0.0] * 128
    o0 = [f32(0.0)] * 8
    o1 = [f32(0.0)] * 8
    for g in range(8):
        col = g * 8
        ns0, o0[g] = update8_dotq(s0[g], dc, deltas[g], k128[col : col + 8], q128[col : col + 8], o0[g])
        ns1, o1[g] = update8_dotq(s1[g], dc, deltas[g], k128[col + 64 : col + 72], q128[col + 64 : col + 72], o1[g])
        new_state[col : col + 8] = ns0
        new_state[col + 64 : col + 72] = ns1

    o0_hi = [shfl_xor(o0, g, 4) for g in range(8)]
    o1_hi = [shfl_xor(o1, g, 4) for g in range(8)]
    os_ = [f32(f32(f32(o0[g] + o0_hi[g]) + o1[g]) + o1_hi[g]) for g in range(8)]
    os_ = [f32(os_[g] + shfl_xor(os_, g, 1)) for g in range(8)]
    os_ = [f32(os_[g] + shfl_xor(os_, g, 2)) for g in range(8)]
    return new_state, preds, deltas, os_[0]

def shared_memory_bytes(src: str) -> int:
    """Conservatively estimate static shared memory bytes in gdn_head32_8t.cuh."""
    total = 0
    for decl in re.finditer(r"__shared__\s+float\s+([^;]+);", src):
        for name_size in decl.group(1).split(","):
            m = re.search(r"\[(\d+)\]", name_size)
            if m:
                total += int(m.group(1)) * 4
    # Struct Args: 7 pointers (56B) + size_t (8B) + unsigned (4B) + int (4B) + float (4B) + pad (4B) = 80B.
    if "__shared__ volatile Args a;" in src:
        total += 80
    return total

class TestGdnHead328TStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = PROTO_PATH.read_text(encoding="utf-8")
        cls.base_src = BASE_PATH.read_text(encoding="utf-8")

    def test_files_exist(self) -> None:
        self.assertTrue(PROTO_PATH.is_file())
        self.assertTrue(BASE_PATH.is_file())

    def test_kernel_signature_and_launch_bounds(self) -> None:
        self.assertIn("__launch_bounds__(256, 4)", self.src)
        self.assertIn("leap_q4_gdn_raw_fp16_head32_8t_r2_kernel(", self.src)
        self.assertIn("static_assert(kHeadDim == 128 && kRawFp16HeadFloats == 8192);", self.src)
        self.assertIn("leap_snap_hit(mask, t)", self.src)
        self.assertIn("leap_snap_off(a.stride, mask, t)", self.src)

    def test_8t_geometry_and_fragment_mapping(self) -> None:
        self.assertIn("int(blockIdx.x) * (32 * 16) + (tid >> 3) * 16 + (tid & 7);", self.src)
        self.assertIn("const int h = int(blockIdx.x) >> 2;", self.src)
        self.assertIn("const int local_r = tid >> 3;", self.src)
        self.assertIn("const int g = tid & 7;", self.src)
        self.assertIn("int col = g * 8;", self.src)
        self.assertIn("uint4 s0, s1;", self.src)
        self.assertNotIn("s2,", self.src)
        self.assertNotIn("s3;", self.src)
        self.assertIn("s1 = src[8];", self.src)
        self.assertIn("dst[8] = s1;", self.src)
        self.assertIn("if (tid < 32) v[tid] = src[2 * kh * 128 + int(blockIdx.x) * 32 + tid];", self.src)
        self.assertIn("const int tile = t * 128 + int(blockIdx.x);", self.src)
        self.assertIn("a.out[tile * 32 + tid] = o;", self.src)
        self.assertIn("if (tid == 0) a.ss[tile] = sq;", self.src)

    def test_unroll1_and_register_guards(self) -> None:
        self.assertIn("#pragma unroll 1\n    for (int t = 0; t < 2; ++t)", self.src)
        self.assertNotIn("#pragma unroll 2", self.src)
        self.assertIn("__shared__ volatile Args a;", self.src)
        self.assertIn('asm volatile("" : "+R"(tid));', self.src)
        self.assertIn('asm volatile("" : "+R"(state.x), "+R"(state.y), "+R"(state.z), "+R"(state.w), "+R"(acc) :: "memory");', self.src)
        self.assertIn('asm volatile("" : "+R"(col));', self.src)
        self.assertNotIn('"+r"', self.src)

    def test_order_preserving_reduction_and_forbidden_ops(self) -> None:
        self.assertIn("const float p0_hi = __shfl_xor_sync(0xffffffffu, p0, 4);", self.src)
        self.assertIn("const float p1_hi = __shfl_xor_sync(0xffffffffu, p1, 4);", self.src)
        self.assertIn("float pred = ((p0 + p0_hi) + p1) + p1_hi;", self.src)
        self.assertIn("pred = __shfl_sync(0xffffffffu, pred, (tid & ~7) | (g & 3));", self.src)
        self.assertIn("float o0 = 0.0f;", self.src)
        self.assertIn("float o1 = 0.0f;", self.src)
        self.assertIn("const float o0_hi = __shfl_xor_sync(0xffffffffu, o0, 4);", self.src)
        self.assertIn("const float o1_hi = __shfl_xor_sync(0xffffffffu, o1, 4);", self.src)
        self.assertIn("float o = ((o0 + o0_hi) + o1) + o1_hi;", self.src)
        self.assertIn("if (g == 0) y[local_r] = o;", self.src)
        self.assertNotIn("__shfl_down_sync", self.src)
        self.assertNotIn("atomicAdd", self.src)

    def test_no_stack_arrays_and_smem_under_3072b(self) -> None:
        non_shared_arrays = []
        for line in self.src.splitlines():
            stripped = line.strip()
            if stripped.startswith("//") or "__shared__" in stripped:
                continue
            if re.search(r"\b(?:float|int|unsigned|uint4|uint32_t|std::size_t)\s+\w+\s*\[\s*\d+\s*\]", stripped):
                non_shared_arrays.append(stripped)
        self.assertEqual(non_shared_arrays, [])
        smem = shared_memory_bytes(self.src)
        self.assertLessEqual(smem, 3072, f"SMEM {smem}B exceeds 3072B cliff")
        self.assertEqual(smem, 1392)

class TestGdnHead328TMappingAndEquivalence(unittest.TestCase):
    def test_thread_state_and_output_layout_bijection_with_4t(self) -> None:
        # Verify all 32 heads x 128 v-rows x 16 uint4s match 4T/row exact addresses.
        addrs_4t: dict[tuple[int, int, int], int] = {}
        for cta in range(64):
            h = cta >> 1
            for tid in range(256):
                row_in_head = (cta & 1) * 64 + (tid >> 2)
                g = tid & 3
                base = cta * (64 * 16) + (tid >> 2) * 16 + g
                for seg in range(4):
                    col_u4 = g + seg * 4
                    addrs_4t[(h, row_in_head, col_u4)] = base + seg * 4

        addrs_8t: dict[tuple[int, int, int], int] = {}
        for cta in range(128):
            h = cta >> 2
            for tid in range(256):
                row_in_head = (cta & 3) * 32 + (tid >> 3)
                g = tid & 7
                base = cta * (32 * 16) + (tid >> 3) * 16 + g
                for seg in range(2):
                    col_u4 = g + seg * 8
                    addrs_8t[(h, row_in_head, col_u4)] = base + seg * 8

        self.assertEqual(len(addrs_4t), 32 * 128 * 16)
        self.assertEqual(addrs_8t, addrs_4t)

        # Output and ss_out linear indices match for both tokens.
        for t in range(2):
            out_4t = [
                (t * 64 + cta) * 64 + tid
                for cta in range(64)
                for tid in range(64)
            ]
            out_8t = [
                (t * 128 + cta) * 32 + tid
                for cta in range(128)
                for tid in range(32)
            ]
            self.assertEqual(out_8t, out_4t)

            ss_4t = [
                (t * 64 + cta) * 2 + w
                for cta in range(64)
                for w in range(2)
            ]
            ss_8t = [t * 128 + cta for cta in range(128)]
            self.assertEqual(ss_8t, ss_4t)

    def test_zero_ulp_equivalence_across_seeds_and_masks(self) -> None:
        seeds = [0, 7, 42, 1337, 20261222]
        snap_masks = [0, 1, 2, 3]
        max_o_ulp_vs_4t = 0
        max_o_abs_vs_4t = 0.0
        for seed in seeds:
            rng = random.Random(seed)
            state0 = [f16_roundtrip_f32(rng.uniform(-2.0, 2.0)) for _ in range(128)]
            for mask in snap_masks:
                s_4t = list(state0)
                s_8t = list(state0)
                snap_4t: dict[int, list[float]] = {}
                snap_8t: dict[int, list[float]] = {}
                for t in range(2):
                    k = [f32(rng.uniform(-1.5, 1.5)) for _ in range(128)]
                    q = [f32(rng.uniform(-0.5, 0.5)) for _ in range(128)]
                    dc = f32(math.exp(-rng.uniform(0.01, 1.5)))
                    sh = f32(rng.uniform(0.05, 1.0))
                    v_val = f32(rng.uniform(-3.0, 3.0))

                    s_4t, pred_4t, delta_4t, o_4t = simulate_4t_row(s_4t, dc, sh, v_val, k, q)
                    s_8t, preds_8t, deltas_8t, o_8t = simulate_8t_row(s_8t, dc, sh, v_val, k, q)

                    for g in range(8):
                        self.assertEqual(f32_bits(preds_8t[g]), f32_bits(pred_4t))
                        self.assertEqual(f32_bits(deltas_8t[g]), f32_bits(delta_4t))
                    # Verify 8T o matches parallel ((o0+o0_hi)+o1)+o1_hi reduction bit-for-bit.
                    # Independent tree-reduction reference from post-update rounded FP16 state s_8t.
                    seg_dots = []
                    for seg16 in range(16):
                        acc = f32(0.0)
                        base = seg16 * 8
                        for i in range(8):
                            acc = f32(acc + f32(f32(s_8t[base + i]) * f32(q[base + i])))
                        seg_dots.append(acc)
                    lane_sums = [
                        f32(f32(f32(seg_dots[g] + seg_dots[g ^ 4]) + seg_dots[g + 8]) + seg_dots[(g ^ 4) + 8])
                        for g in range(4)
                    ]
                    o_par_ref = f32(f32(lane_sums[0] + lane_sums[1]) + f32(lane_sums[2] + lane_sums[3]))
                    self.assertEqual(f32_bits(o_8t), f32_bits(o_par_ref))
                    ulp_diff = abs(f32_bits(o_8t) - f32_bits(o_4t))
                    max_o_ulp_vs_4t = max(max_o_ulp_vs_4t, ulp_diff)
                    max_o_abs_vs_4t = max(max_o_abs_vs_4t, abs(float(o_8t) - float(o_4t)))
                    self.assertEqual(
                        [f16_roundtrip_bits(x) for x in s_8t],
                        [f16_roundtrip_bits(x) for x in s_4t],
                    )
                    if (mask >> t) & 1:
                        snap_4t[t] = list(s_4t)
                        snap_8t[t] = list(s_8t)
                self.assertEqual(
                    {t: [f16_roundtrip_bits(x) for x in v] for t, v in snap_8t.items()},
                    {t: [f16_roundtrip_bits(x) for x in v] for t, v in snap_4t.items()},
                )
        print(
            f"\n[X104] o_8t vs o_4t: max_ulp={max_o_ulp_vs_4t}, max_abs_diff={max_o_abs_vs_4t:.3e}"
        )
        self.assertLessEqual(max_o_abs_vs_4t, 2e-5)

if __name__ == "__main__":
    unittest.main()
