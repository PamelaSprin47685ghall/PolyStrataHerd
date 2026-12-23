#!/usr/bin/env python3
"""Static contract and IEEE-bit reference tests for tools/musa_pmax512_router_pair.hip."""

from pathlib import Path
import re
import struct
import unittest

SRC = Path(__file__).resolve().parent / "musa_pmax512_router_pair.hip"

def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]

def x101_mag_bits(val: float) -> int:
    bits = f32_to_u32(val) & 0x7FFFFFFF
    return bits if bits <= 0x7F800000 else 0

def quant_row_ref(xs):
    peak = max(x101_mag_bits(v) for v in xs)
    amax = struct.unpack("<f", struct.pack("<I", peak))[0]
    if not (amax > 0.0):
        return [0x80808080] * (len(xs) // 4), 0.0, len(xs) * 128
    inv = 127.0 / amax
    codes = []
    total = 0
    for i in range(0, len(xs), 4):
        word = 0
        for k in range(4):
            q = int(round(xs[i + k] * inv))
            q = max(-127, min(127, q))
            u = q + 128
            total += u
            word |= u << (8 * k)
        codes.append(word)
    return codes, amax * (1.0 / 127.0), total

class Pmax512RouterPairContract(unittest.TestCase):
    def setUp(self):
        self.text = SRC.read_text(encoding="utf-8")

    def test_no_fabsf_and_uses_x101_bit_magnitude(self):
        self.assertNotIn("fabsf(", self.text)
        self.assertIn("bits <= 0x7f800000u ? bits : 0u", self.text)

    def test_producer_keeps_four_barriers_and_4kib_buffer(self):
        start = self.text.index("gr_up_v3_vec4_r2_impl(")
        end = self.text.index("fast_quant_r2_u32_kernel(")
        body = self.text[start:end]
        self.assertEqual(body.count("__syncthreads();"), 4)
        self.assertIn("kPmaxElems = kMaxRows * 512", self.text)
        self.assertIn("if (tid < 8)", body)
        self.assertIn("partial_amax_u32[size_t(r) * 512u + size_t(b16) * 4u + size_t(q)]", body)

    def test_consumer_contract_and_no_capture_alloc(self):
        self.assertIn("reinterpret_cast<const uint4*>(partial_amax_u32)[tid]", self.text)
        self.assertIn("static_assert(sizeof(sm) <= 2048", self.text)
        self.assertIn("0x80808080u", self.text)
        self.assertIn("8u * 128u", self.text)
        self.assertIn("cudaMemset(d_pmax, 0xaa", self.text)
        capture_idx = self.text.index("cudaStreamBeginCapture(")
        malloc_last = self.text.rindex("cudaMalloc(")
        self.assertLess(malloc_last, capture_idx)

    def test_pinned_host_buffers_and_drain_before_free(self):
        self.assertNotIn("std::vector", self.text)
        self.assertIsNone(
            re.search(r"cudaMemcpy(?:Async)?\s*\([^;]*\.data\s*\(\)", self.text),
            "pageable vector.data() must never be passed to cudaMemcpy/cudaMemcpyAsync",
        )
        self.assertIn("#define cudaMallocHost musaMallocHost", self.text)
        self.assertIn("#define cudaFreeHost musaFreeHost", self.text)
        self.assertIn("#define cudaDeviceSynchronize musaDeviceSynchronize", self.text)
        capture_idx = self.text.index("cudaStreamBeginCapture(")
        malloc_host_first = self.text.index("cudaMallocHost(")
        malloc_host_last = self.text.rindex("cudaMallocHost(")
        self.assertLess(malloc_host_first, capture_idx)
        self.assertLess(malloc_host_last, capture_idx)
        drain_idx = self.text.index("cudaDeviceSynchronize(")
        free_host_idx = self.text.index("cudaFreeHost(")
        self.assertLess(drain_idx, free_host_idx)
        self.assertIn("if (drain_err != cudaSuccess)", self.text)

    def test_edge_case_names_present(self):
        for name in ("random", "all_zero", "neg_zero", "mixed_nan", "all_nan", "has_inf"):
            self.assertIn(f'"{name}"', self.text)

    def test_x101_mag_reference_matches_edge_cases(self):
        self.assertEqual(x101_mag_bits(0.0), 0)
        self.assertEqual(x101_mag_bits(-0.0), 0)
        self.assertEqual(x101_mag_bits(float("nan")), 0)
        self.assertEqual(x101_mag_bits(float("inf")), 0x7F800000)
        self.assertEqual(x101_mag_bits(float("-inf")), 0x7F800000)

        for row in ([0.0] * 8, [-0.0] * 8, [float("nan")] * 8):
            codes, sc, su = quant_row_ref(row)
            self.assertEqual(codes, [0x80808080, 0x80808080])
            self.assertEqual(sc, 0.0)
            self.assertEqual(su, 8 * 128)

if __name__ == "__main__":
    unittest.main(verbosity=2)
