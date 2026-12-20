import math
import pathlib
import random
import struct
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HPP = REPO_ROOT / "features" / "leapquant-v3" / "include" / "leapquant" / "gdn_leap_gpu.hpp"
GDN_HIP = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

def _f32_to_f16_roundtrip(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]

def _quant_int8_block(vals):
    amax = max((abs(v) for v in vals if math.isfinite(v)), default=0.0)
    if amax <= 0.0:
        return [0] * len(vals), 0.0
    sc = _f32_to_f16_roundtrip(amax / 127.0)
    if not math.isfinite(sc) or sc <= 0.0:
        return [0] * len(vals), 0.0
    inv = 1.0 / sc
    q = [max(-127, min(127, int(round(v * inv)))) for v in vals]
    return q, sc

class MusaWaveX61GdnPer8ZeroBarrierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hpp = GDN_HPP.read_text(encoding="utf-8")
        cls.hip = GDN_HIP.read_text(encoding="utf-8")

    def test_r1_per8_head_bytes_20480(self):
        self.assertIn(
            "20480u",
            self.hip,
            "gdn_leap.hip static_assert must enforce kRawInt8HeadBytes == 20480u (16384 INT8 + 4096 per-8 FP16 scales)",
        )
        self.assertIn(
            "kInt8Per8ScaleBytes",
            self.hpp,
            "gdn_leap_gpu.hpp must declare kInt8Per8ScaleBytes (512 * 4 * sizeof(uint16_t) == 4096)",
        )

    def test_r2_single_pass_update_dotq_requant_and_zero_extra_barriers(self):
        self.assertIn(
            "raw_int8_update8_dotq_requant",
            self.hip,
            "gdn_leap.hip must implement single-pass raw_int8_update8_dotq_requant",
        )
        self.assertNotIn(
            "raw_int8_requant8",
            self.hip,
            "gdn_leap.hip must remove two-pass raw_int8_requant8 recomputation",
        )
        self.assertNotIn(
            "if constexpr (INT8_STATE) __syncthreads()",
            self.hip,
            "gdn_leap.hip must remove extra INT8_STATE __syncthreads() barrier",
        )
        self.assertNotIn(
            "row_amax reduction reusing s_out and dead s_v",
            self.hip,
            "gdn_leap.hip must remove cross-thread SMEM row_amax reduction",
        )

    def test_r3_fp32_to_int8_kernel_zero_barrier_zero_smem(self):
        idx = self.hip.find("leap_gdn_fp32_to_int8_musa_kernel(")
        self.assertNotEqual(idx, -1)
        end_idx = self.hip.find("leap_gdn_raw_fp16_to_fp32_musa_kernel(", idx)
        self.assertNotEqual(end_idx, -1)
        body = self.hip[idx:end_idx]
        self.assertNotIn("__syncthreads()", body, "fp32_to_int8 must have 0 __syncthreads()")
        self.assertNotIn("__shared__", body, "fp32_to_int8 must have 0 __shared__ memory")

    def test_r4_python_per8_vs_per_row_accuracy_and_single_pass_oracle(self):
        rng = random.Random(20261220)
        # Simulate heavy-tailed GDN state row (128 elems with occasional outliers)
        mse_row = 0.0
        mse_per8 = 0.0
        for _ in range(64):
            row = [rng.gauss(0.0, 0.25) for _ in range(128)]
            row[rng.randrange(128)] *= 14.0  # outlier channel
            q_row, sc_row = _quant_int8_block(row)
            rec_row = [q * sc_row for q in q_row]
            mse_row += sum((a - b) ** 2 for a, b in zip(row, rec_row)) / 128.0

            rec_p8 = []
            for blk in range(16):
                seg = row[blk * 8 : blk * 8 + 8]
                q8, sc8 = _quant_int8_block(seg)
                rec_p8.extend([q * sc8 for q in q8])
            mse_per8 += sum((a - b) ** 2 for a, b in zip(row, rec_p8)) / 128.0

        self.assertLess(
            mse_per8 * 3.0,
            mse_row,
            f"Per-8 INT8 MSE ({mse_per8:.6g}) must be >3x lower than per-row MSE ({mse_row:.6g})",
        )

    def test_r5_zero_url_corruption(self):
        self.assertNotIn("google.com", self.hpp)
        self.assertNotIn("google.com", self.hip)

if __name__ == "__main__":
    unittest.main()
