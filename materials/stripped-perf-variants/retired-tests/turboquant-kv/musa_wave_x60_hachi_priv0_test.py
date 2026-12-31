import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HACHI_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "hachi_attention.hip"

def _extract_block(src: str, anchor: str, max_chars: int = 8000) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Anchor not found: {anchor}"
    start = max(0, idx - 220)
    return src[start : idx + max_chars]

class MusaWaveX60HachiPriv0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = HACHI_HIP.read_text(encoding="utf-8")

    def test_r1_eb_reuse_and_pack_basis_launch_bounds_and_fp32(self):
        eb_reuse = _extract_block(self.src, "void hachi_eb_reuse_scores(", 1200)
        self.assertIn(
            "__launch_bounds__(256",
            eb_reuse.split("void hachi_eb_reuse_scores(")[0],
            "hachi_eb_reuse_scores must declare __launch_bounds__(256, ...)",
        )
        pack_basis = _extract_block(self.src, "void hachi_pack_basis(", 1600)
        self.assertIn(
            "__launch_bounds__(256",
            pack_basis.split("void hachi_pack_basis(")[0],
            "hachi_pack_basis must declare __launch_bounds__(256, ...)",
        )
        self.assertNotIn(
            "double kept",
            pack_basis,
            "hachi_pack_basis must not use FP64 `double kept` on MUSA",
        )
        self.assertIn(
            "float kept",
            pack_basis,
            "hachi_pack_basis must accumulate `kept` in FP32 (`float kept`)",
        )

    def test_r2_eb_scores_musa_bounds_and_unroll1(self):
        eb_scores = _extract_block(self.src, "void hachi_eb_scores(", 2200)
        header = eb_scores.split("void hachi_eb_scores(")[0]
        self.assertRegex(
            header,
            r"__MUSA_BUILD__[\s\S]*__launch_bounds__\(256,\s*[4-9]\)",
            "hachi_eb_scores must cap VGPRs under __MUSA_BUILD__ with __launch_bounds__(256, >=4)",
        )
        self.assertIn(
            "#pragma unroll 1",
            eb_scores,
            "hachi_eb_scores must use #pragma unroll 1 on the h < hpb loop under __MUSA_BUILD__",
        )

    def test_r3_saw_exact_single_scan_loop(self):
        saw_exact = _extract_block(self.src, "void hachi_decode_saw_exact(", 9500)
        end_idx = saw_exact.find("if constexpr (Shares > 1)")
        self.assertNotEqual(end_idx, -1, "Expected Shares > 1 epilogue in hachi_decode_saw_exact")
        body = saw_exact[:end_idx]
        # After `auto scan = [&](...) { ... };`, there must be a single `scan(` call inside a 4-section loop.
        after_lambda = body.split("auto scan =")[1]
        # Strip lambda definition up to `const bool copied = exact.k && exact.v;`
        tail = after_lambda.split("const bool copied = exact.k && exact.v;")[1]
        self.assertRegex(
            tail,
            r"#pragma unroll 1\s*\n\s*for\s*\(\s*int section = 0;\s*section < 4;\s*\+\+section\s*\)",
            "hachi_decode_saw_exact must collapse scan calls into a `#pragma unroll 1` 4-section loop",
        )
        scan_calls = re.findall(r"\bscan\s*\(", tail)
        self.assertEqual(
            len(scan_calls),
            1,
            f"Expected exactly 1 scan(...) call site in hachi_decode_saw_exact loop, found {len(scan_calls)}",
        )

    def test_r4_skinny_musa_bounds_and_register_relief(self):
        skinny_fn = _extract_block(self.src, "void hc_decode_skinny(", 16000)
        fn_end = skinny_fn.find("void hachi_decode_skinny(")
        self.assertNotEqual(fn_end, -1)
        body = skinny_fn[:fn_end]
        self.assertNotIn(
            "uint32_t words[4]",
            body,
            "hc_decode_skinny must eliminate temporary `uint32_t words[4]` array",
        )
        v_loop_idx = body.find("for (int r = 0; r < nr; ++r)")
        self.assertNotEqual(v_loop_idx, -1)
        v_loop_hdr = body[max(0, v_loop_idx - 160) : v_loop_idx]
        self.assertIn(
            "#pragma unroll 1",
            v_loop_hdr,
            "hc_decode_skinny V-accumulation loop must use `#pragma unroll 1` under __MUSA_BUILD__",
        )

        skinny_kern = _extract_block(self.src, "void hachi_decode_skinny(", 600)
        self.assertRegex(
            skinny_kern.split("void hachi_decode_skinny(")[0],
            r"__MUSA_BUILD__[\s\S]*__launch_bounds__\(128,\s*[24]\)",
            "hachi_decode_skinny must relax __launch_bounds__(128, 6) to (128, 2|4) under __MUSA_BUILD__",
        )

        mixed_kern = _extract_block(self.src, "void hc_scan_slots_mixed(", 600)
        self.assertRegex(
            mixed_kern.split("void hc_scan_slots_mixed(")[0],
            r"__MUSA_BUILD__[\s\S]*__launch_bounds__\(128,\s*[24]\)",
            "hc_scan_slots_mixed must relax __launch_bounds__(128, 6) to (128, 2|4) under __MUSA_BUILD__",
        )

    def test_r5_preserve_wave_x57_invariants_and_no_url_leak(self):
        self.assertIn("musa_red", self.src, "Wave X57 MUSA LDS reduction must remain intact")
        self.assertNotIn("google.com", self.src, "No URL corruption allowed in hachi_attention.hip")
        self.assertIn("SawExactLds", self.src, "SawExactLds must remain intact")

if __name__ == "__main__":
    unittest.main()
