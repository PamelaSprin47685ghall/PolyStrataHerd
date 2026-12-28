"""Wave X65 D2 unit test: GDN d_parity rows=2..4 multi-slot/single-bank snaps extension."""

from __future__ import annotations

from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"


def _extract_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx != -1, f"missing marker: {marker}"
    brace_start = text.find("{", idx)
    assert brace_start != -1, f"missing opening brace for: {marker}"
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"unterminated block for: {marker}")


def _oracle_r34_snaps(rows: int, has_alt: bool, snap_stride: int) -> int:
    if not has_alt:
        return 0
    if rows == 2:
        return 1
    if rows in (3, 4):
        return ((1 << (rows - 1)) - 1) if snap_stride > 0 else (1 << (rows - 2))
    return 0


def _oracle_snap_hit(snaps: int, row: int) -> bool:
    return 0 <= row < 32 and bool((snaps >> row) & 1)


def _oracle_snap_off(stride: int, snaps: int, row: int) -> int:
    return bin(snaps & ((1 << row) - 1)).count("1") * stride


class TestWaveX65GdnR34Snaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = GDN_HIP.read_text(encoding="utf-8")

    def test_helper_zero_smem_zero_atomic_zero_shfl(self) -> None:
        fn = _extract_block(self.src, "__device__ __forceinline__ unsigned leap_dparity_r34_snaps(")
        self.assertNotIn("__shared__", fn)
        self.assertNotIn("__shfl", fn)
        self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*", fn))
        self.assertIn("if (!has_alt) return 0u;", fn)
        self.assertIn("if (rows == 2) return 1u;", fn)
        self.assertIn("if (rows == 3 || rows == 4)", fn)
        self.assertIn("return (snap_stride > 0u) ? ((1u << (rows - 1)) - 1u) : (1u << (rows - 2));", fn)
        self.assertIn("return 0u;", fn)

    def test_env_parser_default_off_fail_closed(self) -> None:
        fn = _extract_block(self.src, "static inline bool musa_gdn_r34_snaps_enabled() noexcept")
        self.assertIn('std::getenv("HERD_MUSA_GDN_R34_SNAPS")', fn)
        self.assertIn("return false;", fn)
        self.assertIn("value[0] == '1' && value[1] == '\\0'", fn)
        self.assertIn("return true;", fn)
        self.assertIn("std::fprintf(stderr", fn)
        self.assertIn("std::abort();", fn)

    def test_seqs4_and_seqs8_dparity_kernels_default_zero_regression(self) -> None:
        for name in (
            "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel(",
            "leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel(",
        ):
            body = _extract_block(self.src, name)
            self.assertIn("std::size_t snap_stride = 0u", body)
            self.assertIn("leap_dparity_r34_snaps(rows, alt_base != nullptr, snap_stride)", body)
            self.assertIn("((rows == 2 && alt_base != nullptr) ? 1u : 0u)", body)
            self.assertIn("R34_SNAPS ? snap_stride : 0u", body)
            self.assertNotIn("__shared__", body)
            self.assertNotIn("__shfl", body)
            self.assertIsNone(re.search(r"\batomic[A-Za-z0-9_]*", body))

    def test_dispatch_wiring_covers_all_modes_and_fixed_rows(self) -> None:
        fn = _extract_block(self.src, "void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(")
        self.assertIn("const bool r34_snaps = musa_gdn_r34_snaps_enabled();", fn)
        self.assertIn("if (r34_snaps)", fn)
        for fixed_r, park in ((2, "true"), (3, "true"), (4, "true"), (0, "false")):
            self.assertIn(f"<false, true, true, {fixed_r}, {park}, false, true>", fn)
            self.assertIn(f"<true, true, false, {fixed_r}, {park}, false, true>", fn)
            self.assertIn(f"<false, true, false, {fixed_r}, {park}, false, true>", fn)

    def test_oracle_multislot_and_singlebank(self) -> None:
        stride = 32 * 128 * 128 // 2
        # rows=1, has_alt=False, rows=5 must never snapshot
        for r in (0, 1, 5, 6):
            self.assertEqual(_oracle_r34_snaps(r, True, stride), 0)
            self.assertEqual(_oracle_r34_snaps(r, True, 0), 0)
        for r in (2, 3, 4):
            self.assertEqual(_oracle_r34_snaps(r, False, stride), 0)
            self.assertEqual(_oracle_r34_snaps(r, False, 0), 0)

        # Multi-slot mode (snap_stride > 0): steps 0..rows-2 land in distinct slots 0..rows-2
        for r in (2, 3, 4):
            snaps = _oracle_r34_snaps(r, True, stride)
            written_slots = []
            for t in range(r):
                if _oracle_snap_hit(snaps, t):
                    written_slots.append(_oracle_snap_off(stride, snaps, t) // stride)
            self.assertEqual(written_slots, list(range(r - 1)))
            self.assertFalse(_oracle_snap_hit(snaps, r - 1))

        # Single-bank mode (snap_stride == 0): only last pre-commit step t = rows - 2 written
        for r in (2, 3, 4):
            snaps = _oracle_r34_snaps(r, True, 0)
            hits = [t for t in range(r) if _oracle_snap_hit(snaps, t)]
            self.assertEqual(hits, [r - 2])

    def test_oracle_dparity_pingpong_state_separation(self) -> None:
        bank0 = 0x1000
        bank1 = 0x2000
        stride = 0x100
        for flip in (False, True):
            cur_base = bank1 if flip else bank0
            alt_base = bank0 if flip else bank1
            self.assertNotEqual(cur_base, alt_base)
            for r in (2, 3, 4):
                snaps = _oracle_r34_snaps(r, True, stride)
                state = cur_base
                alt_slots = {}
                for t in range(r):
                    state = state + (t + 1) * 10
                    if _oracle_snap_hit(snaps, t):
                        off = _oracle_snap_off(stride, snaps, t)
                        alt_slots[off // stride] = state
                self.assertEqual(len(alt_slots), r - 1)
                for slot_idx in range(r - 1):
                    self.assertEqual(alt_slots[slot_idx], cur_base + sum((k + 1) * 10 for k in range(slot_idx + 1)))


if __name__ == "__main__":
    unittest.main()
