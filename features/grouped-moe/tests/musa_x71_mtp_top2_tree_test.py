#!/usr/bin/env python3
"""Wave X71: Unit tests for the 1-step Top-2 sibling-tree MTP header prototype.

Validates:
- Default OFF + fail-closed env parser (`HERD_MUSA_MTP_TOP2_TREE`)
- Static `parent = [-1, 0, 0]` topology contract
- Anchor 1: deterministic Top-2 selector (distinct, ties, negatives, NaN, remap bounds guard)
- Anchor 2: RoPE `pos+1` / KV `pos+1, pos+2` decoupling
- Anchor 3: QSA sibling attention mask (row2 excludes `pos+1`, attends `[0..pos] U {pos+2}`)
- Anchor 4: GDN state branch contract (row1 and row2 both restore from row0 `s_root`, zero bleed)
- Hygiene: zero `atomic*`, zero `__shfl*`, zero stray external URLs
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HEADER_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_mtp_top2_tree.hpp"

def _find_cxx() -> str:
    for cand in ("g++", "clang++", "c++"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C++ compiler found (tried g++, clang++, c++)")

class MusaX71MtpTop2TreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not HEADER_PATH.is_file():
            raise AssertionError(f"Missing header: {HEADER_PATH}")
        cls.header_text = HEADER_PATH.read_text(encoding="utf-8")
        cls.cxx = _find_cxx()
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="x71_mtp_top2_")
        cls.tmpdir = pathlib.Path(cls._tmpdir.name)
        cls.bin_path = cls.tmpdir / "test_mtp_top2_tree"

        harness = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "imma_mtp_top2_tree.hpp"

using namespace herd::grouped_moe::mtp_top2;

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--env-only") == 0) {
        const bool en = musa_mtp_top2_tree_enabled();
        std::printf("%d\n", en ? 1 : 0);
        return 0;
    }

    // Topology contract: parent = [-1, 0, 0]
    static_assert(kMtpTop2TreeNodes == 3);
    static_assert(kMtpTop2Parent[0] == -1);
    static_assert(kMtpTop2Parent[1] == 0);
    static_assert(kMtpTop2Parent[2] == 0);

    // Anchor 1: Top-2 selector (distinct values)
    {
        const float vals[5] = {1.0f, 3.5f, 2.0f, 4.25f, 0.5f};
        const MtpTop2Result r = mtp_top2_select(vals, 5);
        assert(r.has_top1 && r.has_top2);
        assert(r.top1_id == 3 && r.top1_val == 4.25f);
        assert(r.top2_id == 1 && r.top2_val == 3.5f);
    }

    // Anchor 1: ties broken deterministically by lower id
    {
        const float vals[4] = {2.0f, 5.0f, 5.0f, 5.0f};
        const MtpTop2Result r = mtp_top2_select(vals, 4);
        assert(r.has_top1 && r.has_top2);
        assert(r.top1_id == 1 && r.top1_val == 5.0f);
        assert(r.top2_id == 2 && r.top2_val == 5.0f);
    }

    // Anchor 1: negative values and NaN skipping
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float vals[4] = {-10.0f, nan, -3.5f, -7.25f};
        const MtpTop2Result r = mtp_top2_select(vals, 4);
        assert(r.has_top1 && r.has_top2);
        assert(r.top1_id == 2 && r.top1_val == -3.5f);
        assert(r.top2_id == 3 && r.top2_val == -7.25f);
    }

    // Anchor 1: compact-vocab remap with bounds guard (i < remap_n)
    {
        const float vals[5] = {1.0f, 9.0f, 7.0f, 100.0f, 200.0f};
        const int32_t remap[3] = {500, 120, 80};
        const MtpTop2Result r = mtp_top2_select(vals, 5, remap, 3);
        assert(r.has_top1 && r.has_top2);
        assert(r.top1_id == 120 && r.top1_val == 9.0f);
        assert(r.top2_id == 80 && r.top2_val == 7.0f);
    }

    // Anchor 1: merge two disjoint shards
    {
        const float s0[3] = {2.0f, 8.0f, 6.0f};
        const float s1[3] = {8.0f, 1.0f, 7.5f};
        const int32_t r0[3] = {10, 20, 30};
        const int32_t r1[3] = {15, 25, 35};
        const MtpTop2Result m = mtp_top2_merge(
            mtp_top2_select(s0, 3, r0, 3),
            mtp_top2_select(s1, 3, r1, 3));
        assert(m.has_top1 && m.has_top2);
        assert(m.top1_id == 15 && m.top1_val == 8.0f);
        assert(m.top2_id == 20 && m.top2_val == 8.0f);
    }

    // Anchor 2: RoPE & KV decoupling
    {
        int64_t rope[kMtpTop2TreeNodes] = {};
        int64_t kv[kMtpTop2TreeNodes] = {};
        const int64_t base_pos = 17;
        assert(mtp_top2_compute_positions(base_pos, rope, kv));
        assert(rope[0] == 17 && kv[0] == 17);
        assert(rope[1] == 18 && kv[1] == 18);
        assert(rope[2] == 18 && kv[2] == 19);
        assert(!mtp_top2_pos_for_row(3, base_pos).valid);
        assert(!mtp_top2_compute_positions(-1, rope, kv));
    }

    // Anchor 3: QSA sibling attention mask
    {
        const int64_t base_pos = 5;
        for (int64_t k = 0; k <= base_pos + 3; ++k) {
            const bool a0 = mtp_top2_can_attend(0, k, base_pos);
            const bool a1 = mtp_top2_can_attend(1, k, base_pos);
            const bool a2 = mtp_top2_can_attend(2, k, base_pos);
            assert(a0 == (k <= base_pos));
            assert(a1 == (k <= base_pos || k == base_pos + 1));
            assert(a2 == (k <= base_pos || k == base_pos + 2));
        }
        assert(!mtp_top2_can_attend(2, base_pos + 1, base_pos));
        assert(mtp_top2_can_attend(2, base_pos + 2, base_pos));
        assert(!mtp_top2_can_attend(3, 0, base_pos));
        assert(!mtp_top2_can_attend(0, -1, base_pos));
    }

    // Anchor 4: GDN state branch contract (simulate zero sibling bleed)
    {
        const auto c0 = mtp_top2_gdn_branch_contract(0);
        const auto c1 = mtp_top2_gdn_branch_contract(1);
        const auto c2 = mtp_top2_gdn_branch_contract(2);
        const auto cx = mtp_top2_gdn_branch_contract(3);

        assert(c0.source == MtpTop2GdnStateSource::kInitial && c0.save_root_snapshot && !c0.restore_before_step);
        assert(c1.source == MtpTop2GdnStateSource::kRootSnapshot && !c1.save_root_snapshot && c1.restore_before_step);
        assert(c2.source == MtpTop2GdnStateSource::kRootSnapshot && !c2.save_root_snapshot && c2.restore_before_step);
        assert(cx.source == MtpTop2GdnStateSource::kInvalid);

        // Simulate linear state stepping for parent=[-1,0,0]
        float state = 1.0f;
        float s_root = 0.0f;
        float out[3] = {};
        const float delta[3] = {2.0f, 10.0f, 100.0f};
        for (int r = 0; r < kMtpTop2TreeNodes; ++r) {
            const auto br = mtp_top2_gdn_branch_contract(r);
            if (br.restore_before_step) {
                state = s_root;
            }
            state = state * 2.0f + delta[r];
            out[r] = state;
            if (br.save_root_snapshot) {
                s_root = state;
            }
        }
        assert(s_root == 4.0f);
        assert(out[0] == 4.0f);
        assert(out[1] == 18.0f);   // 4 * 2 + 10
        assert(out[2] == 108.0f);  // 4 * 2 + 100 (NO bleed from out[1]=18)
    }

    std::printf("ALL_CPP_CHECKS_OK\n");
    return 0;
}
"""
        src_path = cls.tmpdir / "harness.cpp"
        src_path.write_text(harness, encoding="utf-8")
        res = subprocess.run(
            [
                cls.cxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(HEADER_PATH.parent),
                str(src_path),
                "-o",
                str(cls.bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(f"Header compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_static_hygiene_zero_atomic_zero_shfl_no_urls(self) -> None:
        self.assertIsNone(re.search(r"\batomic\w*", self.header_text), "Found atomic* in header")
        self.assertIsNone(re.search(r"__shfl\w*", self.header_text), "Found __shfl* in header")
        self.assertNotIn("goo" + "gle.com", self.header_text)
        self.assertIsNone(re.search(r"https?://", self.header_text), "Found stray external URL in header")

    def test_cpp_semantics_all_four_anchors(self) -> None:
        res = subprocess.run([str(self.bin_path)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertIn("ALL_CPP_CHECKS_OK", res.stdout)

    def test_env_default_off_and_fail_closed(self) -> None:
        base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_MTP_TOP2_TREE"}

        # unset -> 0
        r = subprocess.run([str(self.bin_path), "--env-only"], env=base_env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "0")

        # "" and "0" -> 0
        for val in ("", "0"):
            env = dict(base_env)
            env["HERD_MUSA_MTP_TOP2_TREE"] = val
            r = subprocess.run([str(self.bin_path), "--env-only"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=f"val={val!r} stderr={r.stderr}")
            self.assertEqual(r.stdout.strip(), "0")

        # "1" -> 1
        env_on = dict(base_env)
        env_on["HERD_MUSA_MTP_TOP2_TREE"] = "1"
        r = subprocess.run([str(self.bin_path), "--env-only"], env=env_on, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "1")

        # "2" (shared Top-3/R=4 mode) is legal and must not abort; the
        # Top-2-only helpers stay disabled, so --env-only still prints 0.
        env_mode2 = dict(base_env)
        env_mode2["HERD_MUSA_MTP_TOP2_TREE"] = "2"
        r = subprocess.run([str(self.bin_path), "--env-only"], env=env_mode2, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, msg=f"val='2' stderr={r.stderr}")
        self.assertEqual(r.stdout.strip(), "0")

        # invalid values -> abort (non-zero returncode) with env name in stderr
        for bad in ("3", "true", "yes", "01", "1 "):
            env_bad = dict(base_env)
            env_bad["HERD_MUSA_MTP_TOP2_TREE"] = bad
            r = subprocess.run([str(self.bin_path), "--env-only"], env=env_bad, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0, msg=f"Expected fail-closed abort for {bad!r}")
            self.assertIn("HERD_MUSA_MTP_TOP2_TREE", r.stderr)

if __name__ == "__main__":
    unittest.main()
