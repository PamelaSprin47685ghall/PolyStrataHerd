#!/usr/bin/env python3
"""Campaign 3 contract & static audit test for QSA FP16 1-Step Sibling-Tree MTP."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TQ_DIR = ROOT / "features" / "turboquant-kv"
INC_DIR = TQ_DIR / "include"
HIP_FILE = TQ_DIR / "src" / "qsa_fp16_musa.hip"
HPP_FILE = INC_DIR / "qsa_fp16_musa.hpp"
SEAMS_FILE = TQ_DIR / "src" / "seams_cuda.cpp"

CPP_HARNESS = r"""
#include "qsa_sibling_tree.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

int main(int argc, char** argv) {
    using namespace herd::qsa_fp16;
    if (argc >= 2 && std::strcmp(argv[1], "--env") == 0) {
        const bool en = qsa_sibling_tree_env_enabled();
        std::printf("ENV=%d\n", en ? 1 : 0);
        return 0;
    }

    // Valid row counts: rows == 3 (Top-2) and rows == 4 (Top-3) only.
    assert(!qsa_sibling_tree_rows_valid(0));
    assert(!qsa_sibling_tree_rows_valid(1));
    assert(!qsa_sibling_tree_rows_valid(2));
    assert(qsa_sibling_tree_rows_valid(3));
    assert(qsa_sibling_tree_rows_valid(4));
    assert(!qsa_sibling_tree_rows_valid(5));

    for (int rows : {3, 4}) {
        assert(qsa_sibling_tree_parent_for_row(0, rows) == -1);
        for (int r = 1; r < rows; ++r) {
            assert(qsa_sibling_tree_parent_for_row(r, rows) == 0);
        }
        assert(qsa_sibling_tree_parent_for_row(rows, rows) == -2);

        const int64_t base_pos = 128;
        const int64_t base_turn = 64;
        const auto p0 = qsa_sibling_tree_pos_for_row(0, rows, base_pos, base_turn);
        assert(p0.valid && p0.rope_pos == base_turn && p0.kv_slot == base_pos);
        for (int r = 1; r < rows; ++r) {
            const auto pr = qsa_sibling_tree_pos_for_row(r, rows, base_pos, base_turn);
            assert(pr.valid && pr.rope_pos == base_turn + 1 && pr.kv_slot == base_pos + r);
        }
        assert(!qsa_sibling_tree_pos_for_row(rows, rows, base_pos, base_turn).valid);
        assert(!qsa_sibling_tree_pos_for_row(0, rows, -1, base_turn).valid);

        // Attention mask verification over prefix + all sibling slots + beyond.
        for (int r = 0; r < rows; ++r) {
            for (int64_t k = 0; k <= base_pos + rows + 1; ++k) {
                const bool got = qsa_sibling_tree_can_attend(r, rows, k, base_pos);
                const bool want = (r == 0) ? (k <= base_pos) : ((k <= base_pos) || (k == base_pos + r));
                assert(got == want);
            }
            assert(!qsa_sibling_tree_can_attend(r, rows, -1, base_pos));
        }
        assert(!qsa_sibling_tree_can_attend(rows, rows, base_pos, base_pos));
    }

    std::printf("CONTRACT_OK\n");
    return 0;
}
"""

def run_cpp_contract_tests() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "test_qsa_sibling_tree.cpp"
        exe = Path(td) / "test_qsa_sibling_tree"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{INC_DIR}", str(src), "-o", str(exe)],
            check=True,
        )

        # 1. Pure contract assertions
        out = subprocess.check_output([str(exe)], text=True)
        assert "CONTRACT_OK" in out, out

        # 2. Default OFF + explicit 0/1 + fail-closed invalid env
        for val, expected in [(None, "ENV=0"), ("", "ENV=0"), ("0", "ENV=0"), ("1", "ENV=1")]:
            env = os.environ.copy()
            env.pop("HERD_MUSA_QSA_SIBLING_TREE", None)
            if val is not None:
                env["HERD_MUSA_QSA_SIBLING_TREE"] = val
            res = subprocess.run([str(exe), "--env"], env=env, capture_output=True, text=True, check=True)
            assert expected in res.stdout, (val, res.stdout, res.stderr)

        for bad in ["2", "true", "yes", "on"]:
            env = os.environ.copy()
            env["HERD_MUSA_QSA_SIBLING_TREE"] = bad
            res = subprocess.run([str(exe), "--env"], env=env, capture_output=True, text=True)
            assert res.returncode != 0, f"expected fail-closed abort for {bad!r}"
            assert "invalid HERD_MUSA_QSA_SIBLING_TREE" in res.stderr, res.stderr

def run_static_audits() -> None:
    hip_src = HIP_FILE.read_text(encoding="utf-8")
    hpp_src = HPP_FILE.read_text(encoding="utf-8")
    seams_src = SEAMS_FILE.read_text(encoding="utf-8")

    # O-24 standalone kernels in qsa_fp16_musa.hip
    for sym in [
        "q4_prep_fp16_sibling_tree_musa_kernel",
        "store_fp16_sibling_tree_musa_kernel",
        "ov_fp16_dense_sibling_tree_window_kernel",
        "compact_kv_fp16_sibling_tree_musa_kernel",
        "void q4_prep_fp16_sibling_tree_musa(",
        "void store_fp16_sibling_tree_musa(",
        "void attend_fp16_dense_sibling_tree_musa(",
        "void compact_kv_fp16_sibling_tree_musa(",
    ]:
        assert sym in hip_src, f"missing {sym} in {HIP_FILE}"

    for decl in [
        "void q4_prep_fp16_sibling_tree_musa(",
        "void store_fp16_sibling_tree_musa(",
        "void attend_fp16_dense_sibling_tree_musa(",
        "void compact_kv_fp16_sibling_tree_musa(",
    ]:
        assert decl in hpp_src, f"missing {decl} in {HPP_FILE}"

    # C ABI exports in seams_cuda.cpp
    for abi in [
        "herd_q4_fp16_sibling_tree_enabled",
        "herd_q4_fp16_sibling_tree_supported",
        "herd_q4_fp16_sibling_tree_arm",
        "herd_q4_fp16_sibling_tree_disarm",
        "herd_q4_fp16_sibling_tree_prep",
        "herd_q4_fp16_sibling_tree_store",
        "herd_q4_fp16_sibling_tree_attend_dense",
        "herd_q4_fp16_sibling_tree_compact_kv",
    ]:
        pat = rf'extern "C" __attribute__\(\(visibility\("default"\)\)\) (?:bool|void) {abi}\('
        assert re.search(pat, seams_src), f"missing C ABI export {abi} in {SEAMS_FILE}"

    # Zero global atomics in new sibling-tree kernels
    for kname in [
        "q4_prep_fp16_sibling_tree_musa_kernel",
        "store_fp16_sibling_tree_musa_kernel",
        "ov_fp16_dense_sibling_tree_window_kernel",
        "compact_kv_fp16_sibling_tree_musa_kernel",
    ]:
        idx = hip_src.index(kname)
        body = hip_src[idx : idx + 2600]
        assert "atomic" not in body.lower(), f"unexpected atomic in {kname}"
        assert "__shfl" not in body and "__ballot" not in body, f"unexpected warp shfl/ballot in {kname}"

def main() -> int:
    run_cpp_contract_tests()
    run_static_audits()
    print("PASS: musa_campaign3_qsa_sibling_tree_test")
    return 0

if __name__ == "__main__":
    sys.exit(main())
