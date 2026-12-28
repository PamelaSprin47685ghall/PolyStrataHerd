#!/usr/bin/env python3
"""Gate-contract QA (Algorithm G + CCT) for the X43 follow-ups:
QSA_FP16_KV determinism unlock gate + PerHead128 wo rows<=16 widening.

This is a STATIC SOURCE-AUDIT suite (same style as
musa_wave_x41_qsa_fp16_det_test.py). It never edits production sources and
never builds. It pins the contracts that two upcoming devops slices must
satisfy; until they land, the gate-widening tests are honest RED (they fail
on the current tree) and the FP16_KV default-flip test is an explicit
``expectedFailure`` carrying its precondition, so nothing is silently green.

Ordered requirements (precedence preserved):
  R1 X41-A determinism anchors still in place (must PASS now):
     - fp16_reduce16_sum_strided loop-free 16-tap sequential sum
       (features/turboquant-kv/src/qsa_fp16_musa.hip:441).
     - explicit __syncthreads() after the `if (tid < 8)` s_ts[tid].y update,
       before the V-phase (qsa_fp16_musa.hip:1605-1611).
     - fp16_decode_split_outer_cta bijective decode formulae
       (qsa_fp16_musa.hip:2337), used by all 5 scan kernels.
     - ScratchPool capture fail-closed before any pool mutation
       (cmake/musa/musa_gemm_fallback.cu:296-304).
  R2 FP16_KV env gate (seams_cuda.cpp:618-632):
     - Current contract: unset/""/"0" -> false (default OFF), "1" -> true,
       anything else abort. Asserted as PASS-now.
     - Flip contract: default MUST become ON only after the remote 2000-round
       determinism定音 (same-config B=16 twin runs, slot/token bitwise equal,
       with --prompt-batch 16 vs >=32 and WO_PERHEAD128=0 bisection).
       Encoded as expectedFailure; an unexpected pass fails the suite and
       forces a human to re-review, which is the intended poka-yoke.
  R3 PerHead128 wo gate widening to rows<=16 (RED until devops lands):
     - turboquant side q4_can_perhead128_wo (seams_cuda.cpp:1567): n>8 -> n>16.
     - grouped-moe C ABI herd_imma_can_perhead128_wo MUSA branch
       (seams.cpp:21062): rows>8 -> rows>16 (HIP branch already rows>16).
     - grouped-moe C ABI herd_imma_arm_pending_perhead128 MUSA branch
       (seams.cpp:21078): rows>8 -> rows>16 (HIP branch already rows>16).
     Axes: rows in {1, 8, 9, 16, 17}; only the limit constant is contracted
     here, the runtime rows<=16 ABI is covered by the kernel-side tests.
  R4 attend_batch dispatch gate (must PASS now):
     - seams_cuda.cpp:1633-1637: `!at && n >= kStageRows` (kStageRows=32)
       guards attend_batch; this is the bisection axis for the remote
       determinism run (--prompt-batch 16 skips it, >=32 enters it).

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsafp16_gate_contract_test.py
"""

from __future__ import annotations

import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
FP16_HIP = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
GROUPED_SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
FALLBACK_CU = ROOT / "cmake/musa/musa_gemm_fallback.cu"

SCAN_KERNELS = (
    "ov_fp16_dense_window_kernel",
    "ov_fp16_selected_kernel",
    "ov_fp16_seqs4_scan_kernel",
    "ov_fp16_seqs8_scan_kernel",
    "ov_fp16_seqs4_scan_2cta_kernel",
)


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _function_body(src: str, signature_fragment: str) -> str:
    """Return the brace-delimited body starting at the first `{` after the
    signature fragment (plus the fragment itself). Fail loudly if absent."""
    idx = src.find(signature_fragment)
    if idx < 0:
        raise AssertionError(f"signature not found: {signature_fragment!r}")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"no body brace after: {signature_fragment!r}")
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx:i + 1]
    raise AssertionError(f"unterminated body after: {signature_fragment!r}")


def _region_between(src: str, start_fragment: str, end_fragment: str) -> str:
    """Slice from start_fragment to the next end_fragment. Used when raw
    brace counting is invalid because a `{` is duplicated across
    preprocessor branches (only one branch's `}` survives), e.g.
    herd_imma_arm_pending_perhead128 in grouped-moe seams.cpp."""
    start = src.find(start_fragment)
    if start < 0:
        raise AssertionError(f"start fragment not found: {start_fragment!r}")
    end = src.find(end_fragment, start)
    if end < 0:
        raise AssertionError(f"end fragment not found after: {start_fragment!r}")
    return src[start:end]


class TestR1X41ADeterminismAnchors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = _read(FP16_HIP)
        cls.fallback = _read(FALLBACK_CU)

    def test_reduce16_loop_free_16taps(self) -> None:
        body = _function_body(self.hip, "fp16_reduce16_sum_strided(const float* base, int count)")
        self.assertNotRegex(body, r"\bfor\s*\(")
        self.assertNotRegex(body, r"\bwhile\s*\(")
        for tap in range(16):
            self.assertIn(f"count > {tap}", body)
            self.assertIn(f"base[{tap} * Stride]", body)

    def test_barrier_after_tid_lt_8_ts_update(self) -> None:
        anchor = "sm.s_ts[tid].y = sm.s_ts[tid].y * sm.shrink[tid] + tsum;"
        idx = self.hip.find(anchor)
        self.assertGreaterEqual(idx, 0, "s_ts[tid].y update anchor missing")
        window = self.hip[idx:idx + 400]
        self.assertIn("__syncthreads();", window,
                      "no explicit barrier after if(tid<8) s_ts update")

    def test_split_outer_cta_decode_formulae_and_callers(self) -> None:
        body = _function_body(self.hip, "fp16_decode_split_outer_cta(int& kh, int& split, int& z)")
        for formula in ("z = cta % gz;", "kh = rem % gx;", "split = rem / gx;"):
            self.assertIn(formula, body)
        calls = self.hip.count("fp16_decode_split_outer_cta(kh, split,")
        self.assertGreaterEqual(calls, 5, f"expected >=5 scan-kernel call sites, got {calls}")
        for kernel in SCAN_KERNELS:
            self.assertIn(kernel, self.hip)

    def test_scratchpool_capture_fail_closed_before_mutation(self) -> None:
        idx = self.fallback.find("Wave X41-A: Fail-closed under stream capture")
        self.assertGreaterEqual(idx, 0, "fail-closed comment anchor missing")
        window = self.fallback[idx:idx + 600]
        self.assertRegex(window, r"if\s*\(\s*capturing\s*\)\s*\{[^}]*MUBLAS_STATUS_NOT_IMPLEMENTED")
        malloc_idx = self.fallback.find("musaMalloc", idx)
        self.assertGreater(malloc_idx, idx)
        self.assertLess(idx + len(window), malloc_idx + 1)  # guard precedes alloc region


class TestR2Fp16KvEnvGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read(SEAMS_CUDA)

    def test_current_default_off_contract(self) -> None:
        body = _function_body(self.src, "bool q4_fp16_kv_env_enabled()")
        self.assertIn("HERD_MUSA_QSA_FP16_KV", body)
        self.assertIn("if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;", body)
        self.assertIn("std::abort()", body)

    @unittest.expectedFailure
    def test_default_flip_requires_remote_det_pass2(self) -> None:
        # PRECONDITION for flipping this test to a hard assert: remote S80
        # 2000-round determinism定音 PASS (twin same-config B=16 runs bitwise
        # equal per slot/token), including the --prompt-batch 16 vs >=32 and
        # HERD_MUSA_WO_PERHEAD128=0 bisection. Until then the default must
        # stay OFF; an unexpected pass here fails the suite on purpose.
        body = _function_body(self.src, "bool q4_fp16_kv_env_enabled()")
        self.assertIn("if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;", body,
                      "default-OFF branch still returns false on unset (flip not yet earned)")


class TestR3Ph128Gate16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cuda_src = _read(SEAMS_CUDA)
        cls.grouped_src = _read(GROUPED_SEAMS)

    def test_turboquant_q4_can_gate_n_le_16(self) -> None:
        body = _function_body(self.cuda_src, "bool q4_can_perhead128_wo(const Qwen4* e")
        self.assertIn("n > 16", body)
        self.assertNotIn("n > 8", body)

    def test_grouped_can_cabi_musa_branch_rows_le_16(self) -> None:
        body = _function_body(
            self.grouped_src,
            'bool herd_imma_can_perhead128_wo(\n    const void* wo_p, int n_in, int n_out, int rows)')
        self.assertIn("rows > 16", body)  # HIP branch (already widened)
        musa_part = body.split("#else", 1)[-1] if "#else" in body else body
        self.assertIn("rows > 16", musa_part)
        self.assertNotIn("rows > 8", musa_part)

    def test_grouped_arm_cabi_musa_branch_rows_le_16(self) -> None:
        # NOT _function_body: this body opens `{` in both preprocessor
        # branches but closes only once, so brace counting never terminates.
        body = _region_between(
            self.grouped_src,
            'void herd_imma_arm_pending_perhead128(',
            'HERD_MODULE(grouped_moe,')
        self.assertIn("rows > 16", body)  # HIP branch (already widened)
        musa_part = body.split("#else", 1)[-1] if "#else" in body else body
        self.assertIn("rows > 16", musa_part)
        self.assertNotIn("rows > 8", musa_part)

    def test_wo_perhead128_switch_default_on_unchanged(self) -> None:
        body = _function_body(self.cuda_src, "bool q4_wo_perhead128_enabled()")
        self.assertIn("HERD_MUSA_WO_PERHEAD128", body)
        self.assertIn("if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;", body)


class TestR4AttendBatchStageGate(unittest.TestCase):
    def test_attend_batch_guarded_by_kStageRows(self) -> None:
        src = _read(SEAMS_CUDA)
        idx = src.find("attend_batch(e->blas_")
        self.assertGreaterEqual(idx, 0, "attend_batch call missing")
        window = src[max(0, idx - 300):idx]
        self.assertIn("n >= kStageRows", window)
        self.assertIn("!at", window)


if __name__ == "__main__":
    unittest.main(verbosity=2)
