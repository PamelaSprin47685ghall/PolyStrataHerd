#!/usr/bin/env python3
"""Adversarial text contract for musa_q4_draft_rows device guard.

Crash evidence (remote S80, --batch-mtp warmup read on the Behind thread):
  Engine::eval -> musa_q4_draft_rows -> Qwen4::draft_rows -> draft_input_q4
  SIGSEGV SEGV_ACCERR at device VA 0x3f1338000.
The graph path in musa_q4_draft_rows sets cudaSetDevice(e->device_) and
restores it, but every pass-through to original_q4_draft_rows (including the
first>=n copy2 branch) must be dominated by the same device guard: on the
Behind eval thread the caller's current device is not guaranteed, and the
upstream draft path touches device allocations (hn_/gr_xn_/cur_) plus
ev_hr_/stream operations that fault in the host runtime when the current
device does not match e1.

Contract (text-level, same style as other musa_wave_* suites):
  R1  An early cudaSetDevice(e->device_) guard is installed before the first
      original_q4_draft_rows call in musa_q4_draft_rows.
  R2  The guard has a restore path (destructor or explicit saved-device
      restore) tied to that early guard.
  R3  The first>=n copy2(e->hn_...) branch is after the guard install.
  R4  The guard target is e->device_, never a hardcoded 0/1 literal.
  Mutants: deleting the guard install, moving it below the first original
  call, hardcoding the device, and dropping the restore must be killed.
"""
import re
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "seams.cpp"
SIGNATURE = "void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {"

SET_DEVICE_E = re.compile(r"cudaSetDevice\s*\(\s*e->device_\s*\)")
ORIGINAL_CALL = re.compile(r"original_q4_draft_rows\s*\(")
COPY2_HN = re.compile(r"copy2\s*\(\s*e->hn_")
GET_DEVICE = re.compile(r"cudaGetDevice\s*\(\s*&\s*([A-Za-z_][\w]*(?:\.\w+)?)\s*\)")
DESTRUCTOR_RESTORE = re.compile(
    r"~\s*\w+\s*\(\s*\)\s*\{[^}]*cudaSetDevice\s*\(\s*(?:dev|prev_dev|prev|previous)\b",
    re.DOTALL,
)


def extract_function(src: str, signature: str) -> str:
    """Return the brace-balanced body starting at signature (inclusive)."""
    start = src.index(signature)
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise AssertionError(f"unbalanced braces after {signature!r}")


def find_early_device_setup(body: str):
    """First cudaSetDevice(e->device_) strictly before first original call."""
    first_orig = ORIGINAL_CALL.search(body)
    assert first_orig is not None, "no original_q4_draft_rows call in body"
    for m in SET_DEVICE_E.finditer(body):
        if m.start() < first_orig.start():
            return m
    return None


def assert_guard_before_first_original(body: str) -> None:
    first_orig = ORIGINAL_CALL.search(body)
    assert first_orig is not None, "no original_q4_draft_rows call in body"
    setup = find_early_device_setup(body)
    assert setup is not None, (
        "no cudaSetDevice(e->device_) before first original_q4_draft_rows: "
        "pass-through can execute on the wrong device (Behind thread)"
    )
    assert setup.start() < first_orig.start()


def assert_restore_ok(body: str) -> None:
    setup = find_early_device_setup(body)
    assert setup is not None, "no early device guard to restore from"
    first_orig = ORIGINAL_CALL.search(body)
    prefix = body[: first_orig.start()] if first_orig else body[: setup.end() + 400]
    if DESTRUCTOR_RESTORE.search(prefix):
        return
    saved = None
    for m in GET_DEVICE.finditer(body[: setup.end()]):
        saved = m.group(1)
    if saved and re.search(
        r"cudaSetDevice\s*\(\s*" + re.escape(saved) + r"\b", body[setup.end() :]
    ):
        return
    raise AssertionError(
        "early device guard has no restore path tied to it "
        "(no pre-original destructor restore and no saved-device restore)"
    )


def assert_copy2_after_guard(body: str) -> None:
    setup = find_early_device_setup(body)
    assert setup is not None, "no early device guard before copy2 branch"
    copy2 = COPY2_HN.search(body)
    assert copy2 is not None, "no copy2(e->hn_...) first>=n branch found"
    assert setup.start() < copy2.start(), (
        "first>=n copy2 branch executes before the device guard install"
    )


def assert_guard_target_is_engine_device(body: str) -> None:
    setup = find_early_device_setup(body)
    assert setup is not None, "no early cudaSetDevice(e->device_) guard"
    line_start = body.rfind("\n", 0, setup.start()) + 1
    line = body[line_start : setup.end()]
    assert re.search(r"cudaSetDevice\s*\(\s*e->device_\s*\)", line), (
        "guard target must be e->device_, not a hardcoded literal"
    )


class DraftRowsDeviceGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.body = extract_function(cls.src, SIGNATURE)

    def test_r1_guard_before_first_original(self):
        assert_guard_before_first_original(self.body)

    def test_r2_restore_path_exists(self):
        assert_restore_ok(self.body)

    def test_r3_copy2_after_guard(self):
        assert_copy2_after_guard(self.body)

    def test_r4_guard_target_is_engine_device(self):
        assert_guard_target_is_engine_device(self.body)


class MutantKillTest(unittest.TestCase):
    """Each textual mutant of the guarded body must be killed."""

    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.body = extract_function(cls.src, SIGNATURE)

    def test_m1_guard_install_deleted_killed(self):
        pat = re.compile(
            r"if\s*\(\s*e\s*\)\s*\{[^}]*?cudaSetDevice\s*\(\s*e->device_\s*\)[^}]*?\}",
            re.DOTALL,
        )
        self.assertTrue(pat.search(self.body), "guard install block not found to mutate")
        mutant = pat.sub("", self.body, count=1)
        with self.assertRaises(AssertionError):
            assert_guard_before_first_original(mutant)

    def test_m2_guard_moved_below_first_original_killed(self):
        setup = SET_DEVICE_E.search(self.body)
        self.assertIsNotNone(setup, "guard install not found to move")
        line_start = self.body.rfind("\n", 0, setup.start()) + 1
        line_end = self.body.find("\n", setup.end())
        line_end = len(self.body) if line_end == -1 else line_end + 1
        line = self.body[line_start:line_end]
        mutant = self.body[:line_start] + self.body[line_end:]
        first_orig = ORIGINAL_CALL.search(mutant)
        self.assertIsNotNone(first_orig)
        insert_at = mutant.find("\n", first_orig.start())
        insert_at = len(mutant) if insert_at == -1 else insert_at + 1
        mutant = mutant[:insert_at] + line + mutant[insert_at:]
        with self.assertRaises(AssertionError):
            assert_guard_before_first_original(mutant)

    def test_m3_hardcoded_device_target_killed(self):
        self.assertIn("cudaSetDevice(e->device_)", self.body)
        mutant = self.body.replace("cudaSetDevice(e->device_)", "cudaSetDevice(1)", 1)
        with self.assertRaises(AssertionError):
            assert_guard_target_is_engine_device(mutant)

    def test_m4_restore_dropped_killed(self):
        pat = re.compile(r"\(void\)cudaSetDevice\(dev\);")
        self.assertTrue(pat.search(self.body), "guard destructor restore not found")
        mutant = pat.sub("(void)0;", self.body, count=1)
        with self.assertRaises(AssertionError):
            assert_restore_ok(mutant)


if __name__ == "__main__":
    unittest.main()
