"""Pure host checks for the benchmark's pipe lifecycle and completeness gates."""
import pathlib
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import patch

import bench_modules as bench


FAKE = textwrap.dedent(
    """
    import sys, time
    mode = sys.argv[1]
    print('READY 32768 stop', flush=True)
    for line in sys.stdin:
        if line.startswith('GEN'):
            print('T 11\\nT 12', flush=True)
            if mode == 'ok':
                print('DONE 2 2 1.0 2.0 length', flush=True)
            if mode == 'wrong_done':
                print('DONE 3 2 1.0 2.0 length', flush=True)
        if line.startswith('BGEN'):
            slot = int(line.split()[1])
            print(f'T {11 + slot}\\nBADM {slot} 1', flush=True)
            if slot == 1:
                print('BT 0 21\\nBT 1 22\\nBDONE 0 2 length 2.0', flush=True)
                if mode == 'ok':
                    print('BDONE 1 2 length 2.0', flush=True)
        if line.strip() == 'QUIT':
            # Real upstream waits for EOF after QUIT; mock enough delay to
            # distinguish teardown from measured request time.
            continue
    time.sleep(0.35)
    """
)


class BenchmarkContract(unittest.TestCase):
    def run_case(self, mode, *, dual=False):
        class FakeEngine(bench.Engine):
            def command(self):
                return [sys.executable, "-u", "-c", FAKE, mode]

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Engine", FakeEngine):
            args = types.SimpleNamespace(log_dir=pathlib.Path(tmp), max_new=2, batch=2,
                                         load_timeout=4.0, timeout=0.4, idle_grace=1.0)
            spec = bench.Spec("fixture", "none", {})
            if dual:
                return bench.run_dual(args, spec, [1, 2], [3, 4])
            return bench.run_single(args, spec, [1, 2])

    def test_quit_sends_eof_and_request_clock_excludes_teardown(self):
        run = self.run_case("ok")
        self.assertNotIn("error", run)
        self.assertEqual(run["returncode"], 0)
        self.assertEqual(run["teardown"], "quit")
        self.assertLess(run["client_wall_s"], 0.3)
        self.assertEqual(run["interval_ms"]["n"], 1)

    def test_truncated_single_and_inconsistent_done_fail(self):
        self.assertIn("missing DONE", self.run_case("missing_done")["error"])
        self.assertIn("token count", self.run_case("wrong_done")["error"])

    def test_both_dual_finishes_required(self):
        ok = self.run_case("ok", dual=True)
        self.assertNotIn("error", ok)
        self.assertEqual([1, 1], [s["interval_ms"]["n"] for s in ok["per_slot"]])
        self.assertIn("missing BDONE", self.run_case("missing_done", dual=True)["error"])


if __name__ == "__main__":
    unittest.main()
