import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "checkpoint_smoke", Path(__file__).resolve().parents[1] / "checkpoint_smoke.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class NativeReceiptTests(unittest.TestCase):
    def test_prefill_and_generation_are_distinct(self):
        rows = smoke.parse(
            "READY\nDONE 0 2051 25 0 stop 0 0 0 0 0 0 0 0 2051 0\n"
            "SESSION 123 123\nSAVED file\nT 17\n"
            "DONE 1 2052 3 1 length 0 0 2051 0 0 0 0 0 1 0\n"
        )
        self.assertEqual([(t["reused"], t["read"], t["tokens"]) for t in rows],
                         [(0, 2051, []), (2051, 1, [17])])

    def test_native_error_and_inconsistent_counters_rejected(self):
        for out in ("ERR invalid\n", "T 17\n",
                    "DONE 0 2052 3 1 stop 0 0 2051 0 0 0 0 0 2 0\n"):
            with self.subTest(out=out), self.assertRaises(RuntimeError):
                smoke.parse(out)
