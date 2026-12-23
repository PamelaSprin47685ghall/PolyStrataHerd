"""Offline TP3 bus checks against the raw three-card calibration receipt."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import rocm_tp3_roof as roof


BUS = TOOLS / "testdata/rocm_tp3_bus_calibration.txt"


class BusTest(unittest.TestCase):
    def test_receipt_and_original_thresholds(self):
        data = json.loads(subprocess.check_output(
            [sys.executable, "-B", TOOLS / "rocm_tp3_roof.py", "--bus", BUS]
        ))
        self.assertEqual(data["frozen"]["pp_limit_ms"], 794.53)
        self.assertEqual(data["frozen"]["r4_limit_ms"], 9.36)
        bus = data["bus"]
        self.assertEqual(bus["sha256"], "e45e1632d918e0398a77b6325a5d1d42a3ce9d575e22560a4d6d9be97285bc1e")
        self.assertAlmostEqual(bus["paths"]["vram_read"]["aggregate_read_GBs"], 1295.95802, places=5)
        self.assertAlmostEqual(bus["paths"]["vram_read_write"]["ranks"][2]["total_GBs"], 389.46487, places=5)
        self.assertAlmostEqual(bus["pp2015"]["duplex_wall_ms"], 5.423066 * 80 * 2015 / 4096)
        self.assertAlmostEqual(bus["pp2015"]["duplex_event_ms"][2], 3.028247 * 80 * 2015 / 4096)
        self.assertAlmostEqual(bus["r4"]["duplex_wall_ms"], 5.423066 * 80 / 1024)
        self.assertAlmostEqual(bus["r4"]["exchange_wall_ms"], 1.471931)
        self.assertAlmostEqual(bus["r4"]["small_control_wall_ms"], 1.328933)
        self.assertNotIn("uniform_vram", bus["r4"])

    def test_malformed_or_partial_receipts(self):
        text = BUS.read_text()
        for old, new in [
            ("rank=2 name=", "rank=1 name="),
            ("RX 6800", "RX 6800 XT"),
            ("clock_khz=100000", "clock_khz=0"),
            ("samples=7", "samples=6"),
            ("rank=1 event_us", "rank=0 event_us"),
            ("rank=1 event_us", "rank=1 rank=1 event_us"),
            ("exchange_64B", "exchange_R4"),
            ("calls=80", "calls=1"),
            ("per_rank_write_B=1310720", "per_rank_write_B=16384"),
            ("per_rank_read_B=33554432", "per_rank_read_B=16777216"),
            ("aggregate_read_GBs=1295.95802", "aggregate_read_GBs=485.79931"),
            ("aggregate_write_GBs=0.00000", "aggregate_write_GBs=0.00001"),
            ("wall_us_per_call=18.3991", "wall_us_per_call=18.3992"),
            ("wall_us=1242.797", "wall_us=nan"),
            ("event_us=1105.129", "event_us=0.000"),
            ("total_GBs=414.54971", "total_GBs=207.27485"),
            ("read_GBs=0.00851", "read_GBs=0.00852"),
            ("write_GBs=0.91156", "write_GBs=0.91154"),
            ("PASS\n", ""),
            ("PASS\n", "FAIL: AR mismatch\nPASS\n"),
        ]:
            with self.subTest(field=old, replacement=new), self.assertRaises(ValueError):
                roof.parse_bus(text.replace(old, new, 1))
        lines = text.splitlines(keepends=True)
        for i in range(len(lines)):
            with self.subTest(missing=i), self.assertRaises(ValueError):
                roof.parse_bus("".join(lines[:i] + lines[i + 1:]))


if __name__ == "__main__":
    unittest.main()
