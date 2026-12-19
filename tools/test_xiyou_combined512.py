"""Synthetic tests for tools/xiyou_combined512.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from xiyou_combined512 import validate_artifact

TOOL = TOOLS_DIR / "xiyou_combined512.py"


def _gaps(n: int, const_ns: int, explicit_ns: list[int] | None) -> list[int]:
    if explicit_ns is not None:
        if len(explicit_ns) != n - 1:
            raise ValueError("explicit gap list length mismatch")
        return list(explicit_ns)
    return [const_ns] * (n - 1)


def _times(first: int, gaps_ns: list[int]) -> list[int]:
    out = [first]
    for gap in gaps_ns:
        out.append(out[-1] + gap)
    return out


def build_artifact(
    *,
    expected_n: int = 512,
    warmup_generated: int = 8,
    solo_gap_ns: int = 12_000_000,
    slot0_gap_ns: int = 10_000_000,
    slot1_gap_ns: int = 8_000_000,
    solo_gaps_ns: list[int] | None = None,
    slot0_gaps_ns: list[int] | None = None,
    slot1_gaps_ns: list[int] | None = None,
    returncode: int = 0,
    stderr: str = "",
    omit_bdone_slot: int | None = None,
    extra_ticks: list[str] | None = None,
) -> dict:
    solo_gaps = _gaps(expected_n, solo_gap_ns, solo_gaps_ns)
    s0_gaps = _gaps(expected_n, slot0_gap_ns, slot0_gaps_ns)
    s1_gaps = _gaps(expected_n, slot1_gap_ns, slot1_gaps_ns)

    ticks: list[list] = []
    t = 0
    for i in range(warmup_generated):
        t += 1_000_000
        ticks.append([t, f"T {900 + i}"])
    t += 1_000_000
    ticks.append([t, f"DONE {warmup_generated} 288 0.0 0.0 length 0 0 0"])

    solo_first = t + 1_000_000
    solo_times = _times(solo_first, solo_gaps)
    for i, tt in enumerate(solo_times):
        ticks.append([tt, f"T {1000 + i}"])

    t = solo_times[-1] + 1_000_000
    ticks.append([t, f"DONE {expected_n} 288 0.0 0.0 length 0 0 0"])

    slot0_first = t + 1_000_000
    ticks.append([slot0_first, "T 101"])
    t = slot0_first + 100_000
    ticks.append([t, "DONE 1 288 0.0 0.0 length 0 0 0"])
    t += 100_000
    ticks.append([t, "BADM 0 1"])

    slot1_first = t + 500_000
    ticks.append([slot1_first, "T 201"])
    t = slot1_first + 100_000
    ticks.append([t, "DONE 1 288 0.0 0.0 length 0 0 0"])
    t += 100_000
    ticks.append([t, "BADM 1 1"])

    s0_times = _times(slot0_first, s0_gaps)
    s1_times = _times(slot1_first, s1_gaps)
    events: list[list] = []
    for i in range(1, expected_n):
        events.append([s0_times[i], f"BT 0 {100 + i}"])
        events.append([s1_times[i], f"BT 1 {200 + i}"])
    events.sort(key=lambda item: (item[0], item[1]))
    ticks.extend(events)

    last_time = max([ev[0] for ev in events], default=t) + 1_000_000
    if omit_bdone_slot != 0:
        ticks.append([last_time, f"BDONE 0 {expected_n} length 1.0"])
    if omit_bdone_slot != 1:
        ticks.append([last_time + 1, f"BDONE 1 {expected_n} length 1.1"])
    if extra_ticks:
        base = last_time + 2
        for k, line in enumerate(extra_ticks):
            ticks.append([base + k, line])

    return {
        "meta": {
            "returncode": returncode,
            "arm": "synthetic",
            "binary_md5": "0" * 32,
            "cmd": ["strata-poly", "--serve"],
            "env": {},
        },
        "ticks": ticks,
        "stderr": stderr,
    }


def run_cli(artifact: dict | str, tmp: Path, *extra: str) -> tuple[int, dict | None]:
    in_path = tmp / "artifact.json"
    out_path = tmp / "summary.json"
    if isinstance(artifact, str):
        in_path.write_text(artifact, encoding="utf-8")
    else:
        in_path.write_text(json.dumps(artifact), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--input",
            str(in_path),
            "--out",
            str(out_path),
            *extra,
        ],
        capture_output=True,
        text=True,
    )
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else None
    return proc.returncode, summary


class TestXiyouCombined512(unittest.TestCase):
    def test_normal_512_passes_with_exact_tps_and_gap_stats(self) -> None:
        artifact = build_artifact()
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli(artifact, Path(td))
        self.assertEqual(rc, 0, summary)
        self.assertIsNotNone(summary)
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["gate"]["passed"])
        self.assertEqual(summary["complete_counts"], [512, 512, 512])
        self.assertEqual(summary["b2slot0"]["tokens"], 512)
        self.assertEqual(summary["b2slot0"]["gaps"], 511)
        self.assertEqual(summary["b2slot1"]["tokens"], 512)
        self.assertEqual(summary["b2slot1"]["gaps"], 511)
        self.assertEqual(summary["solo"]["tokens"], 512)
        self.assertEqual(summary["solo"]["gaps"], 511)
        self.assertAlmostEqual(summary["solo"]["tps"], 1000.0 / 12.0, places=9)
        self.assertAlmostEqual(summary["b2slot0"]["tps"], 100.0, places=9)
        self.assertAlmostEqual(summary["b2slot1"]["tps"], 125.0, places=9)
        self.assertEqual(summary["b2slot0"]["sum_gaps_ms"], 5110.0)
        self.assertEqual(summary["b2slot1"]["sum_gaps_ms"], 4088.0)
        self.assertAlmostEqual(summary["b2slot0"]["mean_ms"], 10.0, places=9)
        self.assertAlmostEqual(summary["b2slot0"]["p50_ms"], 10.0, places=9)
        self.assertAlmostEqual(summary["b2slot0"]["p95_ms"], 10.0, places=9)
        self.assertAlmostEqual(summary["b2slot1"]["mean_ms"], 8.0, places=9)
        self.assertAlmostEqual(summary["b2slot1"]["p50_ms"], 8.0, places=9)
        self.assertAlmostEqual(summary["b2slot1"]["p95_ms"], 8.0, places=9)
        self.assertAlmostEqual(summary["tps2_supplementary"], 225.0, places=9)
        self.assertAlmostEqual(
            summary["b2slot0"]["tps"], 511000.0 / summary["b2slot0"]["sum_gaps_ms"], places=9
        )

    def test_one_slot_below_gate_fails_and_writes_summary(self) -> None:
        artifact = build_artifact(slot0_gap_ns=10_500_000)
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli(artifact, Path(td))
        self.assertNotEqual(rc, 0)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["ok"])
        self.assertFalse(summary["gate"]["passed"])
        self.assertLess(summary["b2slot0"]["tps"], 100.0)
        self.assertGreaterEqual(summary["b2slot1"]["tps"], 100.0)
        self.assertTrue(any("b2slot0" in r for r in summary["gate"]["reasons"]))

    def test_nonzero_returncode_fails(self) -> None:
        artifact = build_artifact(returncode=1)
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli(artifact, Path(td))
        self.assertNotEqual(rc, 0)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["gate"]["passed"])
        self.assertTrue(any("returncode" in r for r in summary["gate"]["reasons"]))

    def test_missing_bdone_fails(self) -> None:
        artifact = build_artifact(omit_bdone_slot=1)
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli(artifact, Path(td))
        self.assertNotEqual(rc, 0)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["gate"]["passed"])
        self.assertIn("error", summary)
        self.assertTrue(summary["error"])

    def test_incomplete_token_count_fails(self) -> None:
        artifact = build_artifact()
        # Drop the first slot-0 continuation token; BDONE still claims 512.
        artifact["ticks"] = [
            row for row in artifact["ticks"] if row[1] != "BT 0 101"
        ]
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli(artifact, Path(td))
        self.assertNotEqual(rc, 0)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["gate"]["passed"])
        self.assertIn("error", summary)

    def test_err_or_fatal_lines_fail(self) -> None:
        cases = {
            "stderr_fatal": build_artifact(stderr="FATAL synthetic failure\n"),
            "tick_err": build_artifact(extra_ticks=["ERR synthetic failure"]),
            "tick_fatal": build_artifact(extra_ticks=["  FATAL synthetic"]),
        }
        for name, artifact in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                rc, summary = run_cli(artifact, Path(td))
                self.assertNotEqual(rc, 0)
                self.assertIsNotNone(summary)
                self.assertFalse(summary["gate"]["passed"])
                self.assertTrue(any("ERR/FATAL" in r for r in summary["gate"]["reasons"]))

    def test_p95_gaps_calculation_nonuniform_nearest_rank(self) -> None:
        # 20 gaps 1..20 ms: p50 nearest-rank rank=10 -> 10 ms; p95 rank=19 -> 19 ms.
        gaps = [i * 1_000_000 for i in range(1, 21)]
        artifact = build_artifact(
            expected_n=21,
            warmup_generated=2,
            solo_gap_ns=1_000_000,
            slot1_gap_ns=2_000_000,
            slot0_gaps_ns=gaps,
        )
        summary = validate_artifact(
            artifact, expected_n=21, warmup_generated=2, min_slot_tps=0.0
        )
        self.assertTrue(summary["gate"]["passed"], summary["gate"]["reasons"])
        slot0 = summary["b2slot0"]
        self.assertEqual(slot0["gaps"], 20)
        self.assertAlmostEqual(slot0["sum_gaps_ms"], 210.0, places=9)
        self.assertAlmostEqual(slot0["mean_ms"], 10.5, places=9)
        self.assertAlmostEqual(slot0["p50_ms"], 10.0, places=9)
        self.assertAlmostEqual(slot0["p95_ms"], 19.0, places=9)
        self.assertAlmostEqual(slot0["tps"], 20_000.0 / 210.0, places=9)
        self.assertAlmostEqual(
            slot0["tps"], 21_000.0 / slot0["sum_gaps_ms"] * (20.0 / 21.0), places=9
        )
        slot1 = summary["b2slot1"]
        self.assertAlmostEqual(slot1["tps"], 500.0, places=9)
        self.assertAlmostEqual(slot1["p95_ms"], 2.0, places=9)

    def test_invalid_json_writes_error_summary_and_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc, summary = run_cli("{not-json", Path(td))
        self.assertNotEqual(rc, 0)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["gate"]["passed"])
        self.assertIn("error", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
