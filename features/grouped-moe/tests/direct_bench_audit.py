#!/usr/bin/env python3
"""Adversarial auditor for Wave 8 grouped-moe CUDA cuda_direct microbenchmark logs.

Line contract:
  DIRECT_BENCH type=<int> k=<int> n=<int> count=<int> lanes=<0|1> \
    stock_us=<float> direct_us=<float> speedup=<float> parity=<PASS|FAIL>
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_TYPES = (10, 17, 18, 21, 22)
REQUIRED_SHAPES = ((2048, 512), (2048, 1024), (512, 2048))
REQUIRED_LANES = (0, 1)
REQUIRED_COUNTS = (2, 8)
REQUIRED_KEYS = frozenset(
    (t, k, n, c, l)
    for t in REQUIRED_TYPES
    for (k, n) in REQUIRED_SHAPES
    for l in REQUIRED_LANES
    for c in REQUIRED_COUNTS
)
EXPECTED_FIELDS = (
    "type",
    "k",
    "n",
    "count",
    "lanes",
    "stock_us",
    "direct_us",
    "speedup",
    "parity",
)
SPEEDUP_REL_TOL = 0.01
WIN_THRESHOLD = 1.03
NEUTRAL_THRESHOLD = 0.97


@dataclass(frozen=True)
class BenchRecord:
    type: int
    k: int
    n: int
    count: int
    lanes: int
    stock_us: float
    direct_us: float
    speedup: float
    parity: str

    @property
    def point_key(self) -> tuple[int, int, int, int, int]:
        return (self.type, self.k, self.n, self.count, self.lanes)

    @property
    def group_key(self) -> tuple[int, int, int, int]:
        return (self.type, self.k, self.n, self.lanes)


@dataclass(frozen=True)
class GroupDecision:
    type: int
    k: int
    n: int
    lanes: int
    counts: tuple[int, ...]
    mean_speedup: float
    verdict: str


@dataclass(frozen=True)
class AuditResult:
    ok: bool
    records: tuple[BenchRecord, ...]
    decisions: tuple[GroupDecision, ...]
    errors: tuple[str, ...]

    def counts_by_verdict(self) -> dict[str, int]:
        counts = {"WIN": 0, "NEUTRAL": 0, "LOSE": 0}
        for d in self.decisions:
            counts[d.verdict] += 1
        return counts


def classify_speedup(avg_speedup: float) -> str:
    if avg_speedup >= WIN_THRESHOLD:
        return "WIN"
    if avg_speedup >= NEUTRAL_THRESHOLD:
        return "NEUTRAL"
    return "LOSE"


def _parse_int(raw: str, field: str, line_no: int) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"line {line_no}: invalid int for {field}={raw!r}") from exc


def _parse_pos_finite_float(raw: str, field: str, line_no: int) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"line {line_no}: invalid float for {field}={raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"line {line_no}: non-finite or non-positive {field}={raw!r}")
    return val


def parse_bench_line(line: str, line_no: int) -> BenchRecord:
    tokens = line.strip().split()
    if not tokens or tokens[0] != "DIRECT_BENCH":
        raise ValueError(f"line {line_no}: missing DIRECT_BENCH prefix")
    kv: dict[str, str] = {}
    for tok in tokens[1:]:
        if "=" not in tok:
            raise ValueError(f"line {line_no}: malformed token {tok!r}")
        key, val = tok.split("=", 1)
        if key in kv:
            raise ValueError(f"line {line_no}: duplicate field {key!r}")
        if not val:
            raise ValueError(f"line {line_no}: empty value for {key!r}")
        kv[key] = val
    got_keys = set(kv.keys())
    want_keys = set(EXPECTED_FIELDS)
    if got_keys != want_keys:
        missing = sorted(want_keys - got_keys)
        extra = sorted(got_keys - want_keys)
        raise ValueError(f"line {line_no}: field mismatch missing={missing} extra={extra}")

    rec = BenchRecord(
        type=_parse_int(kv["type"], "type", line_no),
        k=_parse_int(kv["k"], "k", line_no),
        n=_parse_int(kv["n"], "n", line_no),
        count=_parse_int(kv["count"], "count", line_no),
        lanes=_parse_int(kv["lanes"], "lanes", line_no),
        stock_us=_parse_pos_finite_float(kv["stock_us"], "stock_us", line_no),
        direct_us=_parse_pos_finite_float(kv["direct_us"], "direct_us", line_no),
        speedup=_parse_pos_finite_float(kv["speedup"], "speedup", line_no),
        parity=kv["parity"],
    )
    if rec.k <= 0 or rec.n <= 0:
        raise ValueError(f"line {line_no}: non-positive shape k={rec.k} n={rec.n}")
    if rec.count < 2:
        raise ValueError(f"line {line_no}: invalid count={rec.count} (must be >= 2)")
    if rec.lanes not in (0, 1):
        raise ValueError(f"line {line_no}: invalid lanes={rec.lanes} (must be 0 or 1)")
    if rec.parity not in ("PASS", "FAIL"):
        raise ValueError(f"line {line_no}: invalid parity={rec.parity!r} (must be PASS or FAIL)")
    return rec


def audit_lines(lines: Iterable[str]) -> AuditResult:
    errors: list[str] = []
    records: list[BenchRecord] = []
    seen_points: dict[tuple[int, int, int, int, int], int] = {}

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not stripped.startswith("DIRECT_BENCH"):
            continue
        if stripped != "DIRECT_BENCH" and not stripped.startswith("DIRECT_BENCH "):
            errors.append(f"line {line_no}: malformed DIRECT_BENCH header {stripped!r}")
            continue
        try:
            rec = parse_bench_line(stripped, line_no)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        if rec.point_key in seen_points:
            errors.append(
                f"line {line_no}: duplicate point {rec.point_key} "
                f"(first seen at line {seen_points[rec.point_key]})"
            )
            continue
        seen_points[rec.point_key] = line_no
        records.append(rec)

        if rec.parity != "PASS":
            errors.append(f"line {line_no}: parity failed for {rec.point_key} (parity={rec.parity})")

        expected_speedup = rec.stock_us / rec.direct_us
        rel_diff = abs(rec.speedup - expected_speedup) / expected_speedup
        if rel_diff > SPEEDUP_REL_TOL:
            errors.append(
                f"line {line_no}: forged/inconsistent speedup for {rec.point_key}: "
                f"reported={rec.speedup:.6f} expected={expected_speedup:.6f} rel_diff={rel_diff:.4%}"
            )

    if not records:
        errors.append("no DIRECT_BENCH records found")

    missing_keys = sorted(REQUIRED_KEYS - set(seen_points.keys()))
    if missing_keys:
        sample = missing_keys[:6]
        errors.append(
            f"missing {len(missing_keys)} required benchmark combinations "
            f"(first few: {sample})"
        )

    grouped: dict[tuple[int, int, int, int], list[BenchRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.group_key].append(rec)

    decisions: list[GroupDecision] = []
    for gkey in sorted(grouped.keys()):
        items = sorted(grouped[gkey], key=lambda r: r.count)
        mean_sp = sum(r.stock_us / r.direct_us for r in items) / len(items)
        decisions.append(
            GroupDecision(
                type=gkey[0],
                k=gkey[1],
                n=gkey[2],
                lanes=gkey[3],
                counts=tuple(r.count for r in items),
                mean_speedup=mean_sp,
                verdict=classify_speedup(mean_sp),
            )
        )

    return AuditResult(
        ok=len(errors) == 0,
        records=tuple(records),
        decisions=tuple(decisions),
        errors=tuple(errors),
    )


def format_report(result: AuditResult) -> str:
    out: list[str] = []
    out.append("| type | k | n | lanes | counts | mean_speedup | decision |")
    out.append("|---:|---:|---:|---:|---|---:|---|")
    for d in result.decisions:
        cnt_s = ",".join(str(c) for c in d.counts)
        out.append(
            f"| {d.type} | {d.k} | {d.n} | {d.lanes} | {cnt_s} | {d.mean_speedup:.4f}x | {d.verdict} |"
        )
    vc = result.counts_by_verdict()
    wins = [(d.type, d.k, d.n, d.lanes) for d in result.decisions if d.verdict == "WIN"]
    loses = [(d.type, d.k, d.n, d.lanes) for d in result.decisions if d.verdict == "LOSE"]
    out.append(
        f"SUMMARY records={len(result.records)} groups={len(result.decisions)} "
        f"WIN={vc['WIN']} NEUTRAL={vc['NEUTRAL']} LOSE={vc['LOSE']}"
    )
    out.append(f"ALLOW_LIST_WIN count={len(wins)} groups={wins}")
    out.append(f"PRUNE_LIST_LOSE count={len(loses)} groups={loses}")
    if result.errors:
        for err in result.errors:
            out.append(f"ERROR: {err}")
        out.append(f"AUDIT_FAIL errors={len(result.errors)}")
    else:
        out.append("AUDIT_PASS")
    return "\n".join(out)


def _make_full_matrix(
    speedup_fn=lambda t, k, n, c, l: 1.10,
    parity_fn=lambda t, k, n, c, l: "PASS",
    reported_speedup_fn=None,
    omit: set[tuple[int, int, int, int, int]] | None = None,
    extra_lines: Iterable[str] = (),
) -> list[str]:
    omit = omit or set()
    lines = ["# header noise should be ignored", "some unrelated ctest line"]
    for t in REQUIRED_TYPES:
        for k, n in REQUIRED_SHAPES:
            for l in REQUIRED_LANES:
                for c in REQUIRED_COUNTS:
                    if (t, k, n, c, l) in omit:
                        continue
                    sp = speedup_fn(t, k, n, c, l)
                    direct_us = 100.0
                    stock_us = direct_us * sp
                    rep_sp = sp if reported_speedup_fn is None else reported_speedup_fn(t, k, n, c, l, sp)
                    par = parity_fn(t, k, n, c, l)
                    lines.append(
                        f"DIRECT_BENCH type={t} k={k} n={n} count={c} lanes={l} "
                        f"stock_us={stock_us:.6f} direct_us={direct_us:.6f} "
                        f"speedup={rep_sp:.6f} parity={par}"
                    )
    lines.extend(extra_lines)
    return lines


def run_self_test() -> None:
    """Constrained combinatorial self-test table (zero GPU)."""
    # Table entries: (name, lines, expect_ok, expect_error_substrings, expect_verdict_counts_or_None)
    cases: list[tuple[str, list[str], bool, tuple[str, ...], dict[str, int] | None]] = [
        (
            "01_all_win_full_60",
            _make_full_matrix(speedup_fn=lambda t, k, n, c, l: 1.15),
            True,
            (),
            {"WIN": 30, "NEUTRAL": 0, "LOSE": 0},
        ),
        (
            "02_all_lose_full_60",
            _make_full_matrix(speedup_fn=lambda t, k, n, c, l: 0.85),
            True,
            (),
            {"WIN": 0, "NEUTRAL": 0, "LOSE": 30},
        ),
        (
            "03_mixed_exact_boundaries",
            _make_full_matrix(
                speedup_fn=lambda t, k, n, c, l: (
                    1.03 if t in (10, 17) else (0.97 if t in (18, 21) else 0.9699)
                )
            ),
            True,
            (),
            {"WIN": 12, "NEUTRAL": 12, "LOSE": 6},
        ),
        (
            "04_speedup_tol_just_inside_0p99pct",
            _make_full_matrix(
                speedup_fn=lambda t, k, n, c, l: 1.05,
                reported_speedup_fn=lambda t, k, n, c, l, sp: sp * 1.0099,
            ),
            True,
            (),
            {"WIN": 30, "NEUTRAL": 0, "LOSE": 0},
        ),
        (
            "05_extra_inkling_point_pass_allowed",
            _make_full_matrix(
                speedup_fn=lambda t, k, n, c, l: 1.04,
                extra_lines=[
                    "DIRECT_BENCH type=42 k=1152 n=2304 count=2 lanes=1 "
                    "stock_us=50.0 direct_us=40.0 speedup=1.25 parity=PASS"
                ],
            ),
            True,
            (),
            {"WIN": 31, "NEUTRAL": 0, "LOSE": 0},
        ),
        (
            "06_empty_log",
            ["", "only noise here"],
            False,
            ("no DIRECT_BENCH records found", "missing 60 required"),
            None,
        ),
        (
            "07_missing_single_required_point",
            _make_full_matrix(omit={(22, 512, 2048, 8, 1)}),
            False,
            ("missing 1 required", "(22, 512, 2048, 8, 1)"),
            None,
        ),
        (
            "08_missing_entire_type_10",
            _make_full_matrix(
                omit={(10, k, n, c, l) for (k, n) in REQUIRED_SHAPES for l in REQUIRED_LANES for c in REQUIRED_COUNTS}
            ),
            False,
            ("missing 12 required",),
            None,
        ),
        (
            "09_parity_fail_on_required_point",
            _make_full_matrix(parity_fn=lambda t, k, n, c, l: "FAIL" if (t, k, n, c, l) == (18, 2048, 512, 2, 0) else "PASS"),
            False,
            ("parity failed for (18, 2048, 512, 2, 0)",),
            None,
        ),
        (
            "10_parity_fail_on_extra_point_caught",
            _make_full_matrix(
                extra_lines=[
                    "DIRECT_BENCH type=42 k=1152 n=2304 count=2 lanes=1 "
                    "stock_us=50.0 direct_us=40.0 speedup=1.25 parity=FAIL"
                ]
            ),
            False,
            ("parity failed for (42, 1152, 2304, 2, 1)",),
            None,
        ),
        (
            "11_nan_and_inf_rejected",
            _make_full_matrix(
                omit={(10, 2048, 512, 2, 0), (10, 2048, 512, 8, 0)},
                extra_lines=[
                    "DIRECT_BENCH type=10 k=2048 n=512 count=2 lanes=0 stock_us=nan direct_us=10.0 speedup=1.0 parity=PASS",
                    "DIRECT_BENCH type=10 k=2048 n=512 count=8 lanes=0 stock_us=10.0 direct_us=inf speedup=1.0 parity=PASS",
                ],
            ),
            False,
            ("non-finite or non-positive stock_us", "non-finite or non-positive direct_us", "missing 2 required"),
            None,
        ),
        (
            "12_zero_and_negative_timings_rejected",
            _make_full_matrix(
                omit={(17, 2048, 1024, 2, 1), (17, 2048, 1024, 8, 1)},
                extra_lines=[
                    "DIRECT_BENCH type=17 k=2048 n=1024 count=2 lanes=1 stock_us=0.0 direct_us=10.0 speedup=1.0 parity=PASS",
                    "DIRECT_BENCH type=17 k=2048 n=1024 count=8 lanes=1 stock_us=10.0 direct_us=-5.0 speedup=1.0 parity=PASS",
                ],
            ),
            False,
            ("non-finite or non-positive stock_us", "non-finite or non-positive direct_us"),
            None,
        ),
        (
            "13_forged_speedup_gt_1pct_and_inverted_ratio",
            _make_full_matrix(
                speedup_fn=lambda t, k, n, c, l: 0.80,
                reported_speedup_fn=lambda t, k, n, c, l, sp: (
                    1.0 / sp if (t, k, n, c, l) == (21, 512, 2048, 2, 0)
                    else (sp * 1.0102 if (t, k, n, c, l) == (21, 512, 2048, 8, 0) else sp)
                ),
            ),
            False,
            ("forged/inconsistent speedup for (21, 512, 2048, 2, 0)", "forged/inconsistent speedup for (21, 512, 2048, 8, 0)"),
            None,
        ),
        (
            "14_duplicate_point_and_malformed_line_and_bad_lanes",
            _make_full_matrix(
                extra_lines=[
                    "DIRECT_BENCH type=10 k=2048 n=512 count=2 lanes=0 stock_us=110.0 direct_us=100.0 speedup=1.10 parity=PASS",
                    "DIRECT_BENCH type=10 k=2048 n=512 count=2 lanes=2 stock_us=110.0 direct_us=100.0 speedup=1.10 parity=PASS",
                    "DIRECT_BENCH_CORRUPT foo=bar",
                ]
            ),
            False,
            ("duplicate point (10, 2048, 512, 2, 0)", "invalid lanes=2", "malformed DIRECT_BENCH header"),
            None,
        ),
        (
            "15_count_lt_2_and_bad_parity_token_and_missing_field",
            _make_full_matrix(
                extra_lines=[
                    "DIRECT_BENCH type=10 k=2048 n=512 count=1 lanes=0 stock_us=110.0 direct_us=100.0 speedup=1.10 parity=PASS",
                    "DIRECT_BENCH type=10 k=2048 n=512 count=4 lanes=0 stock_us=110.0 direct_us=100.0 speedup=1.10 parity=OK",
                    "DIRECT_BENCH type=10 k=2048 n=512 count=4 lanes=1 stock_us=110.0 direct_us=100.0 parity=PASS",
                ]
            ),
            False,
            ("invalid count=1", "invalid parity='OK'", "field mismatch missing=['speedup']"),
            None,
        ),
    ]

    for name, lines, expect_ok, expect_subs, expect_vc in cases:
        res = audit_lines(lines)
        report = format_report(res)
        if res.ok != expect_ok:
            raise AssertionError(f"self-test {name}: expected ok={expect_ok}, got {res.ok}\n{report}")
        for sub in expect_subs:
            if sub not in report:
                raise AssertionError(f"self-test {name}: missing expected text {sub!r}\n{report}")
        if expect_vc is not None:
            got_vc = res.counts_by_verdict()
            if got_vc != expect_vc:
                raise AssertionError(f"self-test {name}: verdict counts {got_vc} != {expect_vc}\n{report}")

    # Exercise CLI file-reading path with a temporary file (pass + fail).
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good.log"
        good.write_text("\n".join(_make_full_matrix(speedup_fn=lambda t, k, n, c, l: 1.05)) + "\n")
        res_good = audit_lines(good.read_text().splitlines())
        assert res_good.ok and res_good.counts_by_verdict() == {"WIN": 30, "NEUTRAL": 0, "LOSE": 0}
        bad = Path(tmp) / "bad.log"
        bad.write_text("\n".join(_make_full_matrix(omit={(10, 2048, 512, 2, 0)})) + "\n")
        res_bad = audit_lines(bad.read_text().splitlines())
        assert not res_bad.ok

    print(f"DIRECT_BENCH_AUDIT_SELF_TEST_PASS cases={len(cases) + 2}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit grouped-moe CUDA cuda_direct benchmark logs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Run zero-GPU combinatorial self-tests")
    group.add_argument("--input", type=Path, help="Benchmark log file containing DIRECT_BENCH lines")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.input.is_file():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    result = audit_lines(args.input.read_text(encoding="utf-8", errors="replace").splitlines())
    print(format_report(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
