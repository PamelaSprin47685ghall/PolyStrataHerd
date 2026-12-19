"""Authoritative validator for xiyou combined 512-token artifacts.

The artifact JSON is expected to have the shape::

    {
      "meta": {
        "returncode": int,
        "arm": str,
        "binary_md5": str,
        "cmd": list,
        "env": dict
      },
      "ticks": [[time_ns, line], ...],
      "stderr": str   # optional
    }

The validator delegates token-stream assembly to ``tools/xiyou_tick_parse.py``
and adds the acceptance gates: zero exit status, complete counts, no ERR/FATAL
lines, and per-slot throughput.  ``tps2_supplementary`` is report-only and is
never used to replace the individual-slot gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from xiyou_tick_parse import parse_full512_ticks, slot_tps


def _nearest_rank_percentile(sorted_values: Sequence[float], pct: int) -> float | None:
    """Deterministic nearest-rank percentile (1-based rank = ceil(pct/100 * n))."""
    n = len(sorted_values)
    if n == 0:
        return None
    rank = (int(pct) * n + 99) // 100
    rank = max(1, min(n, rank))
    return float(sorted_values[rank - 1])


def _find_error_line(ticks: Sequence[tuple[int, str]], stderr: Any) -> str | None:
    for _t, line in ticks:
        stripped = line.lstrip()
        if stripped.startswith("ERR") or stripped.startswith("FATAL"):
            return line
    if isinstance(stderr, str):
        for raw in stderr.splitlines():
            stripped = raw.lstrip()
            if stripped.startswith("ERR") or stripped.startswith("FATAL"):
                return raw
    return None


def _segment_summary(
    name: str,
    segment: dict[str, Any],
    expected_n: int,
    reasons: list[str],
) -> dict[str, Any]:
    ids = segment["ids"]
    times = segment["times_ns"]
    if len(ids) != expected_n or len(times) != expected_n:
        reasons.append(
            f"{name} token/timestamp count mismatch: ids={len(ids)} "
            f"times={len(times)} expected={expected_n}"
        )
    tps = slot_tps(times)
    gaps_ms = [(int(b) - int(a)) / 1_000_000.0 for a, b in zip(times, times[1:])]
    if len(gaps_ms) != expected_n - 1:
        reasons.append(
            f"{name} gap count {len(gaps_ms)} != {expected_n - 1}"
        )
    ordered = sorted(gaps_ms)
    total_gaps = sum(gaps_ms)
    summary: dict[str, Any] = {
        "name": name,
        "tokens": len(ids),
        "gaps": len(gaps_ms),
        "tps": tps,
        "sum_gaps_ms": total_gaps,
        "mean_ms": (total_gaps / len(gaps_ms)) if gaps_ms else None,
        "p50_ms": _nearest_rank_percentile(ordered, 50),
        "p95_ms": _nearest_rank_percentile(ordered, 95),
    }
    return summary


def _error_summary(
    message: str,
    *,
    expected_n: int,
    warmup_generated: int,
    min_slot_tps: float,
    meta: Any = None,
) -> dict[str, Any]:
    return {
        "ok": False,
        "gate": {
            "passed": False,
            "min_slot_tps": float(min_slot_tps),
            "reasons": [message],
        },
        "error": message,
        "meta": meta,
        "complete_counts": None,
        "solo": None,
        "b2slot0": None,
        "b2slot1": None,
        "tps2_supplementary": None,
        "expected_n": expected_n,
        "warmup_generated": warmup_generated,
    }


def validate_artifact(
    data: Any,
    *,
    expected_n: int = 512,
    warmup_generated: int = 8,
    min_slot_tps: float = 100.0,
) -> dict[str, Any]:
    """Validate one combined 512-token artifact and return a summary dict."""
    reasons: list[str] = []
    meta = data.get("meta") if isinstance(data, dict) else None
    summary: dict[str, Any] = {
        "ok": False,
        "gate": {
            "passed": False,
            "min_slot_tps": float(min_slot_tps),
            "reasons": reasons,
        },
        "meta": meta,
        "complete_counts": None,
        "solo": None,
        "b2slot0": None,
        "b2slot1": None,
        "tps2_supplementary": None,
        "expected_n": expected_n,
        "warmup_generated": warmup_generated,
    }

    try:
        if not isinstance(data, dict):
            raise ValueError("artifact root must be a JSON object")

        if not isinstance(meta, dict):
            reasons.append("missing or invalid meta object")
        else:
            rc = meta.get("returncode")
            if not isinstance(rc, int) or isinstance(rc, bool):
                reasons.append(f"meta.returncode missing or not int: {rc!r}")
            elif rc != 0:
                reasons.append(f"meta.returncode={rc} != 0")

        ticks_raw = data.get("ticks")
        if not isinstance(ticks_raw, list):
            raise ValueError("missing or invalid ticks list")
        ticks: list[tuple[int, str]] = []
        for index, item in enumerate(ticks_raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"ticks[{index}] must be [time_ns, line]")
            t, line = item
            if not isinstance(t, int) or isinstance(t, bool):
                raise ValueError(f"ticks[{index}] time_ns must be int")
            if not isinstance(line, str):
                raise ValueError(f"ticks[{index}] line must be str")
            ticks.append((t, line))

        bad_line = _find_error_line(ticks, data.get("stderr"))
        if bad_line is not None:
            reasons.append(f"ERR/FATAL line present: {bad_line!r}")

        parsed = parse_full512_ticks(
            ticks, warmup_generated=warmup_generated, expected_n=expected_n
        )

        counts = parsed["complete_counts"]
        summary["complete_counts"] = counts
        if counts != [expected_n, expected_n, expected_n]:
            reasons.append(
                f"complete_counts {counts} != {[expected_n, expected_n, expected_n]}"
            )

        solo_summary = _segment_summary("solo", parsed["solo"], expected_n, reasons)
        slot0_summary = _segment_summary("b2slot0", parsed["slots"][0], expected_n, reasons)
        slot1_summary = _segment_summary("b2slot1", parsed["slots"][1], expected_n, reasons)

        summary["solo"] = solo_summary
        summary["b2slot0"] = slot0_summary
        summary["b2slot1"] = slot1_summary
        summary["tps2_supplementary"] = slot0_summary["tps"] + slot1_summary["tps"]

        if slot0_summary["tps"] < min_slot_tps:
            reasons.append(
                f"b2slot0 tps {slot0_summary['tps']:.6f} < min_slot_tps {min_slot_tps}"
            )
        if slot1_summary["tps"] < min_slot_tps:
            reasons.append(
                f"b2slot1 tps {slot1_summary['tps']:.6f} < min_slot_tps {min_slot_tps}"
            )
    except Exception as exc:  # malformed artifact or parser rejection
        message = f"{type(exc).__name__}: {exc}"
        summary["error"] = message
        reasons.append(message)
        summary["gate"]["passed"] = False
        summary["ok"] = False
        return summary

    passed = not reasons
    summary["gate"]["passed"] = passed
    summary["ok"] = passed
    return summary


def _write_summary(summary: dict[str, Any], out: str | None) -> None:
    text = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False)
    if out:
        path = Path(out)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a xiyou combined 512-token artifact JSON."
    )
    parser.add_argument("--input", required=True, help="artifact JSON path")
    parser.add_argument("--out", default=None, help="summary JSON output path")
    parser.add_argument("--min-slot-tps", type=float, default=100.0)
    parser.add_argument("--expected-n", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=8)
    args = parser.parse_args(argv)

    try:
        raw = Path(args.input).read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        message = f"input parse error: {type(exc).__name__}: {exc}"
        summary = _error_summary(
            message,
            expected_n=args.expected_n,
            warmup_generated=args.warmup,
            min_slot_tps=args.min_slot_tps,
        )
    else:
        summary = validate_artifact(
            data,
            expected_n=args.expected_n,
            warmup_generated=args.warmup,
            min_slot_tps=args.min_slot_tps,
        )

    try:
        _write_summary(summary, args.out)
    except Exception as exc:
        print(f"failed to write summary: {exc}", file=sys.stderr)
        return 1

    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
