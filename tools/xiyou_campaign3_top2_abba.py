#!/usr/bin/env python3
"""Campaign 3 512-tok isolated ABBA acceptance runner (HERD_MUSA_MTP_TOP2_TREE=1 vs 0).

Collects:
  - beat_us, tps, slot0_tps, lmhead_us, acc_pct, pfx, rep3

Explicit pass/fail gates:
  1. pfx == [tokens, tokens] (zero early divergence for tok 1..512)
  2. acc_pct >= 50.0
  3. lmhead_us <= 750.0 (from `[herd-graph-ct] dev=1 ... lmhead_us=%.1f`)
  4. beat_saved_us > 0.0 (net beat_us reduction: mean(off) - mean(on) > 0)
  5. rep3_pct <= 9.0 for both slots
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

# Reuse host-lock / kernel-check / FAST defaults from X101 ABBA when run on .181.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

LMHEAD_RE = re.compile(re.escape("[herd-graph-ct]") + r"\s+dev=1\b[^\n]*\blmhead_us=([0-9]+(?:\.[0-9]+)?)")
BEAT_RE = re.compile(r"\bbeat_us=([0-9]+(?:\.[0-9]+)?)")
TPS_RE = re.compile(r"\btps=([0-9]+(?:\.[0-9]+)?)")
ACC_RE = re.compile(r"\bacc_pct=([0-9]+(?:\.[0-9]+)?)")
REP3_RE = re.compile(r"\brep3=([0-9]+(?:\.[0-9]+)?)%?")
PFX_RE = re.compile(r"\bpfx=([0-9]+)")

DEFAULT_GATES = {
    "min_acc_pct": 50.0,
    "max_lmhead_us": 750.0,
    "min_beat_saved_us": 0.0,  # strictly > 0.0
    "max_rep3_pct": 9.0,
}

def parse_lmhead_us_samples(text: str) -> list[float]:
    return [float(m.group(1)) for m in LMHEAD_RE.finditer(text)]

def parse_run_metrics(log_text: str, *, tokens: int) -> dict[str, Any]:
    """Parse key metrics from a single run log/summary."""
    lmhead_samples = parse_lmhead_us_samples(log_text)
    beat_samples = [float(m.group(1)) for m in BEAT_RE.finditer(log_text)]
    tps_samples = [float(m.group(1)) for m in TPS_RE.finditer(log_text)]
    acc_samples = [float(m.group(1)) for m in ACC_RE.finditer(log_text)]
    rep3_samples = [float(m.group(1)) for m in REP3_RE.finditer(log_text)]
    pfx_samples = [int(m.group(1)) for m in PFX_RE.finditer(log_text)]

    # Support optional JSON summary block emitted by runner scripts.
    slot_tps: list[float] = []
    for line in log_text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("slot_tps"), list) and obj["slot_tps"]:
                slot_tps = [float(x) for x in obj["slot_tps"]]
            if not beat_samples and "beat_us" in obj:
                beat_samples.append(float(obj["beat_us"]))
            if not tps_samples and "tps" in obj:
                tps_samples.append(float(obj["tps"]))
            if not acc_samples and "acc_pct" in obj:
                acc_samples.append(float(obj["acc_pct"]))
            if not lmhead_samples and "lmhead_us" in obj:
                lmhead_samples.append(float(obj["lmhead_us"]))
            if not pfx_samples and isinstance(obj.get("pfx"), list):
                pfx_samples = [int(x) for x in obj["pfx"]]
            if not rep3_samples and isinstance(obj.get("rep3"), list):
                rep3_samples = [float(x) for x in obj["rep3"]]

    return {
        "tokens": tokens,
        "beat_us": statistics.median(beat_samples) if beat_samples else None,
        "tps": statistics.median(tps_samples) if tps_samples else None,
        "slot0_tps": slot_tps[0] if slot_tps else None,
        "lmhead_us": statistics.median(lmhead_samples) if lmhead_samples else None,
        "acc_pct": statistics.median(acc_samples) if acc_samples else None,
        "pfx": pfx_samples if pfx_samples else [],
        "rep3": rep3_samples if rep3_samples else [],
    }

def evaluate_campaign3_abba(
    off_runs: list[dict[str, Any]],
    on_runs: list[dict[str, Any]],
    *,
    tokens: int = 512,
    gates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate A1/A2 (off) vs B1/B2 (on) against Campaign 3 pass/fail gates."""
    g = dict(DEFAULT_GATES)
    if gates:
        g.update(gates)

    def _mean(runs: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in runs if r.get(key) is not None]
        return statistics.mean(vals) if vals else None

    off_beat = _mean(off_runs, "beat_us")
    on_beat = _mean(on_runs, "beat_us")
    off_tps = _mean(off_runs, "tps")
    on_tps = _mean(on_runs, "tps")
    on_slot0 = _mean(on_runs, "slot0_tps")
    on_lmhead = _mean(on_runs, "lmhead_us")
    on_acc = _mean(on_runs, "acc_pct")
    beat_saved_us = (off_beat - on_beat) if (off_beat is not None and on_beat is not None) else None

    pfx_ok = bool(on_runs) and all(
        len(r.get("pfx", [])) >= 2 and all(int(x) == tokens for x in r["pfx"])
        for r in on_runs
    )
    acc_ok = on_acc is not None and on_acc >= g["min_acc_pct"]
    lmhead_ok = on_lmhead is not None and on_lmhead <= g["max_lmhead_us"]
    beat_ok = beat_saved_us is not None and beat_saved_us > g["min_beat_saved_us"]
    rep3_ok = bool(on_runs) and all(
        len(r.get("rep3", [])) >= 1 and all(float(x) <= g["max_rep3_pct"] for x in r["rep3"])
        for r in on_runs
    )

    checks = {
        "pfx_exact_512": pfx_ok,
        "acc_pct_ge_50": acc_ok,
        "lmhead_us_le_750": lmhead_ok,
        "beat_saved_us_gt_0": beat_ok,
        "rep3_pct_le_9": rep3_ok,
    }
    return {
        "passed": all(checks.values()),
        "tokens": tokens,
        "off": {"beat_us": off_beat, "tps": off_tps},
        "on": {
            "beat_us": on_beat,
            "tps": on_tps,
            "slot0_tps": on_slot0,
            "lmhead_us": on_lmhead,
            "acc_pct": on_acc,
        },
        "beat_saved_us": beat_saved_us,
        "gates": g,
        "checks": checks,
    }

def build_arm_env(
    base_env: dict[str, str],
    *,
    top2_tree: str,
    qsa_sibling_tree: str,
    trunk_r34_fast: str,
) -> dict[str, str]:
    """Construct isolated ABBA arm environment."""
    env = dict(base_env)
    env["HERD_MUSA_MTP_TOP2_TREE"] = str(top2_tree)
    env["HERD_MUSA_QSA_SIBLING_TREE"] = str(qsa_sibling_tree)
    env["HERD_MUSA_TRUNK_R34_FAST"] = str(trunk_r34_fast)
    return env

def run_arm_cmd(cmd_template: str, env: dict[str, str], log_path: Path, tokens: int) -> dict[str, Any]:
    proc = subprocess.run(
        cmd_template,
        shell=True,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    log_path.write_text(combined, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"arm command failed rc={proc.returncode}, log={log_path}")
    return parse_run_metrics(combined, tokens=tokens)

def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign 3 512-tok ABBA acceptance template")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/x106_campaign3_abba"))
    ap.add_argument("--qsa-sibling-tree", choices=("0", "1"), default="1")
    ap.add_argument("--trunk-r34-fast", choices=("0", "1"), default="1")
    ap.add_argument(
        "--arm-cmd",
        required=True,
        help="Shell command to run a single 512-tok benchmark arm (inherits ABBA env vars).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print A1/B1/B2/A2 env plan and exit 0.")
    args = ap.parse_args()

    # Baseline FAST knobs inherited from tools/xiyou_x101_abba.py when available.
    base_env = dict(os.environ)
    try:
        import xiyou_x101_abba as x101  # type: ignore

        if hasattr(x101, "FAST") and isinstance(x101.FAST, dict):
            for k, v in x101.FAST.items():
                base_env.setdefault(str(k), str(v))
    except Exception:
        pass

    arms = [
        ("A1", build_arm_env(base_env, top2_tree="0", qsa_sibling_tree="0", trunk_r34_fast="0")),
        ("B1", build_arm_env(base_env, top2_tree="1", qsa_sibling_tree=args.qsa_sibling_tree, trunk_r34_fast=args.trunk_r34_fast)),
        ("B2", build_arm_env(base_env, top2_tree="1", qsa_sibling_tree=args.qsa_sibling_tree, trunk_r34_fast=args.trunk_r34_fast)),
        ("A2", build_arm_env(base_env, top2_tree="0", qsa_sibling_tree="0", trunk_r34_fast="0")),
    ]

    if args.dry_run:
        plan = [
            {
                "arm": name,
                "HERD_MUSA_MTP_TOP2_TREE": env["HERD_MUSA_MTP_TOP2_TREE"],
                "HERD_MUSA_QSA_SIBLING_TREE": env["HERD_MUSA_QSA_SIBLING_TREE"],
                "HERD_MUSA_TRUNK_R34_FAST": env["HERD_MUSA_TRUNK_R34_FAST"],
                "cmd": args.arm_cmd,
            }
            for name, env in arms
        ]
        print(json.dumps({"plan": plan, "gates": DEFAULT_GATES, "tokens": args.tokens}, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for name, env in arms:
        results[name] = run_arm_cmd(args.arm_cmd, env, args.out_dir / f"{name}.log", args.tokens)

    verdict = evaluate_campaign3_abba(
        [results["A1"], results["A2"]],
        [results["B1"], results["B2"]],
        tokens=args.tokens,
    )
    verdict["arms"] = results
    out_json = args.out_dir / "verdict.json"
    out_json.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
