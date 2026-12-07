#!/usr/bin/env python3
"""Adversarial verifier for the remote sm_75 (2x RTX 2080 Ti) bundle on .71."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any


PINNED_UPSTREAM_HEAD = "df2c3ff3002cd8af4c914c7fe4ee21379a5210d3"
FORBIDDEN_OUTPUT_PATTERNS = (
    r"(?m)^ERR\b",
    r"\bNaN\b",
    r"\bnan\b",
    r"\bInf\b",
    r"CUDA_ERROR_",
    r"cudaError",
    r"Segmentation fault",
    r"failed the logits quality gate",
)


def resolve(value: str, base_dir: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() or p.exists() else (base_dir / p)


def period_stats(seq: list[int]) -> dict[str, Any]:
    n = len(seq)
    if n < 3:
        return {"uniq": len(set(seq)), "period": None, "run": 0, "ratio": 0.0}
    best_p = None
    best_run = 0
    best_ratio = 0.0
    for p in range(1, max(1, n // 2) + 1):
        run = longest = 0
        for i in range(p, n):
            if seq[i] == seq[i - p]:
                run += 1
                if run > longest:
                    longest = run
            else:
                run = 0
        ratio = longest / float(n - p)
        if longest > best_run or (longest == best_run and ratio > best_ratio):
            best_p, best_run, best_ratio = p, longest, ratio
    return {"uniq": len(set(seq)), "period": best_p, "run": best_run, "ratio": best_ratio}


def audit_bundle(bundle_path: Path) -> tuple[bool, dict[str, Any]]:
    if bundle_path.is_dir():
        bundle_path = bundle_path / "bundle.json"
    if not bundle_path.is_file():
        raise ValueError(f"missing bundle.json: {bundle_path}")
    data = json.loads(bundle_path.read_text())
    if not isinstance(data, dict):
        raise ValueError("bundle root must be a JSON object")
    base = bundle_path.parent
    errors: list[str] = []

    if data.get("upstream_dirty", "DIRTY") != "":
        errors.append(f"upstream is dirty: {data.get('upstream_dirty')!r}")
    if data.get("upstream_head") != PINNED_UPSTREAM_HEAD:
        errors.append(f"upstream_head mismatch: {data.get('upstream_head')!r}")
    if data.get("cuda_arch") != "75":
        errors.append(f"cuda_arch must be '75', got {data.get('cuda_arch')!r}")

    # verify_modules
    vm = data.get("verify_modules")
    if not isinstance(vm, dict) or vm.get("rc") != 0 or vm.get("passed") != 21 or vm.get("total") != 21:
        errors.append(f"verify_modules failed: {vm!r}")
    elif "output_file" in vm:
        vm_p = resolve(str(vm["output_file"]), base)
        if not vm_p.is_file() or len(re.findall(r"(?m)^\[PASS\]\s+\S+", vm_p.read_text(errors="replace"))) < 21:
            errors.append(f"verify_modules output missing 21 [PASS] lines: {vm_p}")

    # delivery_smoke
    ds = data.get("delivery_smoke")
    if not isinstance(ds, dict) or ds.get("rc") != 0:
        errors.append(f"delivery_smoke failed: {ds!r}")
    else:
        ds_p = resolve(str(ds.get("output_file", "")), base)
        if not ds_p.is_file() or "REFERENCE_SMOKE_PASS" not in ds_p.read_text(errors="replace"):
            errors.append(f"delivery_smoke missing REFERENCE_SMOKE_PASS: {ds_p}")

    # qwen4_sm75_routed build check
    q75 = data.get("qwen4_sm75_routed_build")
    if not isinstance(q75, dict) or q75.get("rc") != 0 or not q75.get("strata_exe"):
        errors.append(f"qwen4_sm75_routed_build missing/failed: {q75!r}")

    # ctest checks (zero Not Run, zero Failed)
    ctest = data.get("ctest")
    if not isinstance(ctest, dict) or "cpu" not in ctest or "gpu" not in ctest:
        errors.append("ctest must include cpu and gpu sections")
    else:
        for kind in ("cpu", "gpu"):
            entry = ctest[kind]
            if not isinstance(entry, dict):
                errors.append(f"ctest.{kind} must be an object")
                continue
            rc = entry.get("rc")
            total = entry.get("total", 0)
            passed = entry.get("passed", 0)
            failed = entry.get("failed", -1)
            not_run = entry.get("not_run", -1)
            skipped = entry.get("skipped", 0)
            if rc != 0 or failed != 0 or not_run != 0 or total <= 0 or passed <= 0:
                errors.append(
                    f"ctest.{kind} invalid: rc={rc} passed={passed} failed={failed} not_run={not_run} total={total}"
                )
            max_skip = int(entry.get("allowed_skipped", 0 if kind == "cpu" else 8))
            if skipped > max_skip:
                errors.append(f"ctest.{kind} skipped={skipped} exceeds allowed {max_skip}")
            if "output_file" in entry:
                out_p = resolve(str(entry["output_file"]), base)
                if not out_p.is_file():
                    errors.append(f"ctest.{kind} missing output_file: {out_p}")
                else:
                    raw_txt = out_p.read_text(errors="replace")
                    if "***Not Run" in raw_txt or "***Failed" in raw_txt:
                        errors.append(f"ctest.{kind} raw output contains Not Run or Failed")

    # real sm_75 runs
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("runs must be a non-empty list")
    else:
        seen_names: set[str] = set()
        for r in runs:
            rname = r.get("name", "<unnamed>")
            seen_names.add(rname)
            if r.get("rc") != 0:
                errors.append(f"run {rname}: nonzero rc={r.get('rc')!r}")
            toks = r.get("tokens")
            exp_n = r.get("expected_tokens", 0)
            if not isinstance(toks, list) or len(toks) != exp_n or exp_n <= 0:
                errors.append(f"run {rname}: tokens len mismatch ({len(toks) if isinstance(toks, list) else None} != {exp_n})")
            elif any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in toks):
                errors.append(f"run {rname}: invalid token types/values")
            elif len(toks) >= 64:
                st = period_stats(toks)
                if st["uniq"] < 16 or st["ratio"] > 0.45:
                    errors.append(f"run {rname}: degenerate output uniq={st['uniq']} ratio={st['ratio']:.3f}")
            if r.get("expect_bit_exact"):
                if toks != r.get("baseline_tokens"):
                    errors.append(f"run {rname}: expected bit-exact match with baseline")
            req_traces = r.get("require_traces", [])
            if not isinstance(req_traces, list) or not req_traces:
                errors.append(f"run {rname}: require_traces cannot be empty")
            err_p = resolve(str(r.get("stderr_file", "")), base)
            if not err_p.is_file():
                errors.append(f"run {rname}: missing stderr_file {err_p}")
            else:
                err_txt = err_p.read_text(errors="replace")
                for pat in req_traces:
                    if not re.search(pat, err_txt):
                        errors.append(f"run {rname}: missing required trace /{pat}/")
                for fpat in FORBIDDEN_OUTPUT_PATTERNS:
                    if re.search(fpat, err_txt):
                        errors.append(f"run {rname}: forbidden stderr pattern /{fpat}/")
            if r.get("stdout_file"):
                out_p = resolve(str(r["stdout_file"]), base)
                if not out_p.is_file():
                    errors.append(f"run {rname}: missing stdout_file {out_p}")
                else:
                    out_txt = out_p.read_text(errors="replace")
                    for fpat in FORBIDDEN_OUTPUT_PATTERNS:
                        if re.search(fpat, out_txt):
                            errors.append(f"run {rname}: forbidden stdout pattern /{fpat}/")

        req_runs = data.get("require_run_names", ["qwen4_sm75_routed", "qwen4_poly_stack"])
        missing_runs = [n for n in req_runs if n not in seen_names]
        if missing_runs:
            errors.append(f"missing required runs: {missing_runs}")

    return not errors, {"errors": errors, "runs": len(runs) if isinstance(runs, list) else 0}


def make_valid_bundle(root: Path) -> Path:
    (root / "vm.txt").write_text("\n".join(f"[PASS] c{i}" for i in range(21)) + "\n")
    (root / "ds.txt").write_text("REFERENCE_SMOKE_PASS scope=isolated-cpu-baseline-only\n")
    (root / "cpu.txt").write_text("100% tests passed out of 110\n")
    (root / "gpu.txt").write_text("100% tests passed out of 12\n")
    (root / "r1.err").write_text("[herd] seam 'qwen4-sm75-routed.routed' @ 0x1\n")
    (root / "r1.out").write_text(",".join(str((i * 7 + 3) % 97) for i in range(64)) + "\n")
    (root / "r2.err").write_text("[herd] seam 'saw4k4v' @ 0x2\n[herd] yarn-rope: qwen4exp\n[herd] leapquant-v3: sigmoid GDN compact state active\n")
    (root / "r2.out").write_text(",".join(str((i * 11 + 5) % 101) for i in range(64)) + "\n")
    bundle = {
        "host": "kunweiz@172.24.26.71",
        "cuda_arch": "75",
        "upstream_head": PINNED_UPSTREAM_HEAD,
        "upstream_dirty": "",
        "verify_modules": {"rc": 0, "passed": 21, "total": 21, "output_file": "vm.txt"},
        "delivery_smoke": {"rc": 0, "output_file": "ds.txt"},
        "qwen4_sm75_routed_build": {"rc": 0, "strata_exe": "build/cuda-sm75-qwen4/upstream/strata"},
        "ctest": {
            "cpu": {"rc": 0, "total": 110, "passed": 110, "failed": 0, "not_run": 0, "skipped": 0, "output_file": "cpu.txt"},
            "gpu": {"rc": 0, "total": 12, "passed": 12, "failed": 0, "not_run": 0, "skipped": 0, "allowed_skipped": 4, "output_file": "gpu.txt"},
        },
        "runs": [
            {
                "name": "qwen4_sm75_routed", "rc": 0, "expected_tokens": 64,
                "tokens": [(i * 7 + 3) % 97 for i in range(64)],
                "require_traces": [r"qwen4-sm75-routed"],
                "stderr_file": "r1.err", "stdout_file": "r1.out",
            },
            {
                "name": "qwen4_poly_stack", "rc": 0, "expected_tokens": 64,
                "tokens": [(i * 11 + 5) % 101 for i in range(64)],
                "require_traces": [r"saw4k4v", r"yarn-rope:", r"sigmoid GDN compact state active"],
                "stderr_file": "r2.err", "stdout_file": "r2.out",
            },
        ],
    }
    bp = root / "bundle.json"
    bp.write_text(json.dumps(bundle, indent=2))
    return bp


def self_test() -> None:
    def mutate(fn):
        with tempfile.TemporaryDirectory(prefix="sm75-audit-test-") as tmp:
            bp = make_valid_bundle(Path(tmp))
            data = json.loads(bp.read_text())
            fn(Path(tmp), data)
            bp.write_text(json.dumps(data, indent=2))
            return audit_bundle(bp)

    cases = [
        ("valid_bundle", lambda r, d: None, True, ""),
        ("wrong_arch_86", lambda r, d: d.__setitem__("cuda_arch", "86"), False, "cuda_arch"),
        ("dirty_upstream", lambda r, d: d.__setitem__("upstream_dirty", " M foo"), False, "dirty"),
        ("wrong_upstream_head", lambda r, d: d.__setitem__("upstream_head", "deadbeef"), False, "upstream_head"),
        ("fake_green_not_run", lambda r, d: (d["ctest"]["gpu"].__setitem__("not_run", 5), d["ctest"]["gpu"].__setitem__("passed", 7)), False, "not_run"),
        ("raw_not_run_leak", lambda r, d: (r / "gpu.txt").write_text("100% tests passed out of 12\n***Not Run\n"), False, "Not Run"),
        ("excess_skipped", lambda r, d: d["ctest"]["gpu"].__setitem__("skipped", 9), False, "skipped"),
        ("missing_sm75_routed_build", lambda r, d: d["qwen4_sm75_routed_build"].__setitem__("rc", 1), False, "qwen4_sm75_routed_build"),
        ("missing_routed_trace", lambda r, d: (r / "r1.err").write_text("[herd] no seams\n"), False, "required trace"),
        ("periodic_loop_collapse", lambda r, d: d["runs"][1].__setitem__("tokens", [42, 43] * 32), False, "degenerate output"),
        ("bit_exact_mismatch", lambda r, d: d["runs"][0].update({"expect_bit_exact": True, "baseline_tokens": [0] * 64}), False, "bit-exact"),
        ("missing_required_run", lambda r, d: d["runs"].pop(0), False, "missing required runs"),
    ]
    for name, fn, expect_ok, expect_sub in cases:
        ok, summary = mutate(fn)
        assert ok is expect_ok, f"{name}: got ok={ok} errors={summary['errors']}"
        if expect_sub:
            assert any(expect_sub in e for e in summary["errors"]), f"{name}: missing {expect_sub!r} in {summary['errors']}"
    print(f"SM75_REMOTE_VERIFY_SELF_TEST_PASS cases={len(cases)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            return 0
        if args.bundle is None:
            parser.error("require --bundle <json-or-dir> or --self-test")
        ok, summary = audit_bundle(args.bundle)
        print(json.dumps(summary, indent=2))
        if not ok:
            return 1
        print("SM75_REMOTE_VERIFY_PASS")
        return 0
    except Exception as exc:
        print(f"SM75_REMOTE_VERIFY_ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
