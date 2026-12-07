#!/usr/bin/env python3
"""Adversarial verifier for remote RX 6800 HIP (.50) verification bundles.

Checks (all fail-closed):
1. third_party/upstream is clean and pinned to df2c3ff3002cd8af4c914c7fe4ee21379a5210d3.
2. tools/verify_modules.py passes 21/21 checks (both exit status and text).
3. tools/delivery_smoke.sh exits 0 and emits REFERENCE_SMOKE_PASS without errors.
4. build/wip-sage full CTest (CPU + HIP GPU) has 0 Failed and 0 Not Run,
   detecting discrepancies between claimed counters and raw CTest output.
5. Real HIP runs cover all three required models (sage, qwen4, inkling)
   with active HERD_MODULES, zero runtime/HIP errors, live seam traces,
   complete output lengths, and no periodic/constant-token collapse.

Usage:
  python3 -B tools/verify_remote_hip_matrix.py --self-test
  python3 -B tools/verify_remote_hip_matrix.py --bundle <bundle.json|bundle-dir>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

EXPECTED_UPSTREAM_HEAD = "df2c3ff3002cd8af4c914c7fe4ee21379a5210d3"
REQUIRED_MODELS = ("sage", "qwen4", "inkling")
EXPECTED_VERIFY_CHECKS = 21

FATAL_STDERR_PATTERNS = (
    re.compile(r"(?m)^\s*ERR\b"),
    re.compile(r"\bFATAL\b"),
    re.compile(r"Aborted\s*\(core dumped\)|SIGSEGV|Segmentation fault"),
    re.compile(r"Memory access fault|hipError[A-Z]\w*|CUDA_ERROR_\w+"),
    re.compile(r"\b(nan|inf|-inf)\b", re.IGNORECASE),
)

CTEST_BAD_PATTERNS = (
    re.compile(r"\*\*\*Not Run"),
    re.compile(r"\*\*\*Failed"),
    re.compile(r"\*\*\*Timeout"),
    re.compile(r"Unable to find executable:"),
    re.compile(r"\b(\d+)\s+tests?\s+Not Run\b", re.IGNORECASE),
)


def _read_text_field(obj: dict[str, Any], key: str, base_dir: Path | None) -> str:
    file_key = f"{key}_file"
    if file_key in obj and obj[file_key] is not None:
        p = Path(obj[file_key])
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        return p.read_text(encoding="utf-8", errors="replace")
    val = obj.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"field '{key}' must be a string")
    return val


def _best_period(tokens: list[int], max_p: int = 128) -> tuple[int, float, int]:
    """Return (best_period, best_match_ratio, longest_run_of_best_period)."""
    n = len(tokens)
    if n < 8:
        return 0, 0.0, 0
    best_p, best_ratio, best_run = 0, 0.0, 0
    upper = min(max_p, n // 2)
    for p in range(1, upper + 1):
        matches = [tokens[i] == tokens[i - p] for i in range(p, n)]
        ratio = sum(matches) / len(matches)
        run, cur = 0, 0
        for m in matches:
            cur = cur + 1 if m else 0
            if cur > run:
                run = cur
        if ratio > best_ratio:
            best_p, best_ratio, best_run = p, ratio, run
    return best_p, best_ratio, best_run


def _longest_constant_run(tokens: list[int]) -> int:
    if not tokens:
        return 0
    best, cur, prev = 1, 1, tokens[0]
    for tok in tokens[1:]:
        if tok == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = tok
            cur = 1
    return best


def verify_bundle(bundle: dict[str, Any], base_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return list of (code, detail) failures. Empty list means PASS."""
    failures: list[tuple[str, str]] = []

    def fail(code: str, detail: str) -> None:
        failures.append((code, detail))

    if not isinstance(bundle, dict):
        return [("invalid_bundle", "top-level bundle must be a JSON object")]

    # 1. Upstream cleanliness and pinned commit
    if "upstream_dirty" not in bundle or bundle["upstream_dirty"] is None:
        fail("missing_field", "upstream_dirty must be explicitly recorded (not omitted)")
    elif not isinstance(bundle["upstream_dirty"], str):
        fail("invalid_field", "upstream_dirty must be a string")
    elif bundle["upstream_dirty"].strip() != "":
        fail("upstream_dirty", f"third_party/upstream has uncommitted changes: {bundle['upstream_dirty']!r}")

    up_head = bundle.get("upstream_head")
    if not isinstance(up_head, str) or not up_head.strip():
        fail("missing_field", "upstream_head must be recorded")
    elif up_head.strip() != EXPECTED_UPSTREAM_HEAD:
        fail("upstream_head_mismatch", f"upstream_head={up_head!r} != {EXPECTED_UPSTREAM_HEAD!r}")

    # 2. verify_modules.py (21/21)
    vm = bundle.get("verify_modules")
    if not isinstance(vm, dict):
        fail("missing_field", "verify_modules section missing")
    else:
        rc = vm.get("rc")
        passed = vm.get("passed")
        total = vm.get("total")
        out = _read_text_field(vm, "output", base_dir)
        pass_lines = re.findall(r"(?m)^\[PASS\]\s+\S+", out)
        fail_lines = re.findall(r"(?m)^\[FAIL\]\s+\S+", out)
        if rc != 0 or passed != EXPECTED_VERIFY_CHECKS or total != EXPECTED_VERIFY_CHECKS:
            fail("verify_modules_failed", f"rc={rc} passed={passed} total={total} (need 0, 21, 21)")
        elif fail_lines or len(pass_lines) != EXPECTED_VERIFY_CHECKS or "21/21 checks passed" not in out:
            fail(
                "verify_modules_failed",
                f"output mismatch: pass_lines={len(pass_lines)} fail_lines={len(fail_lines)}",
            )

    # 3. delivery_smoke.sh
    ds = bundle.get("delivery_smoke")
    if not isinstance(ds, dict):
        fail("missing_field", "delivery_smoke section missing")
    else:
        rc = ds.get("rc")
        out = _read_text_field(ds, "output", base_dir)
        if rc != 0:
            fail("delivery_smoke_failed", f"delivery_smoke rc={rc}")
        elif "REFERENCE_SMOKE_PASS" not in out:
            fail("delivery_smoke_failed", "delivery_smoke output missing REFERENCE_SMOKE_PASS")
        elif re.search(r"(?m)^(\*\*\*Failed|\*\*\*Not Run|FAIL:|FAILED\b)", out):
            fail("delivery_smoke_failed", "delivery_smoke output contains failure markers")

    # 4. CTest (CPU + GPU) with zero Failed and zero Not Run
    ct = bundle.get("ctest")
    if not isinstance(ct, dict):
        fail("missing_field", "ctest section missing")
    else:
        for suite in ("cpu", "gpu"):
            entry = ct.get(suite)
            if not isinstance(entry, dict):
                fail("missing_field", f"ctest.{suite} missing")
                continue
            rc = entry.get("rc")
            total = entry.get("total")
            passed = entry.get("passed")
            failed = entry.get("failed")
            not_run = entry.get("not_run")
            skipped = entry.get("skipped", 0)
            out = _read_text_field(entry, "output", base_dir)

            if any(not isinstance(x, int) or isinstance(x, bool) for x in (rc, total, passed, failed, not_run, skipped)):
                fail("invalid_field", f"ctest.{suite} counters must be integers")
                continue
            if total <= 0 or passed <= 0:
                fail("ctest_empty", f"ctest.{suite} total={total} passed={passed} must be > 0")
            if not_run != 0:
                fail("ctest_not_run", f"ctest.{suite} has not_run={not_run}")
            if failed != 0 or rc != 0:
                fail("ctest_failed", f"ctest.{suite} rc={rc} failed={failed}")
            if passed + skipped != total:
                fail("ctest_count_mismatch", f"ctest.{suite} passed({passed})+skipped({skipped}) != total({total})")
            for pat in CTEST_BAD_PATTERNS:
                m = pat.search(out)
                if m:
                    code = "ctest_not_run" if ("Not Run" in m.group(0) or "executable" in m.group(0)) else "ctest_failed"
                    fail(code, f"ctest.{suite} raw output contains {m.group(0)!r}")
            m_sum = re.search(r"(\d+)% tests passed,\s*(\d+) tests failed out of (\d+)", out)
            if m_sum:
                f_raw, t_raw = int(m_sum.group(2)), int(m_sum.group(3))
                if f_raw != 0 or t_raw != total:
                    fail("ctest_count_mismatch", f"ctest.{suite} summary failed={f_raw} out of {t_raw} vs claimed total={total}")
            elif out.strip() and "100% tests passed out of" not in out:
                fail("ctest_failed", f"ctest.{suite} output missing '100% tests passed' summary")
            if out.strip() and "Test #" in out:
                raw_skipped = len(re.findall(r"\*\*\*Skipped\b", out))
                if raw_skipped != skipped:
                    fail("ctest_count_mismatch", f"ctest.{suite} raw skipped={raw_skipped} != claimed skipped={skipped}")

    # 5-7. Real HIP four-model runs
    runs = bundle.get("runs")
    if not isinstance(runs, list) or not runs:
        fail("missing_field", "runs list missing or empty")
        return failures

    active_models: set[str] = set()
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            fail("invalid_field", f"runs[{idx}] must be an object")
            continue
        model = str(run.get("model", "")).strip().lower()
        name = str(run.get("name", f"run_{idx}"))
        modules = str(run.get("modules", "")).strip()
        if model not in REQUIRED_MODELS:
            fail("unknown_model", f"{name}: model={model!r} not in {REQUIRED_MODELS}")
            continue

        rc = run.get("rc")
        stdout = _read_text_field(run, "stdout", base_dir)
        stderr = _read_text_field(run, "stderr", base_dir)
        combined = stdout + "\n" + stderr

        if isinstance(rc, bool) or rc != 0:
            fail("run_nonzero_rc", f"{name} ({model}): rc={rc}")

        for pat in FATAL_STDERR_PATTERNS:
            m = pat.search(combined)
            if m:
                fail("runtime_error_marker", f"{name} ({model}): matched {m.group(0)!r}")

        is_active = bool(modules and modules != "none")
        if is_active:
            active_models.add(model)
            if "no seams in this image" in stderr:
                fail("missing_seam_trace", f"{name} ({model}): printed 'no seams in this image' with modules={modules!r}")
            if "[herd] seam " not in stderr and "[herd]" not in stderr:
                fail("missing_seam_trace", f"{name} ({model}): missing [herd] seam trace in stderr")
            req_traces = run.get("require_traces", [])
            if not isinstance(req_traces, list):
                fail("invalid_field", f"{name}: require_traces must be a list")
            else:
                for tr in req_traces:
                    if tr not in combined:
                        fail("missing_required_trace", f"{name} ({model}): missing trace {tr!r}")

        tokens = run.get("tokens")
        expected_tokens = run.get("expected_tokens")
        if not isinstance(tokens, list) or not tokens:
            fail("degenerate_output", f"{name} ({model}): tokens missing or empty")
            continue
        if any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in tokens):
            fail("degenerate_output", f"{name} ({model}): invalid negative/non-int token id")
        if isinstance(expected_tokens, int) and len(tokens) != expected_tokens:
            fail("truncated_output", f"{name} ({model}): len(tokens)={len(tokens)} != expected={expected_tokens}")

        uniq = len(set(tokens))
        const_run = _longest_constant_run(tokens)
        if len(tokens) >= 16 and uniq <= 2 and const_run >= max(8, len(tokens) // 2):
            fail("degenerate_output", f"{name} ({model}): constant-token collapse uniq={uniq} run={const_run}")
        if len(tokens) >= 64:
            p, ratio, run_len = _best_period(tokens)
            min_uniq = 80 if len(tokens) >= 256 else 20
            max_ratio = 0.35 if len(tokens) >= 256 else 0.60
            max_run = 64 if len(tokens) >= 256 else 32
            if uniq < min_uniq or ratio > max_ratio or run_len > max_run:
                fail(
                    "periodic_collapse",
                    f"{name} ({model}): n={len(tokens)} uniq={uniq}<{min_uniq} or period={p} ratio={ratio:.3f} run={run_len}",
                )

        if run.get("expect_bit_exact") is True:
            base_tokens = run.get("baseline_tokens")
            if not isinstance(base_tokens, list) or tokens != base_tokens:
                fail("bit_exact_mismatch", f"{name} ({model}): tokens differ from baseline_tokens")

        kl = run.get("kl")
        if isinstance(kl, dict):
            mean_kl = kl.get("mean_kl")
            max_kl = kl.get("max_kl")
            top1 = kl.get("top1_match")
            for kname, kval in (("mean_kl", mean_kl), ("max_kl", max_kl), ("top1_match", top1)):
                if kval is None or isinstance(kval, bool) or not isinstance(kval, (int, float)) or not math.isfinite(kval):
                    fail("invalid_kl", f"{name}: non-finite {kname}={kval!r}")
            if isinstance(mean_kl, (int, float)) and not isinstance(mean_kl, bool) and mean_kl > 0.10:
                fail("gross_kl_error", f"{name}: mean_kl={mean_kl} > 0.10")
            if isinstance(max_kl, (int, float)) and not isinstance(max_kl, bool) and max_kl > 0.60:
                fail("gross_kl_error", f"{name}: max_kl={max_kl} > 0.60")
            if isinstance(top1, (int, float)) and not isinstance(top1, bool) and top1 < 0.85:
                fail("gross_kl_error", f"{name}: top1_match={top1} < 0.85")

    for m in REQUIRED_MODELS:
        if m not in active_models:
            has_any = any(str(r.get("model", "")).strip().lower() == m for r in runs if isinstance(r, dict))
            code = "missing_active_module_run" if has_any else "missing_model"
            fail(code, f"required HIP model {m!r} lacks an active-module run")

    return failures


def load_bundle_path(path: Path) -> tuple[dict[str, Any], Path]:
    if path.is_dir():
        for candidate in ("bundle.json", "manifest.json", "summary.json"):
            p = path / candidate
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8")), path
        raise FileNotFoundError(f"no bundle.json/manifest.json/summary.json in directory {path}")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), path.parent
    raise FileNotFoundError(f"bundle not found: {path}")


def _make_valid_bundle() -> dict[str, Any]:
    vm_out = "\n".join(f"[PASS] check_{i:02d}" for i in range(1, 22)) + "\n\n21/21 checks passed\n"
    coh_128 = [100 + ((i * 37 + (i // 5) * 13) % 500) for i in range(128)]
    coh_32 = [200 + ((i * 29 + (i // 3) * 17) % 300) for i in range(32)]
    return {
        "host": "kunweiz@172.24.26.50",
        "branch": "wip/2026-12-05",
        "upstream_head": EXPECTED_UPSTREAM_HEAD,
        "upstream_dirty": "",
        "verify_modules": {
            "rc": 0,
            "passed": 21,
            "total": 21,
            "output": vm_out,
        },
        "delivery_smoke": {
            "rc": 0,
            "output": "6/6 Test #86: ok Passed\n100% tests passed out of 6\nREFERENCE_SMOKE_PASS scope=isolated-cpu-baseline-only\n",
        },
        "ctest": {
            "cpu": {
                "rc": 0,
                "total": 101,
                "passed": 100,
                "failed": 0,
                "not_run": 0,
                "skipped": 1,
                "output": "100% tests passed, 0 tests failed out of 101\n",
            },
            "gpu": {
                "rc": 0,
                "total": 18,
                "passed": 18,
                "failed": 0,
                "not_run": 0,
                "skipped": 0,
                "output": "100% tests passed, 0 tests failed out of 18\n",
            },
        },
        "runs": [
            {
                "model": "sage",
                "name": "sage_hip_all",
                "modules": "turboquant-kv,leapquant-v3,yarn-rope,grouped-moe",
                "rc": 0,
                "expected_tokens": 128,
                "tokens": coh_128,
                "require_traces": ["[herd] seam ", "[herd] yarn-rope:"],
                "stdout": "DONE 128\n",
                "stderr": "[herd] seam 'qwen35.attn' @ 0x1000 module=turboquant-kv\n[herd] yarn-rope: qwen35moe factor=1.5\n",
            },
            {
                "model": "qwen4",
                "name": "qwen4_hip_grouped_bcopy",
                "modules": "grouped-moe,batch-copy-draft",
                "rc": 0,
                "expected_tokens": 32,
                "tokens": coh_32,
                "expect_bit_exact": True,
                "baseline_tokens": list(coh_32),
                "require_traces": ["[herd] seam ", "[herd-batch-copy]"],
                "stdout": "BDONE 0 32\n",
                "stderr": "[herd] seam 'moe_card' @ 0x2000 module=grouped-moe\n[herd-batch-copy] active=2 accepted=6\n",
            },
            {
                "model": "inkling",
                "name": "inkling_hip_grouped_trim",
                "modules": "grouped-moe,resident-trim,stable-checkpoint",
                "rc": 0,
                "expected_tokens": 32,
                "tokens": coh_32,
                "expect_bit_exact": True,
                "baseline_tokens": list(coh_32),
                "require_traces": ["[herd] seam "],
                "stdout": "DONE 32\n",
                "stderr": "[herd] seam 'moe_card' @ 0x3000 module=grouped-moe\n",
            },
        ],
    }


def _mutate_bundle(mutator) -> dict[str, Any]:
    b = _make_valid_bundle()
    mutator(b)
    return b


def run_self_test() -> int:
    # Parameterized table mapping constrained requirement subsets to expected outcome codes.
    cases: list[tuple[str, dict[str, Any], str | None]] = [
        ("valid_full_bundle", _make_valid_bundle(), None),
        ("dirty_upstream", _mutate_bundle(lambda b: b.__setitem__("upstream_dirty", " M engine/foo.cpp")), "upstream_dirty"),
        ("missing_upstream_dirty_field", _mutate_bundle(lambda b: b.pop("upstream_dirty")), "missing_field"),
        ("wrong_upstream_head", _mutate_bundle(lambda b: b.__setitem__("upstream_head", "0000000000000")), "upstream_head_mismatch"),
        ("fake_ctest_not_run_in_output", _mutate_bundle(lambda b: b["ctest"]["cpu"].__setitem__(
            "output", "4/101 Test #124: herd.yarn_rope_config ...***Not Run 0.00 sec\nUnable to find executable:\n17% tests passed, 84 tests failed out of 101\n"
        )), "ctest_not_run"),
        ("ctest_nonzero_not_run_counter", _mutate_bundle(lambda b: b["ctest"]["gpu"].update({"not_run": 1, "passed": 17})), "ctest_not_run"),
        ("verify_modules_20_of_21", _mutate_bundle(lambda b: b["verify_modules"].update({
            "rc": 1, "passed": 20,
            "output": "\n".join(f"[PASS] check_{i:02d}" for i in range(1, 21)) + "\n[FAIL] check_21\n20/21 checks passed\n",
        })), "verify_modules_failed"),
        ("verify_modules_fake_rc0_count", _mutate_bundle(lambda b: b["verify_modules"].__setitem__(
            "output", "\n".join(f"[PASS] check_{i:02d}" for i in range(1, 21)) + "\n21/21 checks passed\n"
        )), "verify_modules_failed"),
        ("delivery_smoke_missing_pass", _mutate_bundle(lambda b: b["delivery_smoke"].__setitem__("output", "6/6 ok\n")), "delivery_smoke_failed"),
        ("missing_inkling_model", _mutate_bundle(lambda b: b["runs"].pop()), "missing_model"),
        ("only_none_module_for_qwen4", _mutate_bundle(lambda b: b["runs"][1].update({"modules": "none", "stderr": "[herd] no seams in this image"})), "missing_active_module_run"),
        ("no_seams_in_active_run", _mutate_bundle(lambda b: b["runs"][0].__setitem__("stderr", "[herd] no seams in this image; nothing to install")), "missing_seam_trace"),
        ("missing_required_trace", _mutate_bundle(lambda b: b["runs"][1].__setitem__("stderr", "[herd] seam 'moe_card' @ 0x2000 module=grouped-moe")), "missing_required_trace"),
        ("periodic_loop_collapse", _mutate_bundle(lambda b: b["runs"][0].__setitem__("tokens", [10, 20, 30, 40] * 32)), "periodic_collapse"),
        ("zero_token_collapse_short", _mutate_bundle(lambda b: b["runs"][1].update({"tokens": [16] + [0] * 31, "expect_bit_exact": False})), "degenerate_output"),
        ("bit_exact_mismatch", _mutate_bundle(lambda b: b["runs"][1]["tokens"].__setitem__(5, 99999)), "bit_exact_mismatch"),
        ("runtime_hip_error", _mutate_bundle(lambda b: b["runs"][2].__setitem__("stderr", "[herd] seam 'x'\nERR hipErrorOutOfMemory\n")), "runtime_error_marker"),
        ("gross_kl_error", _mutate_bundle(lambda b: b["runs"][0].__setitem__("kl", {"mean_kl": 0.12, "max_kl": 0.85, "top1_match": 0.80})), "gross_kl_error"),
    ]

    for name, bundle, expected_code in cases:
        fails = verify_bundle(bundle)
        codes = [c for c, _ in fails]
        if expected_code is None:
            assert not fails, f"{name}: unexpected failures {fails}"
        else:
            assert expected_code in codes, f"{name}: expected {expected_code}, got {fails}"

    # Verify directory bundle auto-detection and missing path exit code 2
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "bundle.json").write_text(json.dumps(_make_valid_bundle()), encoding="utf-8")
        loaded, base = load_bundle_path(d)
        assert not verify_bundle(loaded, base)
        try:
            load_bundle_path(d / "missing.json")
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError:
            pass

    print(f"REMOTE_HIP_MATRIX_SELF_TEST_PASS cases={len(cases) + 2}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run offline adversarial self-tests")
    parser.add_argument("--bundle", type=Path, help="Path to remote HIP bundle JSON or directory")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.bundle:
        parser.error("either --self-test or --bundle is required")
    try:
        bundle, base = load_bundle_path(args.bundle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR loading bundle: {exc}", file=sys.stderr)
        return 2

    failures = verify_bundle(bundle, base)
    if failures:
        for code, detail in failures:
            print(f"FAIL [{code}] {detail}", file=sys.stderr)
        print(f"REMOTE_HIP_VERIFY_FAIL failures={len(failures)}", file=sys.stderr)
        return 1
    print(f"REMOTE_HIP_VERIFY_PASS host={bundle.get('host')} models={len(REQUIRED_MODELS)} runs={len(bundle['runs'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
