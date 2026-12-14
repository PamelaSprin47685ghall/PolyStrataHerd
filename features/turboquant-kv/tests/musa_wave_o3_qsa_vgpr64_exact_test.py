#!/usr/bin/env python3
"""Audit the compiled O3 hot-tail kernels, not the presence of unroll hints.

The N12C host CTA witness owns the arithmetic, boundary and traffic checks.
Set HERD_WAVE_N12C_ELF_JSON to supply the matching mp_21 resource measurements.
"""

import hashlib
import json
import os
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"


def check_hot_kernels(report, digest):
    if report["source_sha256"].get(SRC.relative_to(ROOT).as_posix()) != digest:
        raise ValueError("stale attention source")
    # Exclude opt-in QR SMEM and fused-counter variants. Both hot-tail scans
    # must fit with cold DP4A off and on, not just the cheapest instantiation.
    kernels = report["attn"]["kernels"]
    for quant in ("false", "true"):
        for variant in (rf"window2_hot<{quant}>", rf"window_hot<.*QsaFuseMode\)0,false,{quant}>"):
            pattern = re.compile(rf"\bov_saw_skinny_{variant}\(")
            rows = [k for k in kernels if pattern.search(re.sub(r"\s+", "", k["name"]))]
            if len(rows) != 1:
                raise ValueError(f"missing or ambiguous {variant}")
            k = rows[0]
            if not (k["priv"] == k["atom"] == 0 and 0 < k["smem"] <= 3072):
                raise ValueError(f"invalid memory or atomics: {k}")
            if not 0 < k["vgpr"] <= 64:
                raise ValueError(f"VGPR target unmet: {k}")


class QsaResourcesTest(unittest.TestCase):
    def test_hot_window_resources_if_supplied(self):
        path = os.getenv("HERD_WAVE_N12C_ELF_JSON")
        if not path:
            self.skipTest("No source-matched mp_21 ELF supplied; VGPR target unverified")
        report = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        check_hot_kernels(report, hashlib.sha256(SRC.read_bytes()).hexdigest())

    def test_detects_spills_missing_variants_and_high_register_counts(self):
        rows = [dict(name=f"ov_saw_skinny_{name}()", vgpr=64, priv=0, atom=0, smem=3072)
                for dp in ("false", "true")
                for name in (f"window_hot<(QsaFuseMode)0, false, {dp}>", f"window2_hot<{dp}>")]
        key = SRC.relative_to(ROOT).as_posix()
        report = {"source_sha256": {key: "matched"}, "attn": {"kernels": rows}}
        check_hot_kernels(report, "matched")
        with self.assertRaisesRegex(ValueError, "stale"):
            check_hot_kernels(report, "other")
        for field, value, reason in (("vgpr", 101, "VGPR"), ("priv", 16, "memory"),
                                     ("smem", 3073, "memory"), ("atom", 1, "atomics"),
                                     ("name", rows[0]["name"], "ambiguous")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                check_hot_kernels(dict(report, attn={"kernels": rows[:-1] + [dict(rows[-1], **{field:value})]}), "matched")
        with self.assertRaisesRegex(ValueError, "missing"):
            check_hot_kernels(dict(report, attn={"kernels": rows[1:]}), "matched")


if __name__ == "__main__":
    unittest.main()
