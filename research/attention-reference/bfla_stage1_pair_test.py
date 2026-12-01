#!/usr/bin/env python3
"""Synthetic 8K observer receipt tampering tests; never opens a model."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import bfla_stage1_pair as pair

FNV = "73f0fcdbcfa784f5"
N = 9200
BYTES = 32778240
# Absolute schedule independent of the validator's expected_spans helper.
CALLS = ([(p, 128, False) for p in range(0, 8064, 128)]
         + [(8064, 95, False), (8159, 1, True)]
         + [(p, 1, True) for p in range(8160, 8192)])


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(ids):
    return (",".join(map(str, ids)) + "\n").encode("ascii")


def marker(name, **fields):
    return name + " " + json.dumps(fields)


class Fixture(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.n, self.s = (self.base / mode for mode in ("native", "stage1"))
        for d in (self.n, self.s):
            d.mkdir()
            with (d / "logits.bin").open("xb") as f:
                f.truncate(BYTES)
        self.p, self.f = self.base / "prompt", self.base / "forced"
        p, f = [i % 248320 for i in range(8160)], [i + 8 for i in range(32)]
        self.p.write_bytes(canonical(p))
        self.f.write_bytes(canonical(f))
        self.hp, self.hf = digest(canonical(p)), digest(canonical(f))
        self.lp, self.lf = digest(struct.pack("<8160I", *p)), digest(struct.pack("<32I", *f))
        self.logs()

    def logs(self, legacy=False):
        no = [marker("P1_LONG_INPUT", context=8192, prompt_count=8160, forced_count=32,
                     prompt_sha256=self.hp, forced_sha256=self.hf,
                     prompt_ids_le32_sha256=self.lp, forced_ids_le32_sha256=self.lf),
              marker("P1_LONG_READY", context=8192, max_rows=128, batch=0, kv_grow=False,
                     kv_resident=0, vocab=248320, experts=N, vram_free_mib=3200)]
        so = [f"BFLA_STAGE1_INPUT prompt_rows=8160 forced_rows=32 prompt_sha256={self.hp}"
              f" forced_sha256={self.hf} experts={N}"]
        if not legacy:
            so[0] += f" prompt_ids_le32_sha256={self.lp} forced_ids_le32_sha256={self.lf}"
            so.append(marker("BFLA_STAGE1_READY", context=8192, max_rows=128, batch=0,
                             graphs=False, draft=False, window=1, kv_format="q8_0",
                             kv_grow=False, kv_resident=0, vocab=248320, experts=N))
        se = [f"strata-poly: cache set {N} experts fnv {FNV}"]
        for p, n, logit in CALLS:
            no.append(marker("P1_LONG_EVAL", pos=p, rows=n, logits=logit))
            end = p+n
            if end in (8160, 8192):
                no.append(marker("P1_LONG_PHASE", phase="prefill" if end == 8160 else "decode",
                                 pos=end, vram_free_mib=3000))
            for layer in (3,7,11,15,19,23,27,31,35,39):
                phase = "prompt" if p < 8160 else "forced"
                completed = min(p+n, 8160) // 128
                se.append(f"BFLA_STAGE1 phase={phase} layer={layer} pos={p} rows={n}"
                          f" experts={N} completed_blocks={completed}")
        no.append(marker("P1_LONG_DONE", pos=8192, samples=33, vocab=248320, bytes=BYTES))
        so.append(f"BFLA_STAGE1_DONE pos=8192 samples=33 bytes={BYTES}")
        ne = [f"strata-poly: cache set {N} experts fnv {FNV}"]
        for d, logs in ((self.n, {"stdout": no, "stderr": ne}),
                        (self.s, {"stdout": so, "stderr": se})):
            for name, lines in logs.items():
                (d/name).write_text("\n".join(lines)+"\n", encoding="utf-8")

    def check(self, **kwargs):
        return pair.verify(self.p, self.f, self.hp, self.hf, self.n, self.s,
                           **({"experts": N, "native_exit": 0, "stage1_exit": 0,
                               "expected_fnv": FNV} | kwargs))

    def replace(self, d, name, a, b):
        p = d/name
        raw = p.read_text()
        self.assertIn(a, raw)
        p.write_text(raw.replace(a, b, 1))

    def test_positive_and_cli(self):
        a = [sys.executable, pair.__file__, "--prompt", str(self.p), "--forced", str(self.f),
             "--prompt-sha256", self.hp, "--forced-sha256", self.hf, "--native-dir", str(self.n),
             "--stage1-dir", str(self.s), "--experts", str(N), "--native-exit", "0",
             "--stage1-exit", "0", "--expected-fnv", FNV]
        r = subprocess.run(a, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report["status"], "pair-verified")
        self.assertEqual(report["native"]["eval_calls"], 97)
        self.assertEqual(report["stage1"]["records"], 970)
        self.assertEqual(report["stage1"]["completed_blocks_per_layer"], 63)
        self.assertTrue(report["raw_byte_equal"])
        self.assertFalse(report["formal_pass"])

    def test_legacy_cannot_pass_strict(self):
        self.logs(legacy=True)
        with self.assertRaisesRegex(ValueError, "lack consumed LE32"):
            self.check()
        r = self.check(allow_legacy=True)
        self.assertEqual(r["status"], "legacy-diagnostic")
        self.assertIsNone(r["stage1"]["verified_profile"])
        self.assertTrue(r["raw_byte_equal"])

    def test_tampering_schedule(self):
        for a,b in (("layer=3 pos=0", "layer=7 pos=0"),
                    ("phase=prompt layer=3 pos=8159", "phase=forced layer=3 pos=8159"),
                    ("layer=3 pos=8064 rows=95", "layer=3 pos=8064 rows=96"),
                    ("experts=9200 completed_blocks=63", "experts=9200 completed_blocks=62"),
                    ("phase=forced layer=3 pos=8191 rows=1 experts=9200 completed_blocks=63\n", "")):
            with self.subTest(change=b):
                self.logs()
                self.replace(self.s, "stderr", a, b)
                with self.assertRaises(ValueError):
                    self.check()

    def test_tampering_input_effective_or_fingerprint(self):
        for d, name, a, b in ((self.s,"stdout",self.lp,"0"*64),
                               (self.n,"stdout",self.lf,"0"*64),
                               (self.s,"stdout",'"window": 1','"window": true'),
                               (self.n,"stdout",'"max_rows": 128','"max_rows": 127'),
                               (self.s,"stderr",FNV,"1"*16),
                               (self.n,"stdout",'"pos": 8159','"pos": 8160')):
            with self.subTest(change=b):
                self.logs()
                self.replace(d,name,a,b)
                with self.assertRaises(ValueError):
                    self.check()
        self.logs()
        with self.assertRaisesRegex(ValueError, "exit-zero"):
            self.check(stage1_exit=1)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.p.write_bytes(canonical([1]*8160))
            self.check()

    def test_nan_oversized_and_aliased_blobs(self):
        p = self.s/"logits.bin"
        with p.open("r+b") as f:
            f.write(struct.pack("<f", float("nan")))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.check()
        with p.open("r+b") as f:
            f.truncate(BYTES+1)
        with self.assertRaisesRegex(ValueError, "wrong exact"):
            self.check()
        p.unlink()
        os.link(self.n/"logits.bin", p)
        with self.assertRaisesRegex(ValueError, "alias"):
            self.check()

    def test_signed_zero_not_byte_equal(self):
        with (self.s/"logits.bin").open("r+b") as f:
            f.seek(BYTES-4)
            f.write(struct.pack("<f", -0.0))
        r = self.check()
        self.assertEqual(r["status"], "different-logits")
        self.assertFalse(r["raw_byte_equal"])


if __name__ == "__main__":
    unittest.main()
