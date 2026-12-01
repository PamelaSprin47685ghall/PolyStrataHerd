import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import p1_frozen_pair as frozen
import p1_panel_manifest as panel
from p1_panel_manifest_test import synthetic_manifest


class FrozenPair(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        base = Path(self.work.name)
        self.path, self.exe, self.model = (base / n for n in ("manifest", "exe", "model"))
        # Would leave a marker if ever launched: this is an offline planner.
        self.marker = base / "launched"
        self.exe.write_text(f"#!/bin/sh\ntouch '{self.marker}'\n")
        self.exe.chmod(0o700)
        self.model.write_bytes(b"synthetic test model")
        self.m = synthetic_manifest()
        self.m["identities"]["executable_sha256"] = hashlib.sha256(self.exe.read_bytes()).hexdigest()
        self.m["identities"]["model_sha256"] = hashlib.sha256(self.model.read_bytes()).hexdigest()
        self.m["arms"]["candidate"]["profile"] = frozen.PROFILE
        self.m["arms"]["common"]["gpu_experts"] = 9200

    def freeze(self):
        canonical = panel.canonical_bytes(self.m)
        self.path.write_bytes(canonical)
        return hashlib.sha256(canonical).hexdigest()

    def cli(self, expected, *, episode="case-8", options=()):
        return subprocess.run([sys.executable, frozen.__file__, "--manifest", str(self.path),
                               "--expected-sha256", expected, "--episode", episode,
                               "--exe", str(self.exe), "--model", str(self.model), *options],
                              capture_output=True, text=True, check=False, timeout=12)

    def test_preflight_entries_come_only_from_manifest(self):
        expected = self.freeze()
        proc = self.cli(expected)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        ep = self.m["episodes"][8]
        self.assertEqual(p["status"], "preflight-only")
        self.assertEqual(p["manifest_sha256"], expected)
        self.assertEqual(p["episode_sha256"], panel.digest(ep))
        self.assertEqual(p["selected_rows"], ep["selected_rows"])
        self.assertEqual(p["teacher_forcing"], {k: ep[k] for k in ("prompt_ids", "forced_ids")})
        self.assertEqual(p["expected_rows"], 33)
        self.assertEqual(p["arms"]["control"]["engine_env"], {"HERD_MODULES": "kv-p1-trace", "STRATA_GPU_EXPERTS": "9200"})
        self.assertEqual(p["arms"]["candidate"]["engine_env"]["HERD_KV_P1_NATIVE_FINE"], "1")
        digest = p.pop("plan_sha256")
        self.assertEqual(digest, panel.digest(p))
        self.assertFalse(self.marker.exists())
        self.assertNotEqual(self.cli(expected, options=("--tokens", "2,3")).returncode, 0)

    def test_rejects_forged_external_pin_unknown_episode_and_diagnostic_mode(self):
        expected = self.freeze()
        self.assertIn("separately frozen", self.cli("0" * 64).stderr)
        self.assertIn("episode ID not in", self.cli(expected, episode="missing").stderr)
        self.m["arms"]["candidate"]["profile"] = "native-replay"
        self.assertIn("reviewed candidate", self.cli(self.freeze()).stderr)
        self.assertFalse(self.marker.exists())

    def test_mismatched_model_binary_and_symlink_rejected(self):
        expected = self.freeze()
        self.model.write_bytes(b"wrong artifact")
        self.assertIn("model SHA-256", self.cli(expected).stderr)
        self.exe.write_text("#!/bin/sh\nexit 9\n")
        self.assertIn("executable SHA-256", self.cli(expected).stderr)
        dst = self.exe.with_suffix(".target")
        self.exe.rename(dst)
        self.exe.symlink_to(dst)
        self.assertNotEqual(self.cli(expected).returncode, 0)

    def test_preflight_rejects_even_correct_hash_for_noncanonical_data(self):
        self.path.write_bytes(json.dumps(self.m, indent=2).encode() + b"\n")
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertIn("not exact canonical", self.cli(expected).stderr)


if __name__ == "__main__":
    unittest.main()
