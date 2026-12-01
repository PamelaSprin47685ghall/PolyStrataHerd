"""Only outer acquisition checks, with tiny artificial file payloads."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

import stage3_q400_same_run as b


class Conformance(unittest.TestCase):
    def write(self, name, data):
        target = self.root / name
        target.write_bytes(data)
        target.chmod(0o600)

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.observer, self.control = "a" * 32, "b" * 32
        self.files = {name: name.encode("ascii") for name in b.ARTIFACTS}
        for name, data in self.files.items():
            self.write(name, data)
        self.policy = {"schema": b.POLICY, "scene": b.SCENE, "fixture": b.IDENTITY,
                       "gpu_pci": "0000:07:00.0", "control": {"mode": "fresh"},
                       **{k: b.sha(k.encode()) for k in b.PIN_FIELDS}}
        self.runner = {"schema": b.RUNNER, "observer_run": self.observer,
                       "observer_wait": {"kind": "exited", "code": 0},
                       "observer_observed": b.expected_observed(self.policy, "observer"),
                       "control": {"mode": "fresh", "run": self.control,
                                   "wait": {"kind": "exited", "code": 0},
                                   "observed": b.expected_observed(self.policy, "control")},
                       "files": {name: {"bytes": len(data), "sha256": b.sha(data),
                                        "origin": self.observer if name.startswith("observer.")
                                        else self.control} for name, data in self.files.items()}}

    def pin_outer(self):
        policy = json.dumps(self.policy).encode("ascii")
        runner = dict(self.runner, policy_sha256=b.sha(policy))
        manifest = json.dumps(runner).encode("ascii")
        self.write("policy.json", policy)
        self.write("runner.json", manifest)
        return {"policy_pin": b.sha(policy), "runner_pin": b.sha(manifest)}

    def test_valid_outer_and_scope_limit(self):
        params = self.pin_outer()
        self.assertEqual(b.bind(self.root, **params)["observer.heads.json"],
                         b"observer.heads.json")
        # This artificial envelope does not become a real q400 witness.
        with self.assertRaisesRegex(ValueError, "READY"):
            b.verify(self.root, **params)

    def test_supervisor_pin_and_wrong_origin(self):
        old = self.pin_outer()
        self.runner["files"]["observer.heads.json"]["origin"] = self.control
        new = self.pin_outer()
        with self.assertRaisesRegex(ValueError, "independently supplied supervisor pin"):
            b.bind(self.root, **old)
        with self.assertRaisesRegex(ValueError, "artifact identity"):
            b.bind(self.root, **new)

    def test_attested_binary_disagrees_with_policy(self):
        self.runner["observer_observed"]["image_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "observed observer inputs"):
            b.bind(self.root, **self.pin_outer())

    def test_observer_oracle_pin_must_be_attested(self):
        evidence = self.runner["observer_observed"]
        original = evidence.pop("oracle_checker_sha256")
        with self.assertRaisesRegex(ValueError, "observed observer inputs"):
            b.bind(self.root, **self.pin_outer())
        evidence["oracle_checker_sha256"] = b.sha((original + "wrong").encode())
        with self.assertRaisesRegex(ValueError, "observed observer inputs"):
            b.bind(self.root, **self.pin_outer())

    def test_sidecar_replacement_and_same_inode(self):
        params = self.pin_outer()
        side = self.root / "observer.heads.json"
        side.write_bytes(b"substitute")
        with self.assertRaisesRegex(ValueError, "artifact identity"):
            b.bind(self.root, **params)
        side.unlink()
        os.link(self.root / "observer.log", side)
        with self.assertRaisesRegex(ValueError, "unsafe or oversized"):
            b.bind(self.root, **params)

    def test_reused_control_requires_policy_attestation(self):
        c = self.control
        self.policy["control"] = {
            "mode": "reused", "source_receipt_sha256": c * 2,
            "log_sha256": b.sha(self.files["control.log"]),
            "logits_sha256": b.sha(self.files["control.logits.bin"]),
        }
        self.runner["control"] = {"mode": "reused", "source_receipt_sha256": c * 2}
        for name in ("control.log", "control.logits.bin"):
            self.runner["files"][name]["origin"] = c * 2
        self.assertIn("control.log", b.bind(self.root, **self.pin_outer()))
        self.policy["control"]["log_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "archived control log pin"):
            b.bind(self.root, **self.pin_outer())

    def test_failed_or_fake_child_status_and_symlink(self):
        old = copy.deepcopy(self.runner)
        for bad in (False, 1):
            self.runner["observer_wait"]["code"] = bad
            with self.assertRaisesRegex(ValueError, "not an attested successful"):
                b.bind(self.root, **self.pin_outer())
        self.runner = old
        params = self.pin_outer()
        side = self.root / "observer.heads.json"
        side.unlink()
        side.symlink_to("observer.log")
        with self.assertRaises(OSError):
            b.bind(self.root, **params)


if __name__ == "__main__":
    unittest.main()
