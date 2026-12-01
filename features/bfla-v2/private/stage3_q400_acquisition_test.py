"""Combined pure CPU transaction experiment, with explicitly synthetic fields."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stage3_q400_acquisition as a
import stage3_q400_model_binding as model_binding
import stage3_q400_process_binding as process_binding
import stage3_q400_same_run as outer


class Combined(unittest.TestCase):
    def write(self, path, data, mode=0o600):
        path.write_bytes(data)
        path.chmod(mode)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        home = Path(work.name)
        self.bundle, self.stage = home / "bundle", home / "stage"
        self.bundle.mkdir(mode=0o700)
        self.stage.mkdir(mode=0o700)
        self.model = home / "synthetic.gguf"
        model, control_log, tiny_logits = b"not a GGUF", b"not a q400 log", b"tiny bytes"
        self.tiny_logits = tiny_logits
        self.write(self.model, model)
        self.write(self.bundle / "control.log", control_log)
        self.write(self.bundle / "control.logits.bin", tiny_logits)
        image = process_binding.ELF.pack(b"\x7fELF\x02\x01\x01", 3, 62, 1, 0, 0, 0, 0,
                                         process_binding.ELF.size, 0, 0, 0, 0, 0)
        self.image = self.stage / process_binding.STAGED_NAME["observer"]
        self.write(self.image, image, 0o500)
        desc = model_binding.descriptor(self.model.stat())
        prior = {"schema": model_binding.SCHEMA, "split_count": 1, "descriptor": desc,
                 "model_sha256": outer.sha(model)}
        prior = json.dumps(prior).encode("ascii")
        self.policy = {
            "schema": outer.POLICY, "scene": outer.SCENE, "fixture": outer.IDENTITY,
            "gpu_pci": "0000:07:00.0",
            **{key: outer.sha(key.encode("ascii")) for key in outer.PIN_FIELDS},
            "model_sha256": outer.sha(model), "model_descriptor_sha256": model_binding.descriptor_sha(desc),
            "observer_image_sha256": outer.sha(image),
            "control": {"mode": "reused", "source_receipt_sha256": "a" * 64,
                        "log_sha256": outer.sha(control_log), "logits_sha256": outer.sha(tiny_logits)},
        }
        raw = json.dumps(self.policy).encode("ascii")
        self.write(self.bundle / "policy.json", raw)
        self.args = dict(stage=self.stage, model=self.model, policy_pin=outer.sha(raw),
                         prior_model_record=prior, prior_model_pin=outer.sha(prior), observer_run="b"*32)

    def outputs(self):
        for name, value in (("observer.log", b"synthetic"), ("observer.logits.bin", self.tiny_logits),
                            ("observer.heads.json", b"synthetic")):
            self.write(self.bundle / name, value)

    def retirement(self, t, **kw):
        obs = outer.expected_observed(self.policy, "observer")
        t.retire(**(dict(waited_pid=42, raw_status=0, trusted_observed=obs) | kw))

    def test_combined_bind_preserves_scope_and_wait(self):
        with patch.object(outer, "LOGITS_BYTES", len(self.tiny_logits)):
            with a.acquire(self.bundle, **self.args) as t:
                self.assertEqual(Path(t.inputs.model_path).read_bytes(), b"not a GGUF")
                self.assertTrue(Path(t.inputs.image.path).read_bytes().startswith(b"\x7fELF"))
                t.record_child(42)
                self.outputs()
                self.retirement(t)
                with self.assertRaisesRegex(ValueError, "after both"):
                    t.receipt()
        self.assertFalse((self.bundle / "runner.json").exists())
        raw = t.receipt()
        self.write(self.bundle / "runner.json", raw)
        pins = dict(policy_pin=self.args["policy_pin"], runner_pin=outer.sha(raw))
        self.assertEqual(outer.bind(self.bundle, **pins)["observer.log"], b"synthetic")
        with self.assertRaisesRegex(ValueError, "READY"):
            outer.verify(self.bundle, **pins)

    def test_wrong_wait_never_yields_receipt(self):
        with (patch.object(outer, "LOGITS_BYTES", len(self.tiny_logits)),
              self.assertRaisesRegex(ValueError, "no trusted successful wait")):
            with a.acquire(self.bundle, **self.args) as t:
                t.record_child(42)
                self.outputs()
                with self.assertRaises(ValueError):
                    self.retirement(t, waited_pid=43)
                with self.assertRaisesRegex(ValueError, "already consumed"):
                    self.retirement(t)
        with self.assertRaisesRegex(ValueError, "no accepted acquisition"):
            t.receipt()

    def test_rejects_incomplete_control_before_borrows(self):
        with self.assertRaisesRegex(ValueError, "reused control logits incomplete"):
            with a.acquire(self.bundle, **self.args):
                self.fail("unready control must not open observer scope")

    def test_real_borrow_guard_defers_even_well_shaped_receipt(self):
        with patch.object(outer, "LOGITS_BYTES", len(self.tiny_logits)):
            with self.assertRaisesRegex(ValueError, "namespace or write watch"):
                with a.acquire(self.bundle, **self.args) as t:
                    t.record_child(42)
                    self.outputs()
                    self.retirement(t)
                    other = self.stage / "displaced"
                    self.image.rename(other)
                    other.rename(self.image)
        with self.assertRaisesRegex(ValueError, "no accepted acquisition"):
            t.receipt()


if __name__ == "__main__":
    unittest.main()
