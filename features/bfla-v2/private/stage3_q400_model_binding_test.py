"""Tiny synthetic descriptor/watch combination tests; never launches a child."""
from itertools import product
import json
import os
from pathlib import Path
import tempfile
import unittest

import stage3_q400_model_binding as b


class Combination(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.parent = Path(self.work.name)
        self.path = self.parent / "artifact.gguf"
        self.payload = b"not a real GGUF"
        self.path.write_bytes(self.payload)
        self.path.chmod(0o600)
        self.approved = b.sha(self.payload)

    def receipt(self, *, model=None, shards=1, mutate_descriptor=False):
        d = b.descriptor(self.path.stat())
        if mutate_descriptor:
            d["st_size"] += 1
        record = json.dumps({
            "schema": b.SCHEMA, "model_sha256": model or self.approved,
            "split_count": shards, "descriptor": d,
        }).encode("ascii")
        return dict(prior_record=record, prior_pin=b.sha(record), approved_model_pin=self.approved)

    def test_policy_and_descriptor_combinations(self):
        for receipt_ok, model_ok, split_ok, descriptor_ok in product((True, False), repeat=4):
            with self.subTest(case=(receipt_ok, model_ok, split_ok, descriptor_ok)):
                evidence = self.receipt(model=None if model_ok else "a" * 64,
                                        shards=1 if split_ok else 2,
                                        mutate_descriptor=not descriptor_ok)
                if not receipt_ok:
                    evidence["prior_pin"] = "b" * 64
                if all((receipt_ok, model_ok, split_ok, descriptor_ok)):
                    with b.borrow(self.path, **evidence) as (name, parent, identity):
                        # Tiny synthetic consumer; the helper itself never hashes the model.
                        self.assertEqual(Path(name).read_bytes(), self.payload)
                        self.assertEqual(os.fstat(parent).st_ino, self.parent.stat().st_ino)
                        self.assertEqual(identity, b.descriptor_sha(b.descriptor(self.path.stat())))
                else:
                    with self.assertRaises(ValueError):
                        with b.borrow(self.path, **evidence):
                            self.fail("wrong evidence reached borrowed descriptor")

    def test_in_scope_write_and_restored_namespace(self):
        for action in ("write", "replace-and-restore"):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "model namespace or write watch changed"):
                with b.borrow(self.path, **self.receipt()):
                    if action == "write":
                        self.path.write_bytes(self.payload + b"!")
                    else:
                        moved = self.parent / "transient"
                        self.path.rename(moved)
                        self.path.write_bytes(b"same pathname, wrong file")
                        self.path.unlink()
                        moved.rename(self.path)

    def test_unrelated_file_activity_and_final_symlink(self):
        with b.borrow(self.path, **self.receipt()):
            (self.parent / "unrelated").write_bytes(b"logs may change")
        evidence = self.receipt()
        renamed = self.parent / "real.gguf"
        self.path.rename(renamed)
        self.path.symlink_to(renamed.name)
        with self.assertRaises(OSError):
            with b.borrow(self.path, **evidence):
                self.fail("symlink reached borrowed descriptor")


if __name__ == "__main__":
    unittest.main()
