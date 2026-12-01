import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import replay_receipt as check


class ReplayReceiptTest(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        base=Path(d.name)
        self.a=argparse.Namespace(**{n:base/n for n in (
            "exe","plan","prompt","forced","stderr","stdout","state","logits","exit_file")},
            expected_logits_sha256=None,expected_state_sha256=None)
        a=self.a
        a.exe.write_bytes(b"synthetic-test-exe")
        a.exe.chmod(0o500)
        a.prompt.write_bytes(b"2,3\n")
        a.forced.write_bytes((",".join(str(i) for i in range(32))+"\n").encode())
        self.plan={
            "schema":check.SCHEMA,"layer":0,"experts":9500,"expert_fnv":"ae5cad4c13c114c5",
            "prompt_count":2,"dim":128,"key_heads":16,"value_heads":32,"vocab":248320,
            "exe_sha256":check.sha(a.exe.read_bytes()),"model_sha256":"a"*64,
            "prompt_sha256":check.sha(a.prompt.read_bytes()),"forced_sha256":check.sha(a.forced.read_bytes()),
        }
        raw=(json.dumps(self.plan)+"\n").encode()
        a.plan.write_bytes(raw)
        a.plan_sha256=check.sha(raw)
        ids=lambda xs:check.sha(struct.pack("<"+"I"*len(xs),*xs))
        self.input=("LEAP_PAIR_INPUT layer=0 prompt=2 forced=32 experts=9500 "
                    f"prompt_ids_le32_sha256={ids([2,3])} forced_ids_le32_sha256={ids(list(range(32)))}\n")
        self.past=24576
        self.matrix=524288
        self.image=self.past+self.matrix
        self.state_bytes=2*self.image*4
        self.logit_bytes=33*248320*4
        self.done=("LEAP_PAIR_DONE pos=34 captures=34 samples=33 "
                   f"logits_bytes={self.logit_bytes} state_images=2 past_floats={self.past} "
                   f"matrix_floats={self.matrix} state_bytes={self.state_bytes}\n")
        a.stdout.write_text(self.input+self.done)
        a.stderr.write_text("strata-poly: cache set 9500 experts fnv ae5cad4c13c114c5\n")
        a.exit_file.write_bytes(b"0\n")
        with a.state.open("wb") as f:
            f.truncate(self.state_bytes)
            f.seek(self.image*4)
            f.write(struct.pack("<f",3.25))
            f.seek((self.image+self.past)*4)
            f.write(struct.pack("<f",9.75))
        with a.logits.open("wb") as f:
            f.truncate(self.logit_bytes)

    def test_exact_planes_and_interpretation(self):
        result=check.verify(self.a)
        self.assertFalse(result["formal_pass"])
        self.assertEqual(result["native_logits_rows"],33)
        self.assertEqual(result["state"]["initial_past"]["nonzero"],0)
        self.assertEqual(result["state"]["initial_matrix"]["nonzero"],0)
        self.assertEqual(result["state"]["final_past"]["nonzero"],1)
        self.assertEqual(result["state"]["final_matrix"]["nonzero"],1)
        with self.a.state.open("rb") as f:
            self.assertEqual(result["state_sha256"],hashlib.file_digest(f,"sha256").hexdigest())

    def test_cross_layer_truncated_and_wrong_spans_before_read(self):
        for stdout in (
            self.input.replace("layer=0","layer=1")+self.done,
            self.input+self.done.rstrip("\n"), self.done+self.input,
            self.input+self.done.replace("captures=34","captures=33"),
            self.input+self.done.replace("past_floats=24576","past_floats=1"),
        ):
            self.a.stdout.write_text(stdout)
            with self.subTest(stdout=stdout),self.assertRaises(ValueError):
                check.verify(self.a)
        self.a.stdout.write_text(self.input+self.done)
        with self.a.state.open("r+b") as f:
            f.truncate(self.state_bytes-4)
        with self.assertRaisesRegex(ValueError,"regular-file size"):
            check.verify(self.a)

    def test_runtime_error_and_status_do_not_pass(self):
        self.a.exit_file.write_bytes(b"1\n")
        with self.assertRaisesRegex(ValueError,"clean exit"):
            check.verify(self.a)
        self.a.exit_file.write_bytes(b"0\n")
        self.a.stderr.write_text("strata-poly: cache set 9499 experts fnv ae5cad4c13c114c5\n")
        with self.assertRaisesRegex(ValueError,"expert fingerprint"):
            check.verify(self.a)
        self.a.stderr.write_text("Leap GDN pair replay: failed\n")
        with self.assertRaisesRegex(ValueError,"runtime error"):
            check.verify(self.a)

    def test_nonfinite_and_initial_state_remap(self):
        with self.a.state.open("r+b") as f:
            f.seek((self.image+self.past)*4)
            f.write(struct.pack("<f",float("inf")))
        with self.assertRaisesRegex(ValueError,"nonfinite in final_matrix"):
            check.verify(self.a)
        with self.a.state.open("r+b") as f:
            f.seek(4)
            f.write(struct.pack("<f",1.0))
        with self.assertRaisesRegex(ValueError,"cold initial_past"):
            check.verify(self.a)

    def test_finite_substituted_payload_rejected_by_prior_pin(self):
        expected=check.verify(self.a)["state_sha256"]
        self.a.expected_state_sha256=expected
        with self.a.state.open("r+b") as f:
            f.seek(self.image*4)
            f.write(struct.pack("<f",7.0))
        with self.assertRaisesRegex(ValueError,"pinned evidence"):
            check.verify(self.a)


if __name__=="__main__":
    unittest.main()
