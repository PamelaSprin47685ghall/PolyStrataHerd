"""Pick up both wire artifacts from the separately compiled synthetic exporter."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "private"))
import stage3_q400_heads_v2 as v2


class Sidecar(unittest.TestCase):
    def setUp(self):
        self.subject = subprocess.check_output([EXE], text=True)
        self.log = subprocess.check_output([EXE, "--observer"], text=True)

    def test_verified_round_trip(self):
        result = v2.check(self.subject, self.log)
        self.assertIsNone(result["heads"][1]["first_max_channel"])
        self.assertEqual(result["heads"][0]["first_max_channel"], 0)
        self.assertEqual(result["heads"][8]["first_max_channel"], 255)
        self.assertEqual(result["aggregate"]["max_abs"], 2)
        self.assertEqual(result["omitted"], [[1,128,256]])

    def test_scope_and_domain(self):
        for old,new in (('"causal_exclusive":401','"causal_exclusive":512'),
                        ('[3,384,401]','[3,384,512]'),
                        ('[[1,128,256]]','[[2,256,384]]'),
                        ('same-packed-causal','different-backing'),
                        ('original-dense-shadow-only','sparse-replacement')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                v2.check(self.subject.replace(old,new),self.log)

    def test_nonfinite_types_and_duplicates(self):
        for old,new in (('"mass":0.125','"mass":NaN'),
                        ('"mass":0.125','"mass":0.125,"mass":0.125'),
                        ('"first_max_channel":0','"first_max_channel":false'),
                        ('"h":8','"h":7'),('"mass":0.125','"mass":0.126'),
                        ('"max_abs":0,"rms":0','"max_abs":-0,"rms":0')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                v2.check(self.subject.replace(old,new),self.log)

    def test_individual_and_aggregate_rms(self):
        head0=json.loads(self.subject)["heads"][0]
        # Keep unchanged aggregate/V1 values; altering only a head by this
        # amount is individually feasible yet structurally inconsistent.
        before=f'"h":0,"mass":0.125,"max_abs":0.25,"rms":'
        import re
        for changed in ("0", "0.025"):
            subject=re.sub(re.escape(before)+r"[0-9.]+", before+changed,self.subject)
            assert head0["rms"]!=float(changed) and subject!=self.subject
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                v2.check(subject,self.log)

    def test_cannot_attach_to_wrong_run(self):
        for old,new in (("kept_max_abs=2","kept_max_abs=3"),
                        ("omitted_mass=0.125,","omitted_mass=0.126,"),
                        ("spans=0:0:128,2:256:384,3:384:401,","spans=0:0:128,1:128:256,3:384:401,")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                v2.check(self.subject,self.log.replace(old,new))


if __name__=="__main__":
    # The exporter is a separate C++ executable and the default build preset
    # builds the product only, so its absence is a skip: this file measures the
    # sidecar against a verified V1 log and has nothing to say without it.
    # EXIT 77 is CTest's SKIP_RETURN_CODE for this test.
    EXE=sys.argv.pop(1)
    if not Path(EXE).is_file():
        print(f"herd: q400 heads v2 roundtrip skipped; helper not built: {EXE}", file=sys.stderr)
        raise SystemExit(77)
    unittest.main()
