#!/usr/bin/env python3
from pathlib import Path
import tempfile
import unittest

import check_first_lease_test as fixture
import check_first_lease_v2 as check
import stage_first_lease_v2 as stage

HEAD = check.PREFIX + f"model_sha256_external={fixture.MODEL} rotary_policy_sha256={fixture.POLICY}"
WITNESS = HEAD + "".join(
    f" rank{r}_{k}_tv={0 if k=='v' else '0.125'} rank{r}_{k}_max=0.25"
    f" rank{r}_{k}_l2=0.5 rank{r}_{k}_channel=7" for r, k in check.ORDER)


class V2(unittest.TestCase):
    def check(self, record=WITNESS, stderr=fixture.ERR, exit_code=0):
        return check.check_stdout("\n".join((fixture.IN,record,fixture.OUT)),
                                  stderr,9200,exit_code,fixture.MODEL)

    def test_versioned_metrics(self):
        result=self.check()
        self.assertEqual(result["schema"],"hachi-first-lease-diagnostic-v2")
        self.assertEqual(result["rank_metrics"]["1"]["v"]["first_max_channel"],7)
        self.assertFalse(result["formal_pass"])
        self.assertFalse(result["active_bank"])

    def test_bad_scope_or_binding(self):
        for a,b in (("pos=7 ","pos=8 "), ("DIAG_V2","DIAG_V1"),
                    ("5,6,7 support","5,6,8 support"), ("lease=1","lease=2"),
                    (fixture.POLICY,"3"*64), (fixture.MODEL,"4"*64)):
            with self.subTest(a=a), self.assertRaises(ValueError):
                self.check(WITNESS.replace(a,b))
        with self.assertRaises(ValueError):
            self.check(WITNESS+"\n"+WITNESS)
        with self.assertRaises(ValueError):
            self.check(exit_code=2)
        with self.assertRaises(ValueError):
            self.check(stderr=fixture.ERR.replace("pos=0 rows=57","pos=0 rows=8"))

    def test_bad_metrics(self):
        for a,b in (("rank1_k_tv=0.125", "rank1_k_tv=0.25"), ("rank1_v_tv=0","rank1_v_tv=0.1"),
                    ("rank8_v_max=0.25","rank8_v_max=nan"), ("rank8_v_l2=0.5","rank8_v_l2=5"),
                    ("rank8_v_l2=0.5","rank8_v_l2=0.125"), ("rank8_v_channel=7","rank8_v_channel=256"),
                    ("rank8_v_channel=7","rank8_v_channel=none")):
            with self.subTest(a=a), self.assertRaises(ValueError):
                self.check(WITNESS.replace(a,b))

    def test_staging_freshness_and_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            path=stage.stage(dest)
            out=path.read_text()
            self.assertIn("diagnose_first_lease_full_head_v2",out)
            self.assertIn("HACHI_FIRST_LEASE_DIAG_V2",out)
            self.assertNotIn('HACHI_FIRST_LEASE_DIAG_V1',out)
            with self.assertRaises(FileExistsError):
                stage.stage(dest)
            for name in stage.PINS:
                (dest/name).write_bytes((stage.SRC/name).read_bytes())
            (dest/"qwen35_capture_observer.cpp").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"pinned V1 source changed"):
                stage.stage(dest,dest)
            self.assertEqual(path.read_text(),out)


if __name__=="__main__":
    unittest.main()
