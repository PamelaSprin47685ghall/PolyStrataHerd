import runpy
import unittest
from pathlib import Path

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / "private/stage3_q400_support_audit.py"))
layout = mod["exact_layout"]
audit = mod["transcript_layout"]
ready = "BFLA_Q400_READY a=1\n"
done = "BFLA_Q400_DONE a=1\n"
prefix = ("BFLA_Q400_OBS layer=3 begin=384 rows=128 query=400 staged_exclusive=512 "
          "causal_exclusive=401 protected_start=8096 omitted_rows=128 forced_captures=0 spans=")
# Deliberate malformed metric payload: the independent structural check
# must not qualify metrics (the unchanged run checker remains mandatory).
receipt = prefix + "0:0:128,1:128:256,3:384:401, native_rms=NOT_A_NUMBER\n"


class SupportAudit(unittest.TestCase):
    def test_receipt_geometry(self):
        self.assertEqual(audit(ready+receipt+done, observer=True).omitted, ((2, 256, 384),))
        self.assertEqual(audit(ready+receipt.replace("1:128:256", "2:256:384")+done,
                               observer=True).omitted, ((1, 128, 256),))
        self.assertIsNone(audit(ready+done, observer=False))

    def test_hostile_logs_fail_before_metrics(self):
        candidates = [
            ready+done+receipt, receipt+ready+done, ready+receipt+receipt+done,
            ready+" "+receipt+done, ready+"tool:"+receipt+done,
            *(ready+receipt.replace(old, new)+done for old, new in [
                ("401,", "402,"), ("1:128:256,", "0:0:128,"),
                ("0:0:128,1:128:256,", "1:128:256,0:0:128,"),
                ("3:384:401,", "2:256:384,"), ("0:0:128,", "00:0:128,"),
                ("omitted_rows=128", "omitted_rows=0"), ("forced_captures=0", "forced_captures=1"),
                ("layer=3", "layer=3 layer=3"),
            ])
        ]
        for log in candidates:
            with self.subTest(log=log), self.assertRaises(ValueError):
                audit(log, observer=True)
        with self.assertRaises(ValueError):
            audit(ready+receipt+done, observer=False)

    def test_prefix_boundary(self):
        # Compare samples on either side of a block boundary inside one
        # store. A completed later block cannot become an earlier candidate.
        before = layout("0:0:128,1:128:256,2:256:384,", query=383, first=350, rows=80)
        after = layout("0:0:128,1:128:256,3:384:385,", query=384, first=350, rows=80)
        self.assertEqual(before.omitted, ())
        self.assertEqual(after.omitted, ((2, 256, 384),))
        with self.assertRaises(ValueError):
            layout("0:0:128,1:128:256,3:384:385,", query=383, first=350, rows=80)


if __name__ == "__main__":
    unittest.main()
