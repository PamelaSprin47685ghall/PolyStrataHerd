import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "private"))
import check_singleton as s
import check_replay as replay

MODEL = "a" * 64
POLICY = hashlib.sha256((s.NATIVE+"4/theta-f32-bits/1056964608").encode()).hexdigest()
FIRST = (f"HACHI_CAPTURE_INPUT fixture=exposed-staged prompt_rows=58 forced_rows=32 "
         f"prompt_sha256={replay.PROMPT} forced_sha256={replay.FORCED} experts=10240")
WITNESS = s.PREFIX+f"model_sha256_external={MODEL} rotary_policy_sha256={POLICY} tv=0 v_error=0.25 coordinate_bound=0.25"
LAST = "HACHI_CAPTURE_DONE pos=90 captures=34 samples=33 bytes=32778240"
STDOUT = "\n".join((FIRST, WITNESS, LAST))
EVENT = " layer_mask=3ff anchor=39 n_rot=4 theta=0.5 eps=1e-06 sections=0 event=completed"
STDERR = "strata-poly: cache set 10240 experts fnv 0123456789abcdef\n" + "\n".join(
    f"HACHI_CAPTURE pos={pos} rows={rows}"+EVENT for (pos, rows) in [(0,57), *((j,1) for j in range(57,90))])


class SingletonCheck(unittest.TestCase):
    def test_valid_nonzero_error_is_diagnostic(self):
        report = s.check_stdout(STDOUT, STDERR, 10240, 0, MODEL)
        self.assertEqual(report["coordinate_bound"], .25)
        self.assertIsNone(report["native_output_match"])

    def test_bad_evidence(self):
        for mutant in [STDOUT.replace("pos=89 layer=", "pos=88 layer="),
                       STDOUT.replace("q_head=9", "q_head=8"),
                       STDOUT.replace("support=89", "support=88,89"),
                       STDOUT.replace("serial=34", "serial=33"),
                       STDOUT.replace("tv=0", "tv=1"),
                       STDOUT.replace("0.25 coordinate", "nan coordinate"),
                       STDOUT.replace(POLICY, "b"*64),
                       STDOUT.replace(MODEL, "b"*64),
                       STDOUT+"\n"+WITNESS]:
            with self.subTest(mutant=mutant):
                with self.assertRaises(ValueError):
                    s.check_stdout(mutant, STDERR, 10240, 0, MODEL)
        for stderr, code in [(STDERR.replace("event=completed","event=failed"),0), (STDERR,1)]:
            with self.assertRaises(ValueError):
                s.check_stdout(STDOUT, stderr, 10240, code, MODEL)


if __name__ == "__main__":
    unittest.main()
