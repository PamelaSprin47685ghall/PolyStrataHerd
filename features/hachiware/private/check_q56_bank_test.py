"""One tight synthetic combined receipt and independent negative controls."""
import struct
import unittest

import check_q56_bank as c


class Q56Test(unittest.TestCase):
    def test_three_plane_provenance_and_values(self):
        records = [f"HACHI_CAPTURE pos={p} rows={n} layer_mask=3ff anchor=39 "
                   "n_rot=64 theta=0.604296386 eps=9.99999997e-07 sections=32 event=completed"
                   for p,n in [(0,57)] + [(p,1) for p in range(57,90)]]
        stderr = f"strata-poly: cache set 9200 experts fnv {c.FNV}\n" + "\n".join(records)
        policy = c.digest(f"{c.first.NATIVE}64/theta-f32-bits/".encode()
                          + str(int.from_bytes(struct.pack(">f",0.604296386),"big")).encode())
        original=struct.pack("<256f",1.,*[0.]*255)
        exact=struct.pack("<256d",3.,*[0.]*255)
        fit=struct.pack("<256d",7.,*[0.]*255)
        marker = (f"{c.PREFIX}model_sha256_external={c.MODEL} vector_sha256={c.digest(original)} "
                  f"rotary_policy_sha256={policy} retained=49:57 rank_k=1 rank_v=1 "
                  + " ".join(f"{k}={v}" for k,v in zip(c.METRICS,(2,2,4,4),strict=True))
                  + f" vector_f32le_hex={original.hex()}"
                  + f" exact_retained_sha256={c.digest(exact)} exact_retained_f64le_hex={exact.hex()}"
                  + f" factorized_retained_sha256={c.digest(fit)} factorized_retained_f64le_hex={fit.hex()}")
        stdout=("\n".join([f"HACHI_CAPTURE_INPUT fixture=exposed-staged prompt_rows=58 forced_rows=32 "
                           f"prompt_sha256={c.replay.PROMPT} forced_sha256={c.replay.FORCED} experts=9200",
                           marker,"HACHI_CAPTURE_DONE pos=90 captures=34 samples=33 bytes=32778240"]))
        got=c.check_stdout(stdout,stderr,c.MODEL,records)
        self.assertFalse(got["formal_pass"])
        self.assertEqual(got["independently_recomputed"][c.METRICS[2]],"4")
        with self.assertRaisesRegex(ValueError,"max/L2"):
            c.check_stdout(stdout.replace(c.METRICS[2]+"=4",c.METRICS[2]+"=3"),stderr,c.MODEL,records)
        with self.assertRaisesRegex(ValueError,"scope"):
            c.check_stdout(stdout.replace("retained=49:57","retained=48:56"),stderr,c.MODEL,records)
        with self.assertRaisesRegex(ValueError,"digest"):
            c.check_stdout(stdout.replace(fit.hex(),exact.hex()),stderr,c.MODEL,records)
        with self.assertRaisesRegex(ValueError,"expert fingerprint"):
            c.check_stdout(stdout,stderr.replace(c.FNV,"0"*16),c.MODEL,records)
        with self.assertRaisesRegex(ValueError,"receipts differ"):
            c.check_stdout(stdout,stderr.replace("sections=32","sections=31"),c.MODEL,records)
        inf_fit=struct.pack("<256d",float("inf"),*[0.]*255)
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            c.check_stdout(stdout.replace(c.digest(fit),c.digest(inf_fit)).replace(fit.hex(),inf_fit.hex()),
                           stderr,c.MODEL,records)


if __name__=="__main__":
    unittest.main()
