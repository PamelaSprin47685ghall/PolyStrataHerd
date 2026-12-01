#!/usr/bin/env python3
import hashlib
import struct
import unittest

import check_first_lease as check
import check_replay as replay

MODEL = "1"*64
FNV = "2"*16
THETA = "0.604296386"
THETA_BITS = int.from_bytes(struct.pack(">f", float(THETA)), byteorder="big")
POLICY = hashlib.sha256(f"{check.NATIVE}64/theta-f32-bits/{THETA_BITS}".encode()).hexdigest()
WITNESS = check.PREFIX + f"model_sha256_external={MODEL} rotary_policy_sha256={POLICY} " + (
    "rank1_tv=0.2 rank1_v_error=0.1 rank1_coordinate_bound=0.5 "
    "rank8_tv=0 rank8_v_error=2.0e-15 rank8_coordinate_bound=2.0e-15")
IN = ("HACHI_CAPTURE_INPUT fixture=exposed-staged prompt_rows=58 forced_rows=32 "
      f"prompt_sha256={replay.PROMPT} forced_sha256={replay.FORCED} experts=9200")
OUT = "HACHI_CAPTURE_DONE pos=90 captures=34 samples=33 bytes=32778240"
ERR = "\n".join([f"strata-poly: cache set 9200 experts fnv {FNV}"] + [
    f"HACHI_CAPTURE pos={pos} rows={rows} layer_mask=3ff anchor=39 "
    f"n_rot=64 theta={THETA} eps=9.99999997e-07 sections=32 event=completed"
    for pos, rows in [(0, 57)] + [(i, 1) for i in range(57, 90)]])


class FirstLease(unittest.TestCase):
    def check(self, w=WITNESS, stderr=ERR, exit_code=0):
        return check.check_stdout("\n".join((IN, w, OUT)), stderr, 9200, exit_code, MODEL)

    def test_original_schedule_and_both_fixed_ranks(self):
        report = self.check()
        self.assertEqual(report["accepted"], [0, 57])
        self.assertEqual(report["support"], list(range(8)))
        self.assertEqual(report["rank_bounds"]["8"]["coordinate_bound"], "2.0e-15")
        self.assertFalse(report["active_bank"])
        self.assertIsNone(report["packed_native_parity"])

    def test_reject_wrong_scope_and_extra_receipt(self):
        for a, b in (("pos=7 ", "pos=8 "), ("6,7 support_", "6,8 support_"),
                     ("native_route=ordinary-causal ", "native_route=whole "),
                     ("frontier=57 ", "frontier=8 "), ("serial=1 ", "serial=2 "),
                     ("rank8_tv", "rank7_tv"), (POLICY, "3"*64), (MODEL, "4"*64)):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                self.check(WITNESS.replace(a, b))
        with self.assertRaises(ValueError):
            self.check(WITNESS+"\n"+WITNESS)

    def test_reject_wrong_phase_or_inconsistent_values(self):
        for a, b in (("rank1_tv=0.2", "rank1_tv=1.1"), ("rank1_tv=0.2", "rank1_tv=nan"),
                     ("rank8_coordinate_bound=2.0e-15", "rank8_coordinate_bound=3.0e-15"),
                     ("rank1_coordinate_bound=0.5", "rank1_coordinate_bound=0.05")):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                self.check(WITNESS.replace(a, b))
        with self.assertRaises(ValueError):
            self.check(stderr=ERR.replace("pos=0 rows=57", "pos=0 rows=8"))
        with self.assertRaises(ValueError):
            self.check(exit_code=1)


if __name__ == "__main__":
    unittest.main()
