import struct
import unittest

import detached_codec_continuation as codec
import native_frozen_gdn_transplant_test as fixture


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.DetachedTransplantTest.setUpClass()
        cls.f = fixture.DetachedTransplantTest
        t = codec.stock
        cls.decoded = struct.pack("<f", 0.5)+cls.f.transplant[t.PAST+4:t.PAIR]
        cls.q = cls.f.transplant[:t.PAST]+cls.decoded+cls.f.transplant[t.PAIR:]

    def compare(self, data, pin=None):
        sha=codec.host.io.sha
        return codec.compare(self.f.h.spec,self.f.h.raw,self.f.retained,
                             self.f.transplant,self.decoded,data,
                             retained_pin=sha(self.f.retained),exact_pin=sha(self.f.transplant),
                             decoded_pin=sha(self.decoded),codec_pin=sha(data) if pin is None else pin)

    def test_import_change_without_terminal_change(self):
        at=2*codec.stock.PAIR+7*4
        new=self.q[:at]+struct.pack("<f", 0.125)+self.q[at+4:]
        r=self.compare(new)
        self.assertEqual(r["first_changed_readout"],[19,7])
        self.assertEqual(r["p19_B_s"]["changed_f32"],1)
        self.assertTrue(r["p57_B_s"]["exact"])
        self.assertEqual(r["post_rms_silu_pre_wo"]["max_abs"],0.125)
        self.assertFalse(r["quality_gate_applied"])

    def test_guards(self):
        for i, reason in ((0,"changed p19 B.past"),(codec.stock.PAST,"decoded plane"),
                          (codec.stock.PAIR,"not the exact causal plane")):
            wrong=self.q[:i]+struct.pack("<f", 7)+self.q[i+4:]
            with self.subTest(i=i), self.assertRaisesRegex(ValueError,reason):
                self.compare(wrong)
        with self.assertRaisesRegex(ValueError,"independently observed digest"):
            self.compare(self.q,pin="0"*64)


if __name__=="__main__":
    unittest.main()
