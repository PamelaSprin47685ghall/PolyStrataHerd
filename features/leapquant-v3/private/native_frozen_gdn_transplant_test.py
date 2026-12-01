import struct
import unittest

import fixed_input_host_driver_test as host_test
import native_frozen_gdn_transplant as t


class DetachedTransplantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host_test.HostReplayTest.setUpClass()
        cls.h = host_test.HostReplayTest()
        p19 = t.host.past_plane(cls.h.raw["proj"], 19) + struct.pack("<f", 1) + bytes(t.MATRIX-4)
        p57 = t.host.past_plane(cls.h.raw["proj"], 57) + bytes(t.MATRIX)
        split_end = p57 + bytes(38 * t.ROW)
        cls.retained = p57 + bytes(57 * t.ROW) + p19 + bytes(19 * t.ROW) + split_end
        cls.transplant = p19 + split_end

    def audit(self, data, pin=None):
        return t.audit(self.h.spec, self.h.raw, self.retained, data,
                       retained_pin=t.host.io.sha(self.retained),
                       transplant_pin=t.host.io.sha(data) if pin is None else pin)

    def test_exact_and_wrong_start_planes(self):
        self.assertTrue(self.audit(self.transplant)["exact"])
        for at, name in ((0, "B.past"), (t.PAST, "B.s")):
            wrong = self.transplant[:at] + struct.pack("<f", 2) + self.transplant[at+4:]
            with self.subTest(plane=name):
                with self.assertRaisesRegex(ValueError, f"{name} imported-start"):
                    self.audit(wrong)

    def test_same_terminal_bytes_are_not_a_readout_witness(self):
        at = 2 * t.PAIR + 7 * 4
        divergent = self.transplant[:at] + struct.pack("<f", 0.5) + self.transplant[at+4:]
        observed = self.audit(divergent)
        self.assertFalse(observed["exact"])
        self.assertTrue(observed["observed"]["B.past"]["exact"])
        self.assertTrue(observed["observed"]["B.s"]["exact"])
        self.assertEqual((observed["first_readout_row"], observed["first_readout_channel"]), (19, 7))
        with self.assertRaisesRegex(ValueError, "independently pinned output"):
            self.audit(divergent, pin=t.host.io.sha(self.transplant))


if __name__ == "__main__":
    unittest.main()
