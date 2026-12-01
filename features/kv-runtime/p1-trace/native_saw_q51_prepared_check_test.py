import math
import struct
import unittest
from unittest.mock import patch

import native_saw_q51_prepared_check as check


def fixture(route="candidate",swap=False):
    head0=(bytes(52*128),struct.pack("<208H",*([0x3c00]*208)),
           bytes([2])*52*256,struct.pack("<416H",*([0x3c00]*416)))
    head1=(head0[0],head0[1],bytes([4])*52*256,head0[3])
    heads=(head1,head0) if swap else (head0,head1)
    original=(2.,)*(8*256)+(4.,)*(8*256)
    return (check.HEADER.pack(check.MAGIC,check.ROUTES[route],39,51,52,16,2,256,34,1,33,34,1)
            +bytes(check.FLOATS.size*2)+b"".join(x for h in heads for x in h)
            +check.FLOATS.pack(*original)+check.FLOATS.pack(*(x/2 for x in original)))


class Evidence(unittest.TestCase):
    def test_physical_group_and_gate(self):
        a=check.check(fixture(),"candidate")
        self.assertTrue(a["matched"])
        self.assertEqual([x["kv_head"] for x in a["heads"]],[0]*8+[1]*8)
        b=check.check(fixture(swap=True),"candidate")
        self.assertFalse(b["matched"])
        self.assertTrue(all(len(x["merge_outside"])==256 and not x["gate_outside"] for x in b["heads"]))

    def test_identity_length_and_gate_nan(self):
        raw=fixture()
        with self.assertRaisesRegex(ValueError,"identity"):
            check.check(raw,"native-forced-reject")
        with self.assertRaisesRegex(ValueError,"shape"):
            check.check(raw[:-1],"candidate")
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            check.check(raw[:-4]+struct.pack("<f",math.nan),"candidate")

    def test_route_and_last_row(self):
        def logs(route):
            return (f"SAW_Q51_PREPARED_PROJECTION_V1 route={route} pos=51 heads=16 accepted=52\n"
                    "SAW_Q51_PREPARED_SIDECAR_V1 bytes=108072\n").encode()
        native=bytes(33)
        variant=native[:-1]+b"\x01"
        with patch.object(check,"LOGIT_ROW",1):
            self.assertFalse(check.control_checks(logs("candidate"),variant,native,"candidate"))
            route="native-forced-reject"
            self.assertTrue(check.control_checks(logs(route),native,native,route))
            with self.assertRaisesRegex(ValueError,"force-reject"):
                check.control_checks(logs(route),variant,native,route)
            with self.assertRaisesRegex(ValueError,"marker"):
                check.control_checks(logs(route)*2,native,native,route)


if __name__=="__main__":
    unittest.main()
