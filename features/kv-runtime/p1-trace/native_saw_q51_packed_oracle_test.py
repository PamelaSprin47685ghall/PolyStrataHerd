import math
import struct
import unittest

import native_saw_q51_packed_oracle as oracle


def fixture(swap=False):
    q = struct.pack("<256f", 4., *([0.] * 255))
    k, v = [], []
    for i in range(52):
        row = 95-i if swap and i in (47, 48) else i
        score, value = {47: (-1, 7), 48: (1, 21)}.get(row, (0, 0))
        nibble = score & 15
        k.append(bytes([17*nibble])*8 + bytes(120))
        v.append(bytes([value])*256)
    return q, (b"".join(k), struct.pack("<H",0x3c00)*(52*4),
               b"".join(v), struct.pack("<H",0x3c00)*(52*8))


class PackedOracle(unittest.TestCase):
    def test_two_frontiers_and_paired_swap(self):
        normal = oracle.evaluate(*fixture())
        swapped = oracle.evaluate(*fixture(True))
        lo, hi = math.exp(-1), math.exp(1)
        for a,b,c,d in zip(normal[48], normal[52], swapped[48], swapped[52]):
            self.assertAlmostEqual(a, 7*lo/(47+lo))
            self.assertAlmostEqual(b, (7*lo+21*hi)/(50+lo+hi))
            self.assertAlmostEqual(c, 21*hi/(47+hi))
            self.assertAlmostEqual(b, d)
            self.assertGreater(abs(c-a), 1.)

    def test_malformed_late_row_and_inputs(self):
        q, planes = fixture()
        kc, ks, vc, vs = planes
        for malformed,error in [
            ((kc[:-1]+b"\x08",ks,vc,vs), "packed K code"),
            ((kc,ks[:-2]+b"\x00\x00",vc,vs), "packed scale"),
            ((kc,ks,vc[:-1]+b"\x80",vs), "packed V code"),
            ((kc,ks,vc,vs[:-2]+b"\x00\x7c"), "packed scale"),
            ((kc,ks,vc,vs[:-1]), "packed geometry"),
        ]:
            with self.assertRaisesRegex(ValueError,error):
                oracle.evaluate(q,malformed)
        with self.assertRaisesRegex(ValueError,"nonfinite query"):
            oracle.evaluate(struct.pack("<f",float("nan"))+q[4:],planes)

    def test_native_f16_boundary(self):
        self.assertEqual(oracle._f16(1.+2.**-11),1.)
        with self.assertRaisesRegex(ValueError,"finite F16"):
            oracle._f16(65520.)

    def test_grouped_longer_prefix_and_future_slot(self):
        rows=130
        kc=bytes(128*128)+(b"\x11"*8+bytes(120))+bytes(128)
        ks=struct.pack("<H",0x3c00)*(4*rows)
        vc=bytes(128*256)+bytes([4])*256+bytes(255)+b"\x80"
        vs=struct.pack("<H",0x3c00)*(8*rows)
        q1=struct.pack("<256f",4.,*([0.]*255))
        q2=bytes(1024)
        a,b=oracle.evaluate_heads((q1,q2), (kc,ks,vc,vs), rows, (128,129))
        self.assertEqual(a[128],(0.,)*256)
        self.assertEqual(b[128],(0.,)*256)
        self.assertAlmostEqual(a[129][0],4*math.e/(128+math.e))
        self.assertAlmostEqual(b[129][255],4/129)
        with self.assertRaisesRegex(ValueError,"invalid packed V code"):
            oracle.evaluate_prefixes(q1,(kc,ks,vc,vs),rows,(130,))
        with self.assertRaisesRegex(ValueError,"scope"):
            oracle.evaluate_prefixes(q1,(kc,ks,vc,vs),rows,(129,128))


if __name__ == "__main__":
    unittest.main()
