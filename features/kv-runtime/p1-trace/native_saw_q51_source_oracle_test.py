import struct
import unittest

import native_saw_q51_source_oracle as o


class SourceOracle(unittest.TestCase):
    def test_pre_half_value_scale_controls_codes(self):
        values=(o.f32(127.05), o.f32(.5001)) + (0.,)*254
        codes,scales=o.value_row(values)
        self.assertEqual(codes[:2],bytes((127,0)))
        self.assertEqual(scales[:2],struct.pack("<H",0x3c00))
        k,ks=o.key_row((0.,)*256)
        self.assertEqual(k,bytes(128))
        self.assertEqual(ks,struct.pack("<H",0x3c00)*4)

    def test_known_signed_key_transform_and_group(self):
        # DC input of -4 transforms to coefficient -16 exactly; no
        # nonzero lane beyond the first 16 input values.
        codes,scales=o.key_row((-4.,)*16+(0.,)*240)
        self.assertEqual(codes[0],9) # signed -7 low nibble
        self.assertEqual(codes[1:],bytes(127))
        self.assertEqual(scales,struct.pack("<4H",o.half_bits(16/7),0x3c00,0x3c00,0x3c00))

    def test_absolute_planes_and_nonfinite(self):
        rows=[(-4.,)*16+(0.,)*240 if i==47 else (0.,)*256 for i in range(52)]
        values=[(2.,)*256 if i==48 else (0.,)*256 for i in range(52)]
        source_k=b"".join(struct.pack("<256f",*r) for r in rows)
        source_v=b"".join(struct.pack("<256f",*r) for r in values)
        planes=tuple(map(b"".join,zip(*(o.key_row(k)+o.value_row(v) for k,v in zip(rows,values)))))
        self.assertEqual(o.compare(source_k,source_v,planes),())
        swapped=tuple(p[:47*w]+p[48*w:49*w]+p[47*w:48*w]+p[49*w:]
                      for p,w in zip(planes,o.SLICES))
        mismatch=o.compare(source_k,source_v,swapped)
        self.assertEqual(set(row for row,_ in mismatch),{47,48})
        self.assertEqual(set(i for _,i in mismatch),{0,1,2,3})
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            o.compare(source_k,struct.pack("<f",float("nan"))+source_v[4:],planes)


if __name__ == "__main__":
    unittest.main()
