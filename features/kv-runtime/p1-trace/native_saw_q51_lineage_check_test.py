import struct
import unittest

import native_saw_q51_lineage_check as c


class Combined(unittest.TestCase):
    def test_three_questions_single_snapshot(self):
        q = bytes(1024)
        k = bytes(53248)
        source_v = (4.,)*256
        v = struct.pack("<256f", *source_v)*52
        coded,scales = c.source.value_row(source_v)
        host = c.packed.evaluate(q, (bytes(6656),
            struct.pack("<H",0x3c00)*208,coded*52,scales*52))
        planes = (bytes(6656),struct.pack("<H",0x3c00)*208,coded*52,scales*52)
        detached = b"".join(struct.pack("<256f",*host[n]) for n in (48,52))
        raw = q+k+v+b"".join(planes)+detached
        self.assertTrue(c.check(raw)["matched"])
        # A source data mutation can invalidate lineage while preserving
        # the packed-vs-device comparison; the reverse is independent.
        different = raw[:107516]+struct.pack("<f",0.)+raw[107520:]
        r=c.check(different)
        self.assertEqual(r["source_plane_mismatches"],((51,2),))
        self.assertFalse(any(x["outside"] for x in r["outputs"].values()))
        different = raw[:-4]+struct.pack("<f",99.)
        r=c.check(different)
        self.assertFalse(r["source_plane_mismatches"])
        self.assertEqual(r["outputs"][52]["outside"],[255])
        with self.assertRaisesRegex(ValueError,"framing"):
            c.check(raw+b"x")


if __name__ == "__main__":
    unittest.main()
