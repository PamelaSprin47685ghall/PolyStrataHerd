from pathlib import Path
import struct
import tempfile
import unittest

import check_detached_codec_native as c
import stage_detached_codec_native as s


class TestCodec(unittest.TestCase):
    def test_separate_source(self):
        with tempfile.TemporaryDirectory() as d:
            dir=Path(d)
            result=s.stage(dir)
            old=s.SOURCE.read_text()
            self.assertEqual(result.read_text().split("\nint main(")[0],old.split("\nint main(")[0])
            with self.assertRaises(FileExistsError):
                s.stage(dir)
            bad=dir/"bad.cpp"
            bad.write_text(old+"\n")
            with self.assertRaisesRegex(ValueError,"pinned"):
                s.stage(dir,bad)

    def test_receipt_exact(self):
        good=(c.MARKER+"f"*64+"\n").encode()
        c.log(good,b"",b"0\n","f"*64)
        for data,err,exit,pin in ((good,b"bad",b"0\n","f"*64),
                                  (good,b"",b"2\n","f"*64),
                                  (good+good,b"",b"0\n","f"*64),
                                  (good,b"",b"0\n","e"*64),
                                  (good[:-1],b"",b"0\n","f"*64)):
            with self.assertRaises(ValueError):
                c.log(data,err,exit,pin)

    def test_structural_readback_and_all_row_diagnostics(self):
        old=bytes(c.SIZE)
        decoded=struct.pack("<f",0.5)+bytes(c.M-4)
        changed=bytearray(old)
        changed[c.P:c.PAIR]=decoded
        i=2*c.PAIR+4*(37*c.h.READOUT_WIDTH+7)
        struct.pack_into("<f",changed,i,2.0)
        r=c.compare(old,bytes(changed),decoded)
        read=r["continuation_post_rms_silu_pre_wo"]
        self.assertEqual((read["first_row"],read["first_channel"],read["max_abs"]),(56,7,2.0))
        self.assertTrue(r["p57_matrix"]["exact"])
        with self.assertRaisesRegex(ValueError,"readback"):
            c.compare(old,old,decoded)
        struct.pack_into("<f",changed,c.PAIR,3.0)
        with self.assertRaisesRegex(ValueError,"p57 B.past"):
            c.compare(old,bytes(changed),decoded)


if __name__=="__main__":
    unittest.main()
