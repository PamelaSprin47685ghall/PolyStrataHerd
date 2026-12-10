import unittest

from wiki_memory.donor_rows import rows


class DonorRows(unittest.TestCase):
    def test_scoped_byte_evidence_disambiguates_identical_subwords(self):
        target=(1,2,3,4)
        src=(9,1,2,3,8,2,3,4,9)
        b={1:b"!",2:b"AB",3:b"C",4:b"?",8:b"x",9:b"z"}
        spans,repair=rows(target,(1,3),src,(1,len(src)),1,payload=((0,4),b"ABC?"),
                          token_bytes=b.__getitem__)
        self.assertEqual((spans,repair),(((4,2),),()))

    def test_unmatched_clips_are_computed_after_receipt(self):
        target=(1,2,3)
        src=(8,4,5,2,7)
        b={1:"甲乙".encode(),2:b"M",3:b"?!",4:"甲".encode(),5:"乙".encode(),7:b"?",8:b"x"}
        spans,repair=rows(target,(0,3),src,(1,5),1,payload=((0,3),"乙M?".encode()),
                          token_bytes=b.__getitem__)
        self.assertEqual(spans,((4,1),(2,1),(5,1)))
        self.assertEqual(repair,(1,3))
        with self.assertRaisesRegex(ValueError,"seam bound"):
            rows(target,(0,3),src,(1,5),1,payload=((0,3),"乙M?".encode()),
                 token_bytes=b.__getitem__,limit=1)
