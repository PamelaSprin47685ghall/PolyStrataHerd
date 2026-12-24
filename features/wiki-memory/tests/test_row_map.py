import random
import unittest

from wiki_memory.row_map import Layout, Span


A="a"*64
B="b"*64


class TestLayout(unittest.TestCase):
    def test_middle_edit_never_readdresses_suffix(self):
        before=Layout((Span(A,10,5,0),Span(B,0,10,5)))
        edit=before.splice(1,4,(Span(B,50,2,70),))
        self.assertEqual(edit.locate(1),(B,50,-69))
        self.assertEqual(edit.locate(4),(B,0,-1))
        self.assertEqual(before.locate(5),(B,0,0))
        self.assertIs(edit.spans[-1], before.spans[-1])
        self.assertEqual(Layout.from_manifest(edit.manifest(), {A:15,B:52}), edit)

    def test_random_splices_match_row_by_row_address_oracle(self):
        rng=random.Random(44)
        l=Layout()
        ref=[]
        for k in range(120):
            a=rng.randrange(len(ref)+1)
            b=rng.randrange(a,len(ref)+1)
            donor_len=rng.randrange(6)
            donor=[(A,k*10+i,1000+i) for i in range(donor_len)]
            previous=l
            previous_manifest=l.manifest()
            l=l.splice(a,b,(Span(A,k*10,donor_len,1000),) if donor else ())
            ref[a:b]=donor
            self.assertEqual(len(l),len(ref))
            self.assertEqual(l.spans,Layout.from_manifest(l.manifest(),{A:1200}).spans)
            self.assertEqual(previous.manifest(),previous_manifest)
            self.assertEqual([l.locate(j) for j in range(len(ref))],
                             [(f,p,j-r) for j,(f,p,r) in enumerate(ref)])
        with self.assertRaises(IndexError):
            l.locate(len(l))

    def test_partial_missing_artifact_is_not_recoverable(self):
        with self.assertRaisesRegex(ValueError,"absent physical rows"):
            Layout.from_manifest([[A,0,5,0]],{A:4})
        with self.assertRaises(ValueError):
            Layout.from_manifest([[A,True,1,0]],{A:4})


if __name__=="__main__":
    unittest.main()
