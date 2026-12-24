import unittest
import numpy as np
from global_qsa import IndexShard, select


class TestShardedQSA(unittest.TestCase):
    def test_exact_merge_same_as_flat_with_visibility_and_ties(self):
        r=np.random.default_rng(42)
        q=r.normal(size=(4,16)).astype("f4")
        keys=r.normal(size=(2506,16)).astype("f4")
        keys[2246:2290]=keys[2245]
        live=r.random(len(keys))>.15
        visible=2491
        score=np.maximum(keys @ q.T,0).sum(axis=1)
        want=sorted(sorted((i for i in range(visible) if live[i]),
                           key=lambda i:(-score[i],i))[:512])
        shards=[IndexShard(i,keys[i:i+57],live[i:i+57]) for i in range(0,len(keys),57)]
        actual=select(q,reversed(shards),visible_rows=visible*4+3,ratio=4,top_blocks=512,chunk=23)
        self.assertEqual(actual,tuple(j for k in want for j in range(4*k,4*k+4))+
                         tuple(range(visible*4,visible*4+3)))

    def test_never_scores_deleted_or_future_rows(self):
        keys=np.array([[1.,0.],[np.nan,np.nan],[0.,2.],[np.nan,np.nan]],dtype="f4")
        out=select([[1.,1.]],[IndexShard(3,keys,np.array([1,0,1,1],dtype=bool))],
                   visible_rows=25,ratio=4,top_blocks=2)
        self.assertEqual(out,(12,13,14,15,20,21,22,23,24))

    def test_overlap_fails_closed(self):
        same=IndexShard(1,np.eye(2))
        with self.assertRaisesRegex(ValueError,"overlapping"):
            select([[1,1]],[same,same],visible_rows=16,ratio=4,top_blocks=1)
