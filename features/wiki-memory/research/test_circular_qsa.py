import unittest
import numpy as np
from circular_qsa import partition,prefill
from qsa_edit import rotate as native_rotate


class TestCircularQSA(unittest.TestCase):
    def test_dense_relative_ring_and_page_rotation(self):
        r=np.random.default_rng(42)
        q,k,v=r.normal(size=(11,4,8)),r.normal(size=(11,2,8)),r.normal(size=(11,2,8))
        cfg=dict(theta=.2,rotary=4,scale=.5,ratio=4)
        a=prefill(q,k,v,page_lengths=(3,5,3),**cfg)
        roll=lambda t:np.roll(t,-3,axis=0)
        b=prefill(roll(q),roll(k),roll(v),page_lengths=(5,3,3),**cfg)
        np.testing.assert_allclose(roll(a),b,atol=2e-15)
        self.assertFalse(np.allclose(a[0],v[0].repeat(2,axis=0)))

    def test_sparse_rotations_keep_stable_topk_ties_even_with_odd_page_lengths(self):
        r=np.random.default_rng(50)
        n=27
        q,k,v=[r.normal(size=(n,2,8)) for _ in range(3)]
        halves=(11,9,7)
        self.assertEqual(len(partition(halves,4).blocks),5)
        iq=np.zeros((n,2,8))
        ik=r.normal(size=(n,8))
        rotate=lambda t:np.roll(t,-11,axis=0)
        args=dict(theta=.3,rotary=4,scale=.5,top_blocks=2,index_norm=np.ones(8))
        a=prefill(q,k,v,page_lengths=halves,index_query=iq,index_key=ik,block_ids=("a","b","c","d","e"),**args)
        b=prefill(rotate(q),rotate(k),rotate(v),page_lengths=(9,7,11),index_query=rotate(iq),
                  index_key=rotate(ik),block_ids=("c","d","e","a","b"),**args)
        np.testing.assert_allclose(rotate(a),b,atol=3e-15)


    def test_grouped_path_matches_expanded_reference(self):
        r=np.random.default_rng(16)
        n,h,heads,d=73,12,3,16
        q,k,v=r.normal(size=(n,h,d)),r.normal(size=(n,heads,d)),r.normal(size=(n,heads,d))
        actual=prefill(q,k,v,page_lengths=(29,44),rotary=8,theta=.4,scale=.35)
        reference=np.empty_like(q)
        gqa=np.arange(h)//(h//heads)
        order=np.arange(n)
        for t in range(n):
            pos=(t-order)%n
            keys=k[pos][:,gqa,:].reshape(n*h,d)
            rotated=native_rotate(keys,np.repeat(-order,h),n_rot=8,theta_scale=.4).reshape(n,h,d)
            logits=np.einsum("rhd,hd->rh",rotated,q[t])*.35
            weights=np.exp(logits-logits.max(axis=0))
            reference[t]=np.einsum("rh,rhd->hd",weights,v[pos][:,gqa,:])/weights.sum(axis=0)[:,None]
        np.testing.assert_array_equal(actual,reference)
