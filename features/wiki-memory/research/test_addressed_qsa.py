import unittest
import numpy as np

from packed_qsa_rows import Q8Geometry
from addressed_qsa import AddressedLayer, PhysicalLayer
from wiki_memory.row_map import Layout, Span


class TestAddressedLayer(unittest.TestCase):
    def model(self):
        def physical(rows,offset):
            k=np.full((rows,32),1,dtype="i1")
            v=np.repeat(np.arange(offset,offset+rows,dtype="i1")[:,None],32,axis=1)
            s=np.ones((rows,1),dtype="<f2")
            raw=np.zeros((rows,4))
            raw[:,3]=np.arange(offset,offset+rows)
            return PhysicalLayer(k,s,v,s,raw)
        a,b="a"*64,"b"*64
        layout=Layout((Span(a,0,9,0),)).splice(3,5,(Span(b,1,1,22),))
        return AddressedLayer(layout,{a:physical(9,0),b:physical(3,10)},
                              Q8Geometry(1,1,32,1,4,4,4,.1))

    def test_sparse_gather_preserves_physical_addresses_for_shifted_suffix(self):
        model=self.model()
        pos,(k,v,loc)=model.shortlist(np.zeros((1,4)),np.ones(4),
                                     visible=7,eps=1e-5,top_blocks=1,chunk_blocks=1)
        self.assertEqual(pos,tuple(range(7)))
        self.assertEqual(loc[3],("b"*64,1))
        self.assertEqual(loc[4],("a"*64,5))
        np.testing.assert_array_equal(v[:,0,0],[0,1,2,11,5,6,7])
        self.assertFalse(np.array_equal(k[3],k[0]))

    def test_scan_chunks_do_not_load_unselected_kv(self):
        model=self.model()
        pos,(_,_,physical)=model.shortlist(np.zeros((1,4)),np.ones(4),
                                        visible=8,eps=1e-5,top_blocks=1,chunk_blocks=1)
        self.assertEqual(pos,(0,1,2,3))
        self.assertEqual(physical[-1],("b"*64,1))
