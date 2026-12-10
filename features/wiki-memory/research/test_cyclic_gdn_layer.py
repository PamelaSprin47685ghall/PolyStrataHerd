import unittest

import numpy as np

from cyclic_gdn_layer import circular_conv_silu, initialize, origin, project, sigmoid


class TestCyclicGDNLayer(unittest.TestCase):
    def cases(self):
        r=np.random.default_rng(42)
        return (r.normal(size=(11,12)),r.normal(size=(12,4)),
                r.normal(size=(11,2)),r.normal(size=(11,2)),r.normal(size=2),
                -np.exp(r.normal(size=2)))

    def test_chunked_convolution_is_bitwise_equal_to_whole_cycle(self):
        r = np.random.default_rng(42)
        for n in (1, 2, 5, 17):
            x, w = r.normal(size=(n, 12)), r.normal(size=(12, 4))
            expected = sum(np.roll(x, 3-i, axis=0)*w[:, i] for i in range(4))
            expected *= sigmoid(expected)
            for rows in (1, 3, 8, 128):
                with self.subTest(n=n, rows=rows):
                    np.testing.assert_array_equal(
                        circular_conv_silu(x, w, rows=rows).view("u8"), expected.view("u8"))

    def test_move_the_first_page_and_rows_move_together(self):
        x,w,a,b,dt,g=self.cases()
        args=dict(dim=3,key_heads=1,eps=1e-5)
        first=initialize(project(x,w,a,b,dt,g,**args),(3,6,2))
        rot=lambda data: np.roll(data,-3,axis=0)
        second=initialize(project(rot(x),w,rot(a),rot(b),dt,g,**args),(6,2,3))
        np.testing.assert_array_equal(first.state,second.state)
        np.testing.assert_allclose(rot(first.readout),second.readout,atol=2e-14)
        self.assertLess(max(first.residual,second.residual),1e-12)

    def test_shared_start_not_end_state_of_last_page(self):
        x,w,a,b,dt,g=self.cases()
        p=project(x,w,a,b,dt,g,dim=3,key_heads=1,eps=1e-5)
        state=initialize(p,(3,6,2))
        from gdn_groups import page
        q,k,v,d,beta=p
        final=page(k[-2:],v[-2:],d[-2:],beta[-2:])
        self.assertFalse(np.allclose(state.state,final.linear@state.state+final.bias))
        self.assertEqual(state.readout.shape,v.shape)

    def test_bad_partition_and_dimensions(self):
        x,w,a,b,dt,g=self.cases()
        with self.assertRaises(ValueError):
            project(x,w,a,b,dt,g,dim=3,key_heads=1,eps=0)
        p=project(x,w,a,b,dt,g,dim=3,key_heads=1,eps=1e-5)
        with self.assertRaises(ValueError):
            initialize(p,(3,6))

    def test_least_rotation_with_repeated_and_periodic_pages(self):
        import itertools
        for n in range(1,8):
            for keys in itertools.product(range(2),repeat=n):
                i=origin(keys)
                self.assertEqual(keys[i:]+keys[:i],
                                 min(keys[j:]+keys[:j] for j in range(n)))
