import unittest

import numpy as np

from packed_qsa_rows import Q8Geometry
from qsa_edit import index_rows
from splice_qsa_rows import Rows, splice


class TestUnalignedSplice(unittest.TestCase):
    def setUp(self):
        self.g = Q8Geometry(1, 1, 32, 1, 4, 4, 4, .1)
        self.norms = np.array([[1., 2., 3., 4.]])

    def slab(self, start, n, seed):
        g = self.g
        rng = np.random.default_rng(seed)
        k = rng.integers(-63, 64, (n, g.kv_width), dtype=np.int8).tobytes()
        ks = np.full((n, g.scale_width), .125, dtype="<f2").tobytes()
        v = rng.integers(-63, 64, (n, g.kv_width), dtype=np.int8).tobytes()
        vs = np.full((n, g.scale_width), .25, dtype="<f2").tobytes()
        raw = rng.normal(size=(g.qsa_layers, n, g.index_dim)).astype("<f4")
        # Poison old pooled entries: the splice must not read them.
        pool = np.full((g.qsa_layers, n, g.index_dim), np.nan, dtype="<f4").tobytes()
        return Rows(start, n, k + ks + v + vs + pool, raw), k, ks, v, vs

    def test_insert_replace_delete_repool_crossing_blocks(self):
        a = self.slab(0, 3, 1)
        b = self.slab(800, 5, 2)
        c = self.slab(7, 3, 3)
        stride = self.g.kv_width + 2 * self.g.scale_width
        for items in ((a, c), (a, b, c), (a, b), (a,)):
            before = items[0][0].count
            n = sum(item[0].count for item in items)
            got = splice([item[0] for item in items], self.g, self.norms, 1e-5)
            self.assertEqual(got.packed[:before*self.g.kv_width], a[1])
            self.assertEqual(got.packed[n*stride: n*stride + n*self.g.kv_width],
                             b"".join(item[3] for item in items))
            self.assertEqual(got.packed[n*stride+n*self.g.kv_width: 2*n*stride],
                             b"".join(item[4] for item in items))
            expected_raw = np.concatenate([item[0].raw_index for item in items], axis=1)
            np.testing.assert_array_equal(got.raw_index, expected_raw)
            pool = np.frombuffer(got.packed[2*n*stride:], "<f4").reshape(1, n, 4)
            for layer in range(1):
                want = index_rows(expected_raw[layer], self.norms[layer], ratio=4,
                                  eps=1e-5, n_rot=4, theta_scale=.1)
                np.testing.assert_allclose(pool[layer, 3::4], want.pooled, rtol=2e-7)
                np.testing.assert_array_equal(got.raw_tail[layer], want.raw_tail)
                self.assertFalse(pool[layer, np.arange(n) % 4 != 3].any())

    def test_rejects_missing_raw_rows(self):
        slab, *_ = self.slab(0, 4, 1)
        with self.assertRaisesRegex(ValueError, "missing QSA"):
            splice([Rows(0, 4, slab.packed, slab.raw_index[:, :3])], self.g, self.norms, 1e-5)


if __name__ == "__main__":
    unittest.main()
