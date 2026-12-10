import unittest

import numpy as np

from packed_qsa_rows import Q8Geometry, encode_q8, decode_q8, relocate
from qsa_edit import rotate


class PackedRowsTest(unittest.TestCase):
    def setUp(self):
        self.geom = Q8Geometry(1, 2, 64, 1, 64, 32, 4, .75)
        rng = np.random.default_rng(42)
        self.count = 8
        self.k, self.ks = encode_q8(rng.normal(size=(8, 2, 2, 32)))
        self.v, self.vs = encode_q8(rng.normal(size=(8, 2, 2, 32)))
        self.pool = np.zeros((8, 64), dtype="<f4")
        self.pool[3::4] = rng.normal(size=(2, 64))
        self.planes = [p.tobytes() for p in (self.k, self.ks, self.v, self.vs, self.pool)]
        self.slab = b"".join(self.planes)

    def test_insert_delete_relocation_rotates_k_and_index_and_keeps_v_unchanged(self):
        for new_start in (4, 12):
            with self.subTest(new_start=new_start):
                new = relocate(self.slab, start=8, count=8, new_start=new_start, geometry=self.geom)
                delta = new_start - 8
                i, j, k, l = np.cumsum([len(x) for x in self.planes[:-1]])
                self.assertEqual(new[j:l], self.slab[j:l])
                s = np.frombuffer(new[i:j], dtype="<f2").reshape(8, 2, 2)
                decoded = decode_q8(np.frombuffer(new[:i], dtype="i1"), s).reshape(-1, 64)
                want = rotate(decode_q8(self.k, self.ks).reshape(-1, 64), [delta]*16,
                              n_rot=32, theta_scale=.75)
                np.testing.assert_allclose(decoded, want, atol=.018)
                packed = np.frombuffer(new[l:], dtype="<f4").reshape(8, 64)
                np.testing.assert_array_equal(packed[[0,1,2,4,5,6]], 0)
                np.testing.assert_allclose(packed[3::4], rotate(self.pool[3::4], [delta]*2,
                                                n_rot=32, theta_scale=.75), atol=1e-6)

    def test_unchanged_position_preserves_bytes_and_unaligned_fails(self):
        self.assertEqual(relocate(self.slab, start=8, count=8, new_start=8, geometry=self.geom), self.slab)
        with self.assertRaisesRegex(ValueError, "aligned"):
            relocate(self.slab, start=8, count=8, new_start=9, geometry=self.geom)


if __name__ == "__main__":
    unittest.main()
