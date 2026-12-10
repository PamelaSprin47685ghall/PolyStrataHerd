import unittest

import numpy as np

from qsa_edit import PageIndex, ProjectedPage, edit_rows, index_rows, relocate_complete_pool, rotate


class QsaEditTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(42).standard_normal((11, 8))
        self.norm = np.linspace(.7, 1.3, 8)
        self.rope = dict(n_rot=6, theta_scale=.75)
        self.geometry = dict(ratio=4, eps=1e-6, **self.rope)

    def test_move_complete_blocks_agrees_with_repacking_fixed_projected_inputs(self):
        old = index_rows(self.raw, self.norm, start=12, **self.geometry)
        fresh = index_rows(self.raw, self.norm, start=4, **self.geometry)
        moved = relocate_complete_pool(old.pooled, 12, 4, ratio=4, **self.rope)
        np.testing.assert_allclose(moved, fresh.pooled, atol=1e-12)
        np.testing.assert_array_equal(old.raw_tail, self.raw[8:])
        np.testing.assert_array_equal(fresh.raw_tail, self.raw[8:])

    def test_rotated_attention_key_transport_but_nonrotary_suffix_unchanged(self):
        key = rotate(self.raw, np.arange(11), **self.rope)
        moved = rotate(key, np.repeat(4, 11), **self.rope)
        fresh = rotate(self.raw, np.arange(11) + 4, **self.rope)
        np.testing.assert_allclose(moved, fresh, atol=1e-12)
        np.testing.assert_array_equal(moved[:, 6:], self.raw[:, 6:])

    def test_unaligned_edit_cannot_move_a_pooled_vector(self):
        raw = index_rows(self.raw, self.norm, **self.geometry)
        with self.assertRaisesRegex(ValueError, "aligned"):
            relocate_complete_pool(raw.pooled, 0, 1, ratio=4, **self.rope)
        repooled = index_rows(np.vstack(([0]*8, self.raw)), self.norm, **self.geometry)
        self.assertFalse(np.allclose(raw.pooled[0], repooled.pooled[0]))

    def test_create_replace_delete_shift_suffix(self):
        for first, end, size, delta in ((3, 3, 2, 2), (3, 6, 2, -1), (3, 6, 0, -3)):
            edit = edit_rows(10, first, end, size)
            self.assertEqual(edit.new_suffix.start - edit.old_suffix.start, delta)
            self.assertEqual(len(edit.old_suffix), len(edit.new_suffix))
            self.assertEqual(len(edit.replacement), size)


    def test_page_edits_reuse_only_identical_projected_block_membership(self):
        old = [ProjectedPage("a", self.raw[:4]), ProjectedPage("b", self.raw[4:8]),
               ProjectedPage("c", self.raw[8:])]
        index = PageIndex(old, self.norm, **self.geometry)
        for position, delete, replacement, counts in (
                (0, 0, [ProjectedPage("new", self.raw[:4])], (2, 1)),
                (0, 1, [], (1, 0)),
                (1, 1, [ProjectedPage("b", self.raw[:4])], (1, 1)),
                (0, 0, [ProjectedPage("new", self.raw[:1])], (0, 3))):
            update = index.edit(position, delete, replacement)
            full = index_rows(np.concatenate([page.projections for page in update.pages]),
                              self.norm, **self.geometry)
            np.testing.assert_allclose(update.packed().pooled, full.pooled, atol=1e-12)
            np.testing.assert_array_equal(update.raw_tail, full.raw_tail)
            self.assertEqual((update.reused, update.repooled), counts)

    def test_digest_cannot_outlive_mutation_of_projected_page(self):
        raw = self.raw.copy()
        p = ProjectedPage("page", raw)
        raw[0] = 0
        np.testing.assert_array_equal(p.projections, self.raw)
        with self.assertRaises(ValueError):
            p.projections.setflags(write=True)


if __name__ == "__main__":
    unittest.main()
