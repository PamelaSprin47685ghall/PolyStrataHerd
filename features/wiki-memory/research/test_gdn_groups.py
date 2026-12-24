import unittest

import numpy as np

from equilibrium import page as one_page, solve as one_solve
from gdn_groups import page, solve


class GroupEquilibriumTest(unittest.TestCase):
    def test_multi_page_result_matches_each_native_head_mapping(self):
        rng = np.random.default_rng(42)
        keys = rng.normal(size=(11, 2, 4))
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        values = rng.normal(size=(11, 6, 3))
        decay, beta = rng.uniform(.25, .75, size=(2, 11, 6))
        slices = (slice(0, 3), slice(3, 5), slice(5, 11))
        group = [page(keys[s], values[s], decay[s], beta[s]) for s in slices]
        actual = solve(group)
        for h in range(6):
            expected = one_solve([one_page(keys[s, h % 2, :], values[s, h, :],
                                            decay[s, h], beta[s, h]) for s in slices])
            np.testing.assert_allclose(actual[h], expected, atol=1e-12)

    def test_one_singular_head_disqualifies_group(self):
        keys = np.zeros((1, 1, 4))
        values = np.ones((1, 2, 3))
        with self.assertRaisesRegex(ValueError, "head"):
            solve([page(keys, values, [[.5, 1]], [[.5, .5]])])


if __name__ == "__main__":
    unittest.main()
