from __future__ import annotations

import unittest

import numpy as np

from equilibrium import average_rotations, page, solve


def step(state, args):
    keys, values, decay, beta = args
    state = state.copy()
    for k, v, g, b in zip(keys, values, decay, beta):
        previous = g * state
        state = previous + b * np.outer(k, v - k @ previous)
    return state


class EquilibriumTest(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(42)
        self.pages = []
        for n in (1, 4, 3, 5):
            k = random.normal(size=(n, 4))
            k /= np.linalg.norm(k, axis=-1, keepdims=True)
            self.pages.append((k, random.normal(size=(n, 3)),
                               random.uniform(0.7, 0.99, n), random.uniform(0.1, 0.95, n)))

    def brute(self, start):
        finals = []
        for i in range(len(self.pages)):
            state = start
            for data in self.pages[i:] + self.pages[:i]:
                state = step(state, data)
            finals.append(state)
        return np.mean(finals, axis=0)

    def test_compiled_cycle_maps_match_independent_recurrence(self):
        maps = [page(*data) for data in self.pages]
        start = np.random.default_rng(7).normal(size=(4, 3))
        mean = average_rotations(maps)
        np.testing.assert_allclose(mean.linear @ start + mean.bias, self.brute(start), atol=1e-13)

    def test_fixed_point_satisfies_average_map_and_is_cycle_invariant(self):
        maps = [page(*data) for data in self.pages]
        state = solve(maps)
        np.testing.assert_allclose(state, self.brute(state), atol=1e-13)
        for i in range(len(maps)):
            np.testing.assert_allclose(state, solve(maps[i:] + maps[:i]), atol=1e-13)

    def test_underdetermined_map_is_rejected(self):
        bad = page([[0, 0]], [[0]], [1], [1])
        with self.assertRaisesRegex(ValueError, "singular"):
            solve([bad])


if __name__ == "__main__":
    unittest.main()
