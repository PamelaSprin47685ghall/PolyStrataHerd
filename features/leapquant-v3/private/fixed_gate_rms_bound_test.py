import math
import random
import struct
import unittest

from fixed_gate_rms_bound import bound


class RMSBound(unittest.TestCase):
    eps = struct.unpack("<f", bytes.fromhex("bd378635"))[0]

    def test_near_zero_exposes_readout_amplification(self):
        x, y = [1e-6, 0], [-1e-6, 0]
        result = bound(x, y, [1, -0.25], self.eps)
        self.assertAlmostEqual(result["evaluated_gain"], 999.99975, places=5)
        self.assertAlmostEqual(result["evaluated_l2_envelope"], 0.001999999502524943, places=15)

    def test_deterministic_groups(self):
        rng = random.Random(890723)
        for _ in range(1024):
            ax, ay = (10 ** rng.uniform(-10, 6) for _ in range(2))
            x = [ax * rng.uniform(-1, 1) for _ in range(8)]
            y = [ay * rng.uniform(-1, 1) for _ in range(8)]
            a = [rng.uniform(-3, 3) for _ in range(8)]
            d = bound(x, y, a, self.eps)
            measured = math.hypot(*(w * (u / d["r_x"] - v / d["r_y"])
                                     for u, v, w in zip(x, y, a)))
            self.assertLessEqual(measured, d["evaluated_l2_envelope"] * (1 + 1e-13))

    def test_no_shape_or_nan_admission(self):
        for x, y, a, eps in (([], [], [], self.eps), ([1], [1, 2], [1], self.eps),
                             ([1], [1], [float("nan")], self.eps),
                             ([1], [1], [1], 0)):
            with self.assertRaises(ValueError):
                bound(x, y, a, eps)


if __name__ == "__main__":
    unittest.main()
