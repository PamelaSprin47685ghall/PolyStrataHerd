"""Exact rational checks for the proposed nested K5 grid, not codec tests."""
from fractions import Fraction
import unittest


def nearest(x, step, limit):
    return max(-limit, min(limit, round(x / step))) * step


class NestedGridTest(unittest.TestCase):
    def test_nested_and_bound_including_subnormal_clipping(self):
        for scale in (Fraction(1, 2**24), Fraction(1025, 2**24), Fraction(1), Fraction(65504)):
            self.assertTrue({i*scale for i in range(-7, 8)} <=
                            {i*scale/2 for i in range(-14, 15)})
            for n in range(-100, 101):
                z = n * scale / 8  # Midpoints, extremes and clipped values.
                error4 = abs(z - nearest(z, scale, 7))
                error5 = abs(z - nearest(z, scale/2, 14))
                self.assertLessEqual(error5, error4)
                self.assertLessEqual(error5, max(scale/4, abs(z) - 7*scale))
            self.assertEqual(nearest(10*scale, scale/2, 14), 7*scale)
            self.assertEqual(nearest(3*scale/4, scale/2, 14), scale)

    def test_payload_and_inverse_precision(self):
        self.assertEqual((256*5)//8 + 4*2, 168)
        self.assertEqual(104*2*10*524288, 1040*2**20)
        self.assertEqual((2047*224).bit_length(), 19)


if __name__ == "__main__":
    unittest.main()
