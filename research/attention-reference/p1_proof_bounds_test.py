#!/usr/bin/env python3
"""Synthetic checks of the examples and bounds in P1-PROOF-BOUNDS.md, not GPU tests."""
import math
import random
import runpy
import struct
import unittest
from fractions import Fraction
from pathlib import Path


def half(x):
    return struct.unpack(">e", struct.pack(">e", x))[0]


def f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def softmax(x):
    m = max(x)
    t = [math.exp(v - m) for v in x]
    return [v / math.fsum(t) for v in t]


def kl(p, q):
    return math.fsum(x * math.log(x / y) for x, y in zip(p, q))


def tv(p, q):
    return math.fsum(abs(x - y) for x, y in zip(p, q)) / 2


# Evaluate the real pair comparator, not the test's independent KL helper.
COMPARE = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                            "features/turboquant-kv/tests/compare_logits.py"))["compare"]


def sensible_flip(native_logits, score, same, *, slack=5e-14):
    if same:
        return True
    a, b = sorted(softmax(native_logits), reverse=True)[:2]
    return score + slack >= a * math.log(2*a/(a+b)) + b * math.log(2*b/(a+b))


class BoundsTest(unittest.TestCase):
    def test_min_subnormal_clipping(self):
        s = 2.0 ** -24
        z = 10 * s
        self.assertEqual(half(z / 7), s)
        self.assertEqual(z - 7 * s, 3 * s)
        self.assertGreater(z - 7 * s, s / 2)

    def test_inverse_integer_butterflies_exact_in_f32(self):
        rng = random.Random(5)
        # All positive finite half bit patterns, varied signed-nibble blocks.
        code_blocks = [(7,) * 16, (-7,) * 16, tuple(range(-7, 8)) + (0,)]
        code_blocks.extend(tuple(rng.randrange(-7, 8) for _ in range(16)) for _ in range(64))
        for bits in range(1, 0x7C00):
            s = struct.unpack(">e", bits.to_bytes(2, "big"))[0]
            block = code_blocks[bits % len(code_blocks)]
            actual, exact = [f32(s * c) for c in block], list(block)
            for stride in (1, 2, 4, 8):
                actual = [f32(actual[i ^ stride] - x if i & stride else x + actual[i ^ stride])
                          for i, x in enumerate(actual)]
                exact = [exact[i ^ stride] - x if i & stride else x + exact[i ^ stride]
                         for i, x in enumerate(exact)]
                self.assertEqual(actual, [s * c for c in exact])
            self.assertEqual([f32(x / 4) for x in actual], [s * c / 4 for c in exact])

    def test_attention_and_kl_bounds(self):
        rng = random.Random(37)
        for _ in range(600):
            n = rng.randint(1, 128)
            scores = [rng.uniform(-20, 20) for _ in range(n)]
            shifted = [x + rng.uniform(-1.5, 1.5) for x in scores]
            delta = [b - a for a, b in zip(scores, shifted)]
            width = max(delta) - min(delta)
            p, q = softmax(scores), softmax(shifted)
            self.assertLessEqual(kl(p, q), min(width, width ** 2 / 8) + 1e-13)
            self.assertLessEqual(tv(p, q), math.tanh(width / 4) + 1e-13)
            v = [rng.uniform(-8, 8) for _ in range(n)]
            out_error = abs(math.fsum((y - x) * value for x, y, value in zip(p, q, v)))
            self.assertLessEqual(out_error, (max(v) - min(v)) * math.tanh(width / 4) + 1e-13)
            order = sorted(range(n), key=scores.__getitem__, reverse=True)
            if n > 1 and scores[order[0]] - scores[order[1]] > width:
                self.assertEqual(max(range(n), key=shifted.__getitem__), order[0])

    def test_sharp_tv_and_near_tie(self):
        a = 1e-4
        x, y = (a, -a), (-a, a)
        p, q = softmax(x), softmax(y)
        self.assertGreater(p[0], p[1])
        self.assertLess(q[0], q[1])
        self.assertAlmostEqual(kl(p, q), 2*a*math.tanh(a), places=15)
        self.assertAlmostEqual(tv(p, q), math.tanh(a), places=15)

    def test_flip_floor_at_tie_and_reject_impossible_receipt(self):
        # Candidate tie goes to token 0; the original winner is token 1.
        native = tuple(map(math.log, (0.20, 0.70, 0.10)))
        candidate = tuple(map(math.log, (0.45, 0.45, 0.10)))
        score, same = COMPARE(native, candidate)
        self.assertFalse(same)
        analytic = 0.7 * math.log(0.7/0.45) + 0.2 * math.log(0.2/0.45)
        self.assertAlmostEqual(score, analytic, places=14)
        self.assertTrue(sensible_flip(native, score, same))
        # A fabricated tiny measured divergence for the same native margin
        # is impossible, even though the candidate flip itself is real.
        self.assertFalse(sensible_flip(native, 1e-5, same))
        # Close native scores permit an honest, very low-KL strict flip.
        near_native, near_cand = (0.0002, -0.0002, -2), (-0.0001, 0.0001, -2)
        tiny, match = COMPARE(near_native, near_cand)
        self.assertFalse(match)
        self.assertLess(tiny, 1e-6)
        self.assertTrue(sensible_flip(near_native, tiny, match))

    def test_binary_half_significand_budget(self):
        # Worst bound for product before the exact normalization by 1/4.
        self.assertEqual((((1 << 11) - 1) * (16 * 7)).bit_length(), 18)
        self.assertGreater(Fraction(1, 2**24 * 4), Fraction(1, 2**126))


if __name__ == "__main__":
    unittest.main()
