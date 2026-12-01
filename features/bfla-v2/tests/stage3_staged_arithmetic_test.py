"""Source-derived arithmetic witness; not a native tensor emulator."""
import math
import struct
import unittest


def rounded(value, fmt):
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def staged(scores, values, partition, query):
    if len(scores) != len(values) or not 0 <= query < len(scores):
        raise ValueError("invalid causal fixture extent")
    top, norm, acc = -math.inf, 0., 0.
    next_first = 0
    for first, end in partition:
        if first != next_first or not first < end <= len(scores):
            raise ValueError("partition must cover ordered key extent exactly")
        next_first = end
        visible = range(first, min(end, query + 1))
        if not visible:
            continue
        mx = max(top, max(scores[j] for j in visible))
        shrink = rounded(math.exp(top - mx), "f")
        weights = [rounded(rounded(math.exp(scores[j] - mx), "f"), "e") for j in visible]
        # Isolate staged rounding, not BLAS implementation/FMA/reduction order.
        norm = rounded(rounded(norm * shrink, "f") + sum(weights), "f")
        acc = rounded(rounded(acc * shrink, "f") + sum(w * values[j]
                      for w, j in zip(weights, visible)), "f")
        top = mx
    if next_first != len(scores):
        raise ValueError("incomplete partition")
    return rounded(acc * rounded(1. / norm, "f"), "f")


def q30_geometry():
    # engine.cpp rows_, qwen35.cpp chunk_/work_halves_, kernels.cu attend_batch
    heads, dim, kv, max_context, prompt_batch, n = 16, 256, 2, 8192, 128, 57
    rows = min(prompt_batch, max_context)  # dump=false
    chunk = min(rows, max(1, (16 << 20) // (heads * max_context)))
    cells = (chunk * heads * max_context) // 3 * 2
    c = min(n, 65535 // heads, cells // heads, max(16, (8 << 20) // (heads * dim * 4)))
    fit = cells // (c * heads)
    block = fit & ~15 if fit > 16 else fit
    work_rows = (2048 * kv * dim) // (kv * dim)
    return chunk, cells, c, fit, block, work_rows, min(n, block, work_rows)


class StagedArithmeticTest(unittest.TestCase):
    def test_partition_not_support(self):
        scores, values = [-18., 0.], [32768., 0.]
        # Same two causal keys, same decoded values, different rounding point.
        self.assertEqual(staged(scores, values, [(0, 2)], 1), 0.)
        split = staged(scores, values, [(0, 1), (1, 2)], 1)
        dense = 32768 * math.exp(-18) / (1 + math.exp(-18))
        self.assertGreater(split, 0.00049)
        self.assertAlmostEqual(split, dense, places=9)

    def test_q30_one_physical_block_but_31_visible(self):
        self.assertEqual(q30_geometry(), (128, 11184810, 57, 12264, 12256, 2048, 57))
        scores = [-18.] * 30 + [0.] + [100.] * 26
        values = [32768.] * 30 + [0.] + [65504.] * 26
        block = [(0, q30_geometry()[-1])]
        self.assertEqual(staged(scores, values, block, 30), 0.)
        self.assertGreater(staged(scores, values, block, 56), 65000.)
        with self.assertRaises(ValueError):
            staged(scores, values, [(0, 31)], 30)


if __name__ == "__main__":
    unittest.main()
