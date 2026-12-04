"""Run with: python3 features/vision-q4km/tools/test_k_blocks.py"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from quantize_mmproj import Q4_K, Q6_K, quantize_q4k, quantize_q6k


class KBlocksTest(unittest.TestCase):
    def test_roundtrip_against_upstream(self):
        here = Path(__file__).resolve().parent
        engine = here.parents[2] / 'third_party/upstream/engine'
        rng = np.random.default_rng(23)
        x = rng.standard_normal((128, 256)).astype(np.float32)
        x *= rng.uniform(.001, 2, (128, 16)).astype(np.float32).repeat(16, 1)
        x[0] = 0
        x[1] = -0.5
        x[2] = 0.125
        with tempfile.TemporaryDirectory() as work:
            oracle = Path(work) / 'oracle'
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-ffp-contract=off',
                            '-I', here.parent, '-I', engine / 'include', here / 'k_blocks_oracle.cpp',
                            engine / 'src/quant/dequant.cpp', '-o', oracle], check=True)
            for kind, encode, max_rel in ((Q4_K, quantize_q4k, .095), (Q6_K, quantize_q6k, .026)):
                with self.subTest(kind=kind):
                    y = np.frombuffer(subprocess.check_output([oracle, str(kind)], input=encode(x).tobytes()),
                                      dtype='<f4').reshape(x.shape)
                    self.assertTrue(np.all(y[0] == 0))
                    self.assertLess(float(np.max(abs(y[1:3] - x[1:3]))), .001)
                    self.assertLess(float(np.linalg.norm(x - y) / np.linalg.norm(x)), max_rel)


if __name__ == '__main__':
    unittest.main()
