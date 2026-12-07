"""Run with: python3 features/vision-q4km/tools/test_k_blocks.py"""
import mmap
import os
from pathlib import Path
import subprocess
import struct
import tempfile
import unittest

import numpy as np

from quantize_mmproj import Header, Q4_K, Q6_K, convert, quantize_q4k, quantize_q6k


class KBlocksTest(unittest.TestCase):
    @staticmethod
    def compile_oracle(work):
        here = Path(__file__).resolve().parent
        engine = here.parents[2] / 'third_party/upstream/engine'
        oracle = Path(work) / 'oracle'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-ffp-contract=off',
                        '-I', here.parent, '-I', engine / 'include', here / 'k_blocks_oracle.cpp',
                        engine / 'src/quant/dequant.cpp', '-o', oracle], check=True)
        return oracle

    def test_roundtrip_against_upstream(self):
        rng = np.random.default_rng(23)
        x = rng.standard_normal((128, 256)).astype(np.float32)
        x *= rng.uniform(.001, 2, (128, 16)).astype(np.float32).repeat(16, 1)
        x[0] = 0
        x[1] = -0.5
        x[2] = 0.125
        with tempfile.TemporaryDirectory() as work:
            oracle = self.compile_oracle(work)
            for kind, encode, max_rel in ((Q4_K, quantize_q4k, .095), (Q6_K, quantize_q6k, .026)):
                with self.subTest(kind=kind):
                    y = np.frombuffer(subprocess.check_output([oracle, str(kind)], input=encode(x).tobytes()),
                                      dtype='<f4').reshape(x.shape)
                    self.assertTrue(np.all(y[0] == 0))
                    self.assertLess(float(np.max(abs(y[1:3] - x[1:3]))), .001)
                    self.assertLess(float(np.linalg.norm(x - y) / np.linalg.norm(x)), max_rel)

    def test_inkling_converted_metadata_identifies_quantized_weights(self):
        def string(s):
            b = s.encode()
            return struct.pack('<Q', len(b)) + b

        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / 'source.gguf', Path(work) / 'out.gguf'
            meta = (string('general.file_type') + struct.pack('<II', 4, 32)
                    + string('clip.projector_type') + struct.pack('<I', 8) + string('inkling2v')
                    + string('clip.vision.block_count') + struct.pack('<II', 4, 1))
            name = string('v.blk.0.attn_q.weight')
            tensor = name + struct.pack('<IQQIQ', 2, 256, 32, 30, 0)
            head = struct.pack('<4sIQQ', b'GGUF', 3, 1, 3) + meta + tensor
            src.write_bytes(head + bytes(-len(head) % 32) + bytes(256 * 32 * 2))
            convert(src, dst)
            data = dst.read_bytes()
            header = Header(data)
            self.assertEqual(struct.unpack_from('<I', data, header.file_type_offset)[0], 15)
            self.assertEqual(header.tensors[0][2], Q4_K)

    @unittest.skipUnless(os.environ.get('HERD_QWEN4_MMPROJ_BF16') and os.environ.get('HERD_QWEN4_MMPROJ_COMPACT'),
                         'set HERD_QWEN4_MMPROJ_BF16 and HERD_QWEN4_MMPROJ_COMPACT')
    def test_real_qwen4_merger_against_upstream(self):
        source = Path(os.environ['HERD_QWEN4_MMPROJ_BF16'])
        compact = Path(os.environ['HERD_QWEN4_MMPROJ_COMPACT'])
        with tempfile.TemporaryDirectory() as work, source.open('rb') as src, compact.open('rb') as dst, \
             mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as a, \
             mmap.mmap(dst.fileno(), 0, access=mmap.ACCESS_READ) as b:
            oracle = self.compile_oracle(work)
            original, packed = Header(a), Header(b)
            originals = {name: (shape, kind, offset) for name, shape, kind, offset in original.tensors}
            tensors = {name: (shape, kind, offset) for name, shape, kind, offset in packed.tensors}
            for name in ('mm.0.weight', 'mm.2.weight'):
                with self.subTest(tensor=name):
                    shape, kind, offset = originals[name]
                    self.assertEqual(kind, 30)  # BF16
                    self.assertEqual(tensors[name][:2], (shape, Q6_K))
                    self.assertEqual(shape[0], 4608)
                    encoded = packed.payload + tensors[name][2]
                    source_offset = original.payload + offset
                    elements = int(np.prod(shape))
                    error2 = norm2 = 0.0
                    # Bounded batches avoid materializing either full matrix.
                    for first in range(0, elements, 256 * 4096):
                        count = min(elements - first, 256 * 4096)
                        raw = b[encoded + first // 256 * 210:encoded + (first + count) // 256 * 210]
                        decoded = np.frombuffer(subprocess.check_output([oracle, str(Q6_K)], input=raw), '<f4')
                        source_bits = np.frombuffer(a, '<u2', count, source_offset + 2 * first)
                        ref = (source_bits.astype(np.uint32) << 16).view(np.float32)
                        delta = decoded.astype(np.float64) - ref
                        error2 += float(delta @ delta)
                        ref64 = ref.astype(np.float64)
                        norm2 += float(ref64 @ ref64)
                        del source_bits
                    relative = (error2 / norm2) ** .5
                    print(f'{name}: independent Q6_K oracle {elements} weights, rel_l2={relative:.8f}', flush=True)
                    self.assertLess(relative, .026)


if __name__ == '__main__':
    unittest.main()
