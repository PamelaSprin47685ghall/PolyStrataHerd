"""Run the actual load seam and post-pack commit paths against deferred host DMA."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from musa_wave_x42_single_gpu_fastpath_test import (
    SEAMS_PATH, compile_cpp, extract_function, strip_cpp_comments,
)


def build_fixture(work):
    src = strip_cpp_comments(SEAMS_PATH.read_text())
    load = extract_function(src, 'musa_engine_load')
    upload = extract_function(src, 'upload_repacked_weight', r'static\s+cudaError_t')
    # The fixture supplies packed bytes. Keep the actual transfer, exception and
    # publication code together, through the final metadata registration.
    start = src.index('pack_slice(0, local_rows, packed);') + len('pack_slice(0, local_rows, packed);')
    dense = src[start:src.index('static std::atomic<int> logged', start)]
    start = src.index('e->exp_ = static_cast<uint8_t*>(e->dmalloc(need_total + own_scratch_bytes')
    arena = src[start:src.index('const unsigned hw_threads', start)]
    commits = []
    for _ in range(2):
        start = src.index('uint8_t* dev_dst = e->exp_ + e->exp_at_;', start)
        end = src.index('e->exp_at_ += copy_bytes;', start) + len('e->exp_at_ += copy_bytes;')
        commits.append(src[start:end])
        start = end
    code = Path(__file__).with_suffix('.cpp.in').read_text()
    for name, body in zip(('LOAD', 'UPLOAD', 'DENSE', 'ARENA', 'PACKED', 'NATIVE'),
                          (load, upload, dense, arena, *commits), strict=True):
        marker = f'@{name}@'
        if not body or code.count(marker) != 1:
            raise ValueError(f'expected one live {name} fragment')
        code = code.replace(marker, body)
    return compile_cpp(work, 'load_scope', code, extra_includes=[SEAMS_PATH.parent])


class LoadScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.binary = build_fixture(Path(work.name))

    def run_load(self, mode, enabled=True):
        env = os.environ.copy()
        env.pop('HERD_MUSA_U3_EXPERTS', None)
        env['HERD_MUSA_LOAD_PINNED'] = str(int(enabled))
        run = subprocess.run([self.binary, mode], env=env, text=True, capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stderr)
        return [s for s in run.stderr.splitlines() if '[herd-x103] pinned_upload' in s]

    def test_two_cards(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.assertEqual(self.run_load('split', enabled), [
                    f'[herd-x103] pinned_upload bytes=48 chunks=3 dev={dev}' for dev in range(2)
                ] if enabled else [])

    def test_excluded_loaders(self):
        for mode in ('single', 'tp', 'ep', 'other-model', 'no-repack'):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_load(mode), [])

    def test_failure_does_not_publish_or_poison_next_load(self):
        for mode in ('dense', 'zero', 'zero-fence', 'packed', 'native'):
            with self.subTest(mode=mode):
                self.assertEqual(self.run_load(mode), [
                    '[herd-x103] pinned_upload bytes=48 chunks=3 dev=1'])


if __name__ == '__main__':
    unittest.main()
