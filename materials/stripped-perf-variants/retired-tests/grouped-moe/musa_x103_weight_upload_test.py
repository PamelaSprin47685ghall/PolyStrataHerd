"""Exercise the weight upload adapter without loading a GPU runtime."""
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import unittest

SWITCH = 'HERD_MUSA_LOAD_PINNED'


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class UploadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.binary = Path(work.name) / 'upload'
        src = Path(__file__).with_suffix('.cpp')
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', '-pthread',
                        '-fsanitize=undefined', '-fno-sanitize-recover=all',
                        '-I', str(src.parents[1] / 'src'), str(src), '-o', str(cls.binary)], check=True)

    def run_case(self, mode, value='1', invalid=False):
        env = os.environ.copy()
        env.pop(SWITCH, None)
        if value is not None:
            env[SWITCH] = value
        result = subprocess.run([str(self.binary), str(mode)], env=env, text=True, capture_output=True,
                                preexec_fn=no_core, timeout=15)
        self.assertEqual(result.returncode, -signal.SIGABRT if invalid else 0, result.stderr)
        if invalid:
            self.assertIn(SWITCH, result.stderr)

    def test_exact_environment(self):
        for value in (None, '', '0', '01', '1 ', '2', 'true'):
            with self.subTest(value=value):
                self.run_case(0, value, value not in (None, '', '0'))

    def test_weight_bytes_and_guards(self):
        self.run_case(1)

    def test_thread_nested_owner_and_zero(self):
        self.run_case(2)

    def test_no_retry_or_replay_on_fault(self):
        for mode in (11, 12, 13, 14, 16):
            with self.subTest(mode=mode):
                self.run_case(mode)

    def test_in_flight_error_preserves_first_failure_and_source(self):
        for mode, stage, drained in ((17, 'submit', True), (18, 'stream', True),
                                     (19, 'submit', False), (20, 'stream', False)):
            with self.subTest(stage=stage, drained=drained):
                self.run_case(mode)


if __name__ == '__main__':
    unittest.main()
