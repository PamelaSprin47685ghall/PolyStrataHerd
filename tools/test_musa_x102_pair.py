"""Exercise the guarded pair protocol with a real child and no GPU runtime."""

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import musa_x102_pair as pair
import xiyou_x101_abba as abba


# The child, not the runner, records which operations received permission. A
# malformed witness replaces only the last row, after seven successful groups.
CHILD = r'''
import os
from pathlib import Path
import signal
import sys

signal.alarm(10)  # Bound a broken handshake in this CPU fixture only.
root = Path(__file__).parent
mode = (root / 'mode').read_text()
gpu = int(sys.argv[1])
assert sys.argv[2:] == ['--guarded'] and gpu in (0, 1)

def record(event):
    with (root / 'trace').open('a') as f:
        print(gpu, event, file=f)

def check(stage):
    print('CHECK', stage, flush=True)
    answer = sys.stdin.readline()
    if answer != 'GO\n':
        assert answer in ('STOP\n', ''), answer
        record('stop:' + stage)
        raise SystemExit(3)

record('start')
print('pair-stderr-device-' + str(gpu), file=sys.stderr, flush=True)
assert not any(k in os.environ for k in ('HERD_UNSAFE', 'MUSA_UNSAFE', 'STRATA_UNSAFE', 'LD_PRELOAD'))
try:
    if mode != 'unguarded':
        check('start')
        if mode != 'no_inputs':
            check('inputs')
    for i in range(8):
        if mode not in ('unguarded', 'no_groups'):
            check('capture')
            for j in range(5 if mode == 'short_group' and i == 7 else 6):
                check('measure')
                if mode == 'warning' and i == 2 and j == 1:
                    (root / 'warning').touch()
                check('launch')
                if (root / 'warning').exists():
                    record('launched-after-warning')
                if mode != 'skipped_download' or i != 3 or j != 2:
                    check('download')
                check('compare')
        row = dict(gpu=gpu, sigmoid=i // 4, mask=i % 4, parity='ok',
                   x101_us='41.200', x102_us='40.100', saved_us='1.100')
        if i == 7:
            if mode == 'missing':
                continue
            changes = {
                'duplicate': dict(mask=2), 'mask': dict(mask=4), 'gate': dict(sigmoid=2),
                'device': dict(gpu=1 - gpu), 'parity': dict(parity='fail'),
                'zero': dict(x102_us='0.000', saved_us='41.200'),
                'negative': dict(x101_us='-0.500', saved_us='-40.600'),
                'nan': dict(x102_us='nan'), 'inf': dict(saved_us='inf'),
                'too_high': dict(saved_us='1.102'), 'too_low': dict(saved_us='1.098'),
                'rounded': dict(saved_us=('1.101', '1.099')[gpu]),
                'tie': dict(x102_us='41.200', saved_us='0.000'),
                'slower': dict(x102_us='41.300', saved_us='-0.100'),
            }
            if mode not in ('slower', 'tie') or gpu == 1:
                row.update(changes.get(mode, {}))
        print(' '.join(f'{k}={v}' for k, v in row.items()), flush=True)
        record('result')
finally:
    record('cleanup')
    if mode in ('reboot', 'after_warning'):
        (root / mode).touch()
if mode == 'cleanup_error':
    raise SystemExit(19)
'''


class PairAcceptance(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.exe = self.root / 'pair'
        self.exe.write_text(f'#!{sys.executable}\n' + CHILD)
        self.exe.chmod(0o755)
        self.trace = self.root / 'trace'
        stack.enter_context(mock.patch.dict(os.environ, HERD_UNSAFE='1', MUSA_UNSAFE='1',
                                             STRATA_UNSAFE='1', LD_PRELOAD=''))
        stack.enter_context(mock.patch.object(abba, 'HOST_LOCK', f'\0pair-{os.getpid()}-{id(self)}'.encode()))
        stack.enter_context(mock.patch.object(abba, '_check_idle'))
        self.history = stack.enter_context(mock.patch.object(abba, 'kernel_history', return_value=b''))
        stack.enter_context(mock.patch.object(abba, 'boot_id', side_effect=lambda:
                                              'new' if (self.root / 'reboot').exists() else 'old'))
        stack.enter_context(mock.patch.object(abba, 'kernel_log', side_effect=lambda:
            b'WARNING: find_vma\n' if self.dirty() else b''))
        self.queries = []
        stack.enter_context(mock.patch.object(abba, 'admit', side_effect=self.query))

    def dirty(self):
        return any((self.root / marker).exists() for marker in ('warning', 'after_warning'))

    def query(self):
        self.queries.append('dirty' if self.dirty() or (self.root / 'reboot').exists() else 'clean')
        with self.assertRaises(OSError), abba.host_lock():
            self.fail('GPU admission outside the shared reservation')

    def events(self):
        return self.trace.read_text().splitlines() if self.trace.exists() else []

    def collect(self, mode, *, valid=False):
        self.trace.unlink(missing_ok=True)
        self.queries.clear()
        for name in ('warning', 'after_warning', 'reboot'):
            (self.root / name).unlink(missing_ok=True)
        (self.root / 'mode').write_text(mode)
        self.out = self.root / ('out-' + mode)
        if valid:
            result = pair.run_pair(exe=self.exe, out_dir=self.out)
        else:
            with self.assertRaises((RuntimeError, ValueError, OSError, subprocess.CalledProcessError)):
                pair.run_pair(exe=self.exe, out_dir=self.out)
        report = json.loads((self.out / 'summary.json').read_text())
        self.assertIs(report['ok'], valid)
        if valid:
            self.assertEqual((result['ok'], result['faster']), (True, report['faster']))
        else:
            self.assertFalse(report.get('faster', False))
            self.assertNotIn('1 start', self.events())
        self.assertNotIn('dirty', self.queries)
        return report

    def test_paired_results_and_rounding_do_not_hide_regression(self):
        for mode, faster in [('rounded', True), ('slower', False), ('tie', False)]:
            with self.subTest(mode=mode):
                report = self.collect(mode, valid=True)
                self.assertIs(report['faster'], faster)
                self.assertEqual(self.events(), [f'{d} {event}' for d in (0, 1)
                                                 for event in ['start', *(['result'] * 8), 'cleanup']])
                self.assertGreaterEqual(len(self.queries), 3)

    def test_bad_eighth_row_invalidates_the_card(self):
        for mode in ('missing', 'duplicate', 'mask', 'gate', 'device', 'parity', 'zero',
                     'negative', 'nan', 'inf', 'too_high', 'too_low'):
            with self.subTest(mode=mode):
                self.collect(mode)
                self.assertEqual(self.events().count('0 result'), 7 if mode == 'missing' else 8)
                self.assertIn('0 cleanup', self.events())

    def test_no_result_without_guarded_execution(self):
        for mode in ('unguarded', 'no_inputs', 'no_groups', 'short_group', 'skipped_download'):
            with self.subTest(mode=mode):
                self.collect(mode)
                self.assertIn('0 start', self.events())

    def test_cleanup_error_after_all_rows_keeps_raw_evidence(self):
        self.collect('cleanup_error')
        self.assertEqual(self.events().count('0 result'), 8)
        evidence = b'\n'.join(p.read_bytes() for p in self.out.rglob('*') if p.is_file())
        self.assertIn(b'gpu=0 sigmoid=1 mask=3 parity=ok x101_us=41.200 x102_us=40.100 saved_us=1.100', evidence)
        self.assertIn(b'pair-stderr-device-0', evidence)

    def test_same_card_warning_blocks_next_launch_and_allows_cleanup(self):
        self.collect('warning')
        self.assertEqual(self.events(), ['0 start', '0 result', '0 result', '0 stop:launch', '0 cleanup'])
        self.assertIn(b'find_vma', (self.out / 'kernel.changed').read_bytes())

    def test_exit_boundary_precedes_the_next_memory_query(self):
        for mode in ('reboot', 'after_warning'):
            with self.subTest(mode=mode):
                self.collect(mode)
                self.assertEqual(self.events()[-1], '0 cleanup')
                self.assertEqual(self.events().count('0 result'), 8)
                self.assertTrue(self.queries)

    def test_boot_history_blocks_before_first_memory_query(self):
        self.history.return_value = b'kern :warn : WARNING: at find_vma\n'
        self.collect('old_history')
        self.assertFalse(self.events())
        self.assertFalse(self.queries)

    def test_reserved_host_never_claims_another_output(self):
        out = self.root / 'reserved'
        out.mkdir()
        with abba.host_lock(), self.assertRaises((RuntimeError, OSError)):
            pair.run_pair(exe=self.exe, out_dir=out)
        self.assertEqual(list(out.iterdir()), [])
        self.assertFalse(self.events())
        self.assertFalse(self.queries)


if __name__ == '__main__':
    unittest.main()
