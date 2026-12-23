"""CPU-only checks of the MUSA admission and transfer probe. No driver access."""

import ctypes as c
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import musa_load_probe as probe


class Runtime:
    """Use actual buffers, but defer async transfers until stream synchronization."""

    def __init__(self):
        self.gpu = None
        self.log = b''
        self.boot = 'boot-a'
        self.calls = []
        self.buffers = {}
        self.pending = []
        self.copies = []
        self.stream = None
        self.after = lambda name: 0
        self.before_drain = lambda name, direction: 0
        self.corrupt = None

    def __getattr__(self, name):
        if not name.startswith('musa'):
            raise AttributeError(name)

        def invoke(*args):
            if name == 'musaSetDevice':
                self.gpu = args[0]
            self.calls.append((self.gpu, name))
            if name == 'musaMemGetInfo':
                for out, size in zip(args, (14196, 16335)):
                    out._obj.value = size << 20
            elif name in ('musaMalloc', 'musaMallocHost', 'musaHostAlloc'):
                out, n, *flags = args
                buf = c.create_string_buffer(n)
                out._obj.value = addr = c.addressof(buf)
                self.buffers[addr] = (buf, name, flags)
            elif name == 'musaHostGetDevicePointer':
                out, p, flags = args
                assert flags == 0 and self.buffers[p.value][2] == [3]
                out._obj.value = p.value
            elif name == 'musaStreamCreateWithFlags':
                out, flags = args
                assert flags == 1 and self.stream is None
                out._obj.value = self.stream = 37
            elif name == 'musaMemset':
                p, val, n = args
                assert self.kind(p, n) == 'musaMalloc'
                c.memset(p, val, n)
            elif name in ('musaMemcpy', 'musaMemcpyAsync'):
                dst, src, n, direction, *streams = args
                assert direction in (1, 2)
                device, host = (dst, src) if direction == 1 else (src, dst)
                kind = self.kind(host, n)
                assert self.kind(device, n) == 'musaMalloc' and kind != 'musaMalloc'
                self.copies.append((self.gpu, kind, n, direction, bool(streams)))
                if streams:
                    assert streams[0].value == self.stream and kind != 'pageable'
                    self.pending.append((dst, src, n, direction))
                else:
                    self.transfer(dst, src, n, direction)
            elif name in ('musaDeviceSynchronize', 'musaStreamSynchronize'):
                if args:
                    assert args[0].value == self.stream
                if self.pending:
                    rc = self.before_drain(name, self.pending[0][3])
                    if rc:
                        return rc
                for copy in self.pending:
                    self.transfer(*copy)
                self.pending.clear()
            elif name == 'musaStreamDestroy':
                assert not self.pending and args[0].value == self.stream
                self.stream = None
            elif name in ('musaFree', 'musaFreeHost'):
                assert not self.pending
                _, kind, _ = self.buffers.pop(args[0].value)
                assert (kind == 'musaMalloc') == (name == 'musaFree')
            elif name != 'musaSetDevice':
                raise AssertionError(name)
            return self.after(name)
        return invoke

    def kind(self, p, n):
        for start, (buf, kind, _) in self.buffers.items():
            if start <= p.value < start + len(buf):
                assert 0 < n <= start + len(buf) - p.value
                return kind
        return 'pageable'

    def transfer(self, dst, src, n, direction):
        if self.corrupt == ('noop', direction):
            return
        c.memmove(dst, src, n)
        if self.corrupt == ('tail', direction):
            c.c_ubyte.from_address(dst.value + n - 1).value ^= 1


class ProbeChecks(unittest.TestCase):
    def setUp(self):
        guards = contextlib.ExitStack()
        self.addCleanup(guards.close)
        guards.enter_context(mock.patch.object(probe.abba, 'HOST_LOCK',
                                                f'\0probe-test-{id(self)}-{os.getpid()}'.encode(), create=True))
        self.history = guards.enter_context(mock.patch.object(probe.abba, 'kernel_history', return_value=b'', create=True))

    def test_busy_host_does_not_write_to_owners_empty_directory(self):
        with tempfile.TemporaryDirectory() as out, probe.abba.host_lock(), \
                mock.patch.object(probe, '_runtime') as runtime, contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(probe.main(['--out-dir', out]), 0)
            runtime.assert_not_called()
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_journal_only_failure_prevents_runtime_load(self):
        for record in (b'kern :err : prior error', b'kern :warn : WARNING: rwsem.h:81 at find_vma',
                       PermissionError('journal inaccessible')):
            with self.subTest(record=record):
                self.history.side_effect = [record]
                lib = Runtime()
                self.collect(lib)
                self.assertFalse(lib.calls)

    def collect(self, lib, case='all', *, ok=False, log=None, retained=False, first_warning=None):
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(probe, 'SIZES', (4096, 8192)), \
                mock.patch.object(probe.abba, '_check_idle'), \
                mock.patch.object(probe.abba, 'boot_id', side_effect=lambda: lib.boot), \
                mock.patch.object(probe.abba, 'kernel_log', side_effect=log or (lambda: lib.log)), \
                mock.patch.object(probe, '_runtime', return_value=lib) as runtime, \
                contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            rc = probe.main(['--out-dir', out, '--case', case])
            report = json.loads((Path(out) / 'summary.json').read_text())
            self.assertEqual(rc, 0 if ok else 1, report.get('error'))
            self.assertIs(report['ok'], ok)
            if not lib.calls:
                runtime.assert_not_called()
            if first_warning is not None:
                self.assertEqual((Path(out) / 'kernel.changed').read_bytes(), first_warning)
            if retained:
                self.assertFalse(ok)
                self.assertEqual(len(lib.pending), 1)
                self.assertCountEqual([row[1] for row in lib.buffers.values()],
                                      ['musaMalloc', 'musaMallocHost', 'musaMallocHost'])
                self.assertEqual(lib.stream, 37)
            else:
                self.assertFalse(lib.pending)
                self.assertFalse(lib.buffers)
                self.assertIsNone(lib.stream)
            return report

    def test_round_trips_both_devices_and_sizes(self):
        lib = Runtime()
        self.collect(lib, ok=True)
        for gpu in (0, 1):
            for n in (4096, 8192):
                for d in (1, 2):
                    self.assertIn((gpu, 'pageable', n, d, False), lib.copies)
                    self.assertIn((gpu, 'musaMallocHost', n, d, False), lib.copies)
                    self.assertIn((gpu, 'musaHostAlloc', n, d, False), lib.copies)
                    self.assertIn((gpu, 'musaMallocHost', n, d, True), lib.copies)
            self.assertIn((gpu, 'musaHostGetDevicePointer'), lib.calls)

    def test_baseline_or_permission_failure_precedes_runtime(self):
        for fault in (b'WARNING: rwsem.h:81 at find_vma', b'kern :err : unknown', PermissionError('denied')):
            with self.subTest(fault=fault):
                lib = Runtime()
                self.collect(lib, log=[fault] if isinstance(fault, Exception) else lambda: fault)
                self.assertFalse(lib.calls)

    def test_successful_allocation_then_warning_or_boot_change(self):
        for api, case in (('musaMalloc', 'pageable'), ('musaMallocHost', 'pinned'), ('musaHostAlloc', 'mapped')):
            with self.subTest(api=api):
                lib = Runtime()

                def after(name):
                    if name == api:
                        if api == 'musaMalloc':
                            lib.boot = 'boot-b'
                        else:
                            lib.log = b'WARNING: find_vma'
                    return 0

                lib.after = after
                report = self.collect(lib, case)
                self.assertIn(api, report['failed_stage'])
                self.assertFalse(lib.copies)
                self.assertEqual(lib.calls.count((0, api)), 1)

    def test_corruption_and_noop_copies_never_pass(self):
        for error in ('tail', 'noop'):
            for direction in (1, 2):
                with self.subTest(error=error, direction=direction):
                    lib = Runtime()
                    lib.corrupt = (error, direction)
                    report = self.collect(lib, 'pageable')
                    self.assertIn('gpu0/pageable/4096', report['failed_stage'])
                    self.assertEqual({row[0] for row in lib.copies}, {0})

    def test_gpu1_only_d2h_failure(self):
        lib = Runtime()
        lib.after = lambda name: 18 if name == 'musaMemcpy' and lib.gpu == 1 and lib.copies[-1][3] == 2 else 0
        report = self.collect(lib, 'pageable')
        self.assertIn('gpu1/pageable/4096/musaMemcpy.D2H', report['failed_stage'])
        self.assertIn((0, 'pageable', 8192, 2, False), lib.copies)

    def test_inflight_warning_forces_sync_before_free(self):
        lib = Runtime()

        def after(name):
            if name == 'musaMemcpyAsync':
                lib.log = b'WARNING: transfer'
            return 0

        lib.after = after
        report = self.collect(lib, 'async')
        self.assertIn('musaMemcpyAsync', report['failed_stage'])
        self.assertEqual(len(lib.copies), 1)
        self.assertIn((0, 'musaStreamSynchronize'), lib.calls)

    def test_inflight_drain_failures(self):
        # A nonzero enqueue status does not establish that DMA never started.
        for direction, fault, drain in product((1, 2), ('warn', 'submit', 'sync'), (0, 21, 'exception')):
            with self.subTest(direction=direction, fault=fault, drain=drain):
                lib = Runtime()
                warning = b'WARNING: transfer' if fault == 'warn' else None

                def after(name):
                    if name == 'musaMemcpyAsync' and lib.copies[-1][3] == direction:
                        if warning:
                            lib.log = warning
                        if fault == 'submit':
                            return 17
                    return 0

                def before_drain(name, pending_direction):
                    if pending_direction != direction:
                        return 0
                    lib.log = b''  # A transient WARN must survive log recovery.
                    if name == 'musaStreamSynchronize':
                        return 19
                    if drain == 'exception':
                        raise RuntimeError('device drain exception')
                    return drain

                lib.after = after
                lib.before_drain = before_drain
                report = self.collect(lib, 'async', retained=bool(drain), first_warning=warning)
                api = 'musaStreamSynchronize' if fault == 'sync' else 'musaMemcpyAsync'
                label = 'H2D' if direction == 1 else 'D2H'
                self.assertEqual(report['failed_stage'], f'gpu0/async/4096/{api}.{label}')
                self.assertIn({'warn': 'kernel log changed', 'submit': '17', 'sync': '19'}[fault],
                              report['error'])
                self.assertEqual(lib.copies, [(0, 'musaMallocHost', 4096, d, True)
                                              for d in range(1, direction + 1)])
                tail = lib.calls[lib.calls.index((0, 'musaMemcpyAsync')):]
                expected = ['musaMemcpyAsync', 'musaStreamSynchronize'] * direction + ['musaDeviceSynchronize']
                if not drain:
                    expected += ['musaStreamDestroy', 'musaFreeHost', 'musaFreeHost', 'musaFree']
                self.assertEqual(tail, [(0, name) for name in expected])
                cleanup = '\n'.join(report['cleanup_errors'])
                if fault != 'sync':
                    self.assertRegex(cleanup, r'musaStreamSynchronize.*19')
                if drain:
                    self.assertRegex(cleanup, rf'musaDeviceSynchronize.*{drain}')
                    self.assertIn('until process exit', cleanup)

    def test_completed_stream_warning_stops_without_another_drain(self):
        lib = Runtime()
        warning = b'WARNING: stream complete'

        def after(name):
            if name == 'musaStreamSynchronize':
                lib.log = warning
            return 0

        lib.after = after
        report = self.collect(lib, 'async', first_warning=warning)
        self.assertEqual(report['failed_stage'], 'gpu0/async/4096/musaStreamSynchronize.H2D')
        self.assertEqual(len(lib.copies), 1)
        self.assertEqual(lib.calls.count((0, 'musaDeviceSynchronize')), 1)  # memset only
        self.assertEqual(lib.calls.count((0, 'musaStreamSynchronize')), 1)

    def test_delayed_error_survives_cleanup_failure(self):
        lib = Runtime()
        lib.after = lambda name: {'musaStreamSynchronize': 19, 'musaFreeHost': 23}.get(name, 0)
        report = self.collect(lib, 'async')
        self.assertIn('musaStreamSynchronize', report['failed_stage'])
        self.assertIn('19', report['error'])
        self.assertIn('musaFreeHost', str(report['cleanup_errors']))
        self.assertTrue(lib.copies)
        self.assertEqual({row[0] for row in lib.copies}, {0})

    def test_release_failure_stops_next_case(self):
        lib = Runtime()
        lib.after = lambda name: 24 if name == 'musaFreeHost' else 0
        report = self.collect(lib, 'pinned')
        self.assertIn('musaFreeHost', str((report['failed_stage'], report['cleanup_errors'])))
        self.assertTrue(lib.copies)
        self.assertEqual({row[0] for row in lib.copies}, {0})


    def test_static_boot_noise_passes_but_fault_blocks(self):
        n = b"kern  :err   : [    0.550455] virt/tdx: TDX not supported by the host platform\nkern  :warn  : [    2.626264] mtgpu: loading out-of-tree module taints kernel.\nkern  :err   : [    3.436073] EDAC sbridge: CPU SrcID #0, Ha #0, Channel #0 has DIMMs, but ECC is disabled\nkern  :err   : [    3.436077] EDAC sbridge: Couldn't find mci handler\nkern  :err   : [    3.436079] EDAC sbridge: Failed to register device with error -19.\nkern  :warn  : [    3.439341] workqueue: mtgpu-wq is using neither WQ_PERCPU or WQ_UNBOUND. Setting WQ_PERCPU.\nkern  :warn  : [    3.439343] WARNING: kernel/workqueue.c:5938 at __alloc_workqueue+0x6b1/0x730\nkern  :warn  : [    3.440307]  MTGPUDriverInit+0x92/0xd0 [mtgpu 4f7ae3e5]\nkern  :warn  : [    3.440721]  mtgpu_driver_init+0x168/0xff0 [mtgpu 4f7ae3e5]\nkern  :warn  : [    3.440992] ---[ end trace 0000000000000000 ]---\n"
        with mock.patch.object(probe.abba, 'kernel_history', return_value=n):
            lib = Runtime(); lib.log = n
            self.collect(lib, 'pinned', ok=True)
            lib2 = Runtime(); lib2.log = n.replace(b'MTGPUDriverInit+', b'mtgpu_bo_from_userptr_ioctl+')
            self.collect(lib2, 'pinned', ok=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
