"""Isolate the MUSA host transfers used before READY, without loading the model.

Use a new --out-dir on an idle, admitted S80 pair. --case selects one path
or all of them. A stage is the first observation of a failure, not necessarily
its cause. An asynchronous error may surface at the following synchronization.
"""

import argparse
import ctypes as c
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import xiyou_x101_abba as abba

# 32 U4 experts: two 2048x512 projections and one 512x2048, with per-row
# scale + sum and 256 bytes of padding per slot (musa_fill_expert_cache).
EXPERT_BATCH = 32 * (3 * (2048 * 512 // 2) + (2 * 512 + 2048) * 8 + 256)
SIZES = (4096, 1 << 20, EXPERT_BATCH)
CASES = ('pageable', 'pinned', 'mapped', 'async')
H2D, D2H = 1, 2
PORTABLE, MAPPED, NONBLOCKING = 1, 2, 1
VRAM_MIB = (14196, 16335)
PAD = 64
GUARD = b'\xa7' * PAD


def _runtime():
    lib = c.CDLL('/usr/local/musa/lib/libmusart.so')
    ptr, size = c.c_void_p, c.c_size_t
    out = c.POINTER(ptr)
    copy = (ptr, ptr, size, c.c_int)
    for name, args in {
        'musaSetDevice': (c.c_int,),
        'musaMemGetInfo': (c.POINTER(size), c.POINTER(size)),
        'musaMalloc': (out, size), 'musaFree': (ptr,),
        'musaMemset': (ptr, c.c_int, size), 'musaDeviceSynchronize': (),
        'musaMallocHost': (out, size), 'musaFreeHost': (ptr,),
        'musaHostAlloc': (out, size, c.c_uint),
        'musaHostGetDevicePointer': (out, ptr, c.c_uint),
        'musaStreamCreateWithFlags': (out, c.c_uint),
        'musaStreamDestroy': (ptr,), 'musaStreamSynchronize': (ptr,),
        'musaMemcpy': copy, 'musaMemcpyAsync': (*copy, ptr),
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = c.c_int
    return lib


class Probe:
    def __init__(self, dest, report):
        self.dest = dest
        self.report = report
        self.stage = 'admission'
        self.prefix = ''
        self.dma_pending = False
        self.rng = random.Random(101)

    def guard(self):
        abba.check_kernel(self.dest, self.report['boot_id'], self.baseline)

    def call(self, name, *args, part='', release=None, cleanup=False):
        stage = self.prefix + name + part
        if not cleanup:
            self.stage = stage
            # Draining a submitted transfer is mandatory even if an asynchronous
            # warning arrives between enqueue and synchronization.
            if name != 'musaStreamSynchronize':
                self.guard()
        step = {'stage': stage, 'cleanup': cleanup}
        self.report['steps'].append(step)
        print(stage, flush=True)
        # A failed submit can still have queued work. A pre-submit guard
        # failure, in contrast, must not start any new runtime operation.
        if name == 'musaMemcpyAsync':
            self.dma_pending = True
        rc = getattr(self.lib, name)(*args)
        step['rc'] = rc
        # The return code proves completion even if the next log check fails.
        if not rc and name in ('musaStreamSynchronize', 'musaDeviceSynchronize'):
            self.dma_pending = False
        # Own a successful allocation before checking for an rc=0 driver WARN.
        if not rc and release is not None:
            stack, free, ptr = release
            if not ptr.value:
                raise RuntimeError('successful allocation returned null')
            stack.callback(self.release, free, ptr)
        if not cleanup or not (self.dest / 'kernel.changed').exists():
            try:
                self.guard()
            except Exception as exc:
                step['kernel_error'] = str(exc)
                if not rc:
                    raise
        if rc:
            raise RuntimeError(f'{name} returned {rc}')

    def release(self, name, *args):
        # ExitStack must drain all resources without replacing the first error.
        try:
            self.call(name, *args, cleanup=True)
        except Exception as exc:
            self.report['cleanup_errors'].append(f'{self.prefix}{name}: {exc}')

    def _copy_async(self, stack, stream, target, source, size, direction, label):
        try:
            self.call('musaMemcpyAsync', target, source, size, direction, stream, part=label)
        except BaseException:
            if self.dma_pending:
                self.release('musaStreamSynchronize', stream)
            raise
        else:
            self.call('musaStreamSynchronize', stream, part=label)
        finally:
            if self.dma_pending:
                # Disarm frees before the last drain: it may itself be interrupted.
                resources = stack.pop_all()
                self.release('musaDeviceSynchronize')
                if self.dma_pending:
                    self.report['cleanup_errors'].append(
                        f'{self.prefix}DMA completion unconfirmed; retaining stream, device and host buffers '
                        'until process exit')
                else:
                    resources.close()

    def allocate(self, stack, name, free, *args):
        ptr = c.c_void_p()
        self.call(name, c.byref(ptr), *args, release=(stack, free, ptr))
        return ptr

    def check_vram(self, phase):
        for gpu in (0, 1):
            self.prefix = f'gpu{gpu}/{phase}/'
            self.call('musaSetDevice', gpu)
            free, total = c.c_size_t(), c.c_size_t()
            self.call('musaMemGetInfo', c.byref(free), c.byref(total))
            result = (free.value >> 20, total.value >> 20)
            self.report['steps'][-1]['mib'] = result
            if result != VRAM_MIB:
                raise RuntimeError(f'unexpected VRAM: {result}')

    def transfer(self, stack, mode, n):
        extent = n + 2 * PAD
        dev = self.allocate(stack, 'musaMalloc', 'musaFree', extent)
        self.call('musaMemset', dev, GUARD[0], extent)
        self.call('musaDeviceSynchronize')
        if mode == 'pageable':
            buffers = [c.create_string_buffer(extent) for _ in range(2)]
            src, dst = (c.cast(buf, c.c_void_p) for buf in buffers)
        elif mode == 'mapped':
            src, dst = (self.allocate(stack, 'musaHostAlloc', 'musaFreeHost', extent,
                                      PORTABLE | MAPPED) for _ in range(2))
            for ptr in (src, dst):
                alias = c.c_void_p()
                self.call('musaHostGetDevicePointer', c.byref(alias), ptr, 0)
                if not alias.value:
                    raise RuntimeError('null device mapping')
        else:
            src, dst = (self.allocate(stack, 'musaMallocHost', 'musaFreeHost', extent) for _ in range(2))
        data = self.rng.randbytes(n)
        c.memset(src, 0x5a, extent)
        c.memmove(src.value + PAD, data, n)
        c.memset(dst, 0, extent)
        stream = None
        if mode == 'async':
            stream = self.allocate(stack, 'musaStreamCreateWithFlags', 'musaStreamDestroy', NONBLOCKING)
        for direction, target, source, size, label in (
                (H2D, c.c_void_p(dev.value + PAD), c.c_void_p(src.value + PAD), n, '.H2D'),
                (D2H, c.c_void_p(dst.value + PAD), c.c_void_p(dev.value + PAD), n, '.D2H')):
            if stream is None:
                self.call('musaMemcpy', target, source, size, direction, part=label)
            else:
                self._copy_async(stack, stream, target, source, size, direction, label)
        self.stage = self.prefix + 'verify'
        received = memoryview((c.c_ubyte * extent).from_address(dst.value)).cast('B')
        if (received[:PAD] != bytes(PAD) or received[-PAD:] != bytes(PAD)
                or received[PAD:-PAD] != data):
            raise RuntimeError('transfer or host guard mismatch')
        # Verify the device red zones separately. Both measured copies above
        # must have exactly the requested byte count, not n + padding.
        for offset, label in ((0, '.prefix'), (PAD + n, '.suffix')):
            target = c.c_void_p(dst.value + offset)
            self.call('musaMemcpy', target, c.c_void_p(dev.value + offset), PAD, D2H, part=label)
            if c.string_at(target, PAD) != GUARD:
                raise RuntimeError('device guard mismatch')

    def run(self, modes):
        abba._check_idle()
        self.report['boot_id'], self.baseline = abba.kernel_baseline(self.dest)
        self.stage = 'runtime'
        self.lib = _runtime()
        self.check_vram('before')
        for gpu in (0, 1):
            self.prefix = f'gpu{gpu}/'
            self.call('musaSetDevice', gpu)
            for mode in modes:
                for n in SIZES:
                    self.prefix = f'gpu{gpu}/{mode}/{n}/'
                    self.stage = self.prefix + 'admission'
                    abba._check_idle()
                    with ExitStack() as resources:
                        self.transfer(resources, mode, n)
                    if self.report['cleanup_errors']:
                        self.stage = self.report['cleanup_errors'][0].split(':')[0]
                        raise RuntimeError(self.report['cleanup_errors'][0])
        self.check_vram('after')
        self.stage = 'final'
        abba._check_idle()
        self.guard()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--case', choices=(*CASES, 'all'), default='all')
    args = parser.parse_args(argv)
    try:
        with abba.host_lock():
            return _collect(args.out_dir, args.case)
    except OSError as exc:
        print(f'admission: {exc}', file=sys.stderr)
        return 1


def _collect(dest, case):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        print('use a new or empty output directory', file=sys.stderr)
        return 1
    report = dict(ok=False, case=case, steps=[], failed_stage=None, error=None, cleanup_errors=[])
    probe = Probe(dest, report)
    try:
        probe.run(CASES if case == 'all' else (case,))
        report['ok'] = True
    except Exception as exc:
        report.update(failed_stage=probe.stage, error=str(exc))
        print(f'{probe.stage}: {exc}', file=sys.stderr)
    finally:
        (dest / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
