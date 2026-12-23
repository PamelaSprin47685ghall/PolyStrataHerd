#!/usr/bin/env python3
"""Run the X101/X102 two-node comparison on both admitted S80s, one at a time.

Use a reviewed pair binary after transfer diagnostics. A successful report
certifies the pair only, not the WO consumer or end-to-end decode speed.
"""

import argparse
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

import xiyou_x101_abba as abba
from xiyou_combined512_runner import BASE_ENV, _md5_file, _write_artifact, build_engine_env


ROW = re.compile(rb'gpu=([01]) sigmoid=([01]) mask=([0-3]) parity=ok '
                 rb'x101_us=(\d+\.\d{3}) x102_us=(\d+\.\d{3}) saved_us=(-?\d+\.\d{3})\n')


def _result(line, gpu, sigmoid, mask):
    match = ROW.fullmatch(line)
    if not match or tuple(map(int, match.groups()[:3])) != (gpu, sigmoid, mask):
        raise ValueError(f'expected GPU {gpu}, sigmoid={sigmoid}, mask={mask}: {line!r}')
    before, after, saved = map(float, match.groups()[3:])
    # The child rounds all three values separately to the nearest 0.001 us.
    if (not all(map(math.isfinite, (before, after, saved))) or min(before, after) <= 0
            or abs(before - after - saved) > 0.0015):
        raise ValueError(f'invalid pair timing: {line!r}')
    return dict(sigmoid=sigmoid, mask=mask, x101_us=before, x102_us=after, saved_us=saved)


def _measure(binary, gpu, env, dest, guard, record):
    # Keep stderr off the protocol pipe, including during driver teardown.
    with (dest / f'gpu{gpu}.stdout').open('wb') as log, (dest / f'gpu{gpu}.stderr').open('wb') as err:
        proc = subprocess.Popen([binary, str(gpu), '--guarded'], env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err)

        def read_line():
            line = proc.stdout.readline()
            log.write(line)
            return line

        def permit(stage):
            record['stage'] = stage
            if read_line() != f'CHECK {stage}\n'.encode():
                raise RuntimeError(f'GPU {gpu}: missing or out-of-order checkpoint {stage}')
            guard()
            proc.stdin.write(b'GO\n')
            proc.stdin.flush()

        with proc:
            try:
                permit('start')
                permit('inputs')
                for sigmoid in (0, 1):
                    for mask in range(4):
                        permit('capture')
                        # One replay per arm, then two ABBA pairs of 50 replays.
                        for _ in range(6):
                            for stage in ('measure', 'launch', 'download', 'compare'):
                                permit(stage)
                        record['rows'].append(_result(read_line(), gpu, sigmoid, mask))
                # Final EOF also rejects a child that waits for an unexpected extra reply.
                proc.stdin.close()
                if read_line():
                    raise RuntimeError(f'GPU {gpu}: unexpected output after final pair')
            finally:
                # EOF denies the next operation. Allow normal stream/graph cleanup,
                # never terminate a live GPU process on a guard or protocol error.
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                shutil.copyfileobj(proc.stdout, log)
                record['returncode'] = proc.wait()
        if proc.returncode:
            raise RuntimeError(f'GPU {gpu}: pair exit code {proc.returncode}')


def run_pair(*, exe, out_dir):
    binary = Path(exe).absolute()
    dest = Path(out_dir)
    with abba.host_lock():
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise ValueError('use a new or empty output directory')
        report = dict(ok=False, faster=False, exe=str(binary), devices=[])
        try:
            abba._check_idle()
            boot, baseline = abba.kernel_baseline(dest)
            driver = {k: v for k, v in abba.FAST.items() if k.startswith('MUSA_')}
            env = build_engine_env('native_mtp')
            for k in BASE_ENV:
                env.pop(k, None)
            env.update(driver)
            digest = _md5_file(binary)
            report.update(boot_id=boot, binary_md5=digest, driver=driver)

            def guard():
                abba.check_kernel(dest, boot, baseline)

            def idle():
                guard()
                abba.admit()
                if _md5_file(binary) != digest:
                    raise RuntimeError('pair executable changed')
                guard()

            idle()
            for gpu in (0, 1):
                record = dict(gpu=gpu, rows=[])
                report['devices'].append(record)
                try:
                    _measure(binary, gpu, env, dest, guard, record)
                except Exception:
                    # Check even on child failure. Preserve the first error if
                    # cleanup also emitted a warning. Never query VRAM then.
                    try:
                        guard()
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        record['cleanup_error'] = str(exc)
                    raise
                idle()
            report['faster'] = all(row['saved_us'] > 0 and row['x102_us'] < row['x101_us']
                                   for device in report['devices'] for row in device['rows'])
            report['ok'] = True
            return report
        except Exception as exc:
            report['error'] = str(exc)
            raise
        finally:
            _write_artifact(str(dest / 'summary.json'), report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = run_pair(exe=args.exe, out_dir=args.out_dir)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f'pair failed: {exc}', file=sys.stderr)
        return 1
    print(f"parity=ok faster={report['faster']}")
    return 0 if report['faster'] else 2


if __name__ == '__main__':
    sys.exit(main())
