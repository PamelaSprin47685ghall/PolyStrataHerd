#!/usr/bin/env python3
"""CPU-only checks. Add --routes DIR to verify the private three-rank capture."""

import argparse
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import rocm_tp3_toss_build as build


HERE = Path(__file__).resolve().parent
NAMES = [f'r4_{i}.bin' for i in range(3)]
RECORD = struct.Struct('<1302i')


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def reference(root):
    receipt = (root / 'RECEIPT').read_bytes()
    require(sha256(receipt).hexdigest() == '17cfbc22da1116ba831ae240ae251cc3da721ba3b0ea39ec0ec1f2e224be8b10',
            'unrecognized capture')
    hashes = {name: h for h, name in map(str.split, receipt.decode().splitlines())}
    data = [(root / name).read_bytes() for name in NAMES]
    for name, blob in zip(NAMES, data):
        require(len(blob) == 335 * RECORD.size and sha256(blob).hexdigest() == hashes[name], 'unverified rank file')
    masks = bytearray()
    for beat, records in enumerate(zip(*(RECORD.iter_unpack(blob) for blob in data))):
        for rank, record in enumerate(records):
            require(record[:2] == (rank, beat) and record[2:22] == records[0][2:22], 'misaligned rows')
        for layer in range(40):
            for row in range(4):
                start = 22 + 32 * layer + 8 * row
                mask = [0, 0, 0]
                unique = set()
                for k in range(8):
                    values = [record[start + k] for record in records]
                    eid = max(values)
                    owner = (eid - 1) % 3
                    require(0 <= eid < 256 and values.count(-1) == 2 and values[owner] == eid, 'wrong owner')
                    unique.add(eid)
                    mask[owner] |= 1 << k
                require(len(unique) == 8, 'duplicate expert')
                if beat and 1 <= layer <= 38:
                    masks.extend(mask)
    require(sha256(masks).hexdigest() == '7d2fb8d0f0f6962b30354722a05a83dcc2542a67e05ed53db8fb92e28a2a4ac1',
            'window or packing mismatch')
    actual = build.route_masks(root)
    require(isinstance(actual, bytes) and actual == masks, 'export does not match the capture')
    return data, bytes(masks)


def rejected(tmp, data):
    # Never edit or link the originals. Change even excluded coordinates:
    # selecting the right window does not authenticate a different recording.
    bad = tmp / 'invalid'
    bad.mkdir()
    size = RECORD.size

    def corrupt(src, word):
        out = bytearray(src)
        out[4 * word] ^= 1
        return out

    a, b, c = data
    cases = {'missing': (a, b, None), 'truncated': (a, b[:-4], c), 'trailing': (a, b, c + b'\0')}
    if a != b:
        cases.update({
            'swapped ranks': (c, b, a), 'duplicate rank': (a, a, c),
            'swapped beats': (a, b[size:2*size] + b[:size] + b[2*size:], c),
            'different coordinate': (a, b, corrupt(c, 21 + 334 * 1302)),
            'warmup': (corrupt(a, 22 + 32), b, c), 'boundary': (a, corrupt(b, 1302 + 22), c),
            'timed': (a, b, corrupt(c, 334 * 1302 + 22 + 38 * 32 + 31)),
        })
    for name, files in cases.items():
        for path, blob in zip(NAMES, files):
            target = bad / path
            if blob is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(blob)
        for flag, out in [('--headers', tmp / 'headers'), ('--build', tmp / 'unpublished')]:
            # No compiler in PATH. Rejection must occur before any compiler call.
            result = subprocess.run([sys.executable, '-B', build.__file__, flag, out, '--routes', bad],
                                    env={'PATH': ''}, capture_output=True)
            require(result.returncode == 2 and b'hipcc' not in result.stderr and
                    b'unrecognized arguments' not in result.stderr, f'{name}: invalid refusal')
            require(not (tmp / 'unpublished').exists() and not any((tmp / 'headers').iterdir()),
                    f'{name}: output published')
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path)
    root = parser.parse_args().routes
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        headers = tmp / 'headers'
        headers.mkdir()
        compiler = ['c++', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-fsanitize=undefined',
                    '-fno-sanitize-recover=all', HERE / 'rocm_tp3_toss_routes_test.cpp', '-o', tmp / 'check']
        data, masks = reference(root) if root is not None else ([bytes(335 * RECORD.size)] * 3, b'')
        count = rejected(tmp, data)
        if root is not None:
            subprocess.run([sys.executable, '-B', build.__file__, '--headers', headers, '--routes', root], check=True)
            compiler += ['-DTEST_RECORDED', '-I', headers]
        subprocess.run(compiler, check=True)
        subprocess.run([tmp / 'check'], input=masks, check=True)
        print(f'PASS: host fixture; {count} invalid inputs x 2 entry points; recorded mask bytes={len(masks)}')


if __name__ == '__main__':
    main()
