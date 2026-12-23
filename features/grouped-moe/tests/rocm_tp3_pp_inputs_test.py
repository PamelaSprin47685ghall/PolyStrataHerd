#!/usr/bin/env python3
"""CPU only: distinguish the signed two-request recording from a valid reorder."""

import argparse
import os
from pathlib import Path
from struct import Struct, pack_into
import subprocess
import tempfile


SOURCE = Path(__file__).with_name('rocm_tp3_r8_replay.hip')
HEADER = Struct('<5i')


def swapped(blob):
    # Keep both complete request bodies, valid ranks, offsets, slot ownership,
    # and the original file length. Relabel the two request ordinals only.
    start = end = 0
    for _ in range(80):
        _, _, _, n, valid = HEADER.unpack_from(blob, end)
        end += HEADER.size + (8 * n + 257 + 2 * valid) * 4
    out = bytearray(len(blob))
    for request, (lo, hi) in enumerate(((end, len(blob)), (0, end))):
        while lo < hi:
            _, _, _, n, valid = HEADER.unpack_from(blob, lo)
            count = HEADER.size + (8 * n + 257 + 2 * valid) * 4
            out[start:start + count] = blob[lo:lo + count]
            pack_into('<i', out, start + 4, request)
            lo += count
            start += count
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True)
    root = parser.parse_args().routes
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        shape, paired = tmp / 'shape', tmp / 'paired'
        compiler = [os.environ.get('CXX', 'c++'), '-x', 'c++', '-std=c++20', '-O2', '-Wall', '-Wextra',
                    '-Werror', '-DREPLAY_HOST_ONLY', SOURCE]
        subprocess.run([*compiler, '-o', shape], check=True)
        subprocess.run([*compiler, '-DTP3_PP_PAIRED', '-lcrypto', '-o', paired], check=True)
        subprocess.run([paired, '--check', root], check=True)

        def refuse(reason):
            result = subprocess.run([paired, '--check', tmp], capture_output=True)
            if result.returncode != 1 or reason not in result.stderr or b'INPUT_OK' in result.stdout:
                raise RuntimeError(f'unexpected refusal for {reason!r}')

        names = [f'pp{i}.bin' for i in range(3)]
        for name in names:
            (tmp / name).write_bytes(swapped((root / name).read_bytes()))
        subprocess.run([shape, '--check', tmp], check=True, stdout=subprocess.DEVNULL)
        refuse(b'wrong paired PP recording')
        for name in names:
            dest = tmp / name
            data = (root / name).read_bytes()
            dest.write_bytes(data[:-1])
            refuse(b'recording size mismatch')
            dest.write_bytes(data + b'X')
            refuse(b'recording size mismatch')
            dest.write_bytes(data)
            with dest.open('r+b') as out:
                out.seek(-1, os.SEEK_END)
                out.write(bytes([data[-1] ^ 1]))
            refuse(b'wrong paired PP recording')
            dest.write_bytes(data)
        (tmp / names[0]).replace(tmp / names[1])
        (tmp / names[0]).write_bytes((root / names[1]).read_bytes())
        refuse(b'recording size mismatch')
        print('PASS: valid request swap, rank swap and three ranks x short/long/bit flip rejected')


if __name__ == '__main__':
    main()
