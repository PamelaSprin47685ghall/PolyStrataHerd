#!/usr/bin/env python3
"""Independently verify every Marlin sidecar index and scale against source GGUF."""
import argparse
import json
import mmap
from pathlib import Path

import numpy as np
from quantize_mmproj import Header
from convert_marlin import digest_file, inspect


def decode(blob, entry):
    k, n = entry['padded_k'], entry['padded_n']
    words = np.frombuffer(blob, '<u4', k*n//8, entry['packed_offset'])
    # Construct the inverse using scalar Marlin lane coordinates, not encoder reshape.
    inverse = np.empty(1024, dtype=np.intp)
    order = (0, 2, 4, 6, 1, 3, 5, 7)
    for lane in range(32):
        for tile in range(4):
            for i, t in enumerate(order):
                b, r = divmod(t, 4)
                row = 2*(lane % 4) + (r % 2) + (8 if r >= 2 else 0)
                source = 256*tile + 16*row + lane//4 + 8*b
                inverse[source] = (lane*4 + tile)*8 + i
    codes = np.empty((k, n), dtype=np.uint8)
    for kt in range(k//16):
        tile_words = words[kt*(n*2):(kt+1)*(n*2)]
        shifts = np.arange(8, dtype=np.uint32)*4
        unpacked = ((tile_words[:, None] >> shifts) & 15).astype(np.uint8).reshape(-1, 1024)
        tiles = unpacked[:, inverse].reshape(n//16, 16, 16)
        codes[kt*16:(kt+1)*16] = tiles.transpose(1, 0, 2).reshape(16, n)
    encoded_scales = np.frombuffer(blob, '<f2', k//128*n, entry['scale_offset']).reshape(-1, 64)
    # Encoder stores element (column*8+row) at (row*8+column).
    scales = encoded_scales.reshape(-1, 8, 8).transpose(0, 2, 1).reshape(k//128, n).copy()
    return codes, scales


def verify(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['format'] != 'herd-marlin-int4-group128-v1' or manifest['not_gguf_or_q4_k_m'] is not True:
        raise ValueError('wrong format')
    paths = [Path(s['path']) for s in manifest['sources']]
    family, shards, expected = inspect(paths)
    if family != manifest['family'] or shards != manifest['sources']:
        raise ValueError('source shard or tensor inventory changed')
    if digest_file(directory / 'weights.bin') != manifest['weights_sha256']:
        raise ValueError('packed payload checksum mismatch')
    retained = manifest.get('retained', [])
    if len(set(retained)) != len(retained) or not set(retained) <= expected:
        raise ValueError('invalid retained tensor inventory')
    expected -= set(retained)
    entries = manifest['matrices']
    if len(entries) != len(expected) or {e['name'] for e in entries} != expected:
        raise ValueError('output tensor inventory mismatch')
    by_name = {e['name']: e for e in entries}
    cursor = 0
    for e in entries:
        k, n = e['k'], e['n']
        kp, npad = (k+127)//128*128, (n+127)//128*128
        if (e['padded_k'], e['padded_n'], e['packed_offset'], e['packed_bytes'], e['scale_offset'], e['scale_bytes']) != (kp, npad, cursor, kp*npad//2, cursor+kp*npad//2, kp//128*npad*2):
            raise ValueError(f"bad layout: {e['name']}")
        cursor += kp*npad//2 + kp//128*npad*2
    if cursor != (directory / 'weights.bin').stat().st_size:
        raise ValueError('unexpected payload length')
    with (directory / 'weights.bin').open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        for shard in shards:
            with open(shard['path'], 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                h = Header(data)
                for t in shard['tensors']:
                    if t['name'] not in expected:
                        continue
                    e = by_name[t['name']]
                    if t['shape'] != [e['k'], e['n']] or t['type'] not in (0, 1, 30):
                        raise ValueError(f"source dimensions/type mismatch: {t['name']}")
                    k, n, kp, npad = e['k'], e['n'], e['padded_k'], e['padded_n']
                    raw = np.frombuffer(data, {0:'<f4', 1:'<f2', 30:'<u2'}[t['type']], k*n, h.payload+t['offset'])
                    values = (raw.astype('<u4') << 16).view('<f4') if t['type'] == 30 else raw.astype('<f4')
                    del raw
                    source = np.zeros((kp, npad), dtype=np.float32)
                    source[:k, :n] = values.reshape(n, k).T
                    codes, scales = decode(blob, e)
                    grouped = source.reshape(kp//128, 128, npad)
                    expected_scales = (np.max(np.abs(grouped), axis=1)/7).astype('<f2')
                    if not np.array_equal(scales, expected_scales):
                        raise ValueError(f"scale mismatch: {t['name']}")
                    expected_codes = (np.clip(np.rint(grouped / np.where(expected_scales > 0, expected_scales, 1).astype('f4')[:, None, :]), -8, 7).astype('i1') + 8).reshape(kp, npad)
                    if not np.array_equal(codes, expected_codes):
                        raise ValueError(f"packed index mismatch: {t['name']}")
                    del codes, scales, expected_codes, grouped, source, values
                    print(t['name'], 'OK', flush=True)
    print(f'{family}: {len(entries)} matrices verified, sha256 {manifest["weights_sha256"]}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    verify(p.parse_args().directory)


if __name__ == '__main__':
    main()
