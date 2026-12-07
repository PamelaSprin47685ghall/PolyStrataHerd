"""GPU regression for mixed QKV; pass BF16 mmproj, extended helper, upstream helper."""
import argparse
import mmap
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from quantize_mmproj import Header, SIZES


def fixture(src, dst, kinds, dense=False):
    with src.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data, dst.open('wb') as out:
        h = Header(data)
        out.write(data[:h.metadata_end])
        offset = 0
        rows = []
        for name, shape, kind, start in h.tensors:
            count = int(np.prod(shape))
            size = SIZES[kind][1] * count
            payload = None
            if name in kinds:
                kind = kinds[name]
                # Exact binary16 values, independent of production quantizers.
                lane = np.broadcast_to(np.arange(32, dtype=np.int16) % 13, (count // 32, 32)).copy()
                lane *= 1 if '_q.' in name else -1 if '_k.' in name else 2
                half = struct.pack('<e', 1 / 256)
                if dense or kind == 1:
                    payload = (lane / 256).astype('<f2').tobytes()
                    kind = 1
                elif kind == 8:
                    payload = b''.join(half + row.tobytes() for row in lane.astype('i1'))
                elif kind == 12:
                    # A positive Q/V lane has zero minimum; K uses -15/256.
                    q = lane[0].astype('i2') + (15 if '_k.' in name else 0)
                    minimum = 15 / 256 if '_k.' in name else 0
                    assert q.min() >= 0 and q.max() <= 15
                    payload = (half + struct.pack('<e', minimum) + bytes([1] * 8 + [17] * 4)
                               + bytes(q.astype('u1') | (q.astype('u1') << 4)) * 4) * (count // 256)
                else:
                    q = (lane[0] + 32).astype('u1')
                    lo = (q & 15) * 17
                    hi = (q >> 4) * 85
                    payload = (bytes(lo) * 4 + bytes(hi) * 2 + bytes([1]) * 16 + half) * (count // 256)
                size = len(payload)
            n = name.encode()
            out.write(struct.pack('<Q', len(n)) + n + struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, kind, offset))
            offset = h.align(offset + size)
            rows.append((h.payload + start, size, payload))
        out.write(bytes(h.align(out.tell()) - out.tell()))
        for start, size, payload in rows:
            out.write(data[start:start+size] if payload is None else payload)
            out.write(bytes(h.align(out.tell()) - out.tell()))


def encode(exe, model, image, dest, memcheck=False, round_out=False):
    cmd = [str(exe.resolve()), '--gpu', '--max-tokens', '64', '--mmproj', str(model)]
    if memcheck:
        cmd = ['compute-sanitizer', '--tool', 'memcheck', '--error-exitcode', '9', *cmd]
    env = dict(os.environ, STRATA_VIT_REF_ROUND='1' if round_out else '0')
    result = subprocess.run(cmd, input=f'ENC {image} {dest}\nQUIT\n', text=True, capture_output=True, timeout=60, env=env)
    lines = result.stdout.splitlines()
    if result.returncode or not lines or lines[0].split()[:3] != ['READY', '2304', 'own'] or not any(line.startswith('OK ') for line in lines[1:]):
        raise RuntimeError(result.stdout + result.stderr)
    if memcheck and 'ERROR SUMMARY: 0 errors' not in result.stdout + result.stderr:
        raise RuntimeError(result.stdout + result.stderr)
    data = dest.read_bytes()
    magic, n, nx, ny, width = struct.unpack_from('<4s4i', data)
    assert magic == b'SVE1' and width == 2304 and n == nx * ny > 0 and len(data) == 20 + 4*n*width
    assert np.isfinite(np.frombuffer(data, '<f4', offset=20)).all()
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('bf16', 'extended', 'upstream'):
        p.add_argument(arg, type=Path)
    p.add_argument('--memcheck', action='store_true')
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix='vision-mixed-qkv-') as tmp:
        work = Path(tmp)
        image = work / 'image.ppm'
        y, x = np.indices((160, 160))
        rgb = np.stack((x * 3, y * 5, (x ^ y) * 7), axis=-1).astype('u1')
        image.write_bytes(b'P6\n160 160\n255\n' + rgb.tobytes())
        mixed, ref, dest = (work / f'{name}.gguf' for name in ('mixed', 'ref', 'result'))
        base = encode(args.upstream, args.bf16, image, dest)
        assert base == encode(args.extended, args.bf16, image, dest)
        print('BF16: upstream and extended byte-identical', flush=True)
        q, k, v = (f'v.blk.0.attn_{letter}.weight' for letter in 'qkv')
        for kinds in ({q: 8}, {q: 8, k: 12, v: 14}, {q: 12, k: 12, v: 14}):
            fixture(args.bf16, mixed, kinds)
            fixture(args.bf16, ref, kinds, dense=True)
            got = encode(args.extended, mixed, image, dest, args.memcheck)
            expected = encode(args.upstream, ref, image, dest)
            assert got == expected, f'mixed QKV differs from exact F16 reference: {kinds}'
            if 12 in kinds.values() or 14 in kinds.values():
                rounded = encode(args.extended, mixed, image, dest, round_out=True)
                rounded_ref = encode(args.upstream, ref, image, dest, round_out=True)
                assert rounded == rounded_ref, f'rounded mixed QKV differs from F16 reference: {kinds}'
                assert rounded != got, 'rounding fixture did not affect embeddings'
            assert got != base, 'fixture did not affect embeddings'
            if 12 not in kinds.values() and 14 not in kinds.values():
                assert got == encode(args.upstream, mixed, image, dest)
            print(f'{kinds}: byte-identical to exact F16 reference' + ('; memcheck 0 errors' if args.memcheck else ''), flush=True)


if __name__ == '__main__':
    main()
