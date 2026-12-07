#!/usr/bin/env python3
"""Convert BF16/F16/F32 vision GGUF matrices to experimental Marlin INT4.

Output is a sidecar directory, not GGUF and NOT Q4_K_M. The original GGUF
remains necessary for all non-matrix tensors. Weights use unsigned INT4 with
zero point 8 and one FP16 scale per 128 input values and output channel. Both
K and N are zero-padded to 128; padding decodes to zero. The packed words and
scales use Marlin's 16x16 tile permutation and 64-element scale permutation.
"""
import argparse
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from quantize_mmproj import Header, LAYER, PROJECTORS, SIZES


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def metadata(data):
    h = Header(data)
    h.pos = 0
    _, _, _, count = h.take('4sIQQ')
    result = {}
    for _ in range(count):
        key = h.string().decode()
        kind, = h.take('I')
        if key in ('split.no', 'split.count', 'split.tensors.count'):
            if key in result or kind not in (2, 4, 5, 10, 11):
                raise ValueError(f'invalid split metadata {key}')
            result[key], = h.take({2: 'H', 4: 'I', 5: 'i', 10: 'Q', 11: 'q'}[kind])
        else:
            h.skip_value(kind)
    return result


def inspect(paths):
    shards, seen, families, layers = [], set(), set(), set()
    for path in paths:
        with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            h = Header(data)
            meta = metadata(data)
            families.add(h.projector or h.vision_projector)
            layers.add(h.layers)
            inventory = []
            for name, shape, kind, off in h.tensors:
                if name in seen:
                    raise ValueError(f'duplicate tensor: {name}')
                seen.add(name)
                if kind not in SIZES or not shape or any(not x for x in shape):
                    raise ValueError(f'unsupported tensor: {name} {shape} type {kind}')
                block, size = SIZES[kind]
                n = math.prod(shape)
                if n % block or off % h.alignment or h.payload + off + n // block * size > len(data):
                    raise ValueError(f'invalid tensor extent: {name}')
                inventory.append({'name': name, 'shape': list(shape), 'type': kind,
                                  'offset': off, 'bytes': n // block * size})
            extents = sorted((t['offset'], t['offset'] + t['bytes']) for t in inventory)
            if any(a[1] > b[0] for a, b in zip(extents, extents[1:])):
                raise ValueError(f'overlapping tensors in {path}')
            shards.append({'path': str(path.resolve()), 'sha256': digest_file(path),
                           'size': len(data), 'split': meta, 'tensors': inventory})
    if len(families) != 1 or next(iter(families)) not in PROJECTORS or len(layers) != 1:
        raise ValueError('inconsistent or unsupported projector metadata')
    family, count = next(iter(families)), next(iter(layers))
    if count <= 0:
        raise ValueError('missing vision block count')
    if any(s['split'] for s in shards):
        if any(set(s['split']) != {'split.no', 'split.count', 'split.tensors.count'} for s in shards):
            raise ValueError('incomplete shard metadata')
        if any(s['split']['split.count'] != len(shards) or s['split']['split.tensors.count'] != len(seen) for s in shards):
            raise ValueError('shard count or tensor count mismatch')
        if sorted(s['split']['split.no'] for s in shards) != list(range(len(shards))):
            raise ValueError('missing or duplicate shard index')
    elif len(shards) != 1:
        raise ValueError('multiple files without shard metadata')
    kinds = ('attn_q', 'attn_k', 'attn_v', 'attn_out', 'ffn_up', 'ffn_down') if family == 'inkling2v' else ('attn_qkv', 'attn_out', 'ffn_up', 'ffn_down')
    expected = {f'v.blk.{i}.{kind}.weight' for i in range(count) for kind in kinds} | set(PROJECTORS[family])
    actual = {name for name in seen if LAYER.fullmatch(name) or name in PROJECTORS[family]}
    if actual != expected:
        raise ValueError(f'vision matrix inventory mismatch: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    return family, shards, expected


def permutation():
    p = []
    for i in range(32):
        col = i // 4
        tile = [16 * r + col + 8 * b for b in (0, 1)
                for r in (2*(i%4), 2*(i%4)+1, 2*(i%4+4), 2*(i%4+4)+1)]
        for j in range(4):
            p.extend(v + 256*j for v in tile)
    return np.array(p).reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].ravel()


def encode(values, k, n):
    kp, npad = (k + 127) // 128 * 128, (n + 127) // 128 * 128
    weights = np.zeros((kp, npad), dtype=np.float32)
    weights[:k, :n] = values.reshape(n, k).T
    groups = weights.reshape(kp // 128, 128, npad)
    scales = (np.max(np.abs(groups), axis=1) / 7).astype('<f2')
    if not np.isfinite(scales).all():
        raise ValueError('non-finite or overflowing scales')
    safe = np.where(scales > 0, scales, 1).astype(np.float32)
    q = (np.clip(np.rint(groups / safe[:, None, :]), -8, 7).astype(np.int8).reshape(kp, npad) + 8).astype(np.uint8)
    w = q.reshape(kp//16, 16, npad//16, 16).transpose(0, 2, 1, 3).reshape(-1, 1024)[:, permutation()].reshape(kp//16, npad*16)
    packed = np.zeros((kp//16, npad*2), dtype='<u4')
    for i in range(8):
        packed |= w[:, i::8].astype('<u4') << (4*i)
    sp = [i+8*j for i in range(8) for j in range(8)]
    return packed, scales.reshape(-1, 64)[:, sp].copy(), kp, npad


def convert(paths, output, retain_layers=(), quantize_retained=()):
    family, shards, expected = inspect(paths)
    retain_layers = set(retain_layers)
    retained = {name for name in expected if name.startswith('v.blk.') and int(name.split('.')[2]) in retain_layers}
    if retain_layers != {int(name.split('.')[2]) for name in retained}:
        raise ValueError('unknown retained layer')
    quantize_retained = set(quantize_retained)
    if not quantize_retained <= retained:
        raise ValueError('quantized tensor is not in a retained layer')
    if family == 'inkling2v':
        for layer in retain_layers:
            joined = {f'v.blk.{layer}.attn_{part}.weight' for part in ('q', 'k', 'v')}
            if quantize_retained & joined and not joined <= quantize_retained:
                raise ValueError(f'Inkling joined QKV must use one precision: layer {layer}')
    retained -= quantize_retained
    expected -= retained
    if not expected:
        raise ValueError('at least one matrix must remain INT4')
    if output.exists():
        raise FileExistsError(output)
    temp = Path(tempfile.mkdtemp(prefix='.' + output.name + '.', dir=output.parent))
    try:
        manifest = {'format': 'herd-marlin-int4-group128-v1', 'not_gguf_or_q4_k_m': True,
                    'family': family, 'sources': shards, 'matrices': [], 'retained': sorted(retained)}
        with (temp / 'weights.bin').open('wb') as out:
            for shard in shards:
                path = Path(shard['path'])
                with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    h = Header(data)
                    for t in shard['tensors']:
                        if t['name'] not in expected:
                            continue
                        shape, kind = t['shape'], t['type']
                        if len(shape) != 2 or kind not in (0, 1, 30):
                            raise ValueError(f"not a floating matrix: {t['name']}")
                        k, n = shape
                        raw = np.frombuffer(data, dtype={0:'<f4', 1:'<f2', 30:'<u2'}[kind], count=k*n, offset=h.payload+t['offset'])
                        values = (raw.astype('<u4') << 16).view('<f4') if kind == 30 else raw.astype('<f4')
                        del raw
                        if not np.isfinite(values).all():
                            raise ValueError(f"non-finite weight: {t['name']}")
                        packed, scales, kp, npad = encode(values, k, n)
                        entry = {'name': t['name'], 'k': k, 'n': n, 'padded_k': kp, 'padded_n': npad,
                                 'packed_offset': out.tell(), 'packed_bytes': packed.nbytes}
                        out.write(packed.tobytes())
                        entry.update(scale_offset=out.tell(), scale_bytes=scales.nbytes)
                        out.write(scales.tobytes())
                        manifest['matrices'].append(entry)
                if digest_file(path) != shard['sha256']:
                    raise ValueError(f'source changed during conversion: {path}')
        manifest['weights_sha256'] = digest_file(temp / 'weights.bin')
        (temp / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        os.rename(temp, output)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new sidecar directory')
    parser.add_argument('sources', type=Path, nargs='+', help='all GGUF source shards')
    parser.add_argument('--retain-layer', type=int, action='append', default=[], help='retain this whole vision block in source precision')
    parser.add_argument('--quantize-retained', action='append', default=[], help='INT4-quantize this tensor within a retained block')
    args = parser.parse_args()
    convert(args.sources, args.output, args.retain_layer, args.quantize_retained)


if __name__ == '__main__':
    main()
