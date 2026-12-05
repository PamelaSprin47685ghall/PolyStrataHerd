#!/usr/bin/env python3
"""Independent Inkling-2 Mini embedding reference from raw GGUF and RGB pixels.

Uses dense FP32 math by default (or FP64 as a roundoff control), not the
production tower, image preparation, quantized kernels, or SVE output.
The small input fixtures must fit the native unresized Inkling token budget.
"""
import argparse
import json
import math
import mmap
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import erf

from quantize_mmproj import Header


class Weights:
    def __init__(self, data, dtype):
        self.dtype = dtype
        self.data = data
        header = Header(data)
        self.tensors = {name: (shape[::-1], kind, off + header.payload)
                        for name, shape, kind, off in header.tensors}
        header.pos = 0
        _, _, _, count = header.take('4sIQQ')
        self.meta = {}
        formats = {4: 'I', 6: 'f'}
        for _ in range(count):
            key = header.string().decode()
            kind, = header.take('I')
            if kind in formats:
                self.meta[key], = header.take(formats[kind])
            elif kind == 9 and key in ('clip.vision.image_mean', 'clip.vision.image_std'):
                sub, size = header.take('IQ')
                self.meta[key] = header.take(f'{size}{formats[sub]}')
            else:
                header.skip_value(kind)

    def __getitem__(self, name):
        shape, kind, off = self.tensors[name]
        count = math.prod(shape)
        if kind in (0, 1, 30):
            raw = np.frombuffer(self.data, {0: '<f4', 1: '<f2', 30: '<u2'}[kind], count, off)
            if kind == 30:
                raw = (raw.astype('<u4') << 16).view('<f4')
            return raw.astype(self.dtype).reshape(shape)
        blocks = count // 256
        if kind == 12:
            raw = np.frombuffer(self.data, 'u1', blocks * 144, off).reshape(-1, 144)
            dm = np.ascontiguousarray(raw[:, :4]).view('<f2').astype(self.dtype)
            scales, minima = raw[:, 4:8], raw[:, 8:12]
            extra = raw[:, 12:16]
            s = np.stack((scales & 63, (scales >> 6) * 16 + (extra & 15)), axis=1).reshape(-1, 8)
            m = np.stack((minima & 63, (minima >> 6) * 16 + (extra >> 4)), axis=1).reshape(-1, 8)
            q = raw[:, 16:].reshape(-1, 4, 32)
            codes = np.stack((q & 15, q >> 4), axis=2).reshape(-1, 8, 32)
            return ((dm[:, :1] * s)[:, :, None] * codes - (dm[:, 1:] * m)[:, :, None]).reshape(shape)
        if kind == 14:
            raw = np.frombuffer(self.data, 'u1', blocks * 210, off).reshape(-1, 210)
            low = raw[:, :128].reshape(-1, 2, 2, 32)
            high = raw[:, 128:192].reshape(-1, 2, 1, 32)
            q = np.concatenate((low & 15, low >> 4), axis=2)
            q = (q | (((high >> np.array([0, 2, 4, 6], dtype='u1')[None, None, :, None]) & 3) << 4))
            q = q.reshape(-1, 16, 16).astype('i1') - 32
            s = raw[:, 192:208].view('i1')
            d = np.ascontiguousarray(raw[:, 208:210]).view('<f2').astype(self.dtype)
            return ((d * s)[:, :, None] * q).reshape(shape)
        raise ValueError(f'unsupported GGUF dtype {kind} for {name}')


def pixel_patches(path, p, k, mean, std, dtype):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    height, width, _ = rgb.shape
    ph, pw = [math.ceil(x / (k*p)) * k for x in (height, width)]
    if ph * pw > 4096 * k * k:
        raise ValueError(f'{path} requires resizing; provide a native-size fixture')
    canvas = np.full((ph*p, pw*p, 3), -1, dtype=dtype)
    canvas[:height, :width] = rgb
    canvas = (canvas / 255 - mean) / std
    return canvas.reshape(ph, p, pw, p, 3).transpose(0, 2, 4, 1, 3).reshape(ph*pw, -1), ph, pw


def position_grid(table, ph, pw, dtype):
    side = math.isqrt(len(table))
    assert side**2 == len(table)
    table = table.reshape(side, side, -1)
    # Align pixel centres then interpolate separably; clip coordinates to edges.
    def coords(n):
        t = np.clip((np.arange(n, dtype=dtype) + .5) * (side/n) - .5, 0, side-1)
        i = t.astype(int)
        return i, np.minimum(i+1, side-1), (t-i).astype(dtype)
    x, x1, dx = coords(pw)
    y, y1, dy = coords(ph)
    a = table[:, x] * (1-dx)[None, :, None] + table[:, x1] * dx[None, :, None]
    return (a[y] * (1-dy)[:, None, None] + a[y1] * dy[:, None, None]).reshape(ph*pw, -1)


def reference(w, paths):
    meta = {k.removeprefix('clip.vision.'): v for k, v in w.meta.items() if k.startswith('clip.vision.')}
    layers, heads, p, k = [meta[key] for key in ('block_count','attention.head_count','patch_size','spatial_merge_size')]
    hd = meta['embedding_length'] // heads
    eps = meta['attention.layer_norm_epsilon']
    mean = np.array(meta.get('image_mean', [.5]*3), dtype=w.dtype)
    std = np.array(meta.get('image_std', [.5]*3), dtype=w.dtype)
    def norm(x, weight, bias):
        x = x - x.mean(axis=-1, keepdims=True)
        return x * (weight / np.sqrt((x*x).mean(axis=-1, keepdims=True) + eps)) + bias
    def linear(prefix):
        weight = w[prefix+'.weight'].T
        bias = w[prefix+'.bias'] if prefix+'.bias' in w.tensors else 0
        return lambda x: x @ weight + bias
    def gelu(x):
        return .5 * x * (1 + erf(x * (2**-.5)))
    patch_weight = w['v.patch_embd.weight'].reshape(-1, 3*p*p)
    table = w['v.position_embd.weight']
    cls = w['v.class_embd'] + w['v.class_position_embd.weight']
    pre_w, pre_b = w['v.pre_ln.weight'], w['v.pre_ln.bias']
    states = []
    frequency = (10000 ** (-np.arange(hd//4, dtype=w.dtype) * (4/hd)))
    for path in paths:
        patches, ph, pw = pixel_patches(path, p, k, mean, std, w.dtype)
        seq = np.concatenate((cls[None], patches @ patch_weight.T + position_grid(table, ph, pw, w.dtype)))
        y, x = np.indices((ph, pw))
        pos = np.column_stack((x.ravel()+1, y.ravel()+1))
        angle = np.vstack(((0, 0), pos)).astype(w.dtype)[..., None] * frequency
        states.append([norm(seq, pre_w, pre_b), ph, pw, np.cos(angle)[:, None], np.sin(angle)[:, None]])
    for layer in range(layers):
        prefix = f'v.blk.{layer}.'
        ln1w, ln1b, ln2w, ln2b, ls1, ls2 = [w[prefix+s] for s in (
            'ln1.weight','ln1.bias','ln2.weight','ln2.bias','ls1.weight','ls2.weight')]
        qkv = [linear(prefix+'attn_'+q) for q in 'qkv']
        out, up, down = [linear(prefix+s) for s in ('attn_out', 'ffn_up', 'ffn_down')]
        for state in states:
            a, _, _, c, s = state
            b = norm(a, ln1w, ln1b)
            def rope(x):
                pairs = x.reshape(len(a), heads, 2, hd//4, 2)
                u, v = pairs[..., 0], pairs[..., 1]
                return np.stack((u*c-v*s, u*s+v*c), axis=-1).reshape(len(a), heads, hd).transpose(1, 0, 2)
            q, key = [rope(f(b)) for f in qkv[:2]]
            value = qkv[2](b).reshape(len(a), heads, hd).transpose(1, 0, 2)
            attn = (q @ key.transpose(0, 2, 1)) * (hd**-.5)
            attn = np.exp(attn - attn.max(axis=-1, keepdims=True))
            attn /= attn.sum(axis=-1, keepdims=True)
            a += ls1 * out((attn @ value).transpose(1, 0, 2).reshape(a.shape))
            a += ls2 * down(gelu(up(norm(a, ln2w, ln2b))))
    m1, m2 = linear('mm.1'), linear('mm.2')
    for path, (a, ph, pw, _, _) in zip(paths, states):
        if 'v.post_ln.weight' in w.tensors:
            a = norm(a, w['v.post_ln.weight'], w['v.post_ln.bias'])
        merged = a[1:].reshape(ph//k,k,pw//k,k,-1).transpose(0,2,1,3,4).reshape(ph*pw//k**2,-1)
        yield path, (pw//k,ph//k), m2(gelu(m1(merged)))


def measure(gold, candidate):
    g, x = (z.astype(np.float64).ravel() for z in (gold,candidate))
    normg, normx = np.linalg.norm(g), np.linalg.norm(x)
    assert np.isfinite(g).all() and np.isfinite(x).all() and normg > 0 and normx > 0
    return {'max_abs': float(np.max(np.abs(g-x))), 'rel_l2': float(np.linalg.norm(g-x)/normg),
            'cosine': float((g @ x)/(normg*normx))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('images', type=Path, nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--compare', type=Path, action='append', default=[])
    p.add_argument('--fp64', action='store_true')
    args = p.parse_args()
    args.out.mkdir()
    with args.model.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        weights = Weights(data, np.float64 if args.fp64 else np.float32)
        metrics = {}
        for i, (path, (nx,ny), gold) in enumerate(reference(weights, args.images)):
            np.save(args.out/f'{path.stem}.npy',gold,allow_pickle=False)
            results = metrics[path.name] = {}
            for run in args.compare:
                with (run/f'{i}-{path.stem}.sve').open('rb') as sve:
                    assert tuple(np.fromfile(sve,'<u4',5)) == (0x31455653,nx*ny,nx,ny,gold.shape[1])
                    embed = np.fromfile(sve,'<f4').reshape(gold.shape)
                results[run.name] = measure(gold,embed)
            print(path.name, (nx,ny), results, flush=True)
        (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__ == '__main__':
    main()
