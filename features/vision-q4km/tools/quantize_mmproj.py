#!/usr/bin/env python3
"""Convert Inkling 2 to mixed K-quants or Qwen4's aligned merger to Q6_K."""
import argparse
import mmap
import re
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

Q4_K, Q6_K = 12, 14
SIZES = {0: (1, 4), 1: (1, 2), 30: (1, 2), Q4_K: (256, 144), Q6_K: (256, 210)}
LAYER = re.compile(r'v\.blk\.(\d+)\.(attn_qkv|attn_[qkv]|attn_out|ffn_up|ffn_down)\.weight\Z')
PROJECTORS = {'inkling2v': ('mm.1.weight', 'mm.2.weight'),
              'qwen3vl_merger': ('mm.0.weight', 'mm.2.weight')}


def rounded(value, lo, hi):
    return np.clip(np.rint(value), lo, hi).astype(np.int32)


def half_bytes(x):
    return x.astype('<f2').view(np.uint8).reshape(-1, 2)


def quantize_q4k(x):
    x = x.reshape(-1, 8, 32)
    low = np.minimum(x.min(axis=2), 0)
    d = (x.max(axis=2) - low) / 15
    # Refine each affine fit before quantizing the 8 scales and minima.
    for _ in range(3):
        q = rounded((x - low[..., None]) / np.where(d > 0, d, 1)[..., None], 0, 15).astype(np.float32)
        q_mean = q.mean(axis=2)
        x_mean = x.mean(axis=2)
        centered = q - q_mean[..., None]
        variance = (centered * centered).sum(axis=2)
        slope = (centered * x).sum(axis=2) / np.where(variance > 0, variance, 1)
        intercept = x_mean - slope * q_mean
        slope = np.where(intercept > 0, (q * x).sum(axis=2) / np.maximum((q * q).sum(axis=2), 1), slope)
        d = np.where(variance > 0, np.maximum(slope, 0), d)
        low = np.where(variance > 0, np.minimum(intercept, 0), low)
    d0 = (d.max(axis=1) / 63).astype('<f2').astype(np.float32)
    m0 = ((-low).max(axis=1) / 63).astype('<f2').astype(np.float32)
    scale = rounded(d / np.where(d0 > 0, d0, 1)[:, None], 0, 63)
    minimum = rounded(-low / np.where(m0 > 0, m0, 1)[:, None], 0, 63)
    step = d0[:, None] * scale
    origin = m0[:, None] * minimum
    q = rounded((x + origin[..., None]) / np.where(step > 0, step, 1)[..., None], 0, 15)
    out = np.empty((x.shape[0], 144), dtype=np.uint8)
    out[:, :2], out[:, 2:4] = half_bytes(d0), half_bytes(m0)
    out[:, 4:8] = scale[:, :4] | ((scale[:, 4:] >> 4) << 6)
    out[:, 8:12] = minimum[:, :4] | ((minimum[:, 4:] >> 4) << 6)
    out[:, 12:16] = (scale[:, 4:] & 15) | ((minimum[:, 4:] & 15) << 4)
    out[:, 16:] = (q[:, ::2] | (q[:, 1::2] << 4)).reshape(-1, 128)
    return out


def quantize_q6k(x):
    x = x.reshape(-1, 16, 16)
    peak = np.take_along_axis(x, np.abs(x).argmax(axis=2, keepdims=True), axis=2)[..., 0]
    d = -peak / 32
    d0 = (np.abs(d).max(axis=1) / 127).astype('<f2').astype(np.float32)
    scale = rounded(d / np.where(d0 > 0, d0, 1)[:, None], -127, 127)
    step = d0[:, None] * scale
    q = rounded(x / np.where(step != 0, step, 1)[..., None], -32, 31) + 32
    q = q.reshape(-1, 2, 4, 32)
    out = np.empty((x.shape[0], 210), dtype=np.uint8)
    out[:, :128] = ((q[:, :, :2] & 15) | ((q[:, :, 2:] & 15) << 4)).reshape(-1, 128)
    high = q >> 4
    out[:, 128:192] = (high[:, :, 0] | (high[:, :, 1] << 2) | (high[:, :, 2] << 4) | (high[:, :, 3] << 6)).reshape(-1, 64)
    out[:, 192:208] = scale.astype(np.int8).view(np.uint8)
    out[:, 208:] = half_bytes(d0)
    return out


class Header:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        magic, version, count, metadata = self.take('4sIQQ')
        if (magic, version) != (b'GGUF', 3):
            raise ValueError('expected little-endian GGUF v3')
        self.alignment = 32
        self.projector = None
        self.vision_projector = None
        self.layers = 0
        self.file_type_offset = None
        for _ in range(metadata):
            key = self.string()
            kind, = self.take('I')
            if key == b'general.alignment' and kind == 4:
                self.alignment, = self.take('I')
            elif key == b'general.file_type' and kind == 4:
                self.file_type_offset = self.pos
                self.take('I')
            elif key == b'clip.vision.block_count' and kind == 4:
                self.layers, = self.take('I')
            elif key == b'clip.projector_type' and kind == 8:
                self.projector = self.string().decode()
            elif key == b'clip.vision.projector_type' and kind == 8:
                self.vision_projector = self.string().decode()
            else:
                self.skip_value(kind)
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise ValueError('GGUF alignment must be a power of two')
        self.metadata_end = self.pos
        self.tensors = []
        for _ in range(count):
            name = self.string().decode()
            dims, = self.take('I')
            shape = self.take(f'{dims}Q')
            kind, offset = self.take('IQ')
            self.tensors.append((name, shape, kind, offset))
        self.payload = self.align(self.pos)

    def take(self, fmt):
        result = struct.unpack_from('<' + fmt, self.data, self.pos)
        self.pos += struct.calcsize('<' + fmt)
        return result

    def string(self):
        n, = self.take('Q')
        start = self.pos
        self.pos += n
        if self.pos > len(self.data):
            raise ValueError('truncated GGUF string')
        return self.data[start:self.pos]

    def skip_value(self, kind):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind == 8:
            self.string()
        elif kind == 9:
            sub, count = self.take('IQ')
            if sub in sizes:
                self.pos += count * sizes[sub]
            else:
                for _ in range(count):
                    self.skip_value(sub)
        else:
            self.pos += sizes[kind]

    def align(self, n):
        return (n + self.alignment - 1) & -self.alignment


def target_type(name, shape, original, family, layers):
    layer = LAYER.fullmatch(name)
    projector = name in PROJECTORS[family]
    if not (layer or projector):
        return original
    if len(shape) != 2 or original not in (0, 1, 30):
        raise ValueError(f'not a floating-point matrix: {name} {shape} type {original}')
    # GGML blocks cannot straddle rows. The Qwen4 tower has 1152- and
    # 4304-wide layer matrices, but both merger matrices are 4608-wide.
    if shape[0] % 256:
        return original
    # Keep projector/output in Q6_K; elevate V/down in the edge layers and
    # every third middle layer (the K_M higher-precision mixture).
    if projector or layer[2] == 'attn_out':
        return Q6_K
    i = int(layer[1])
    return Q6_K if layer[2] in ('attn_v', 'ffn_down') and (i < 2 or i >= layers - 2 or (i - 2) % 3 == 2) else Q4_K


def convert(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError('input and output must differ')
    with src.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        h = Header(data)
        family = h.projector or h.vision_projector
        if family not in PROJECTORS:
            raise ValueError(f'unsupported mmproj projector: {family!r}')
        temp = NamedTemporaryFile(dir=dst.parent, prefix=f'.{dst.name}.', delete=False)
        try:
            with temp as out:
                # Preserve the input metadata except its mostly-weight type,
                # which must reflect the actual multi-dimensional output.
                counts = {}
                for name, shape, kind, _ in h.tensors:
                    if len(shape) > 1:
                        target = target_type(name, shape, kind, family, h.layers)
                        counts[target] = counts.get(target, 0) + int(np.prod(shape))
                file_types = {0: 0, 1: 1, 30: 32, Q4_K: 15, Q6_K: 18}
                metadata = bytearray(data[:h.metadata_end])
                if h.file_type_offset is not None and counts:
                    dominant = max(counts, key=counts.get)
                    struct.pack_into('<I', metadata, h.file_type_offset, file_types[dominant])
                out.write(metadata)
                plan = []
                offset = 0
                for name, shape, kind, start in h.tensors:
                    n = 1
                    for dim in shape:
                        n *= dim
                    target = target_type(name, shape, kind, family, h.layers)
                    encoded = name.encode()
                    out.write(struct.pack('<Q', len(encoded)) + encoded)
                    out.write(struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, target, offset))
                    block, size = SIZES[target]
                    offset = h.align(offset + n // block * size)
                    plan.append((n, kind, target, h.payload + start))
                if not any(kind != target for _, kind, target, _ in plan):
                    raise ValueError(f'{family}: no eligible 256-aligned matrices')
                out.write(bytes(h.align(out.tell()) - out.tell()))
                for n, kind, target, start in plan:
                    block, size = SIZES[kind]
                    end = start + n // block * size
                    if end > len(data):
                        raise ValueError('truncated GGUF tensor')
                    if target == kind:
                        out.write(data[start:end])
                    else:
                        for i in range(0, n, 256 * 4096):
                            count = min(n - i, 256 * 4096)
                            dtype = {0: '<f4', 1: '<f2', 30: '<u2'}[kind]
                            x = np.frombuffer(data, dtype, count, start + i * size)
                            values = (x.astype(np.uint32) << 16).view(np.float32) if kind == 30 else x.astype(np.float32)
                            del x
                            out.write((quantize_q4k if target == Q4_K else quantize_q6k)(values))
                    out.write(bytes(h.align(out.tell()) - out.tell()))
            Path(temp.name).replace(dst)
        finally:
            Path(temp.name).unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.input, args.output)
