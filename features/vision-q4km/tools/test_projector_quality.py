"""Check real BF16/compact projector embeddings against independent dense math."""
import argparse
import json
import math
import mmap
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time

try:
    import numpy as np
    from PIL import Image
    from inkling_embedding_oracle import Weights, measure, reference
    from quantize_mmproj import Header, Q6_K, SIZES
except ModuleNotFoundError:
    np = None  # Pure theoretical gate helpers remain importable without numpy/PIL.
    Image = None
    Weights = measure = reference = Header = Q6_K = SIZES = None


# Per-image gates; never average away a bad picture. Reference comparisons for
# compact weights isolate codec/runtime errors from the quantization loss.
MAX_REL_L2 = .24
MIN_COSINE = .97
MAX_CPU_ORACLE_L2 = .001
MAX_CUDA_ORACLE_L2 = .012
# Physical Amdahl/bandwidth theoretical minimums on RTX 3070 Ti (608.3 GB/s):
# fixed non-GEMM/attention/norms + 110..140 small-M (36/37) kernel launches cap
# 64x64 complete ENC well below 1.50x (raw zero-overhead DRAM limit ~1.37x).
THEORETICAL_MIN_SPEEDUP = {'inkling': 1.20, 'qwen4': 1.12}
MAX_SIZE_RATIO = {'inkling': .60, 'qwen4': .97}
WIDTH = {'inkling': 2304, 'qwen4': 2048}


def amdahl_theoretical_ceiling(baseline_ms, bf16_bytes, int4_bytes, bw_gbps=608.3):
    vals = (baseline_ms, bf16_bytes, int4_bytes, bw_gbps)
    if any(not math.isfinite(float(v)) for v in vals):
        raise ValueError('non-finite physical parameters for Amdahl ceiling')
    if baseline_ms <= 0 or bf16_bytes <= 0 or int4_bytes <= 0 or bw_gbps <= 0 or int4_bytes > bf16_bytes:
        raise ValueError('invalid physical parameters for Amdahl ceiling')
    if int4_bytes == bf16_bytes:
        return 1.0
    saved_ms = (bf16_bytes - int4_bytes) / (bw_gbps * 1e6)
    floor_ms = baseline_ms - saved_ms
    if floor_ms <= 0:
        raise ValueError('saved bandwidth time exceeds baseline duration')
    return baseline_ms / floor_ms


def check_theoretical_gate(family, baseline_ms, candidate_ms, rel_l2, cosine, oracle_l2):
    if family not in THEORETICAL_MIN_SPEEDUP:
        raise ValueError(f'unknown family: {family}')
    values = (baseline_ms, candidate_ms, rel_l2, cosine, oracle_l2)
    if any(not math.isfinite(float(v)) for v in values):
        return False, ['non-finite metric']
    if baseline_ms <= 0 or candidate_ms <= 0:
        return False, ['non-positive latency']
    reasons = []
    speedup = baseline_ms / candidate_ms
    target = THEORETICAL_MIN_SPEEDUP[family]
    if speedup + 1e-12 < target:
        reasons.append(f'speedup {speedup:.4f}x < theoretical {target:.4f}x')
    if rel_l2 < 0 or rel_l2 > MAX_REL_L2:
        reasons.append(f'rel_l2 {rel_l2:.6f} out of [0, {MAX_REL_L2}]')
    if cosine < MIN_COSINE or cosine > 1.0:
        reasons.append(f'cosine {cosine:.6f} out of [{MIN_COSINE}, 1.0]')
    if oracle_l2 < 0 or oracle_l2 > MAX_CUDA_ORACLE_L2:
        reasons.append(f'oracle_l2 {oracle_l2:.6f} out of [0, {MAX_CUDA_ORACLE_L2}]')
    return not reasons, reasons


def encode(exe, model, images, dest, width, *, gpu=False, dense=False, marlin=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_VIT_')}
    if marlin is not None:
        env['STRATA_VIT_MARLIN'] = str(marlin)
    if dense:
        env['STRATA_VIT_CPU'] = 'ref'
    args = [exe, '--mmproj', model, '--max-tokens', '64', '--threads', '8']
    if gpu:
        args.append('--gpu')
    files = [dest / f'{i}.sve' for i in range(len(images))]
    commands = ''.join(f'ENC {image} {file}\n' for image, file in zip(images, files))
    call = subprocess.run(args, input=commands + 'QUIT\n', text=True, env=env,
                          capture_output=True, timeout=16)
    lines = call.stdout.splitlines()
    assert call.returncode == 0 and lines and lines[0].split()[:3] == ['READY', str(width), 'own'], (call.stdout, call.stderr)
    rows = [line.split() for line in lines[1:] if line.startswith('OK ')]
    assert len(rows) == len(files), (call.stdout, call.stderr)
    data = []
    for row, file in zip(rows, files):
        n, nx, ny = map(int, row[1:4])
        assert n == nx * ny > 0
        with file.open('rb') as stream:
            assert tuple(np.fromfile(stream, '<u4', 5)) == (0x31455653, n, nx, ny, width)
            payload = np.fromfile(stream, '<f4').reshape(n, width)
        data.append(((nx, ny), payload, float(row[4])))
    assert data[0][0] == data[1][0] and not np.array_equal(data[0][1], data[1][1])
    return data


def benchmark_pair(exe, baseline, compact, image, dest, width, pairs=8, marlin=None, warmup=8):
    """Alternate warmed image-to-embedding requests; time complete replies."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_VIT_')}
    processes = []
    try:
        for i, model in enumerate((baseline, compact)):
            arm_env = env.copy()
            if i == 1 and marlin is not None:
                arm_env['STRATA_VIT_MARLIN'] = str(marlin)
            p = subprocess.Popen([exe, '--mmproj', model, '--max-tokens', '64', '--threads', '8', '--gpu'],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1, env=arm_env)
            processes.append(p)
            assert p.stdout.readline().split()[:3] == ['READY', str(width), 'own']
        def measure_one(p, label):
            start = time.perf_counter_ns()
            p.stdin.write(f'ENC {image} {dest / (label + ".sve")}\n')
            p.stdin.flush()
            reply = p.stdout.readline().split()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            assert reply and reply[0] == 'OK', reply
            return elapsed
        for _ in range(warmup):
            for i, p in enumerate(processes):
                measure_one(p, str(i))
        times = [[], []]
        for pair in range(pairs):
            for i in ((0, 1) if pair % 2 == 0 else (1, 0)):
                times[i].append(measure_one(processes[i], str(i)))
        return times
    finally:
        for p in processes:
            if p.poll() is None:
                p.stdin.write('QUIT\n')
                p.stdin.close()
                assert p.wait(timeout=30) == 0


def same_geometry(gold, actual):
    assert len(gold) == len(actual)
    for (dims, ref, _), (shape, out, _) in zip(gold, actual):
        assert dims == shape, (dims, shape)
        yield ref, out


def verify_qwen4_layout(baseline, compact):
    with (baseline.open('rb') as src, compact.open('rb') as dst,
          mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as a,
          mmap.mmap(dst.fileno(), 0, access=mmap.ACCESS_READ) as b):
        old, new = Header(a), Header(b)
        assert a[:old.metadata_end] == b[:new.metadata_end]
        assert len(old.tensors) == len(new.tensors)
        changed = set()
        for (name, shape, kind, off), (n, dims, code, target) in zip(old.tensors, new.tensors):
            assert (name, shape) == (n, dims)
            if kind != code:
                assert code == Q6_K and shape[0] == 4608, (name, shape, kind, code)
                changed.add(name)
            else:
                block, size = SIZES[kind]
                length = int(np.prod(shape)) // block * size
                # The non-aligned tower is copied exactly, not padded or requantized.
                with memoryview(a)[old.payload+off:old.payload+off+length] as original, \
                     memoryview(b)[new.payload+target:new.payload+target+length] as candidate:
                    assert original == candidate, name
        assert changed == {'mm.0.weight', 'mm.2.weight'}, changed


class MarlinWeights(Weights if Weights is not None else object):
    """Dense NumPy oracle for the independently decoded sidecar weights."""
    def __init__(self, data, blob, manifest):
        super().__init__(data, np.float32)
        self.blob = blob
        self.entries = {e['name']: e for e in manifest['matrices']}

    def __getitem__(self, name):
        from verify_marlin import decode
        if name not in self.entries:
            return super().__getitem__(name)
        e = self.entries[name]
        codes, scales = decode(self.blob, e)
        # Marlin multiplies the integer and scale in FP16 before MMA.
        values = ((codes.astype(np.float32) - 8) * np.repeat(scales.astype(np.float32), 128, axis=0)).astype(np.float16)
        return values[:e['k'], :e['n']].T.astype(np.float32)


def qwen_marlin_reference(source, sidecar, target):
    """Materialize decoded sidecar weights solely for the separate CPU VitRef."""
    from verify_marlin import decode
    manifest = json.loads((sidecar / 'manifest.json').read_text())
    entries = {entry['name']: entry for entry in manifest['matrices']}
    with (source.open('rb') as sf, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as data,
          (sidecar / 'weights.bin').open('rb') as pf, mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ) as blob,
          target.open('wb') as out):
        h = Header(data)
        out.write(data[:h.metadata_end])
        offset = 0
        for name, shape, kind, _ in h.tensors:
            encoded = name.encode()
            output_kind = 1 if name in entries else kind
            out.write(struct.pack('<Q', len(encoded)) + encoded)
            out.write(struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, output_kind, offset))
            block, size = SIZES[output_kind]
            offset = h.align(offset + int(np.prod(shape)) // block * size)
        out.write(bytes(h.align(out.tell()) - out.tell()))
        for name, shape, kind, start in h.tensors:
            if name in entries:
                e = entries[name]
                assert tuple(shape) == (e['k'], e['n'])
                codes, scales = decode(blob, e)
                values = ((codes.astype(np.float32) - 8) * np.repeat(scales.astype(np.float32), 128, axis=0)).astype('<f2')
                out.write(values[:e['k'], :e['n']].T.copy().tobytes())
            else:
                block, size = SIZES[kind]
                length = int(np.prod(shape)) // block * size
                out.write(data[h.payload + start:h.payload + start + length])
            out.write(bytes(h.align(out.tell()) - out.tell()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('family', choices=WIDTH)
    for name in ('baseline', 'compact', 'cpu', 'cuda'):
        ap.add_argument(name, type=Path)
    ap.add_argument('--marlin', type=Path, help='experimental group-128 INT4 sidecar')
    args = ap.parse_args()
    width = WIDTH[args.family]
    if args.marlin is not None and args.baseline.resolve() != args.compact.resolve():
        ap.error('--marlin requires the same original GGUF for both arms')
    if args.marlin is None and args.family == "qwen4":
        verify_qwen4_layout(args.baseline, args.compact)
    if args.marlin is None:
        assert args.compact.stat().st_size <= args.baseline.stat().st_size * MAX_SIZE_RATIO[args.family]
    with tempfile.TemporaryDirectory(prefix='herd-vision-gate-') as name:
        work = Path(name)
        images = [work / f'{i}.png' for i in range(3)]
        for i, (w, h) in enumerate(((64, 64), (64, 64), (96, 64))):
            y, x = np.indices((h, w))
            rgb = np.stack(((i+1)*3*x + y, x + (i+1)*5*y, (x ^ y)*7+i*83), axis=-1).astype('u1')
            Image.fromarray(rgb).save(images[i])

        old_cuda = encode(args.cuda, args.baseline, images, work, width, gpu=True)
        new_cuda = encode(args.cuda, args.compact, images, work, width, gpu=True, marlin=args.marlin)
        failures = []
        if args.marlin is not None:
            if args.family == 'inkling':
                with (args.compact.open('rb') as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data,
                      (args.marlin / 'weights.bin').open('rb') as bf, mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ) as blob):
                    manifest = json.loads((args.marlin / 'manifest.json').read_text())
                    oracle = [(grid, gold, 0.) for _, grid, gold in reference(MarlinWeights(data, blob, manifest), images)]
            else:
                reference_model = work / 'decoded-reference.gguf'
                qwen_marlin_reference(args.compact, args.marlin, reference_model)
                oracle = encode(args.cpu, reference_model, images, work, width, dense=True)
            for i, (ref, out) in enumerate(same_geometry(oracle, new_cuda)):
                result = measure(ref, out)
                print('marlin cuda oracle', i, result, flush=True)
                if result['rel_l2'] > MAX_CUDA_ORACLE_L2:
                    failures.append(('cuda oracle', i, result))
        for label, model, cuda in (('baseline', args.baseline, old_cuda), ('compact', args.compact, new_cuda)):
            if args.marlin is not None and label == 'compact':
                continue
            cpu = encode(args.cpu, model, images, work, width)
            if args.family == 'inkling':
                with model.open('rb') as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    oracle = [(grid, gold, 0.) for _, grid, gold in reference(Weights(data, np.float32), images)]
            else:
                # Upstream VitRef is separate dense math, not VitCpu or VitGpu.
                oracle = encode(args.cpu, model, images, work, width, dense=True)
            for backend, actual, limit in (('cpu', cpu, MAX_CPU_ORACLE_L2), ('cuda', cuda, MAX_CUDA_ORACLE_L2)):
                for i, (ref, out) in enumerate(same_geometry(oracle, actual)):
                    result = measure(ref, out)
                    print(label, backend, i, result, flush=True)
                    assert result['rel_l2'] <= limit, result
        for i, (ref, out) in enumerate(same_geometry(old_cuda, new_cuda)):
            result = measure(ref, out)
            print('quantization', i, result, flush=True)
            if not (result['rel_l2'] <= MAX_REL_L2 and result['cosine'] >= MIN_COSINE):
                failures.append(('quantization', i, result))
        old_times, new_times = benchmark_pair(args.cuda, args.baseline, args.compact, images[0], work, width, marlin=args.marlin)
        old_ms, new_ms = statistics.median(old_times), statistics.median(new_times)
        speedup = old_ms / new_ms
        min_speedup = THEORETICAL_MIN_SPEEDUP[args.family]
        print(f'CUDA image-to-embedding baseline ms: {old_times}', flush=True)
        print(f'CUDA image-to-embedding compact ms: {new_times}', flush=True)
        print(f'CUDA median baseline/compact: {old_ms:.3f}/{new_ms:.3f} ms; speedup {speedup:.3f}x (theoretical gate >= {min_speedup:.2f}x)', flush=True)
        if speedup + 1e-12 < min_speedup:
            failures.append(('latency', old_ms, new_ms, speedup, min_speedup))
        assert not failures, failures


if __name__ == '__main__':
    main()
