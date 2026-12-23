#!/usr/bin/env python3
"""Build the two-arm TP3 R8 probe against the measured ROCm tree, never the mixed tree.

--src SRC --headers EMPTY_DIR: emit device code for a separate HIP/ISA check.
--src SRC --compile EMPTY_DIR: build both HIP objects, no device required.
Add --objects PRODUCTION_OBJ_DIR to --compile to also link the replay executable.
Add --paired to include the two-request MoE exchange experiment (libcrypto).
No mode executes the result. The public production path is the reference arm.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
INC = 'rocm_tp3_r8_device.inc'
FLAGS = ['--offload-arch=gfx1030', '-std=c++20', '-DSTRATA_USE_HIP', '-O3', '-Wall', '-Wextra', '-Werror']
SOURCE = {
    'imma_u4_experts.hip': '87153272c7700c7f691577247867e2f23836b9ba7060b17b89ef33d0aad6c9d6',
    'imma_u4_experts.hpp': 'af0ad26d5efbca8b5c395eb745626d6f427dfaebbbc2726862121d165a6e2e4b',
    'imma_repack.hpp': '2e5b73851a08ac2bcf723a270ba4b389766baf16146758363a896c49813cae53',
    'rocm_tp3_route_plan.hpp': '2aa3184a0e7a385b474edd548e51a427002ebdfcdcc516e8740de54efc3b4161',
    'rocm_tp3_gr_u8.hpp': 'c597b547587d3104441b1e529f1aec78b3e446444d1ab6451effb18e07789d3f',
    'herd_rocm_compat.cuh': 'b33e1962b6242c56b394b9459dd740730f2c38d7d5d213f9a90b9b398c4fe85c',
}
OBJECTS = {
    'imma_repack.hip.o': 'eadcb12c76b78bf06f2a0d7871d504b70f83fd9052bbf31529fa5d369ebd43a9',
    'musa_sym_tp3.hip.o': '7c520f4a8a2aa7c6dfe9b874dc991c60a7a1c5034d171bd478945851797d9b6c',
    'imma_u4_experts.hip.o': '91b4878413f45eb8886af595943c8a06435c55787e7af61c8f0e3ea6648b215c',
    'imma_gr_u4_asym.hip.o': 'f952c74f214dd9d1e808f0b729b01c427152b0d17b4e26f66e73db65d1e0b5dc',
}


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'not a measured dependency: {path.name}')
    return data


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'unexpected number of kernel anchors: {old}')
    return text.replace(old, new)


def kernels(text, sliced=True):
    # The only changed kernel inputs are the bucket range and its owner.
    # Select a task before any slot, weight or activation load, even for
    # the quantizer whose unsliced variant tests the slot first.
    for name in ('gu_dp4a_r8', 'local_quant_512', 'down_dp4a_r8'):
        decl = text.index(f'\nimma_u4_moe_prefill_{name}_kernel(')
        start = text.rindex('\ntemplate <', 0, decl) + 1
        end = text.index('\n}', decl) + 2
        body = text[start:end]
        if sliced:
            body = replace_once(body, 'const int32_t* __restrict__ offsets,', 'const Plan* __restrict__ plan,')
            # All three signatures end with the same two grid parameters.
            grid = body.index('int eid_rem = 0, int eid_stride = 1) {')
            body = body[:body.rindex(',', 0, grid)] + body[body.index(') {', grid):]
            lo = body.index('    const int eid = eid_rem + int(blockIdx.y) * eid_stride;')
            hi = body.index('\n', body.index('    if (start >= end) return;', lo))
            select = '''    const unsigned i = blockIdx.y;
    if (plan->count > capacity || i >= plan->count) return;
    const auto [eid, start, end] = decode(plan->words[i]);'''
            if name == 'local_quant_512':
                select += '\n    if (!d_slots_layer[eid]) return;'
            body = body[:lo] + select + body[hi:]
            # The pinned prefetch loop copies its final unused register.
            # Give that dead value a defined initial state in the new TU.
            if name.startswith('gu'):
                body = replace_once(body, 'uint4 g_nxt, u_nxt;', 'uint4 g_nxt{}, u_nxt{};')
            if name.startswith('down'):
                body = replace_once(body, 'uint4 w_nxt;', 'uint4 w_nxt{};')
        yield body


def paired_sources(src):
    import rocm_tp3_toss_build as transport

    # Bind the combine, the GR arithmetic and the transfer helpers to the
    # measured revision. Keep both row loops intact; replace only handshakes.
    digest = '8f957af449feb4c361eefc39301acf86162eff149bff2eeb9edfcc7e3221a411'
    text = checked(src / 'musa_sym_tp3.hip', digest).decode()
    helpers, files = transport.production(src, prefill=True)
    if sha256(files['musa_sym_tp3.hpp']).hexdigest() != transport.PAIRS[digest]:
        raise ValueError('mixed prefill headers')
    lo = text.index('__device__ __forceinline__ float sym_tp3_block_max_256_shfl(')
    hi = text.index('__device__ __forceinline__ float4 sym_tp3_ld_vol_f4(', lo)
    files[transport.INC] = helpers.encode()
    files['rocm_tp3_pp_math.inc'] = text[lo:hi].encode()
    kernel = text.index('\nsym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel(')
    send = text.index('    const size_t j4_0 = ', kernel)
    fence = text.index('    __threadfence_system();', send)
    reduce = text.index('    float4* __restrict__ s_tot4 = ', fence)
    done = text.index('\n    __syncthreads();', reduce)
    files['rocm_tp3_pp_send.inc'] = text[send:fence].encode()
    files['rocm_tp3_pp_reduce.inc'] = text[reduce:done].encode()
    return files


def build(args):
    if args.objects and not args.compile:
        raise ValueError('--objects requires --compile')
    dest = (args.headers or args.compile).resolve()
    if any(dest.iterdir()):
        raise ValueError('output directory must be empty')
    files = {name: checked(args.src / name, digest) for name, digest in SOURCE.items()}
    generated = {INC: ('\n\n'.join(kernels(files.pop('imma_u4_experts.hip').decode())) + '\n').encode()}
    sources = ['r8_launch', 'r8_replay']
    flags = FLAGS.copy()
    if args.paired:
        generated.update(paired_sources(args.src))
        sources.append('pp_exchange')
        flags.append('-DTP3_PP_PAIRED')
    if args.headers:
        for name, data in generated.items():
            with (dest / name).open('xb') as out:
                out.write(data)
        return
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        for name, data in (files | generated).items():
            (root / name).write_bytes(data)
        # Link exactly the bytes that passed validation, even if a concurrent
        # build replaces one of the source objects during compilation.
        objects = []
        if args.objects:
            for name, digest in OBJECTS.items():
                path = root / name
                path.write_bytes(checked(args.objects / name, digest))
                objects.append(path)
        outputs = []
        for part in sources:
            obj = root / (part.split('_', 1)[1] + '.o')
            subprocess.run(['hipcc', *flags, '-I', root, '-c', HERE / f'rocm_tp3_{part}.hip', '-o', obj], check=True)
            outputs.append(obj)
        if objects:
            exe = root / 'replay'
            libs = ['-lcrypto'] if args.paired else []
            subprocess.run(['hipcc', FLAGS[0], *outputs, *objects, *libs, '-o', exe], check=True)
            outputs.append(exe)
        for item in outputs:
            (dest / item.name).hardlink_to(item)
            print(sha256(item.read_bytes()).hexdigest(), item.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--objects', type=Path)
    parser.add_argument('--paired', action='store_true')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--headers', type=Path)
    target.add_argument('--compile', type=Path)
    try:
        build(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
