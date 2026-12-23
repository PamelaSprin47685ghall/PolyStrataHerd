#!/usr/bin/env python3
"""Build the standalone gfx1030 handoff probe without opening a device.

Use --build NEW_EXE, or --headers EMPTY_DIR for a separate compiler/ISA audit
(add -IEMPTY_DIR -ISRC). Optional --routes DIR embeds only the three ranks'
assignment bits for the timed R4 interior layers. Keep this output private.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import re
from struct import Struct
import subprocess
import tempfile


TESTS = Path(__file__).resolve().parent
INC = 'rocm_tp3_toss_production.inc'
# The mixed development and measured ROCm trees differ outside the probe.
# Accept only matched TU/header pairs, never a splice of the two trees.
PAIRS = {
    'cd88abb29b55de73b74789fa652341ae409de46bd08d1070a7f2d85dd2761dc9':
        '65df93b77543f87b90ca1df26303f2d2ae3a47513f6ca5e511367077e7a3fa08',
    '8f957af449feb4c361eefc39301acf86162eff149bff2eeb9edfcc7e3221a411':
        '634079108e7d24752cc55ee668651c16d4f6f4967b195dc77b68545e4f597e46',
}
HEADERS = {
    'herd_rocm_compat.cuh': 'b33e1962b6242c56b394b9459dd740730f2c38d7d5d213f9a90b9b398c4fe85c',
    'rocm_tp3_gr_u8.hpp': 'c597b547587d3104441b1e529f1aec78b3e446444d1ab6451effb18e07789d3f',
    'rocm_tp3_gr_u8_pack.cuh': 'ed8f16ee8afd89922d36870c01f49d7d2c9253c36a1d0dfd0816d395fd5ab766',
    'rocm_tp3_gr_u8_rows.cuh': '3f63c122996bedbbeeb002c624ae69f31de1c07303d5115104c772b2a517f952',
}


# The 335 full records include the first (untimed) beat and both boundary
# layers. Bind all bytes, including coordinates and picks, before projection.
RECORDS = (
    'cb090a1a9ae3f7f22fde55e2e9741de333ba54e6efc1233075cbeaa13b4e2114',
    'b5f069b917e3fbbe895f3089dc9d25f833daf9ed8de33191db579c4e9dce618b',
    '1ca8f3b2204caf443c2f7672f61dc867ba8e263d2dbb283e6bf8a17aa8b96690',
)
MASK_SHA = '7d2fb8d0f0f6962b30354722a05a83dcc2542a67e05ed53db8fb92e28a2a4ac1'


def route_masks(root: Path) -> bytes:
    record = Struct('<1302i')
    ranks = []
    for rank, digest in enumerate(RECORDS):
        with (root / f'r4_{rank}.bin').open('rb') as f:
            data = f.read(335 * record.size + 1)
        if len(data) != 335 * record.size or sha256(data).hexdigest() != digest:
            raise ValueError(f'wrong R4 recording for rank {rank}')
        ranks.append(record.iter_unpack(data))
    masks = bytearray()
    for beat, items in enumerate(zip(*ranks, strict=True)):
        for r, item in enumerate(items):
            if item[:2] != (r, beat) or item[2:22] != items[0][2:22]:
                raise ValueError('inconsistent rank or beat coordinates')
        for row in range(40 * 4):
            start = 22 + row * 8
            owner = [0, 0, 0]
            unique = set()
            for r, item in enumerate(items):
                for k, eid in enumerate(item[start:start + 8]):
                    if eid == -1:
                        continue
                    if not 0 <= eid < 256 or eid % 3 != (r + 1) % 3 or eid in unique:
                        raise ValueError('invalid or duplicate expert')
                    unique.add(eid)
                    owner[r] |= 1 << k
            if len(unique) != 8 or (owner[0] | owner[1] | owner[2]) != 255:
                raise ValueError('missing or duplicated routed slot')
            if beat and 1 <= row // 4 <= 38:
                masks.extend(owner)
    if sha256(masks).hexdigest() != MASK_SHA:
        raise ValueError('R4 mask order or coverage changed')
    return bytes(masks)


def write_headers(root, inc, masks):
    with (root / INC).open('x') as out:
        out.write(inc)
    with (root / 'rocm_tp3_toss_masks.inc').open('x') as out:
        if masks:
            (root / 'rocm_tp3_toss_masks.inc').chmod(0o600)
        print('#define TP3_TOSS_RECORDED', int(bool(masks)), file=out)
        if masks:
            print('namespace tp3_toss { inline constexpr unsigned char recorded_masks[] = {', file=out)
            for i in range(0, len(masks), 48):
                print(','.join(map(str, masks[i:i+48])) + ',', file=out)
            print('}; }', file=out)


def production(src, *, prefill=False):
    hip = (src / 'musa_sym_tp3.hip').read_bytes()
    hpp = (src / 'musa_sym_tp3.hpp').read_bytes()
    if PAIRS.get(sha256(hip).hexdigest()) != sha256(hpp).hexdigest():
        raise ValueError('unverified musa_sym_tp3 source pair; re-audit the transport')
    headers = {name: (src / name).read_bytes() for name in HEADERS}
    for name, data in headers.items():
        if sha256(data).hexdigest() != HEADERS[name]:
            raise ValueError(f'unverified GR dependency: {name}')

    # Extract the private helpers in declaration order. The pinned definitions
    # end with a closing brace at column zero, unlike their internal blocks.
    text = hip.decode()
    names = ('store_flag_rel', 'load_flag_acq', 'sum3_exact', 'sum3_f4_exact', 'order3_f4',
             'clamp_f16', 'pack_h2', 'pack_f4x2_to_h8', 'unpack_h8_to_f4x2',
             'moe_combine_local_f4x2', 'ld_vol_u4', 'advance_seq_last_cta')
    constants = re.findall(r'^constexpr int kSymTp3(?:World|Slots|MaxRows|MaxDim|FlagStride) = .*?;',
                           hpp.decode(), re.M)
    spin, = re.findall(r'^constexpr unsigned long long kSymTp3HipSpinLimitTicks = .*?;', text, re.M)
    types = re.findall(r'^typedef (?:uint32_t sym_tp3_u32x4|sym_tp3_u32x4 ).*?;', text, re.M)
    if len(constants) != 5 or len(types) != 2:
        raise ValueError('incomplete TP3 declarations')
    if prefill:
        # The paired probe also links the public transport. Never give it
        # two definitions of kSymTp3World and the other layout constants.
        headers['musa_sym_tp3.hpp'] = hpp
        constants = []
        names = tuple(name for name in names if name not in ('moe_combine_local_f4x2', 'advance_seq_last_cta'))
        spin = ''
    pieces = ['#pragma once', '#include <cmath>', 'namespace herd::grouped_moe {',
              *constants, spin, '#if defined(__HIP_DEVICE_COMPILE__)', *types, '#endif']
    for name in names:
        match, = re.finditer(rf'^__device__ __forceinline__ \w+ sym_tp3_{name}\(', text, re.M)
        pieces.append(text[match.start():text.index('\n}', match.end()) + 2])
    rows = headers['rocm_tp3_gr_u8_rows.cuh'].decode()
    if prefill:
        # Share the sum tree, but don't instantiate any of the R4 kernels.
        first = rows.index('__device__ __forceinline__ float4 gr_ordered_sum(')
        pieces.append(rows[first:rows.index('\n}', first) + 2])
    else:
        pieces.append(rows[rows.index('constexpr int gr_rows'):rows.index('\nvoid launch_gr_u8_rows(')])
    pieces.append('} // namespace herd::grouped_moe\n')
    return '\n'.join(pieces), headers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=TESTS.parent / 'src')
    parser.add_argument('--routes', type=Path, metavar='DIR')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--headers', type=Path, metavar='EMPTY_DIR')
    target.add_argument('--build', type=Path, metavar='NEW_EXE')
    args = parser.parse_args()
    try:
        inc, headers = production(args.src)
        masks = route_masks(args.routes) if args.routes else b''
        if args.headers:
            if any(args.headers.iterdir()):
                parser.error('header directory must be empty')
            write_headers(args.headers, inc, masks)
            return
        if args.build.exists() or args.build.is_symlink():
            parser.error('output already exists')
        # Compile from the checked bytes. Publish only a fully linked program,
        # and refuse a racing output even if it appeared during compilation.
        with tempfile.TemporaryDirectory(dir=args.build.parent) as tmp:
            root = Path(tmp).resolve()
            write_headers(root, inc, masks)
            for name, data in headers.items():
                (root / name).write_bytes(data)
            exe = root / 'toss'
            subprocess.run(['hipcc', '--offload-arch=gfx1030', '-std=c++20', '-DSTRATA_USE_HIP',
                            '-O3', '-Wall', '-Wextra', '-Werror', '-I', root,
                            TESTS / 'rocm_tp3_toss_parity.hip', '-o', exe], check=True)
            if masks:
                exe.chmod(0o700)
            args.build.hardlink_to(exe)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
