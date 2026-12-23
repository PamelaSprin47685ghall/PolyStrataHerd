#!/usr/bin/env python3
"""20c0acdd R4 working-set estimator; logical bytes, not DRAM counters.
Usage: python3 -B tools/rocm_tp3_workload.py /path/to/measure/joint [--dumps REF CAND] [--trace CSV]
Reconstruct R4 positions from the four archived runs. The optional full dumps
and 96-token trace check coordinates, logits and dispatches independently.
"""

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
from types import SimpleNamespace

import rocm_tp3_audit as audit
from rocm_tp3_audit import PROMPT, require

# SHA256 of full_B1_11/config.json, serialized with sorted keys and basenames
# as in the portable archive. Only the measurement mode and GDN bit may vary.
CONFIG = 'c854c9336b3215f944c1fc90abfb2c794e12d7a7436fe30f6655e2e0212f87bf'
GDN = 'HERD_ROCM_GDN_R4_COMPACT'
# SHA256 of literal BT lines with single LF terminators.
BT = 'dd35822ab5855841d01d35c0a57a2030d5d206671e46e938300f2be0c97b6a75'
E, H = 2048, 8192
# v heads, query heads, KV heads, experts per layer, vocabulary rows, D2D GB/s
RANKS = [(10, 6, 1, 85, 82816, 435.08), (10, 4, 2, 85, 82816, 434.46), (12, 6, 1, 86, 82688, 435.01)]


def calibration(folder, mode, arm):
    cfg, rec, geometry, segments, _ = audit.load(folder, mode)
    env = cfg['env'].copy()
    require(env[GDN] == arm, 'wrong GDN arm')
    env[GDN] = '1'
    env[audit.PP] = '0'
    if mode == 'dump':
        env.pop(audit.DUMP)
    require(cfg['length'] == (32 if mode == 'pp' else 512), 'wrong request length')
    normalized = dict(cfg, env=env, args=[Path(x).name for x in cfg['args']], length=512, rounds=1)
    require(
        hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest() == CONFIG,
        'not the calibrated configuration',
    )
    for rank, (v, h, k, b, V, _) in enumerate(RANKS):
        rem = (rank + 1) % 3
        layout = (
            f'GDN(k={v // 2},v={v},conv={256 * v},inner={128 * v}) '
            f'QSA(h={h},kv={k},wo_in={256 * h}) '
            f'Shared(run={int(rank < 2)},ff=256,off={256 * int(rank == 1)}) '
            f'ExpertRem={rem} Vocab(local={V},draft={43648 if rank == 2 else 43712})'
        )
        require(
            b == len(range(rem, 256, 3)) and geometry[rank].endswith(layout),
            'rank geometry changed',
        )
    require(rec['captures'] == (6 if mode == 'pp' else 21), 'capture count changed')
    expected = [(19, 22, 38)] * 3 if mode == 'pp' else [(335, 341, 670), (6, 2, 6)]
    require(audit.signature(segments) == expected, 'different R4/R2 accounting')
    return rec['results']


def rows(folder, arm):
    (result,) = calibration(folder, 'plain', arm)
    lines = (folder / 'stdout').read_text().splitlines()
    require([s for s in lines if s.startswith('T ')] == ['T 104705', 'T 95871'], 'different initial tokens')
    require(
        [s.split()[1:4] for s in lines if s.startswith('BDONE ')]
        == [['0', '512', 'length'], ['1', '512', 'length']],
        'slot order changed',
    )
    bt = [s for s in lines if s.startswith('BT ')]
    require(hashlib.sha256(('\n'.join(bt) + '\n').encode()).hexdigest() == BT, 'different BT history')
    slots = (int(line.split()[1]) for line in bt)
    groups = [(slot, len(list(g))) for slot, g in itertools.groupby(slots)]
    require(len(groups) == 672 and groups[-2:] == [(0, 1), (1, 10)], 'not the calibrated tail')
    pos = [PROMPT, PROMPT]
    beats = []
    for i in range(335):
        beats.append(tuple(pos))
        for s in range(2):
            slot, n = groups[2 * i + s]
            require(slot == s and n in (1, 2), 'illegal beat')
            pos[s] += n
    require(pos == [2526, 2517], 'wrong R4 endpoint')
    return beats, result['toks']


def check_dump(path, arm, beats):
    calibration(path, 'dump', arm)
    raw = (path / 'stderr').read_text()
    observed = [
        tuple(map(int, m))
        for m in re.findall(
            r'\[tp3-verify-row\] offset=(\d+) seq=(\d+) pos=(\d+) token=\d+ snap=(-?\d+) n=4 row=(\d+) pick=\d+',
            raw,
        )
    ]
    expected = [
        ((2 + 4 * i + 2 * s + j) * 248320 * 4, s + 1, p + j, s if not j else -1, 2 * s + j)
        for i, beat in enumerate(beats)
        for s, p in enumerate(beat)
        for j in (0, 1)
    ]
    require(observed == expected, 'wrong offsets, seq, positions, snapshot or row')


def check_trace(path):
    with path.open('rb') as fp:
        require(
            hashlib.file_digest(fp, 'sha256').hexdigest()
            == '15950fae48947686b38f3abd98f426235af5a7372390a86c48efc0f003899055',
            'not the calibrated 96-token trace',
        )
    decode = defaultdict(list)
    with path.open(newline='') as fp:
        for r in csv.DictReader(fp):
            if r['Kind'] == 'KERNEL_DISPATCH':
                k = (
                    r['Kernel_Name']
                    .replace('(anonymous namespace)::', '')
                    .split('(')[0]
                    .split('<')[0]
                    .split('::')[-1]
                )
                decode[r['Agent_Id']].append((int(r['Start_Timestamp']), k))
    require(sorted(decode) == ['Agent 1', 'Agent 2', 'Agent 3'], 'card list')
    for card, events in decode.items():
        names = [k for _, k in sorted(events)]
        first = [i for i, k in enumerate(names) if k == 'sym_tp2_broadcast_hc_rows_kernel']
        last = [i for i, k in enumerate(names) if k == 'sym_tp3_lmhead_reduce_merge_perrow_kernel']
        require((len(first), len(last)) == (63, 125), 'wrong trace')
        for b, lo in enumerate(first[:61]):
            w = names[lo : last[2 * b + 1] + 1]
            c = Counter(w)
            sparse = b >= 20
            tags = {
                'sym_tp3_allreduce_perrow_fp16_kernel': 'A',
                'imma_u4_moe_decode_down_fw256_dedup_r4_lv64_kernel': 'D',
                'sym_tp3_moe_combine_ar_gr_write_perrow_fp16_kernel': 'M',
            }
            require(''.join(tags.get(n, '') for n in w) == 'ADM' * 40, 'missing AR or MoE')
            require(
                len(w) == (923 if sparse else 913)
                and c['rocm_gdn_r4_state_kernel'] == 30
                and c['q4_idx_store_pool_seqs_kernel'] == 10
                and c['imma_u8_router_shgate_fast_rN_kernel'] == 40,
                'layer counts',
            )
            require(
                c['imma_gr_prep_norm_quant_kernel']
                == c['imma_gr_down_prequant_rN_kernel']
                == c['imma_gr_finish_up_128cta_rN_kernel']
                == 81,
                'GR triple',
            )
            require(
                c['q4_qsa_score_kernel']
                == c['rocm_qsa_topk_kernel']
                == c['qsa_fp16_split']
                == c['qsa_fp16_merge']
                == 20 * int(sparse),
                'sparse dispatch count',
            )


def count(beats):
    c = Counter()
    for pair in beats:
        for p in pair:
            # In a two-row slot, room(2)>2048 selects sparse for both rows.
            sparse = p + 2 > 2048
            c['sparse_pairs' if sparse else 'dense_pairs'] += 1
            a, b = p + 1, p + 2
            c['completed_blocks'] += (a % 4 == 0) + (b % 4 == 0)
            if not sparse:
                c['dense_union'] += b
                c['dense_row_cells'] += a + b
                continue
            c['pool_union_blocks'] += b // 4
            # Both queries choose 512 complete blocks plus the raw tail. If the
            # second completes a block the first's 3 tail cells can overlap it.
            c['union_min'] += 2048 + max(a % 4, b % 4)
            c['union_max'] += b
            for n in (a, b):
                full, tail = divmod(n, 4)
                cells = 2048 + tail
                c['cells'] += cells
                c['pool_blocks'] += full
                c['topk_score_reads'] += full if full > 512 else 0
                c['true_topk_rows'] += int(full > 512)
                c['chunks'] += (cells + 63) // 64
                c['empty_chunks'] += int(tail == 0)
    return c


def model(rank, n, t):
    v, h, k, b, V, bw = RANKS[rank]
    D = 128 * v
    Q = 256 * h
    K = 256 * k

    def w4(i, o):
        return (i // 2 + 8) * o

    def w8(i, o):
        return (i + 8) * o

    def g(o):
        return w8(H, o) + w8(256, H)

    W = 30 * (w4(E, 3 * D) + w4(D, E) + w8(E, 64)) + 10 * (
        w4(E, 2 * Q) + w4(Q, E) + 2 * w8(E, K) + w8(E, 512) + w8(E, 128)
    )
    W += (
        80 * g(272)
        + g(256)
        + 40 * (w8(E, 256) + 2 * E + 2 * w4(E, 256) + w4(256, E))
        + w8(E, H)
        + w8(E, E)
        + 800 * V
    )
    require(W == [730436608, 725152768, 761975808][rank], 'weight formula drift')
    # X is a four-row FP32 E-vector, C is four CompactX rows, L is 4-row HC.
    X = 16 * E
    L = 16 * H
    C = 4 * (E + 8)
    # Once per kernel per direction, per tensor slice. Count consumers of
    # separate kernels, do not multiply metadata per thread or per CTA.
    # W_out of each stage is counted by the producer. Explicitly noted
    # exceptions: ao covers wo write, AR read/write and GR prep read together.
    d = {}
    d['matrix_6x'] = 6 * 30 * v * 128**2 * 4
    d['conv_6x'] = 6 * 30 * 6 * D * 4
    d['ple_hist_6x'] = 6 * 9 * H * 4
    d['GR_residual_Xn'] = (81 + 40 + 2 * 40 + 2 * 81) * L
    d['GR_segments'] = 2 * 81 * 16 * (E + 8)
    d['GR_partials'] = 64 * (80 * (272 + 260) + 2 * 256)
    d['GR_lo_inj_mixed'] = 81 * (4096 + X) + 2 * 80 * 64
    d['ao'] = 4 * 40 * X
    d['GDN_internal'] = 30 * (X + 2 * C + 16 * (10 * D + 4 * v) + 2 * 4 * (D + 8))
    # PLE embedding, quantization and 2 projections; conv input and gated
    # materialization and residual updates. Exclude CPU table & H2D.
    d['PLE_broadcast'] = X + L + X + 3 * C + 2 * (L + X) + 3 * L + 4 * L
    # rank2 dispatches the shared placeholder but does not read it into M.
    d['moe_shared'] = 40 * (2 * 4 * 256 * 4 + X * (1 + int(rank < 2)))
    d['router'] = 40 * (X + 2 * C + 2 * 4096 + 16 * (1 + int(rank < 2)) + 4 * 128 + 128)
    # The routed terms depend on local nonnegative slots S and unique IDs U.
    # 512 floats H and 2048 floats D, each written and read once; one weight.
    per_slot = 2 * 4 * (512 + 2048) + 4
    per_unique = 2 * w4(E, 512) + w4(512, E)
    # QSA index projection writes Kraw, Qraw. Kraw read & raw ring store.
    # Each completed block: four source vectors (ring/current), one pool write.
    # IQ RoPE input/output + score consumption only after switching to sparse.
    sp = t['sparse_pairs']
    de = t['dense_pairs']
    s = 2 * sp

    def layers(x):
        return x * 10 / n

    d['idx_ring'] = layers(4 * n * (512 * 4 + 3 * 128 * 4) + t['completed_blocks'] * 5 * 128 * 4)
    d['idx_pool_Q_scores'] = layers(
        s * 512 * 4 * 3 + 512 * t['pool_blocks'] + s * 4096 + 4 * t['topk_score_reads']
    )
    d['ids_counts'] = layers(2 * 4 * (t['cells'] + s))
    # One KV vector per selected cell in each row; dense pair read once per
    # slot here. True requests, split union and dense multiplicities below.
    d['KV_write'] = 10 * 4 * 1024 * k
    d['KV_read'] = layers((t['cells'] + t['dense_union']) * 1024 * k)
    d['split_merge'] = layers(2 * h * 4 * (256 * t['chunks'] + 2 * 33 * s))
    d['dense_scores_partials'] = layers(
        4 * h * (4 * t['dense_union'] + 2 * t['dense_row_cells']) + 2 * 4 * h * 32 * 256 * (2 * de)
    )
    # 3 separate quantizers and 5 projections; 2Q/K/V outputs consumed
    # once; Q/K RoPE materialization; attention output, Q8_1, CompactX.
    d['QSA_local'] = 10 * (
        3 * X
        + 8 * C
        + 2 * 16 * (2 * Q + 2 * K)
        + 2 * 16 * (Q + K)
        + 2 * 16 * Q
        + 2 * 4 * (Q // 32) * 36
        + 2 * 4 * (Q + 8)
    )
    d['head'] = X + C + 8192 + 8192 + 16 + 2 * 128 + 2 * 4 * 12 * (V // 32)
    # This is an arithmetic sensitivity exercise, not actual routing.
    U = b * (1 - (248 / 256) ** 4)
    S = 32 * b / 256
    W_u = 40 * U * per_unique
    A_s = 40 * S * per_slot
    total = W + sum(d.values()) + W_u + A_s
    obs = {}
    obs['sparse_union_min'] = layers(t['union_min'] * 1024 * k)
    obs['sparse_union_max'] = layers(t['union_max'] * 1024 * k)
    obs['sparse_KV_requests'] = layers(t['cells'] * 1024 * k)
    obs['dense_KV_requests'] = layers((k * t['dense_union'] + 2 * t['dense_row_cells']) * 512)
    obs['score_pool_requests'] = layers(512 * t['pool_blocks'])
    obs['score_pool_union'] = layers(512 * t['pool_union_blocks'])
    obs['score_IQ_requests'] = layers(2048 * t['pool_blocks'])
    obs['GR_low_read_requests'] = 81 * 128 * 16384 + 80 * 256
    obs['GR_seg_code_read_requests'] = (80 * 17 + 16) * 32768
    obs['GDN_compact_code_read_front'] = 30 * (3 + 48 * v) * 8192
    obs['router_X_read_requests'] = 40 * 33 * X
    obs['ID_read_GU_DN'] = 40 * 2 * 512 * 128
    obs['uniform_moe_H_read'] = 40 * S * 16 * 512 * 4
    obs['uniform_moe_Xcodes_read'] = 40 * S * 16 * 2048
    obs['head_Xcodes_read'] = 8192 * (V // 32)
    obs['coherent_AR_tx'] = 80 * 4 * 2048 * 2
    obs['coherent_AR_rx'] = 2 * 80 * 4 * 2048 * 2
    obs['coherent_head_tx'] = 4 * 16
    obs['coherent_head_rx'] = int(rank == 2) * 2 * 4 * 16
    obs['host_at_embed_ple_in'] = 4 * (2 * 8 + 2 * E * 4)
    obs['host_picks_out'] = int(rank == 2) * 4 * 8
    obs['minimum_flag_write'] = 81 * 4 * 4
    obs['minimum_flag_read'] = 81 * 4 * 4 * 2
    adj = {
        'GDN_BA_nonpadding': -30 * (w8(E, 64) - (24 * E + 8 * 2 * v)),
        'GR_down_nosums': -4 * (80 * (272 * 2 - 260) + 256),
    }
    return {
        'rank': rank,
        'logical_components_B': d,
        'logical_no_route_B': sum(d.values()),
        'fixed_reference_weight_B': W,
        'corrections_not_added_B': adj,
        'uniform_U': U,
        'uniform_S': S,
        'route_weight_B': W_u,
        'route_activations_B': A_s,
        'slot_B': per_slot,
        'unique_B': per_unique,
        'logical_uniform_B': total,
        'conditional_ms': total / (1e6 * bw),
        'required_U_at_1945_uniform_S': (1.945e9 - W - sum(d.values()) - A_s) / (40 * per_unique),
        'independent_sensitivity_dont_add_B': obs,
    }


def estimate(args):
    full = [args.joint / ('full_' + s) for s in ('A1_10', 'B1_11', 'B2_11', 'A2_10')]
    pp = [args.joint / s for s in ('pp1_11', 'pp2_11')]
    data = [rows(folder, arm) for folder, arm in zip(full, '0110', strict=True)]
    beats, tokens = data[0]
    require(all(item == data[0] for item in data), 'different positions or tokens')
    for folder in pp:
        for result in calibration(folder, 'pp', '1'):
            require(
                result['toks'] == {s: ids[:32] for s, ids in tokens.items()}, 'different PP session output'
            )
    timings = {}
    for key, folders in [('pp', pp), ('decode', full[1:3])]:
        rec = audit.timings(folders, key)
        for run in rec['runs']:
            run['path'] = Path(run['path']).name
        timings[key] = rec
    quality = None
    if args.dumps:
        for folder, arm in zip(args.dumps, '01', strict=True):
            check_dump(folder, arm, beats)
        quality = audit.kl(SimpleNamespace(dumps=args.dumps, plain=full[:2], changed=[GDN], bitwise=True))
        require(quality['rows'] == 1357 and quality['pass_gate'], 'full vocabulary replay failed')
        for key in ('reference', 'candidate'):
            quality[key] = Path(quality[key]).name
    if args.trace:
        check_trace(args.trace)
    require(
        [i + 1 for i, pair in enumerate(beats) if min(pair) >= 2047] == list(range(21, 336))
        and max(max(pair) for pair in beats[:20]) <= 2046,
        'unexpected sparse switch',
    )
    windows = {}
    for name, part in [('all', beats), ('timed', beats[1:]), ('sparse', beats[20:])]:
        counts = count(part)
        ranks = [model(r, len(part), counts) for r in range(3)]
        # All three ranks together receive 4 x 8 slots per layer. Count each
        # slot once and suppose none share an expert across rows.
        base = sum(r['fixed_reference_weight_B'] + r['logical_no_route_B'] for r in ranks)
        ceiling = base + 40 * 32 * (ranks[0]['slot_B'] + ranks[0]['unique_B'])
        windows[name] = dict(beats=len(part), counts=counts, ranks=ranks, three_rank_no_dedup_B=ceiling)
    return dict(**timings, quality=quality, trace96_checked=bool(args.trace), windows=windows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('joint', type=Path)
    p.add_argument('--dumps', nargs=2, type=Path, metavar=('REF', 'CAND'))
    p.add_argument('--trace', type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(estimate(args), indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
