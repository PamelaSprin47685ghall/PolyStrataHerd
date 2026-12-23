"""Audit TP3 BGEN artifacts (config.json, result.json, stdout, stderr, optional logits.bin).

    python tools/rocm_tp3_audit.py pp RUN1 RUN2
    python tools/rocm_tp3_audit.py decode FULL
    python tools/rocm_tp3_audit.py kl REF_DUMP NEW_DUMP --plain REF NEW --changed HERD_ROCM_QSA_TOPK --bitwise

PP and decode report independent measurements, never a joint pass. KL compares
all rows of paired, same-history runs, not a common prefix of diverging texts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from xiyou_tick_parse import parse_bgen_ticks

PROMPT = 2016
VOCAB = 248320
DUMP = 'HERD_TP3_DUMP_LOGITS_PATH'
PP = 'HERD_ROCM_TP3_PP_WALL'
WALL = re.compile(r'\[tp3-pp-wall\] rows=(\d+) chunks=(\d+) first=(\d+) last=(\d+) marks=(\d+) wall_ms=([\d.]+)')
PROFILE = re.compile(r'\[herd-sym-tp3\] bgen_step MTP beats=(\d+) avg_beat_ms=([\d.]+) draft_ms=([\d.]+) '
                     r'verify_ms=([\d.]+) commit_ms=([\d.]+) accept=(\d+)/(\d+) \([\d.]+%\)')
EVAL = re.compile(r'\[tp3-eval-row\] offset=(\d+) n=1 row=0')
VERIFY = re.compile(r'\[tp3-verify-row\] offset=(\d+) seq=(\d+) pos=(\d+) token=(\d+) '
                    r'snap=(-?\d+) n=(\d+) row=(\d+) pick=(\d+)')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(x):
    return math.isfinite(x) and x > 0


def profile(line):
    m = PROFILE.fullmatch(line)
    require(m, f'invalid MTP profile: {line}')
    steps, hits, offered = map(int, m.group(1, 6, 7))
    beat, draft, verify, commit = map(float, m.group(2, 3, 4, 5))
    require(steps > 1 and steps <= offered <= 2 * steps and hits <= offered, 'invalid acceptance counters')
    require(all(map(positive, (beat, draft, verify, commit))) and
            abs(beat - draft - verify - commit) <= .00201, 'inconsistent beat breakdown')
    # The engine counts all offers but excludes the first beat of each call from timing.
    return dict(beats=steps, timed=steps - 1, r4=offered - steps, r2=2 * steps - offered,
                accepted=hits, offered=offered, verify_ms=verify, draft_ms=draft, commit_ms=commit, beat_ms=beat)


def check_protocol(lines, results, length):
    # These are line numbers for ordering only. Timing comes from the harness,
    # not from artificial timestamps on an untimed transcript.
    pending = []
    finished = 0
    paired_steps = []
    for number, line in enumerate(lines):
        pending.append((number, line))
        if not line.startswith('BDONE '):
            continue
        finished += 1
        i, last = divmod(finished - 1, 2)
        slot, count, reason, ms = line.split()[1:]
        require(results[i]['bdone'][slot] == [int(count), reason, float(ms)], 'BDONE disagrees with result')
        if last:
            slots = parse_bgen_ticks(pending, expected_n=length)['slots']
            require(set(results[i]['toks']) == set(results[i]['bdone']) == {'0', '1'}, 'expected exactly two slots')
            for s, data in enumerate(slots):
                ids = data['ids']
                require(ids == results[i]['toks'][str(s)] and all(0 <= v < VOCAB for v in ids),
                        f'invalid token stream round {i}, slot {s}')
            # Each paired call emits one or two BT 0 followed by one or
            # two BT 1. After a slot closes there are no more transitions.
            order = [line.split()[1] for _, line in pending if line.startswith('BT ')]
            paired_steps.append(sum(a == '0' and b == '1' for a, b in zip(order, order[1:])))
            pending.clear()
    require(finished == 2 * len(results) and not any(line.startswith(('BT ', 'BADM ', 'T ')) for _, line in pending),
            'incomplete or extra BGEN request')
    return paired_steps


def _check_steps(segments, paired_steps, length):
    # A two-slot no-guess step breaks the MTP loop. The surviving slot
    # can start a new call, which the engine logs only if it has >1 beat.
    index = 0
    for paired in paired_steps:
        require(index < len(segments), 'missing dual-slot profile')
        first = segments[index]
        index += 1
        tail = paired - first['r4']
        require(first['r4'] and tail in (0, 1) and not (tail and first['r2']), 'wrong R4/R2 counts')
        left = 2 * (length - 1) - first['offered'] - first['accepted'] - 2 * tail
        if tail and index < len(segments) and not segments[index]['r4']:
            last = segments[index]
            index += 1
            left -= last['offered'] + last['accepted']
            require(left in (0, 1), 'wrong single-slot tail length')
        else:
            # One unreported R2 can emit an anchor and a bonus, followed
            # by one last unverified row. Without a break only that row fits.
            require(0 <= left <= (3 if tail else 1), 'MTP counters do not cover the generated stream')
    require(index == len(segments), 'extra MTP profile')


def load(folder, mode):
    cfg = json.loads((folder / 'config.json').read_text())
    rec = json.loads((folder / 'result.json').read_text())
    out = (folder / 'stdout').read_text().splitlines()
    err = (folder / 'stderr').read_text()
    env, args, length = cfg['env'], cfg['args'], cfg['length']
    rounds = 3 if mode == 'pp' else 1
    require(cfg['rounds'] == len(rec['results']) == rounds and length >= 3, 'wrong request count')
    require(cfg['n_vocab'] == VOCAB and re.fullmatch('[a-f0-9]{32}', cfg['md5']) and
            re.fullmatch('[a-f0-9]{64}', cfg['prompts_sha256']), 'missing binary, prompt or vocabulary identity')
    require(args[1:5:2] == ['--model', '--draft-model'] and
            args[5:] == ['--layer-split', '14,27', '--max-context', '4096', '--batch', '2', '--batch-mtp', '--serve'],
            'expected an unprofiled TP3 B=2 MTP serve command')
    require(env['HERD_ROCM_SYM_TP3'] == env['HERD_MUSA_BGEN_PROF'] == '1' and
            env['HERD_ROCM_TP3_EXP_ROT'] == env['HERD_ROCM_TP3_SHARED_BAL'] == '0' and
            env[PP] == str(int(mode == 'pp')) and (DUMP in env) == (mode == 'dump'), 'wrong measurement mode')
    require(rec['rc'] == 0 and 'the engine ends (exit code 0)' in err and
            not re.search(r'FATAL|fallback-trio|timed out|\btimeout\b', err, re.I) and
            not any(line.startswith(('ERR', 'FATAL')) for line in out), 'engine error, timeout or fallback')
    geometry = sorted(line for line in err.splitlines() if 'geometry active' in line)
    captures = Counter(re.findall(r'\[tp3-graph\] capture-ok dev=(\d+)', err))
    require(geometry == sorted(rec['geometry']) and len(geometry) == 3 and
            all(f'rank={i} geometry active' in s for i, s in enumerate(geometry)) and
            set(captures) == {'0', '1', '2'} and sum(captures.values()) == rec['captures'], 'incomplete three-rank run')
    prompts = re.findall(r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in', err)
    done = [line for line in out if line.startswith('DONE ')]
    require(prompts == [('2016', '0', '2016')] * (2 * rounds) and rec['prompt_counts'] == list(map(list, prompts)) and
            done == rec['done'] and all(s.startswith('DONE 1 2016 ') for s in done), 'short or reused prompt')
    paired_steps = check_protocol(out, rec['results'], length)
    walls = list(map(list, WALL.findall(err)))
    require(walls == rec['wall_calls'] and len(walls) == err.count('[tp3-pp-wall]') == (6 if mode == 'pp' else 0),
            'missing or unexpected synchronized PP timing')
    dump = mode == 'dump'
    require((folder / 'logits.bin').exists() == dump and err.count('[tp3-eval-row]') == 2 * int(dump) and
            err.count('[tp3-verify-row]') == rec['dump_rows'] and bool(rec['dump_rows']) == dump, 'wrong dump coverage')
    bgen = [s for s in err.splitlines() if 'bgen_step MTP' in s]
    require(bgen == rec['bgen'] and len(bgen) >= rounds, 'missing MTP profile')
    segments = [profile(s) for s in bgen]
    _check_steps(segments, paired_steps, length)
    return cfg, rec, geometry, segments, err


def timings(folders, mode):
    require(len({p.resolve() for p in folders}) == len(folders), 'duplicate run')
    summaries, hot, verify_ms = [], [], []
    identity = None
    for folder in folders:
        cfg, rec, geometry, segments, _ = load(folder, mode)
        current = cfg, geometry, rec['results'][0]['toks'], signature(segments), rec['captures']
        if identity is None:
            identity = current
        require(identity == current and all(r['toks'] == current[2] for r in rec['results']), 'mixed runs or token drift')
        if mode == 'pp':
            times = []
            for *shape, ms in rec['wall_calls']:
                require(shape == ['2015', '2', '1024', '991', '0'] and positive(float(ms)), 'wrong PP work')
                times.append(float(ms))
            hot.extend(times[2:])
            summaries.append(dict(path=str(folder), warmup_ms=times[:2], hot_ms=times[2:], mean_ms=statistics.mean(times[2:])))
        else:
            require(cfg['length'] == 512 and segments[0]['r4'] and len(segments) <= 2 and
                    all(not s['r4'] for s in segments[1:]), 'expected a 512-token dual-slot run with optional R2 tail')
            run = rec['results'][0]
            require(positive(run['wall_ms']), 'invalid wall time')
            slots = []
            for key, ids in run['toks'].items():
                gen, ttft = run['gen_ms'][key], run['ttft_ms'][key]
                require(positive(gen) and positive(ttft) and gen + ttft <= run['wall_ms'] + .02, 'invalid slot clocks')
                unique = len(set(zip(ids, ids[1:], ids[2:])))
                slots.append(dict(slot=int(key), intervals=len(ids) - 1, ttft_ms=ttft, gen_ms=gen,
                                  tok_s=511000 / gen, unique=len(set(ids)), rep3=1 - unique / 510))
            # A bonus can close one slot while the other continues in this
            # same MTP call. Its mixed mean cannot certify an R4 time.
            if not segments[0]['r2']:
                verify_ms.append(segments[0]['verify_ms'])
            summaries.append(dict(path=str(folder), slots=slots, segments=segments, wall_ms=run['wall_ms']))
    if mode == 'decode' and not verify_ms:
        return dict(mode=mode, md5=cfg['md5'], prompts_sha256=cfg['prompts_sha256'], runs=summaries,
                    mean_ms=None, work_model_fraction=None, limit_ms=9.360, within_limit=False,
                    reason='R4 and R2 share a timing window')
    mean = statistics.mean(hot or verify_ms)
    roof, limit = (635.62, 794.53) if hot else (7.488, 9.360)
    return dict(mode=mode, md5=cfg['md5'], prompts_sha256=cfg['prompts_sha256'], runs=summaries,
                mean_ms=mean, work_model_fraction=roof / mean, limit_ms=limit, within_limit=mean <= limit)


def replay(run, folder):
    import numpy as np

    cfg, rec, _, segments, err = run
    rows = [s for s in err.splitlines() if s.startswith(('[tp3-eval-row]', '[tp3-verify-row]'))]
    path = folder / 'logits.bin'
    require(len(rows) == rec['dump_rows'] + 2 and path.stat().st_size == len(rows) * VOCAB * 4, 'wrong dump length')
    logits = np.memmap(path, mode='r', dtype='<f4', shape=(len(rows), VOCAB))
    tokens = rec['results'][0]['toks']
    n = cfg['length']
    counters = []
    pos = [0, 0]
    beats = hits = offers = cursor = 0

    def read(slot, kind, expected=None):
        nonlocal cursor
        require(cursor < len(rows), f'missing logits at row {cursor}')
        line = rows[cursor]
        m = (EVAL if expected is None else VERIFY).fullmatch(line)
        require(m and int(m[1]) == cursor * VOCAB * 4, f'bad metadata or offset at row {cursor}')
        scores = logits[cursor]
        require(np.isfinite(scores).all(), f'non-finite logits at row {cursor}')
        pick = int(scores.argmax())
        token = None
        if expected is not None:
            seq, anchor, token, snap, width, row, logged = map(int, m.groups()[1:])
            require((seq, anchor, snap, width, row) == expected and 0 <= token < VOCAB and logged == pick,
                    f'bad history or pick at row {cursor}')
        cursor += 1
        return (slot, kind, line.rsplit(' pick=', 1)[0], scores), token, pick

    for s in range(2):
        entry, _, pick = read(s, 'eval')
        require(pick == tokens[str(s)][0], 'wrong prompt pick')
        yield entry
    while min(pos) < n - 1:
        live = [s for s in range(2) if pos[s] < n - 1]
        mtp = all(pos[s] < n - 2 for s in live)
        step = 2 if mtp else 1
        width = step * len(live)
        kind = f'R{width}' if mtp else f'tail{width}'
        for i, s in enumerate(live):
            ids = tokens[str(s)]
            anchor = PROMPT + pos[s]
            entry, token, pick = read(s, kind, (s + 1, anchor, i if mtp else -1, width, step * i))
            require(token == ids[pos[s]] and pick == ids[pos[s] + 1], 'anchor does not reproduce token stream')
            yield entry
            pos[s] += 1
            if mtp:
                entry, guess, bonus = read(s, kind, (s + 1, anchor + 1, -1, width, 2 * i + 1))
                yield entry
                offers += 1
                if guess == pick:
                    hits += 1
                    pos[s] += 1
                    require(bonus == ids[pos[s]], 'wrong accepted bonus')
        beats += int(mtp)
        if not mtp or min(pos) == n - 1:
            if beats > 1:
                counters.append((beats, hits, offers))
            beats = hits = offers = 0
    require(cursor == len(rows) and counters == signature(segments), 'extra rows or MTP counters disagree')


def signature(segments):
    return [(s['beats'], s['accepted'], s['offered']) for s in segments]


def kl(args):
    import numpy as np

    left, right = args.dumps
    require(not (left / 'logits.bin').samefile(right / 'logits.bin'), 'same dump')
    runs = [load(p, 'dump') for p in args.dumps]
    for (cfg, rec, geometry, segments, _), folder in zip(runs, args.plain):
        plain, timing, ranks, profile_rows, _ = load(folder, 'plain')
        env = {k: v for k, v in cfg['env'].items() if k != DUMP}
        require({**cfg, 'env': env} == plain and ranks == geometry and rec['captures'] == timing['captures'] and
                rec['results'][0]['toks'] == timing['results'][0]['toks'] and signature(segments) == signature(profile_rows),
                'dump changed the workload or execution path')
    a, b = [run[0] for run in runs]
    delta = {k for k in a['env'].keys() | b['env'].keys() if k != DUMP and a['env'].get(k) != b['env'].get(k)}
    require(delta == set(args.changed) and {**a, 'env': b['env']} == b and runs[0][2] == runs[1][2],
            f'unexpected configuration difference: {sorted(delta)}')
    require(runs[0][1]['results'][0]['toks'] == runs[1][1]['results'][0]['toks'] and
            signature(runs[0][3]) == signature(runs[1][3]), 'different token or acceptance history')
    records = [replay(run, folder) for run, folder in zip(runs, args.dumps)]
    count, total, peak, hits, different = 0, 0., 0., 0, 0
    coverage = Counter()
    for x, y in zip(*records, strict=True):
        require(x[:3] == y[:3], f'different history at row {count}')
        coverage[f'slot{x[0]}_{x[1]}'] += 1
        count += 1
        hits += int(x[3].argmax() == y[3].argmax())
        bits = int(np.count_nonzero(x[3].view('<u4') != y[3].view('<u4')))
        different += bits
        if not bits:
            continue
        u, v = x[3].astype(np.float64), y[3].astype(np.float64)
        u -= u.max()
        v -= v.max()
        p = np.exp(u)
        mass = p.sum()
        divergence = float(np.dot(p, u - v) / mass + np.log(np.exp(v).sum()) - np.log(mass))
        require(math.isfinite(divergence) and divergence >= -1e-12, 'invalid KL')
        total += max(0., divergence)
        peak = max(peak, divergence)
    ok = total / count <= .01 and peak <= .1 and hits / count >= .95 and (not args.bitwise or not different)
    return dict(mode='KL(reference||candidate)', reference=str(left), candidate=str(right), md5=a['md5'],
                prompts_sha256=a['prompts_sha256'], changed=sorted(delta), vocab=VOCAB, coverage=coverage,
                rows=count, mean_kl=total / count, max_kl=peak, top1=hits / count, bit_differences=different, pass_gate=ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('pp', 'decode'):
        modes.add_parser(mode).add_argument('folders', type=Path, nargs='+')
    compare = modes.add_parser('kl')
    compare.add_argument('dumps', type=Path, nargs=2)
    compare.add_argument('--plain', type=Path, nargs=2, required=True, help='matching runs without logits export')
    compare.add_argument('--changed', nargs='+', required=True, help='exact environment differences, excluding dump paths')
    compare.add_argument('--bitwise', action='store_true')
    args = parser.parse_args()
    try:
        result = kl(args) if args.mode == 'kl' else timings(args.folders, args.mode)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(not result.get('pass_gate', True))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
