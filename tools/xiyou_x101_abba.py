"""Same-binary BGEN-only OFF/ON/ON/OFF. Run locally on the admitted S80 host.

Use a new --out-dir. By default compare X101 to the original stack. With
--candidate x102 compare staged head32 to X101, keeping X101 enabled.
RC 0 and ok mean collection completed, not that the candidate should ship.
Dispatch markers prove launch selection, not execution counts on graph replay.
A stopped run preserves its ticks, stderr and failure reason. Never signals the engine.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import re
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import xiyou_combined512_runner as runner
from build_draft_vocab_map import read_remap_bin, validate_remap_table
from xiyou_combined512 import _segment_summary
from xiyou_tick_parse import parse_bgen_ticks

VOCAB = 248320
DRAFT = 32768
HOST_LOCK = b'\0polystrataherd.musa.s80'
SWITCH = "HERD_MUSA_QUANT_R2_U32"
STAGED = "HERD_MUSA_GDN_HEAD32_STAGED_R2"
PINNED = "HERD_MUSA_LOAD_PINNED"
UPLOAD_CHUNK_BYTES = 4 << 20  # MusaWeightUpload staging capacity
# Inherited HERD/MUSA/STRATA settings are stripped before applying this fixed stack.
FAST = {
    "HERD_MUSA_" + name: "1" for name in (
        "QSA_FP16_KV", "DEFER_MAX_NXT", "GR_DOWN_128CTA_TILE", "GR_PREP_T512",
        "MOE_COMBINE_128CTA", "MOE_DEDUP_INLINE_ROUTE", "GR_NOQ_SMEM4K",
        "GR_UP_F32M_V2", "MOE_DOWN_BATCH_RED", "U3_LMHEAD_PERSIST128", "GR_NOQ_VEC4",
        "PLE_CONV_BAR_FIX", "GPU1_HN_COPY_KERNEL", "GDN_PREQUANT_R2",
    )
}
FAST.update({
    "HERD_MUSA_" + name: "0" for name in (
        "B2_SUFFIX_MTP", "QSA_FP16_WAVE_CAP", "GDN_INT8_STATE", "WO4096_R34_FAST",
        "GR_U4_ASYM_FUSED2", "GR_PMAX_QUANT", "GDN_HEAD_AMAX_QUANT", "GDN_HEAD32_LOWREG",
        "MTP_TOP2_TREE", "QSA_SIBLING_TREE", "TRUNK_R34_FAST", "WO_PERHEAD128",
        "GDN_WO_PH128_R2", "GDN_INLINE_R2", "GDN_INLINE_0SHFL", "GDN_INLINE_PMAX_R2",
        "GDN_PXSUM_SMEM_REDUCE_R2",
    )
})
FAST.update(HERD_MUSA_BGEN_PROF="2", HERD_MUSA_ROUTER_128CTA="2",
            HERD_MUSA_DRAFT_VOCAB_K=str(DRAFT), MUSA_INFLIGHT_SUBMISSION_LIMIT="64",
            MUSA_DISABLE_TEMP_REGION_LIMIT="1", MUSA_CDM_PREFETCH="1")


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def kernel_log():
    return subprocess.check_output(['sudo', '-n', 'dmesg', '--decode', '--color=never',
                                    '--level=warn,err,crit,alert,emerg'])


def kernel_history():
    # dmesg is a ring: high-volume lock warnings can evict their own cause.
    raw = subprocess.check_output(['sudo', '-n', 'journalctl', '-k', '-b', '0', '-p', 'warning',
                                   '--no-pager', '-o', 'json', '--output-fields=PRIORITY,MESSAGE'])
    lines = []
    for line in raw.splitlines():
        row = json.loads(line)
        priority = int(row['PRIORITY'])
        message = row['MESSAGE']
        if not 0 <= priority <= 4 or not isinstance(message, str):
            raise RuntimeError('invalid kernel journal record')
        level = 'err' if priority < 4 else 'warn'
        lines.append(f"kern :{level}: {message}\n".encode())
    return b''.join(lines)


_STATIC_BOOT_LINE_RE = re.compile(
    rb'^[^\n]*:\s*(?:err|warn)\s*:\s*(?:\[\s*\d+\.\d+\]\s*)?(?:'
    rb'virt/tdx: TDX not supported by the host platform|'
    rb'EDAC sbridge: (?:CPU SrcID #\d+, Ha #\d+, Channel #\d+ has DIMMs, but ECC is disabled|'
    rb"Couldn't find mci handler|Failed to register device with error -19\.)|"
    rb'mtgpu: loading out-of-tree module taints kernel\.'
    rb')\s*$')
_WQ_PREAMBLE_RE = re.compile(
    rb'^[^\n]*:\s*warn\s*:\s*(?:\[\s*\d+\.\d+\]\s*)?'
    rb'workqueue: mtgpu-wq is using neither WQ_PERCPU or WQ_UNBOUND\. Setting WQ_PERCPU\.\s*$')
_WQ_WARN_RE = re.compile(
    rb'^[^\n]*:\s*warn\s*:\s*(?:\[\s*\d+\.\d+\]\s*)?'
    rb'WARNING: kernel/workqueue\.c:\d+ at __alloc_workqueue\+')
_WQ_END_RE = re.compile(
    rb'^[^\n]*:\s*warn\s*:\s*(?:\[\s*\d+\.\d+\]\s*)?---\[ end trace [0-9a-fA-F]+ \]---\s*$')
_FATAL_TOKEN_RE = re.compile(
    rb'find_vma|rm_os_mem_desc_get_pages|userptr|BUG:|Oops:|force destroy|'
    rb'refcount_t:|kernel panic|lockup|page fault|stalled', re.IGNORECASE)


def _strip_static_boot_noise(log):
    lines = log.splitlines(keepends=True)
    kept = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _STATIC_BOOT_LINE_RE.match(line):
            i += 1
            continue
        if (_WQ_PREAMBLE_RE.match(line) and i + 1 < len(lines)
                and _WQ_WARN_RE.search(lines[i + 1])):
            end = next((j for j in range(i + 2, min(len(lines), i + 64))
                        if _WQ_END_RE.match(lines[j])), None)
            if end is not None:
                block = lines[i:end + 1]
                raw = b''.join(block)
                if (all(re.search(rb':\s*warn\s*:', row) for row in block)
                        and b'MTGPUDriverInit+' in raw
                        and b'mtgpu_driver_init+' in raw
                        and not _FATAL_TOKEN_RE.search(raw)):
                    i = end + 1
                    continue
        kept.append(line)
        i += 1
    return b''.join(kept)


def _check_baseline(log):
    # --decode preserves severity: strip only verified static boot/init lines,
    # keep zero-tolerance on any driver/runtime fault, and check_kernel() still
    # rejects any byte delta during execution.
    filtered = _strip_static_boot_noise(log)
    if re.search(rb':\s*(err|crit|alert|emerg)\s*:|find_vma|rm_os_mem_desc_get_pages|BUG:|'
                 rb'Oops:|force destroy|refcount_t:|WARNING:|mtgpu|\bGPU\d*\b|\bDRM\b|'
                 rb'kernel panic|lockup|page fault|stalled', filtered, re.IGNORECASE):
        raise RuntimeError('unresolved kernel warning before admission')


def kernel_baseline(dest):
    boot = boot_id()
    if not boot:
        raise RuntimeError('missing boot ID')
    baseline = kernel_log()
    (dest / 'kernel.before').write_bytes(baseline)
    history = kernel_history()
    (dest / 'journal.before').write_bytes(history)
    _check_baseline(baseline)
    _check_baseline(history)
    check_kernel(dest, boot, baseline)
    return boot, baseline


def check_kernel(dest, boot, baseline):
    current = kernel_log()
    if boot_id() != boot or current != baseline:
        path = dest / 'kernel.changed'
        if not path.exists():
            path.write_bytes(current)
        raise RuntimeError('kernel log changed or host rebooted')


def _watchdog():
    active = subprocess.check_output(['systemctl', 'is-active', 'frp-ssh-watchdog']).strip()
    if (active != b'active' or Path('/sys/class/watchdog/watchdog0/state').read_text().strip() != 'active'
            or json.loads(Path('/run/frp-ssh-watchdog.status').read_text()).get('last_probe_ok') is not True):
        raise RuntimeError('watchdog not ready')


def admit():
    # The helper exits before Popen. A second live MUSA context changes the free-memory reading.
    raw = subprocess.check_output([sys.executable, '-B', '-c',
                                   'import json, xiyou_x101_abba as a; print(json.dumps(a._memory()))'],
                                  cwd=Path(__file__).resolve().parent,
                                  env=runner.build_engine_env('native_mtp'))
    if json.loads(raw) != [[14196, 16335]] * 2:
        raise RuntimeError(f'unexpected VRAM: {raw!r}')


@contextmanager
def host_lock():
    # One reservation across checkouts, binaries and diagnostics. Linux releases
    # abstract socket names on close, even if the holder crashes.
    with socket.socket(socket.AF_UNIX) as lock:
        lock.bind(HOST_LOCK)
        yield


def _check_idle():
    _watchdog()
    # Linux truncates the comm field of strata-poly-x101/x102 to 15 bytes.
    for name in ('strata-poly(-x10[12]?)?', 'ninja'):
        if subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode != 1:
            raise RuntimeError(f'cannot confirm idle host: {name}')


def _memory():
    _check_idle()
    lib = ctypes.CDLL('/usr/local/musa/lib/libmusart.so')
    result = []
    for d in (0, 1):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if lib.musaSetDevice(d) or lib.musaMemGetInfo(ctypes.byref(free), ctypes.byref(total)):
            raise RuntimeError(f'cannot read GPU {d} memory')
        result.append([free.value >> 20, total.value >> 20])
    return result


def parse_profile(stderr):
    windows = []
    for line in stderr.splitlines():
        if '[herd-bgen-prof]' not in line:
            continue
        match = re.fullmatch(
            r'\[herd-bgen-prof\] mode=b2_g1 slots=2 valid=1 beats=(\d+) timed_beats=(\d+) '
            r'offered=(\d+) accepted=(\d+) acc_pct=(?P<acc>[\d.]+|n/a) wlen=(?P<wlen>\d+/\d+/\d+) '
            r'.*?host_us\([^)]*\bbeat=([\d.]+)\) '
            r'gpu_us\(st1=([\d.]+)/n=(\d+) dr=([\d.]+)/n=(\d+) st0=([\d.]+)/n=(\d+) ok=1\)',
            line.strip())
        if not match:
            raise ValueError(f'invalid profile window: {line}')
        beats, timed, offered, accepted = map(int, match.groups()[:4])
        # b2_g1 emits one base BT per beat. With a single draft step, only
        # two-row windows offer a token. The last drain is counted but untimed.
        singles, pairs, triples = map(int, match['wlen'].split('/'))
        if (not 0 < timed == beats - 1 or accepted > offered or offered != pairs
                or triples or singles + pairs != beats
                or (offered and not math.isclose(float(match['acc']), 100 * accepted / offered, abs_tol=.00051))):
            raise ValueError('inconsistent profile counts')
        row = dict(beats=beats, offered=offered, accepted=accepted, beat_n=timed, beat_us=float(match[7]))
        for i, stage in enumerate(('st1', 'dr', 'st0')):
            row[stage + '_us'] = float(match[8 + i * 2])
            row[stage + '_n'] = int(match[9 + i * 2])
            if row[stage + '_n'] > beats + 1:
                raise ValueError('more GPU samples than submitted work')
        if not all(math.isfinite(v) and v > 0 for k, v in row.items() if k.endswith(('_us', '_n'))):
            raise ValueError('missing or invalid timing samples')
        row['st1_dr_us'] = row['st1_us'] + row['dr_us']
        windows.append(row)
    if not windows:
        raise ValueError('missing BGEN profile')
    total = {k: sum(row[k] for row in windows) for k in ('beats', 'accepted', 'offered')}
    for field in ('beat', 'st1', 'dr', 'st0'):
        us, n = field + '_us', field + '_n'
        total[us] = sum(row[us] * row[n] for row in windows) / sum(row[n] for row in windows)
    total['st1_dr_us'] = total['st1_us'] + total['dr_us']
    if not total['offered']:
        raise ValueError('no draft proposals')
    return dict(total, windows=windows, acc_pct=100 * total['accepted'] / total['offered'],
                beat_median_us=statistics.median(w['beat_us'] for w in windows))


def _prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def summarize(ticks, stderr, tokens, reference=None):
    errors = runner._collect_error_lines(ticks, stderr)
    if errors:
        raise ValueError(errors[0])
    parsed = parse_bgen_ticks(ticks, expected_n=tokens)
    # Intersect the actual T-to-last-BT intervals. BADM/BDONE define only
    # the aggregate wall; overlapping token lifetimes do not imply GPU overlap.
    shared_start = max(slot['times_ns'][0] for slot in parsed['slots'])
    shared_end = min(slot['times_ns'][-1] for slot in parsed['slots'])
    slots, reasons = [], []
    for i, slot in enumerate(parsed['slots']):
        ids = slot['ids']
        if any(t < 0 or t >= VOCAB for t in ids):
            raise ValueError('invalid token ID')
        ref = ids if reference is None else reference[i]
        # The historical X97 repetition metric compares BT triples preceding
        # each continuation, not the initial T or the final trailing triple.
        bt = ids[1:]
        count = max(0, len(bt) - 3)
        triples = {tuple(bt[j:j+3]) for j in range(count)}
        rep3 = 100 * (count - len(triples)) / max(1, count)
        item = _segment_summary(f'slot{i}', slot, tokens, reasons)
        first, last = slot['times_ns'][0], slot['times_ns'][-1]
        item.update(lead_ns=shared_start - first, shared_ns=shared_end - shared_start,
                    tail_ns=last - shared_end, elapsed_ns=last - first)
        item.update(pfx=_prefix(ids, ref), bt_pfx=_prefix(bt, ref[1:]), rep3_pct=rep3, uniq=len(set(bt)))
        slots.append(item)
    if reasons:
        raise ValueError('; '.join(reasons))
    wall = parsed['wall_ns'] / 1e9
    profile = parse_profile(stderr)
    profiled = profile['beats'] + profile['accepted']
    concurrent = parsed['concurrent_bt']
    total = 2 * (tokens - 1)
    # The last in-flight window drains after the first BDONE. Any remaining
    # single-slot decoding may not have b2_g1 timings, but still counts for tps.
    if not concurrent <= profiled <= total:
        raise ValueError(f'profile covers {profiled} BT, expected {concurrent}..{total}')
    profile.update(profiled_bt=profiled, concurrent_bt=concurrent, tail_bt=total - profiled)
    return dict(slots=slots, profile=profile, wall_s=wall, tps=total / wall)


def _dispatch_verified(stderr, env):
    lines = set(stderr.splitlines())
    narrow = '[herd-x101] quant_r2_u32 n=2048' in lines
    wide = '[herd-x101] quant_r2_u32 n=4096' in lines
    staged = '[herd-x102] staged_gdn_r2 n=4096' in lines
    if env.get(STAGED) == '1':
        return narrow and staged  # staged GDN can replace all wide X101 calls
    if env[SWITCH] == '1':
        return narrow and wide and not staged
    return not (narrow or wide or staged)


def _pinned_uploads(stderr):
    # Inspect drained stderr, not a possibly incomplete snapshot at READY.
    uploads = {}
    for line in stderr.splitlines():
        if '[herd-x103] pinned_upload' not in line:
            continue
        match = re.fullmatch(r'\[herd-x103\] pinned_upload bytes=([1-9][0-9]*) chunks=([1-9][0-9]*) dev=([01])', line)
        if not match or match[3] in uploads:
            raise ValueError(f'invalid or duplicate pinned_upload: {line}')
        size, chunks = int(match[1]), int(match[2])
        if not chunks <= size <= chunks * UPLOAD_CHUNK_BYTES:
            raise ValueError(f'impossible pinned_upload: {line}')
        uploads[match[3]] = dict(bytes=size, chunks=chunks)
    if len(uploads) != 2:
        raise ValueError('missing pinned_upload evidence for both devices')
    return uploads


def _collect(cmd, env, prompts, tokens, guard, record):
    session = runner._EngineProc(cmd, env)
    deadline = time.monotonic() + 300
    next_check = time.monotonic() + 1

    def monitor():
        nonlocal next_check
        if time.monotonic() >= next_check:
            guard()
            next_check = time.monotonic() + 1

    def wait(kind, stage):
        def accept(line):
            parts = line.split()
            if parts and parts[0] in ('ERR', 'FATAL'):
                raise RuntimeError(line)
            return parts and parts[0] == kind
        return session.wait_until(accept, deadline, stage, guard=monitor)

    try:
        wait('READY', 'ready')
        for i, prompt in enumerate(prompts):
            guard()
            session.send(f'BGEN {i} {tokens} ' + ','.join(map(str, prompt)))
        for i in range(len(prompts)):
            if wait('BADM', f'admit{i}').split() != ['BADM', str(i), '1']:
                raise ValueError(f'cannot admit slot {i}')
        for _ in range(2):
            wait('BDONE', 'bdone')
    finally:
        try:
            session.quit_and_wait()
        finally:
            record['ticks'] = session.ticks
            record['stderr'] = session.stderr_text()
            record['meta']['returncode'] = session.proc.returncode
    if session.proc.returncode != 0:
        raise RuntimeError(f'engine exit code {session.proc.returncode}')
    if not re.search(r'(?<![0-9])10496 of 10496 routed experts in VRAM(?![A-Za-z])', record['stderr']):
        raise ValueError('not all experts resident')


def _identity(paths):
    # atime is changed by the loader itself. Match device/inode and nanosecond
    # modification metadata, including a replacement behind a symlink.
    return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in map(Path.stat, paths)]


def _inputs(binary, gguf, source, vocab):
    shards = [gguf]
    match = re.fullmatch(r'(.+)-([0-9]{5})-of-([0-9]{5})[.]gguf', gguf.name)
    if match:
        if match[2] != '00001' or match[3] != '00002':
            raise ValueError('X101 requires the first shard of the two-part model')
        shards.append(gguf.with_name(match[1] + '-00002-of-00002.gguf'))
    inputs = [binary, *shards, source, vocab]
    if not all(p.is_file() and p.stat().st_size for p in inputs):
        raise ValueError('missing or empty benchmark input')
    return inputs


def run_abba(*, exe, model, prompt_ids_file, draft_map, out_dir, tokens, candidate='x101', pinned_upload=False):
    # Reserve both devices before creating artifacts. Retain the executable
    # lock to interoperate with earlier versions running the same binary.
    with host_lock(), open(exe, 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_abba(exe, model, prompt_ids_file, draft_map, out_dir, tokens, candidate, pinned_upload)


def _run_abba(exe, model, prompt_ids_file, draft_map, out_dir, tokens, candidate, pinned_upload):
    if not isinstance(pinned_upload, bool):
        raise ValueError('pinned_upload must be a boolean')
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('use a new or empty output directory')
    arms = []
    report = dict(ok=False, target_met=False, arms=arms, tokens=tokens, candidate=candidate,
                  pinned_upload=pinned_upload, dispatch_verified=False, activation_verified=False)
    try:
        if candidate not in ('x101', 'x102'):
            raise ValueError('unknown candidate')
        if tokens not in (128, 512):
            raise ValueError('tokens must be 128 or 512')
        paths = [Path(p).absolute() for p in (exe, model, prompt_ids_file, draft_map)]
        binary, gguf, source, vocab = paths
        inputs = _inputs(*paths)
        identity = _identity(inputs)
        digest = runner._md5_file(binary)
        payload = json.loads(source.read_text())
        prompts = payload.get('prompts') if isinstance(payload, dict) else payload
        if not isinstance(prompts, list) or len(prompts) != 2 or prompts[0] == prompts[1] or any(
                not runner._is_id_list(p) or len(p) + tokens > 4096 or
                any(not 0 <= t < VOCAB for t in p) for p in prompts):
            raise ValueError('need two distinct non-empty token lists fitting the context')
        if vocab.stat().st_size != DRAFT * 4:
            raise ValueError('draft vocabulary must have exactly 32768 int32 entries')
        valid, reason = validate_remap_table(read_remap_bin(vocab), DRAFT, VOCAB)
        if not valid:
            raise ValueError(f'invalid draft vocabulary: {reason}')
        cmd = runner.build_cmd(str(binary), str(gguf))
        cmd[cmd.index('--lookup') + 1] = '3'
        cmd.extend(['--draft-vocab', str(VOCAB)])
        common = runner.build_engine_env('native_mtp')
        common.update(FAST, HERD_MUSA_DRAFT_VOCAB_MAP=str(vocab))
        if pinned_upload:
            common[PINNED] = '1'
        switch = SWITCH
        if candidate == 'x102':
            common[SWITCH] = '1'
            switch = STAGED
        boot, baseline = kernel_baseline(dest)
        report.update(binary_md5=digest, prompts=prompts, draft_md5=runner._md5_file(vocab), boot_id=boot)

        def guard():
            check_kernel(dest, boot, baseline)

        def check_idle():
            guard()
            admit()
            if _identity(inputs) != identity or runner._md5_file(binary) != digest:
                raise RuntimeError('benchmark inputs changed')
            guard()

        reference = None
        for tag in ('A1', 'B1', 'B2', 'A2'):
            env = {**common, switch: '1' if tag.startswith('B') else '0'}
            meta = dict(tag=tag, cmd=cmd, env=runner.relevant_env(env), binary_md5=digest, boot_id=boot,
                        ld_library_path=env.get('LD_LIBRARY_PATH'))
            record = dict(meta=meta, ticks=[], stderr='')
            try:
                check_idle()
                try:
                    _collect(cmd, env, prompts, tokens, guard, record)
                finally:
                    check_idle()
                stats = summarize(record['ticks'], record['stderr'], tokens, reference)
                if pinned_upload:
                    stats['pinned_uploads'] = _pinned_uploads(record['stderr'])
                    if arms and stats['pinned_uploads'] != arms[0]['pinned_uploads']:
                        raise ValueError(f'{tag}: pinned_upload bytes or chunks differ from A1')
                record['summary'] = dict(stats, tag=tag, dispatch_verified=_dispatch_verified(record['stderr'], env))
                arms.append(record['summary'])
                if any(s['pfx'] != tokens or s['rep3_pct'] > 9 for s in stats['slots']):
                    raise ValueError(f'{tag}: token divergence or rep3 above 9%')
                if reference is None:
                    reference = [s['ids'] for s in parse_bgen_ticks(record['ticks'], tokens)['slots']]
            except Exception as exc:
                meta['error'] = str(exc)
                raise
            finally:
                runner._write_artifact(str(dest / (tag + '.json')), record)
        report['dispatch_verified'] = all(a['dispatch_verified'] for a in arms)
        report['target_met'] = report['dispatch_verified'] and tokens == 512 and all(
            s['tps'] >= 100 for arm in arms[1:3] for s in arm['slots'])
        for label, pair in (('off', [arms[0], arms[3]]), ('on', arms[1:3])):
            report[label] = dict(beat_us=statistics.mean(a['profile']['beat_us'] for a in pair),
                                 tps=statistics.mean(a['tps'] for a in pair),
                                 slot_tps=[statistics.mean(a['slots'][i]['tps'] for a in pair) for i in (0, 1)])
        report['beat_saved_us'] = report['off']['beat_us'] - report['on']['beat_us']
        report['slot_delta_tps'] = [b - a for a, b in zip(report['off']['slot_tps'], report['on']['slot_tps'])]
        report['ok'] = True
        return report
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        runner._write_artifact(str(dest / 'summary.json'), report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exe', 'model', 'prompt-ids-file', 'draft-map', 'out-dir'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--tokens', type=int, choices=(128, 512), required=True)
    parser.add_argument('--candidate', choices=('x101', 'x102'), default='x101')
    parser.add_argument('--pinned-upload', action='store_true',
                        help='use pinned weight uploads on both cards in all four arms')
    args = parser.parse_args(argv)
    try:
        report = run_abba(**vars(args))
        print(json.dumps(report))
        return 0
    except Exception as exc:
        print(f'{args.candidate}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
