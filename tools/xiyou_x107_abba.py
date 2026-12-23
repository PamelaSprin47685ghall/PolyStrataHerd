"""Same-binary X107 BGEN-only OFF/ON/ON/OFF ABBA harness.

Runs locally on the admitted S80 host with HERD_MUSA_QUANT_R2_U32=1 fixed as
the X101 baseline, toggling an arbitrary X107 environment variable (default
HERD_MUSA_GR_UP_OPT_WARP=1) across A1/B1/B2/A2 arms. Reuses all fail-closed
checks, QUIT exit protocol, VRAM/dmesg guards, and pinned upload validation
from tools/xiyou_x101_abba.py without modifying it.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import statistics
import sys
from pathlib import Path

import xiyou_combined512_runner as runner
import xiyou_x101_abba as x101
from build_draft_vocab_map import read_remap_bin, validate_remap_table
from xiyou_tick_parse import parse_bgen_ticks

DEFAULT_TOGGLE = "HERD_MUSA_GR_UP_OPT_WARP=1"
_ENV_KEY_RE = re.compile(r'^(?:HERD|MUSA)_[A-Z0-9_]+$')
_RESERVED_KEYS = frozenset({
    x101.SWITCH,
    x101.PINNED,
    "HERD_MUSA_DRAFT_VOCAB_MAP",
})

def parse_toggle_env(spec: str) -> tuple[str, str]:
    if not isinstance(spec, str) or '=' not in spec:
        raise ValueError(f'toggle env must be KEY=VAL, got: {spec!r}')
    key, val = spec.split('=', 1)
    if not _ENV_KEY_RE.fullmatch(key):
        raise ValueError(f'invalid toggle env key: {key!r}')
    if key in _RESERVED_KEYS:
        raise ValueError(f'toggle env key is reserved by baseline: {key}')
    if not val or val == '0':
        raise ValueError(f'toggle env ON value must be non-empty and not "0": {spec!r}')
    return key, val

def _baseline_x101_verified(stderr: str) -> bool:
    lines = set(stderr.splitlines())
    narrow = '[herd-x101] quant_r2_u32 n=2048' in lines
    wide = '[herd-x101] quant_r2_u32 n=4096' in lines
    return narrow and wide

def _dispatch_verified(stderr: str, is_on: bool, on_marker: str | None) -> bool:
    if not _baseline_x101_verified(stderr):
        return False
    if not on_marker:
        return True
    present = on_marker in stderr
    return present if is_on else not present

def run_abba(
    *,
    exe,
    model,
    prompt_ids_file,
    draft_map,
    out_dir,
    tokens: int,
    toggle_env: str = DEFAULT_TOGGLE,
    on_marker: str | None = None,
    pinned_upload: bool = True,
):
    with x101.host_lock(), open(exe, 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_abba(
            exe=exe,
            model=model,
            prompt_ids_file=prompt_ids_file,
            draft_map=draft_map,
            out_dir=out_dir,
            tokens=tokens,
            toggle_env=toggle_env,
            on_marker=on_marker,
            pinned_upload=pinned_upload,
        )

def _run_abba(
    *,
    exe,
    model,
    prompt_ids_file,
    draft_map,
    out_dir,
    tokens: int,
    toggle_env: str,
    on_marker: str | None,
    pinned_upload: bool,
):
    if not isinstance(pinned_upload, bool):
        raise ValueError('pinned_upload must be a boolean')
    switch_key, switch_on_val = parse_toggle_env(toggle_env)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('use a new or empty output directory')
    arms = []
    report = dict(
        ok=False,
        target_met=False,
        arms=arms,
        tokens=tokens,
        candidate='x107',
        baseline_switch=f'{x101.SWITCH}=1',
        toggle_env=f'{switch_key}={switch_on_val}',
        on_marker=on_marker,
        pinned_upload=pinned_upload,
        dispatch_verified=False,
        candidate_marker_verified=bool(on_marker),
    )
    try:
        if tokens not in (128, 512):
            raise ValueError('tokens must be 128 or 512')
        paths = [Path(p).absolute() for p in (exe, model, prompt_ids_file, draft_map)]
        binary, gguf, source, vocab = paths
        inputs = x101._inputs(*paths)
        identity = x101._identity(inputs)
        digest = runner._md5_file(binary)
        payload = json.loads(source.read_text())
        prompts = payload.get('prompts') if isinstance(payload, dict) else payload
        if not isinstance(prompts, list) or len(prompts) != 2 or prompts[0] == prompts[1] or any(
                not runner._is_id_list(p) or len(p) + tokens > 4096 or
                any(not 0 <= t < x101.VOCAB for t in p) for p in prompts):
            raise ValueError('need two distinct non-empty token lists fitting the context')
        if vocab.stat().st_size != x101.DRAFT * 4:
            raise ValueError('draft vocabulary must have exactly 32768 int32 entries')
        valid, reason = validate_remap_table(read_remap_bin(vocab), x101.DRAFT, x101.VOCAB)
        if not valid:
            raise ValueError(f'invalid draft vocabulary: {reason}')
        cmd = runner.build_cmd(str(binary), str(gguf))
        cmd[cmd.index('--lookup') + 1] = '3'
        cmd.extend(['--draft-vocab', str(x101.VOCAB)])
        common = runner.build_engine_env('native_mtp')
        common.update(x101.FAST, HERD_MUSA_DRAFT_VOCAB_MAP=str(vocab))
        common[x101.SWITCH] = '1'
        if pinned_upload:
            common[x101.PINNED] = '1'
        boot, baseline = x101.kernel_baseline(dest)
        report.update(
            binary_md5=digest,
            prompts=prompts,
            draft_md5=runner._md5_file(vocab),
            boot_id=boot,
        )

        def guard():
            x101.check_kernel(dest, boot, baseline)

        def check_idle():
            guard()
            x101.admit()
            if x101._identity(inputs) != identity or runner._md5_file(binary) != digest:
                raise RuntimeError('benchmark inputs changed')
            guard()

        reference = None
        for tag in ('A1', 'B1', 'B2', 'A2'):
            is_on = tag.startswith('B')
            env = {**common, switch_key: switch_on_val if is_on else '0'}
            meta = dict(
                tag=tag,
                cmd=cmd,
                env=runner.relevant_env(env),
                binary_md5=digest,
                boot_id=boot,
                ld_library_path=env.get('LD_LIBRARY_PATH'),
            )
            record = dict(meta=meta, ticks=[], stderr='')
            try:
                check_idle()
                try:
                    x101._collect(cmd, env, prompts, tokens, guard, record)
                finally:
                    check_idle()
                stats = x101.summarize(record['ticks'], record['stderr'], tokens, reference)
                if pinned_upload:
                    stats['pinned_uploads'] = x101._pinned_uploads(record['stderr'])
                    if arms and stats['pinned_uploads'] != arms[0]['pinned_uploads']:
                        raise ValueError(f'{tag}: pinned_upload bytes or chunks differ from A1')
                record['summary'] = dict(
                    stats,
                    tag=tag,
                    baseline_x101_verified=_baseline_x101_verified(record['stderr']),
                    dispatch_verified=_dispatch_verified(record['stderr'], is_on, on_marker),
                )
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
            report[label] = dict(
                beat_us=statistics.mean(a['profile']['beat_us'] for a in pair),
                tps=statistics.mean(a['tps'] for a in pair),
                slot_tps=[statistics.mean(a['slots'][i]['tps'] for a in pair) for i in (0, 1)],
            )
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
    parser.add_argument(
        '--toggle-env',
        default=DEFAULT_TOGGLE,
        help=f'KEY=VAL switch toggled 0/VAL across A1/B1/B2/A2 (default: {DEFAULT_TOGGLE})',
    )
    parser.add_argument(
        '--on-marker',
        default=None,
        help='optional stderr substring required on B1/B2 and forbidden on A1/A2',
    )
    parser.add_argument(
        '--pinned-upload',
        dest='pinned_upload',
        action='store_true',
        default=True,
        help='enable HERD_MUSA_LOAD_PINNED=1 on both cards in all four arms (default: enabled)',
    )
    parser.add_argument(
        '--no-pinned-upload',
        dest='pinned_upload',
        action='store_false',
        help='disable HERD_MUSA_LOAD_PINNED',
    )
    args = parser.parse_args(argv)
    try:
        report = run_abba(**vars(args))
        print(json.dumps(report))
        return 0
    except Exception as exc:
        print(f'x107: {exc}', file=sys.stderr)
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
