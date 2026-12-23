"""CPU-only X101 acceptance tests. No driver, journal, or watchdog access."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_xiyou_combined512 import build_artifact
from test_xiyou_combined512_runner import FAKE_ENGINE_BODY
import xiyou_x101_abba as x101
from xiyou_tick_parse import parse_bgen_ticks, parse_full512_ticks


SWITCH = "HERD_MUSA_QUANT_R2_U32"
STAGED = "HERD_MUSA_GDN_HEAD32_STAGED_R2"


def profile_line(beats, accepted, beat_us, st0, st1, dr, drafts):
    return (
        f"[herd-bgen-prof] mode=b2_g1 slots=2 valid=1 beats={beats} timed_beats={beats - 1} "
        f"offered={beats} accepted={accepted} acc_pct={100 * accepted / beats:.3f} "
        f"wlen=0/{beats}/0 drwb=0 drbt=0 drw2={accepted} fb_dr={beats - accepted} "
        f"host_us(wait_st1=8.000 emit_keep=1.000 wait_dr=2.000 st0_enq=1.000 beat={beat_us:.3f}) "
        f"gpu_us(st1={st1:.3f}/n={beats} dr={dr:.3f}/n={drafts} st0={st0:.3f}/n={beats} ok=1)"
    )


PROFILE = "\n".join((
    profile_line(128, 40, 11000, 10800, 9300, 1200, 128),
    profile_line(56, 30, 10400, 10200, 9000, 1100, 55),
))

# 128 tokens per slot: 184 beats + 70 accepted = 254 BT. For 512,
# four such bursts plus a 4-beat/2-accepted tail account for all 1022 BT.
SHORT_PROFILE = profile_line(4, 2, 10000, 9700, 8800, 1100, 4)
FULL_PROFILE = "\n".join([PROFILE] * 4 + [SHORT_PROFILE])


def batch_ticks(artifact):
    # The first two DONEs belong to warmup and solo in the older combined protocol.
    start = [i for i, (_, s) in enumerate(artifact["ticks"]) if s.startswith("DONE ")][1] + 1
    return artifact["ticks"][start:]


def staggered_ticks(end0_ns, end1_ns):
    # T0 at 10 ms, T1 at 620 ms. Neither BADM nor BDONE shares a token timestamp.
    ms = 1_000_000
    ticks = [(10 * ms, 'T 1'), (15 * ms, 'DONE 1'), (25 * ms, 'BADM 0 1'),
             (620 * ms, 'T 2'), (650 * ms, 'DONE 1'), (670 * ms, 'BADM 1 1')]
    for i in range(510):
        for slot in (0, 1):
            ticks.append(((730 + 8 * i + slot) * ms, f'BT {slot} {1000 * (slot + 1) + i}'))
    ticks.extend([(end0_ns, 'BT 0 1510'), (end1_ns, 'BT 1 2510'),
                  (5140 * ms, 'BDONE 0 512 length 5130'), (5160 * ms, 'BDONE 1 512 length 4540')])
    return sorted(ticks)


class X101Evidence(unittest.TestCase):
    def test_slot_times_partition_token_intervals_not_protocol_events(self):
        ms = 1_000_000
        # In the second witness slot 1 emits its final token first but closes last.
        for end0, end1, shared, tails in [(5100, 5121, 4480, (0, 21)), (5121, 5100, 4480, (21, 0))]:
            with self.subTest(end0=end0, end1=end1):
                stats = x101.summarize(staggered_ticks(end0 * ms, end1 * ms), FULL_PROFILE, 512)
                self.assertAlmostEqual(stats['wall_s'], 4.490)
                self.assertGreater(stats['tps'], 200)
                for slot, lead, tail, elapsed in zip(stats['slots'], (610, 0), tails,
                                                      (end0 - 10, end1 - 620), strict=True):
                    self.assertEqual(slot['gaps'], 511)
                    pieces = tuple(slot[k] for k in ('lead_ns', 'shared_ns', 'tail_ns'))
                    self.assertTrue(all(type(n) is int for n in (*pieces, slot['elapsed_ns'])))
                    self.assertEqual(pieces, (lead * ms, shared * ms, tail * ms))
                    self.assertEqual(sum(pieces), slot['elapsed_ns'])
                    self.assertEqual(slot['elapsed_ns'], elapsed * ms)
                    self.assertAlmostEqual(slot['sum_gaps_ms'], elapsed)
                    self.assertAlmostEqual(slot['tps'], 511_000 / elapsed)

    def test_slow_first_interval_counts_even_when_aggregate_is_fast(self):
        artifact = build_artifact(slot0_gaps_ns=[1_100_000_000] + [8_000_000] * 510,
                                  slot1_gap_ns=6_000_000)
        ticks = batch_ticks(artifact)
        slots = parse_bgen_ticks(ticks)["slots"]
        self.assertEqual(parse_full512_ticks(artifact["ticks"])["slots"], slots)
        summary = x101.summarize(ticks, FULL_PROFILE, 512)
        left, right = summary["slots"]
        self.assertEqual([left["tokens"], left["gaps"], right["tokens"], right["gaps"]], [512, 511, 512, 511])
        self.assertAlmostEqual(left["tps"], 511 / 5.18, places=5)
        self.assertAlmostEqual(right["tps"], 1 / .006, places=5)
        self.assertLess(left["tps"], 100)
        self.assertGreater(left["tps"] + right["tps"], 200)
        self.assertEqual(left["pfx"], 512)
        self.assertEqual(left["bt_pfx"], 511)
        self.assertEqual(left["uniq"], 511)
        self.assertEqual(left["rep3_pct"], 0)

    def test_malformed_streams_are_not_evidence(self):
        ticks = batch_ticks(build_artifact(expected_n=4))
        self.assertEqual(len(x101.summarize(ticks, SHORT_PROFILE, 4)["slots"]), 2)
        for fault in ("clock_reverse", "clock_equal", "admission_rejected", "missing_done",
                      "duplicate_done", "serial", "short_slot", "wrong_finish"):
            with self.subTest(fault=fault):
                broken = [list(row) for row in ticks]
                if fault.startswith("clock_"):
                    broken[7][0] = broken[6][0] - int(fault == "clock_reverse")
                elif fault == "admission_rejected":
                    broken[2][1] = "BADM 0 0"
                elif fault == "missing_done":
                    del broken[1]
                elif fault == "duplicate_done":
                    broken.insert(2, [broken[1][0] + 1, broken[1][1]])
                elif fault == "serial":
                    # Both slots are locally complete, but slot 0 closed before slot 1 opened.
                    lines = [s for _, s in broken]
                    first = [s for s in lines[6:] if s.split()[1] == "0"]
                    second = [s for s in lines[6:] if s.split()[1] == "1"]
                    broken = list(enumerate(lines[:3] + first + lines[3:6] + second, 1))
                elif fault == "short_slot":
                    del broken[-3]
                else:
                    broken[-1][1] = "BDONE 1 4 nonfinite 1.0"
                with self.assertRaises(ValueError):
                    x101.summarize(broken, SHORT_PROFILE, 4)

    def test_bad_finish_time_is_not_a_length_finish(self):
        ticks = batch_ticks(build_artifact(expected_n=4))
        for ms in ("garbled", "nan", "inf", "-0.01", "1.0 unexpected"):
            with self.subTest(ms=ms), self.assertRaises(ValueError):
                malformed = ticks[:-1] + [[ticks[-1][0], f"BDONE 1 4 length {ms}"]]
                parse_bgen_ticks(malformed, 4)

    def test_slot_zero_cannot_run_ahead_of_the_wall_clock(self):
        lines = [line for _, line in batch_ticks(build_artifact(expected_n=4))]
        first_zero = next(i for i, line in enumerate(lines) if line.startswith("BT 0 "))
        lines.insert(3, lines.pop(first_zero))
        parsed = parse_bgen_ticks(list(enumerate(lines, 1)), 4)
        self.assertEqual(parsed["concurrent_bt"], 5)

    def test_missing_or_unrelated_profile_cannot_certify_full_ticks(self):
        ticks = batch_ticks(build_artifact())
        for profile in ("", PROFILE, PROFILE.splitlines()[0], FULL_PROFILE + "\n" + PROFILE,
                        profile_line(100000, 0, 10, 9, 8, 1, 100000)):
            with self.subTest(profile=profile[:120]), self.assertRaises(ValueError):
                x101.summarize(ticks, profile, 512)

    def test_final_single_slot_tail_needs_no_fake_concurrent_window(self):
        # 127 BT on slot 0, 123 on slot 1, then the last four on slot 1 alone.
        ticks = batch_ticks(build_artifact(expected_n=128, slot0_gap_ns=8_000_000,
                                          slot1_gap_ns=8_200_000))
        tail = [row for row in ticks if row[1].startswith("BT 1 ")][-4:]
        done0 = ticks.pop(-2)
        done0[0] = tail[0][0] - 1
        ticks.insert(ticks.index(tail[0]), done0)
        profile = "\n".join((profile_line(128, 48, 11000, 10800, 9300, 1200, 128),
                             profile_line(56, 18, 10400, 10200, 9000, 1100, 55)))
        coverage = x101.summarize(ticks, profile, 128)["profile"]
        self.assertEqual((coverage["concurrent_bt"], coverage["profiled_bt"], coverage["tail_bt"]),
                         (250, 250, 4))

    def test_weight_by_actual_sample_count_not_window_count(self):
        p = x101.parse_profile("loader output\n" + PROFILE)
        self.assertEqual((p["offered"], p["accepted"]), (184, 70))
        self.assertAlmostEqual(p["beat_us"], (127 * 11000 + 55 * 10400) / 182, delta=.001)
        self.assertAlmostEqual(p["st0_us"], (128 * 10800 + 56 * 10200) / 184, delta=.001)
        st1 = (128 * 9300 + 56 * 9000) / 184
        dr = (128 * 1200 + 55 * 1100) / 183
        self.assertAlmostEqual(p["st1_us"], st1, delta=.001)
        self.assertAlmostEqual(p["dr_us"], dr, delta=.001)
        self.assertAlmostEqual(p["st1_dr_us"], st1 + dr, delta=.001)

    def test_bad_tail_window_cannot_be_dropped(self):
        a, b = PROFILE.splitlines()
        for src, dst in (("valid=1", "valid=0"), ("ok=1", "ok=0"), ("dr=1100.000", "dr=n/a"),
                         ("dr=1100.000/n=55", "dr=1100.000/n=0"), ("accepted=30", "accepted=80"),
                         ("st0=10200.000/n=56", "st0=10200.000/n=58"), ("timed_beats=55", "timed_beats=57")):
            with self.subTest(dst=dst), self.assertRaises(ValueError):
                x101.parse_profile(a + "\n" + b.replace(src, dst))


# Reuse the combined-runner test engine for its actual T/DONE/BADM/BT/BDONE
# protocol. Record what the child *receives*, not what the runner says it sent.
ADAPTER = r'''
import json

def record(event, **details):
    with open(os.environ["X101_TRACE"], "a") as trace:
        print(json.dumps(dict(event=event, **details)), file=trace)

original_emit = emit
on = os.environ.get("HERD_MUSA_QUANT_R2_U32")
staged = os.environ.get("HERD_MUSA_GDN_HEAD32_STAGED_R2")
mode = os.environ.get("FAKE_MODE")

def emit(line):
    if line == "BADM 0 1":
        record("admitted0")
    if line.startswith("READY"):
        if os.environ.get("HERD_MUSA_LOAD_PINNED") == "1":
            failure = mode if (staged or on) == '1' else ''
            devices = {'missing': (0,), 'duplicate': (0, 0), 'extra': (0, 1, 0)}.get(failure, (1, 0))
            for dev in devices:
                size = (8388608, 6001)[1 - dev if failure == 'swap' else dev]
                chunks = 2
                if dev == 1:
                    size = {'oversized': 8388609, 'too_many_chunks': 1}.get(mode, size)
                    size = {'empty': 0, 'drift_bytes': 6002}.get(failure, size)
                elif failure == 'drift_chunks':
                    chunks = 3
                log(f"[herd-x103] pinned_upload bytes={size} chunks={chunks} dev={dev}")
        log("strata-poly: loaded in 1.0 s; 10496 of 10496 routed experts in VRAM (15.6 GiB), 22 CPU threads")
        record("ready", arm=on, args=sys.argv[1:], env={k: v for k, v in os.environ.items()
               if k.startswith(("HERD_", "MUSA_", "STRATA_")) or k in ("LD_PRELOAD", "X101_SENTINEL")})
        if on == "1" and mode != "silent":
            log("[herd-x101] quant_r2_u32 n=2048")
            if staged == "1":
                if mode != "missing_staged":
                    log("[herd-x102] staged_gdn_r2 n=4096")
            elif mode != "missing_wide":
                log("[herd-x101] quant_r2_u32 n=4096")
    if on == "1" and mode == "first" and line == "T 2000":
        line = "T 9999"
    if on == "1" and mode == "last" and line == "BT 1 3001":
        line = "BT 1 9999"
    original_emit(line)

def commands(source):
    for cmd in source:
        record("command", text=cmd.strip(), arm=on)
        yield cmd

sys.stdin = commands(sys.stdin)
log(os.environ["X101_PROFILE"])
rc = main()
record("exit", rc=rc)
sys.exit(rc)
'''


class X101Collection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "result"
        self.trace = root / "received.jsonl"
        self.exe = root / "engine"
        self.exe.write_text(f"#!{sys.executable}\n__name__ = 'x101_fixture'\n" + FAKE_ENGINE_BODY + ADAPTER)
        self.exe.chmod(0o755)
        model = root / "model.gguf"
        model.write_bytes(b"not a model")
        vocab = root / "draft.bin"
        vocab.write_bytes(struct.pack("<32768I", *range(32768)))
        self.prompts = root / "prompts.json"
        self.prompts.write_text(json.dumps({"prompts": [[8, 3], [42, 7]]}))
        self.args = ["--exe", str(self.exe), "--model", str(model), "--prompt-ids-file", str(self.prompts),
                     "--draft-map", str(vocab), "--out-dir", str(self.out)]
        self.patches = contextlib.ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(mock.patch.dict(os.environ, {
            "X101_SENTINEL": "retain", "X101_TRACE": str(self.trace),
            "HERD_MUSA_LOAD_PINNED": "1",
            "FAKE_MODE": "", "HERD_UNKNOWN": "bogus", "MUSA_UNKNOWN": "bad", "STRATA_BAD": "1",
            "LD_PRELOAD": "", SWITCH: "9", STAGED: "9", "HERD_MUSA_WO_PERHEAD128": "1"}))
        lock = f"\0abba-test-{os.getpid()}-{id(self)}".encode()
        self.patches.enter_context(mock.patch.object(x101, "HOST_LOCK", lock, create=True))
        self.admit = self.patches.enter_context(mock.patch.object(x101, "admit"))
        self.history = self.patches.enter_context(mock.patch.object(x101, "kernel_history", return_value=b"", create=True))
        self.patches.enter_context(mock.patch.object(x101, "boot_id", return_value="boot"))
        self.log = self.patches.enter_context(mock.patch.object(x101, "kernel_log", return_value=b""))

    def events(self, event):
        if not self.trace.exists():
            return []
        return [r for r in map(json.loads, self.trace.read_text().splitlines()) if r["event"] == event]

    def collect(self, tokens=128):
        profile = FULL_PROFILE if tokens == 512 else PROFILE
        with mock.patch.dict(os.environ, X101_PROFILE=profile), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return x101.main(self.args + ["--tokens", str(tokens)])

    def test_abba_same_stack_only_quant_flag_changes(self):
        self.assertEqual(self.collect(), 0)
        children = self.events("ready")
        self.assertEqual([child["arm"] for child in children], ["0", "1", "1", "0"])
        for child in children:
            env, args = child["env"], child["args"]
            self.assertEqual(env["X101_SENTINEL"], "retain")
            self.assertFalse(set(env) & {"HERD_UNKNOWN", "MUSA_UNKNOWN", "STRATA_BAD", "LD_PRELOAD"})
            self.assertEqual(env["HERD_MUSA_WO_PERHEAD128"], "0")
            self.assertNotIn(STAGED, env)
            self.assertNotIn("HERD_MUSA_LOAD_PINNED", env)
            self.assertEqual(env["HERD_MUSA_BGEN_PROF"], "2")
            self.assertEqual(env, {**children[0]["env"], SWITCH: child["arm"]})
            self.assertEqual(args, children[0]["args"])
            for key, value in (("--layer-split", "22"), ("--lookup", "3"), ("--draft-vocab", "248320")):
                self.assertEqual(args[args.index(key) + 1], value)
        commands = [e["text"].split()[0] for e in self.events("command")]
        self.assertEqual(commands, ["BGEN", "BGEN", "QUIT"] * 4)
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["dispatch_verified"])
        self.assertFalse(summary["activation_verified"])
        self.assertFalse(summary["target_met"], "128-token screening cannot certify 512-token performance")
        self.assertEqual([a["tag"] for a in summary["arms"]], ["A1", "B1", "B2", "A2"])
        for arm in summary["arms"]:
            self.assertEqual([s["gaps"] for s in arm["slots"]], [127, 127])
            self.assertEqual([s["pfx"] for s in arm["slots"]], [128, 128])
            self.assertEqual(arm["profile"]["profiled_bt"], 254)

    def test_pinned_upload_is_fixed_across_both_experiments(self):
        base = self.args[:-1]
        for candidate, switch in [('x101', SWITCH), ('x102', STAGED)]:
            with self.subTest(candidate=candidate):
                self.out = self.out.parent / candidate
                self.args = [*base, str(self.out), '--candidate', candidate, '--pinned-upload']
                self.assertEqual(self.collect(), 0)
                envs = [e['env'] for e in self.events('ready')][-4:]
                self.assertEqual([e[switch] for e in envs], ['0', '1', '1', '0'])
                self.assertEqual([e['HERD_MUSA_LOAD_PINNED'] for e in envs], ['1'] * 4)
                report = json.loads((self.out / 'summary.json').read_text())
                for arm in report['arms']:
                    self.assertEqual(arm['pinned_uploads'], {'0': dict(bytes=8388608, chunks=2),
                                                            '1': dict(bytes=6001, chunks=2)})

    def test_malformed_pinned_evidence_stops_at_first_bad_arm(self):
        base = self.args[:-1]
        cases = [('x101', mode, 2) for mode in ('missing', 'duplicate', 'extra', 'empty', 'drift_bytes')]
        cases += [('x102', 'drift_chunks', 2), ('x102', 'swap', 2),
                  ('x101', 'oversized', 1), ('x102', 'too_many_chunks', 1)]
        for candidate, mode, count in cases:
            with self.subTest(mode=mode, candidate=candidate):
                self.out = self.out.parent / mode
                self.args = [*base, str(self.out), '--candidate', candidate, '--pinned-upload']
                start = len(self.events('ready'))
                os.environ['FAKE_MODE'] = mode
                self.assertEqual(self.collect(512), 1)
                self.assertEqual(len(self.events('ready')) - start, count)
                self.assertEqual([e['rc'] for e in self.events('exit')[start:]], [0] * count)
                report = json.loads((self.out / 'summary.json').read_text())
                self.assertIn('pinned_upload', report['error'])
                self.assertFalse(report['ok'] or report['target_met'])

    def test_staged_candidate_only_changes_head32_on_top_of_x101(self):
        self.args.extend(["--candidate", "x102"])
        self.assertEqual(self.collect(512), 0)
        envs = [e["env"] for e in self.events("ready")]
        self.assertEqual([e[STAGED] for e in envs], ["0", "1", "1", "0"])
        for env in envs:
            self.assertEqual(env[SWITCH], "1")
            self.assertEqual(env, {**envs[0], STAGED: env[STAGED]})
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertTrue(summary["dispatch_verified"])
        self.assertFalse(summary["activation_verified"])
        self.assertTrue(all(a["dispatch_verified"] for a in summary["arms"]))
        self.assertTrue(all(a["profile"]["profiled_bt"] == 1022 for a in summary["arms"]))

    def test_one_slow_candidate_slot_fails_even_with_fast_aggregate(self):
        # Move only B2's last BT by 1 ns across the 5.11 s limit. Wall and IDs stay fixed.
        for delay in (0, 1):
            with self.subTest(delay_ns=delay):
                self.out = self.out.parent / f'limit{delay}'
                self.args[-1] = str(self.out)
                endings = iter((0, 0, delay, 0))

                def collect_ticks(cmd, env, prompts, tokens, guard, record):
                    record['ticks'] = staggered_ticks(5_120_000_000 + next(endings), 5_100_000_000)
                    record['stderr'] = FULL_PROFILE
                    if env[SWITCH] == '1':
                        record['stderr'] += '\n[herd-x101] quant_r2_u32 n=2048\n[herd-x101] quant_r2_u32 n=4096'

                with mock.patch.object(x101, '_collect', side_effect=collect_ticks):
                    self.assertEqual(self.collect(512), 0)
                report = json.loads((self.out / 'summary.json').read_text())
                self.assertTrue(report['dispatch_verified'])
                self.assertGreater(report['on']['tps'], 200)
                self.assertIs(report['target_met'], delay == 0)

    def test_missing_dispatch_cannot_certify_even_a_fast_512_run(self):
        for mode in ("silent", "missing_wide", "missing_staged"):
            with self.subTest(mode=mode):
                self.out = self.out.parent / mode
                self.args[-1] = str(self.out)
                if mode == "missing_staged":
                    self.args.extend(["--candidate", "x102"])
                os.environ["FAKE_MODE"] = mode
                self.collect(512)
                report = json.loads((self.out / "summary.json").read_text())
                self.assertFalse(report["dispatch_verified"])
                self.assertFalse(report["activation_verified"])
                self.assertFalse(report["target_met"])

    def check_warning_at_ready(self, index):
        self.log.side_effect = lambda: (b"WARNING: linux/rwsem.h:81 at find_vma\n"
                                       if len(self.events("ready")) >= index else b"")
        self.assertNotEqual(self.collect(), 0)
        self.assertEqual(len(self.events("ready")), index)
        self.assertEqual([x["rc"] for x in self.events("exit")], [0] * index)
        self.assertEqual([e["text"].split()[0] for e in self.events("command")],
                         ["BGEN", "BGEN", "QUIT"] * (index - 1) + ["QUIT"])
        tag = "A1" if index == 1 else "B1"
        artifact = json.loads((self.out / (tag + ".json")).read_text())
        self.assertEqual(artifact["meta"]["returncode"], 0)
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["ok"])

    def test_warning_after_load_stops_before_first_request(self):
        self.check_warning_at_ready(1)

    def test_direct_caller_cannot_enter_while_host_reserved(self):
        kwargs = {arg[2:].replace("-", "_"): val for arg, val in zip(self.args[::2], self.args[1::2])}
        with x101.host_lock(), mock.patch.dict(os.environ, X101_PROFILE=PROFILE):
            with self.assertRaises((OSError, RuntimeError)):
                x101.run_abba(tokens=128, **kwargs)
        self.admit.assert_not_called()
        self.assertFalse(self.events("ready"))
        self.assertFalse((self.out / "summary.json").exists())

    def test_warning_after_slot_zero_prevents_second_request(self):
        self.log.side_effect = lambda: b"WARNING: find_vma" if self.events("admitted0") else b""
        self.assertNotEqual(self.collect(), 0)
        self.assertEqual([e["text"].split()[:2] for e in self.events("command")], [["BGEN", "0"], ["BGEN", "1"], ["QUIT"]])
        self.assertEqual([e["rc"] for e in self.events("exit")], [0])
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["ok"])

    def test_boot_history_blocks_even_if_ring_has_rolled_over(self):
        for i, record in enumerate((b"kern :err : device unavailable", b"kern :warn : WARNING: at find_vma",
                                    PermissionError("journal inaccessible"))):
            with self.subTest(record=record):
                self.args[-1] = str(self.out.parent / f"history{i}")
                self.history.side_effect = [record]
                self.assertNotEqual(self.collect(), 0)
                self.admit.assert_not_called()
                self.assertFalse(self.events("ready"))

    def test_warning_in_b1_aborts_remaining_arms(self):
        self.check_warning_at_ready(2)

    def test_existing_runtime_warning_blocks_even_the_first_engine(self):
        for index, fault in enumerate((b"[737.6] WARNING: ./include/linux/rwsem.h:81 at find_vma+0x55/0x60",
                                       b"[1.0] mtgpu 0000:03:00.0 GPU reset required",
                                       b"[1.0] GPU0 page fault, stalled",
                                       b"kern  :err   : [1.0] storage controller unavailable")):
            with self.subTest(fault=fault):
                self.log.return_value = fault + b"\n"
                self.args[-1] = str(self.out.parent / f"fault{index}")
                self.assertNotEqual(self.collect(), 0)
                self.assertFalse(self.events("ready"))

    def test_kernel_log_rotation_is_not_a_clean_delta(self):
        self.log.side_effect = lambda: b"" if self.events("ready") else b"kern  :warn  : [1.0] clock skew\n"
        self.assertNotEqual(self.collect(), 0)
        self.assertEqual([e["text"] for e in self.events("command")], ["QUIT"])
        self.assertEqual([e["rc"] for e in self.events("exit")], [0])

    def test_changed_binary_does_not_count_as_second_arm(self):
        changed = False

        def after_exit():
            nonlocal changed
            if not changed and self.events("exit"):
                with self.exe.open("a") as writer:
                    writer.write("\n# a new build\n")
                changed = True
            return b""

        self.log.side_effect = after_exit
        self.assertNotEqual(self.collect(), 0)
        self.assertTrue(changed)
        self.assertEqual([r["arm"] for r in self.events("ready")], ["0"])

    def test_first_T_difference_with_identical_BT(self):
        self.check_divergence("first")

    def test_last_BT_difference_after_510_identical_BT(self):
        self.check_divergence("last")

    def check_divergence(self, mode):
        os.environ["FAKE_MODE"] = mode
        self.assertNotEqual(self.collect(512), 0)
        self.assertEqual([e["arm"] for e in self.events("ready")], ["0", "1"])
        self.assertEqual([x["rc"] for x in self.events("exit")], [0, 0])
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["ok"])

    def test_do_not_silently_duplicate_a_single_prompt(self):
        self.prompts.write_text(json.dumps({"prompts": [[1, 2]]}))
        self.assertNotEqual(self.collect(), 0)
        self.assertFalse(self.events("ready"))

    def test_static_boot_noise_passes_baseline_but_runtime_or_malformed_blocks(self):
        boot_noise = (
            b"kern  :err   : [    0.550455] virt/tdx: TDX not supported by the host platform\n"
            b"kern  :warn  : [    2.626264] mtgpu: loading out-of-tree module taints kernel.\n"
            b"kern  :err   : [    3.436073] EDAC sbridge: CPU SrcID #0, Ha #0, Channel #0 has DIMMs, but ECC is disabled\n"
            b"kern  :err   : [    3.436077] EDAC sbridge: Couldn't find mci handler\n"
            b"kern  :err   : [    3.436079] EDAC sbridge: Failed to register device with error -19.\n"
            b"kern  :warn  : [    3.439341] workqueue: mtgpu-wq is using neither WQ_PERCPU or WQ_UNBOUND. Setting WQ_PERCPU.\n"
            b"kern  :warn  : [    3.439343] WARNING: kernel/workqueue.c:5938 at __alloc_workqueue+0x6b1/0x730, CPU#26: (udev-worker)/651\n"
            b"kern  :warn  : [    3.439425] Call Trace:\n"
            b"kern  :warn  : [    3.440307]  MTGPUDriverInit+0x92/0xd0 [mtgpu 4f7ae3e5]\n"
            b"kern  :warn  : [    3.440721]  mtgpu_driver_init+0x168/0xff0 [mtgpu 4f7ae3e5]\n"
            b"kern  :warn  : [    3.440992] ---[ end trace 0000000000000000 ]---\n"
        )
        self.log.return_value = boot_noise
        self.history.return_value = boot_noise.replace(b"[    0.550455] ", b"")
        self.assertEqual(self.collect(), 0)
        for idx, bad in enumerate((
                boot_noise + b"kern  :warn  : [   12.0] WARNING: rwsem.h:81 at find_vma+0x55/0x60\n",
                boot_noise.replace(b"MTGPUDriverInit+", b"mtgpu_bo_from_userptr_ioctl+"),
                boot_noise.replace(b":warn  : [    3.440307]", b":err   : [    3.440307]"),
                boot_noise.replace(b"---[ end trace 0000000000000000 ]---\n", b""))):
            with self.subTest(idx=idx):
                self.out = self.out.parent / f"boot_bad_{idx}"
                self.args[-1] = str(self.out)
                self.log.return_value = bad
                self.history.return_value = boot_noise
                self.assertNotEqual(self.collect(), 0)



if __name__ == "__main__":
    unittest.main(verbosity=2)
