"""Pure host checks for the benchmark's pipe lifecycle and completeness gates."""
import pathlib
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import patch

import bench_modules as bench


FAKE = textwrap.dedent(
    """
    import sys, time
    mode = sys.argv[1]
    print('READY 32768 stop', flush=True)
    for line in sys.stdin:
        if line.startswith('GEN'):
            print('T 11\\nT 12', flush=True)
            if mode == 'ok':
                print('DONE 2 2 1.0 2.0 length', flush=True)
            if mode == 'wrong_done':
                print('DONE 3 2 1.0 2.0 length', flush=True)
        if line.startswith('BGEN'):
            slot = int(line.split()[1])
            print(f'T {11 + slot}\\nBADM {slot} 1', flush=True)
            if slot == 1:
                print('BT 0 21\\nBT 1 22\\nBDONE 0 2 length 2.0', flush=True)
                if mode == 'ok':
                    print('BDONE 1 2 length 2.0', flush=True)
        if line.strip() == 'QUIT':
            # Real upstream waits for EOF after QUIT; mock enough delay to
            # distinguish teardown from measured request time.
            continue
    time.sleep(0.35)
    """
)


class ArmEnvironment(unittest.TestCase):
    """Every arm states the managed layout keys, so no arm inherits another's."""

    @staticmethod
    def env_of(tag):
        table = bench.specs(pathlib.Path("/nonexistent-draft.gguf"))
        return dict(item.split("=", 1) for item in bench.arm_env(table[tag]))

    def test_default_exe_is_the_single_wip_sage_build(self):
        self.assertEqual(bench.DEFAULT_EXE.parent.parent.name, "wip-sage")
        self.assertEqual(bench.DEFAULT_EXE.parent.name, "upstream")
        self.assertEqual(bench.DEFAULT_EXE.name, "strata-poly")

    def test_every_arm_states_both_managed_keys(self):
        table = bench.specs(pathlib.Path("/nonexistent-draft.gguf"))
        for tag, spec in table.items():
            env = dict(item.split("=", 1) for item in bench.arm_env(spec))
            for key in bench.MANAGED_ENV:
                self.assertIn(key, env, msg="arm %s must state %s" % (tag, key))

    def test_none_is_off_and_layouts_do_not_leak(self):
        none = self.env_of("none")
        self.assertEqual(none["HERD_TQ_KV"], bench.ENV_OFF["HERD_TQ_KV"])
        self.assertEqual(none["HERD_BFLA"], bench.ENV_OFF["HERD_BFLA"])
        self.assertEqual(none["HERD_HACHI"], bench.ENV_OFF["HERD_HACHI"])
        self.assertEqual(none["HERD_LEAP"], bench.ENV_OFF["HERD_LEAP"])
        self.assertEqual(self.env_of("tq4k3v")["HERD_TQ_KV"], "turbo4k3v")
        self.assertEqual(self.env_of("tq3v")["HERD_TQ_KV"], "turbo3v")
        self.assertEqual(self.env_of("saw")["HERD_TQ_KV"], "saw4k4v")
        self.assertEqual(self.env_of("saw")["HERD_BFLA"], bench.ENV_OFF["HERD_BFLA"])
        self.assertEqual(self.env_of("saw_bfla")["HERD_TQ_KV"], "saw4k4v")
        self.assertEqual(self.env_of("saw_bfla")["HERD_BFLA"], "1")
        self.assertEqual(self.env_of("tq4k3v_bfla")["HERD_TQ_KV"], "turbo4k3v")
        self.assertEqual(self.env_of("tq4k3v_bfla")["HERD_BFLA"], "1")
        self.assertEqual(self.env_of("tq4k3v_hachi")["HERD_TQ_KV"], "turbo4k3v")
        self.assertEqual(self.env_of("tq4k3v_hachi")["HERD_HACHI"], "1")
        self.assertEqual(self.env_of("tq4k3v_hachi")["HERD_BFLA"], bench.ENV_OFF["HERD_BFLA"])
        self.assertEqual(self.env_of("leap")["HERD_LEAP"], "1")
        self.assertEqual(self.env_of("leap")["HERD_TQ_KV"], bench.ENV_OFF["HERD_TQ_KV"])
        all4 = self.env_of("all4")
        self.assertEqual(all4["HERD_TQ_KV"], "saw4k4v")
        self.assertEqual(all4["HERD_BFLA"], "1")
        self.assertEqual(all4["HERD_HACHI"], "1")
        self.assertEqual(all4["HERD_LEAP"], "1")
        all4_tq4 = self.env_of("all4_tq4")
        self.assertEqual(all4_tq4["HERD_TQ_KV"], "turbo4k3v")
        self.assertEqual(all4_tq4["HERD_HACHI"], "1")
        self.assertEqual(all4_tq4["HERD_LEAP"], "1")

    def test_all4_modules_and_flags(self):
        table = bench.specs(pathlib.Path("/nonexistent-draft.gguf"))
        self.assertEqual(table["all4"].modules, "turboquant-kv,leapquant-v3")
        self.assertEqual(table["all4_tq4"].modules, "turboquant-kv,leapquant-v3")
        self.assertEqual(table["leap"].modules, "leapquant-v3")
        self.assertEqual(table["tq4k3v_hachi"].modules, "turboquant-kv")

    def test_command_unsets_leaked_env_before_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(
                log_dir=pathlib.Path(tmp), batch=2, exe=pathlib.Path("/x/strata-poly"),
                gguf=pathlib.Path("/x/m.gguf"), max_context=262144, kv="q8_0",
                vram_reserve=1024, no_graphs=False, extra_args=[], hip_visible="0",
                module_env=["HERD_X=1"])
            spec = bench.Spec("saw", "turboquant-kv", {"HERD_TQ_KV": "saw4k4v"})
            eng = bench.Engine(args, spec)
            try:
                cmd = eng.command()
            finally:
                eng.log.close()
        env_at = cmd.index("env")
        # Every key in UNSET_ENV is passed as `env -u KEY`.
        for key in bench.UNSET_ENV:
            positions = [i for i in range(env_at, len(cmd) - 1) if cmd[i] == "-u" and cmd[i + 1] == key]
            self.assertTrue(positions, msg="missing `-u %s`" % key)
        # All `-u` options precede the first NAME=VALUE assignment after `env`.
        first_assign = min(i for i, t in enumerate(cmd) if "=" in t and i > env_at)
        last_unset = max(i for i in range(env_at, len(cmd) - 1) if cmd[i] == "-u")
        self.assertLess(last_unset, first_assign, msg="env -u options must precede assignments")
        # The leaked diagnostics are scrubbed even though no arm sets them.
        self.assertIn("HERD_TURBOQUANT_DIAG_Q8",
                      [cmd[i + 1] for i in range(env_at, len(cmd) - 1) if cmd[i] == "-u"])
        self.assertIn("HERD_YARN_FACTOR",
                      [cmd[i + 1] for i in range(env_at, len(cmd) - 1) if cmd[i] == "-u"])
        # The four-feature flags and their tuning knobs are scrubbed too.
        for key in ("HERD_HACHI", "HERD_LEAP", "HERD_HACHI_RANK", "HERD_LEAP_WINDOW",
                    "HERD_BFLA_RATIO", "HERD_HACHI_EB_RATIO", "HERD_HACHI_AUTO_ROUTE",
                    "HERD_HACHI_SCB_HEAD", "HERD_HACHI_EB_HEAD", "HERD_HACHI_RANK_K", "HERD_HACHI_RANK_V",
                    "HERD_LEAP_PREFILL_COMPACT"):
            self.assertIn(key, [cmd[i + 1] for i in range(env_at, len(cmd) - 1) if cmd[i] == "-u"])


class BenchmarkContract(unittest.TestCase):
    def run_case(self, mode, *, dual=False):
        class FakeEngine(bench.Engine):
            def command(self):
                return [sys.executable, "-u", "-c", FAKE, mode]

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Engine", FakeEngine):
            args = types.SimpleNamespace(log_dir=pathlib.Path(tmp), max_new=2, batch=2,
                                         load_timeout=4.0, timeout=0.4, idle_grace=1.0)
            spec = bench.Spec("fixture", "none", {})
            if dual:
                return bench.run_dual(args, spec, [1, 2], [3, 4])
            return bench.run_single(args, spec, [1, 2])

    def test_quit_sends_eof_and_request_clock_excludes_teardown(self):
        run = self.run_case("ok")
        self.assertNotIn("error", run)
        self.assertEqual(run["returncode"], 0)
        self.assertEqual(run["teardown"], "quit")
        self.assertLess(run["client_wall_s"], 0.3)
        self.assertEqual(run["interval_ms"]["n"], 1)

    def test_truncated_single_and_inconsistent_done_fail(self):
        self.assertIn("missing DONE", self.run_case("missing_done")["error"])
        self.assertIn("token count", self.run_case("wrong_done")["error"])

    def test_both_dual_finishes_required(self):
        ok = self.run_case("ok", dual=True)
        self.assertNotIn("error", ok)
        self.assertEqual([1, 1], [s["interval_ms"]["n"] for s in ok["per_slot"]])
        self.assertIn("missing BDONE", self.run_case("missing_done", dual=True)["error"])


if __name__ == "__main__":
    unittest.main()
