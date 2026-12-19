"""Synthetic tests for tools/xiyou_combined512_runner.py."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from xiyou_combined512 import validate_artifact  # noqa: E402
from xiyou_combined512_runner import (  # noqa: E402
    BASE_ENV,
    DF2_ENV,
    build_cmd,
    build_engine_env,
    build_gen_line,
    load_prompt_slots,
    load_warmup_ids,
    run_collection,
)

TOOL = TOOLS_DIR / "xiyou_combined512_runner.py"

FAKE_ENGINE_BODY = r'''
import os
import sys
import time


def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def log(line):
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def main():
    mode = os.environ.get("FAKE_MODE", "")
    log(
        "[fake] mode=%s HERD_BAD=%s MUSA_BAD=%s STRATA_BAD=%s LD_PRELOAD=%s "
        "DUAL=%s FAST=%s DIR=%s"
        % (
            mode,
            os.environ.get("HERD_BAD"),
            os.environ.get("MUSA_BAD"),
            os.environ.get("STRATA_BAD"),
            os.environ.get("LD_PRELOAD"),
            os.environ.get("HERD_MUSA_DF2_DUAL"),
            os.environ.get("HERD_MUSA_FAST_DF2"),
            os.environ.get("HERD_MUSA_DFLASH2_DIR"),
        )
    )
    emit("READY 4096 stop")
    if mode == "hang_after_ready":
        time.sleep(60)
        return 0
    active = {}

    def do_step():
        for b in sorted(active):
            st = active[b]
            if st["remaining"] > 0:
                emit("BT %d %d" % (b, 3000 + st["remaining"]))
                st["produced"] += 1
                st["remaining"] -= 1
            if st["remaining"] == 0:
                emit("BDONE %d %d length 1.0" % (b, st["produced"]))
                active.pop(b)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "QUIT":
            break
        if parts[0] == "GEN":
            n = int(parts[1])
            for i in range(n):
                emit("T %d" % (1000 + i))
            emit("DONE %d 3 1.0 1.0 length 0 0 0 0 0 0 0 0.0 3 0" % n)
        elif parts[0] == "BGEN":
            b = int(parts[1])
            n = int(parts[2])
            emit("T %d" % (2000 + b))
            emit("DONE 1 3 1.0 1.0 length 0 0 0 0 0 0 0 0.0 3 0")
            emit("BADM %d 1" % b)
            active[b] = {"remaining": n - 1, "produced": 1}
            if len(active) == 2:
                if mode == "err_before_bt":
                    emit("ERR synthetic failure")
                while active:
                    do_step()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class TestXiyouCombined512Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xiyou_runner_test_"))
        cls.fake_engine = cls.tmp / "fake_engine.py"
        cls.fake_engine.write_text(
            f"#!{sys.executable}\n" + FAKE_ENGINE_BODY, encoding="utf-8"
        )
        cls.fake_engine.chmod(0o755)
        cls.model = cls.tmp / "fake.gguf"
        cls.model.write_text("not a real model\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _write_json(self, name: str, payload: object) -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _run_kwargs(self, tmp: Path, arm: str = "native_mtp", **overrides):
        prompts = self._write_json("prompts.json", [[1, 2, 3, 4], [5, 6, 7, 8]])
        warmup = self._write_json("warmup.json", [9, 10])
        out = tmp / "artifact.json"
        kwargs = dict(
            exe=str(self.fake_engine),
            model=str(self.model),
            arm=arm,
            prompt_ids_file=str(prompts),
            warmup_ids_file=str(warmup),
            out_path=str(out),
            timeout=30.0,
            expected_n=16,
            warmup=4,
        )
        kwargs.update(overrides)
        return kwargs, out

    def test_build_engine_env_clears_inherited_and_sets_base(self) -> None:
        polluted = {
            "HERD_MODULES": "old",
            "HERD_EXTRA": "1",
            "MUSA_FLAG": "1",
            "STRATA_DCUT": "0",
            "LD_PRELOAD": "libevil.so",
            "UNRELATED_KEEP": "yes",
        }
        with mock.patch.dict(os.environ, polluted, clear=False):
            env = build_engine_env("native_mtp")
            self.assertEqual(env["HERD_MODULES"], BASE_ENV["HERD_MODULES"])
            self.assertEqual(env["HERD_LEAP"], BASE_ENV["HERD_LEAP"])
            self.assertEqual(env["HERD_TQ_KV"], BASE_ENV["HERD_TQ_KV"])
            for key in ("HERD_EXTRA", "MUSA_FLAG", "STRATA_DCUT", "LD_PRELOAD"):
                self.assertNotIn(key, env)
            self.assertEqual(env.get("UNRELATED_KEEP"), "yes")
            for key, value in DF2_ENV.items():
                self.assertNotIn(key, env)

            df2_env = build_engine_env("df2_dual")
            for key, value in DF2_ENV.items():
                self.assertEqual(df2_env[key], value)
            for key in ("HERD_EXTRA", "MUSA_FLAG", "STRATA_DCUT", "LD_PRELOAD"):
                self.assertNotIn(key, df2_env)
        with self.assertRaises(ValueError):
            build_engine_env("bogus")

    def test_prompt_loaders_accept_supported_formats(self) -> None:
        cases = {
            "nested.json": ([[1, 2], [3, 4]], ([1, 2], [3, 4])),
            "slots.json": ({"slot0": [1, 2], "slot1": [3, 4]}, ([1, 2], [3, 4])),
            "prompts.json": (
                {"prompts": [{"name": "a", "ids": [1, 2]}, {"name": "b", "ids": [3, 4]}]},
                ([1, 2], [3, 4]),
            ),
            "named.json": ({"xiyou_a": [1, 2], "xiyou_b": [3, 4]}, ([1, 2], [3, 4])),
            "single.json": ([1, 2, 3], ([1, 2, 3], [1, 2, 3])),
        }
        for name, (payload, expected) in cases.items():
            with self.subTest(name=name):
                path = self._write_json(name, payload)
                self.assertEqual(load_prompt_slots(str(path)), expected)

        warmup_cases = {
            "w_list.json": ([7, 8], [7, 8]),
            "w_ids.json": ({"ids": [5, 6]}, [5, 6]),
            "w_key.json": ({"warmup": [4, 3]}, [4, 3]),
            "w_obj.json": ({"items": [{"ids": [9, 1]}]}, [9, 1]),
        }
        for name, (payload, expected) in warmup_cases.items():
            with self.subTest(name=name):
                path = self._write_json(name, payload)
                self.assertEqual(load_warmup_ids(str(path)), expected)

        bad = self._write_json("bad.json", {"foo": "bar"})
        with self.assertRaises(ValueError):
            load_prompt_slots(str(bad))

    def test_build_gen_line_and_cmd(self) -> None:
        self.assertEqual(
            build_gen_line("GEN", 512, [1, 2, 3]),
            "GEN 512 temperature=0 top_k=0 seed=42 1,2,3",
        )
        self.assertEqual(
            build_gen_line("BGEN 1", 16, [4, 5]),
            "BGEN 1 16 temperature=0 top_k=0 seed=42 4,5",
        )
        with self.assertRaises(ValueError):
            build_gen_line("GEN", 0, [1])
        cmd = build_cmd("/tmp/strata-poly", "/tmp/model.gguf")
        self.assertEqual(cmd[0], "/tmp/strata-poly")
        self.assertIn("--serve", cmd)
        self.assertIn("--model", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "/tmp/model.gguf")
        self.assertIn("--batch-mtp", cmd)
        self.assertEqual(cmd[cmd.index("--layer-split") + 1], "22")
        self.assertEqual(cmd[cmd.index("--window") + 1], "8")

    def test_runner_native_small_collects_valid_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, out = self._run_kwargs(tmp, arm="native_mtp")
            rc = run_collection(**kwargs)
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            artifact = json.loads(out.read_text(encoding="utf-8"))
        meta = artifact["meta"]
        self.assertEqual(meta["returncode"], 0)
        self.assertEqual(meta["arm"], "native_mtp")
        self.assertEqual(meta["binary_md5"], _md5_file(self.fake_engine))
        self.assertEqual(
            meta["cmd"],
            build_cmd(str(self.fake_engine), str(self.model)),
        )
        self.assertEqual(meta["env"], dict(BASE_ENV))
        self.assertEqual(
            meta["prompt_len"],
            {"warmup": 2, "solo": 4, "slot0": 4, "slot1": 4},
        )
        self.assertTrue(meta["completed"])
        self.assertFalse(meta["timeout"])
        self.assertFalse(meta["eof"])
        self.assertEqual(meta["errors"], [])
        self.assertIn("[fake]", artifact["stderr"])
        ticks = artifact["ticks"]
        self.assertGreater(len(ticks), 20)
        times = [row[0] for row in ticks]
        self.assertTrue(all(isinstance(t, int) and not isinstance(t, bool) for t in times))
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))

        summary = validate_artifact(
            artifact, expected_n=16, warmup_generated=4, min_slot_tps=0.0
        )
        self.assertTrue(summary["gate"]["passed"], summary["gate"]["reasons"])
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["complete_counts"], [16, 16, 16])
        self.assertEqual(summary["solo"]["tokens"], 16)
        self.assertEqual(summary["b2slot0"]["tokens"], 16)
        self.assertEqual(summary["b2slot1"]["tokens"], 16)
        self.assertEqual(summary["b2slot0"]["gaps"], 15)
        self.assertEqual(summary["b2slot1"]["gaps"], 15)

    def test_cli_df2_dual_env_injection_and_stderr_capture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            prompts = tmp / "prompts.json"
            prompts.write_text(json.dumps([[11, 12], [13, 14]]), encoding="utf-8")
            warmup = tmp / "warmup.json"
            warmup.write_text(json.dumps([15, 16]), encoding="utf-8")
            out = tmp / "artifact.json"
            env = os.environ.copy()
            env.update(
                {
                    "HERD_BAD": "polluted",
                    "MUSA_BAD": "polluted",
                    "STRATA_BAD": "polluted",
                    "LD_PRELOAD": "",
                    "FAKE_MODE": "",
                }
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOL),
                    "--exe",
                    str(self.fake_engine),
                    "--model",
                    str(self.model),
                    "--arm",
                    "df2_dual",
                    "--out",
                    str(out),
                    "--prompt-ids-file",
                    str(prompts),
                    "--warmup-ids-file",
                    str(warmup),
                    "--timeout",
                    "30",
                    "--expected-n",
                    "12",
                    "--warmup",
                    "3",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            artifact = json.loads(out.read_text(encoding="utf-8"))
        meta = artifact["meta"]
        expected_env = dict(BASE_ENV)
        expected_env.update(DF2_ENV)
        self.assertEqual(meta["env"], expected_env)
        self.assertEqual(meta["arm"], "df2_dual")
        self.assertEqual(meta["prompt_len"], {"warmup": 2, "solo": 2, "slot0": 2, "slot1": 2})
        stderr = artifact["stderr"]
        self.assertIn("HERD_BAD=None", stderr)
        self.assertIn("MUSA_BAD=None", stderr)
        self.assertIn("STRATA_BAD=None", stderr)
        self.assertIn("LD_PRELOAD=None", stderr)
        self.assertIn("DUAL=1", stderr)
        self.assertIn("FAST=1", stderr)
        self.assertIn("DIR=/home/kunweiz/models/Qwen4-35B-A3B-DFlash2-gguf2st", stderr)
        summary = validate_artifact(
            artifact, expected_n=12, warmup_generated=3, min_slot_tps=0.0
        )
        self.assertTrue(summary["gate"]["passed"], summary["gate"]["reasons"])

    def test_runner_records_err_and_continues_to_bdones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, out = self._run_kwargs(tmp, arm="native_mtp")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "err_before_bt"}, clear=False):
                rc = run_collection(**kwargs)
            self.assertEqual(rc, 0)
            artifact = json.loads(out.read_text(encoding="utf-8"))
        meta = artifact["meta"]
        self.assertTrue(meta["completed"])
        self.assertEqual(meta["returncode"], 0)
        self.assertFalse(meta["timeout"])
        self.assertIn("ERR synthetic failure", meta["errors"])
        summary = validate_artifact(
            artifact, expected_n=16, warmup_generated=4, min_slot_tps=0.0
        )
        self.assertFalse(summary["ok"])
        self.assertFalse(summary["gate"]["passed"])
        self.assertTrue(
            any("ERR/FATAL" in reason for reason in summary["gate"]["reasons"]),
            summary["gate"]["reasons"],
        )
        self.assertEqual(summary["complete_counts"], [16, 16, 16])

    def test_runner_timeout_writes_artifact_and_kills_engine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kwargs, out = self._run_kwargs(
                tmp, arm="native_mtp", timeout=1.0, expected_n=8, warmup=2
            )
            with mock.patch.dict(os.environ, {"FAKE_MODE": "hang_after_ready"}, clear=False):
                rc = run_collection(**kwargs)
            self.assertNotEqual(rc, 0)
            self.assertTrue(out.exists())
            artifact = json.loads(out.read_text(encoding="utf-8"))
        meta = artifact["meta"]
        self.assertTrue(meta["timeout"])
        self.assertEqual(meta["timeout_stage"], "warmup")
        self.assertFalse(meta["completed"])
        self.assertFalse(meta["eof"])
        self.assertIsInstance(meta["returncode"], int)
        self.assertTrue(any(int(t) for t, _l in artifact["ticks"]))
        summary = validate_artifact(
            artifact, expected_n=8, warmup_generated=2, min_slot_tps=0.0
        )
        self.assertFalse(summary["ok"])
        self.assertFalse(summary["gate"]["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
