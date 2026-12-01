import array
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import p1_logits_witness as gate

FAKE = r'''#!/usr/bin/env python3
import array, json, os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
prompt = list(map(int, args["--tokens"].split(",")))
forced = list(map(int, args["--decode"].split(",")))
owner = os.getenv("HERD_KV_P1_OWNER") == "1"
assert os.getenv("HERD_MODULES") == "kv-p1-trace"
assert "STRATA_HIP_PREFILL_FP32" not in os.environ
assert "HERD_TQ_KV" not in os.environ and "HERD_KV_P1_SHADOW" not in os.environ
mode = os.environ["P1_TEST_MODE"]
out = args["--out"]
rotate_v = os.getenv("HERD_KV_P1_ROTATE_V") == "1"
q8_v = os.getenv("HERD_KV_P1_Q8_V") == "1"
fine_k = os.getenv("HERD_KV_P1_FINE_K") == "g64"
q8_kv = os.getenv("HERD_KV_P1_Q8_K") == "1"
q8_tensor = os.getenv("HERD_KV_P1_Q8_TENSOR") == "1"
dense_k_tensor = os.getenv("HERD_KV_P1_DENSE_K_TENSOR") == "1"
assert not dense_k_tensor or (q8_kv and not q8_tensor)
fine_native = os.getenv("HERD_KV_P1_NATIVE_FINE") == "1"
assert not fine_native or fine_k
assert not q8_tensor or q8_kv
assert not (fine_k and q8_kv)
assert not (fine_k or q8_kv) or q8_v
assert not (rotate_v and q8_v)
assert not (rotate_v or q8_v) or owner
if mode == "report_rotate" and rotate_v:
    print("P1_SAW_PROFILE rotate_v=1", file=sys.stderr)
if mode == "wrong_rotate" and rotate_v:
    print("P1_SAW_PROFILE rotate_v=0", file=sys.stderr)
if mode == "report_q8" and q8_v:
    print("P1_SAW_PROFILE q8_v=1", file=sys.stderr)
if mode == "wrong_q8" and q8_v:
    print("P1_SAW_PROFILE rotate_v=0", file=sys.stderr)
if mode == "report_fine" and fine_k:
    print("P1_SAW_PROFILE q8_v=1 k_group=64", file=sys.stderr)
if mode.startswith("fine_native_") and fine_native:
    print("P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1", file=sys.stderr)
if mode == "report_full_q8" and q8_kv:
    print("P1_SAW_PROFILE q8_kv=1", file=sys.stderr)
if mode.startswith("tensor_") and q8_tensor:
    print("P1_SAW_PROFILE q8_kv=1 native_tensor=1", file=sys.stderr)
if mode.startswith("dense_") and dense_k_tensor:
    print("P1_SAW_PROFILE q8_kv=1 dense_k_tensor=1", file=sys.stderr)
calls = [(0, len(prompt)-1)] + [(i, 1) for i in range(len(prompt)-1, len(prompt)+len(forced))]
if mode == "merged_prompt":
    calls = [(0, len(prompt))] + calls[2:]
layers = tuple(range(3, 40, 4))
for pos, count in calls:
    if owner or mode == "control_owner":
        for layer in reversed(layers) if mode == "reverse_layers" else layers:
            if fine_native and mode == "fine_native_good":
                print(f"P1_NATIVE_FINE layer={layer} pos={pos} rows={count} route=short", file=sys.stderr)
            if q8_tensor and mode.startswith("tensor_") and not (mode == "tensor_skip" and layer == 39):
                elements = count * 4096
                rms = "nan" if mode == "tensor_nan" else "0.1"
                print(f"P1_TENSOR_NATIVE layer={layer} pos={pos} rows={count} route=short "
                      f"elements={elements} same=0 max=0.2 rms={rms}", file=sys.stderr)
            if dense_k_tensor and not (mode == "dense_missing" and layer == 39):
                elements = count * 4096
                route = "staged" if mode == "dense_wrong_route" else "short"
                same = elements if mode == "dense_invalid_same" else 0
                rms = "nan" if mode == "dense_nan" else "0.1"
                print(f"P1_TENSOR_DENSE_K layer={layer} pos={pos} rows={count} route={route} "
                      f"elements={elements} native_same={same} native_max=0.2 native_rms={rms} "
                      f"key_same=0 key_max=0.4 key_rms=0.3", file=sys.stderr)
            for op in ("WRITE", "READ"):
                if mode == "missing_read" and op == "READ" and layer == 39:
                    continue
                n = count + (mode == "wrong_span" and op == "READ" and layer == 3)
                print(f"P1_OWNER_{op} layer={layer} pos={pos} rows={n}", file=sys.stderr)
rows = len(forced) + 1
print("P1_INPUT", json.dumps({"prompt_ids": prompt, "forced_ids": forced[::-1] if mode == "wrong_ids" else forced,
                             "batch": 2 if mode == "wrong_batch" else 0}))
print(f"vocab=4 samples={rows} output={out}")
sample = [3, 2, 1, 0]
if owner and mode in ("tensor_changed", "dense_changed"):
    sample = [3.00001, 2, 1, 0]
if owner and mode in {"quality", "nan"}:
    sample = [0, 1, 2, 3] if mode == "quality" else [float("nan"), 0, 1, 2]
with open(out, "wb") as f:
    array.array("f", sample * (rows - (mode == "short_same"))).tofile(f)
if owner and mode == "bad_exit":
    sys.exit(9)
'''


class GateTest(unittest.TestCase):
    def execute(self, mode, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            exe, model, ids, out = (tmp / n for n in ("runner", "model", "ids.json", "result test"))
            exe.write_text(FAKE)
            exe.chmod(0o700)
            model.touch()
            ids.write_text(json.dumps({"prompt_ids": [2, 3], "forced_ids": [0, 1]}))
            with mock.patch.dict(os.environ, {"P1_TEST_MODE": mode, "HERD_TQ_KV": "bad",
                                              "STRATA_HIP_PREFILL_FP32": "2", "HERD_KV_P1_OWNER": "1", "HERD_KV_P1_SHADOW": "1"}):
                result = gate.witness(exe, model, ids, out, 10, vocab=4, forced_count=2, **kwargs)
            self.assertEqual(result["status"], json.loads((out / "result.json").read_text())["status"])
            return result

    def test_valid_witness(self):
        result = self.execute("good")
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["metrics"]["mean_kl"], 0)
        self.assertEqual(result["metrics"]["top1_matches"], 3)
        self.assertEqual(result["metrics"]["row_top1_match"], [True, True, True])
        self.assertEqual(result["arms"]["control"]["owner"]["writes"], 0)
        self.assertEqual(result["arms"]["candidate"]["owner"]["reads"], 40)
        self.assertEqual(result["arms"]["candidate"]["logits_bytes"], 48)

    def test_consumed_pair_digests_reject_same_size_episode_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            control, candidate = (Path(tmp) / name for name in ("control", "candidate"))
            control.write_bytes(array.array("f", (2, 0, 0, 2)).tobytes())
            candidate.write_bytes(array.array("f", (2, 0, 2, 0)).tobytes())
            expected = {"control": gate.digest(control), "candidate": gate.digest(candidate)}
            result = gate.measure(control, candidate, 2, 2, expected_sha256=expected)
            self.assertEqual(result["row_top1_match"], [True, False])
            self.assertEqual(result["row_kl"][0], 0)
            self.assertGreater(result["row_kl"][1], 0)
            # Alternate episode bytes remain finite and the same size.
            candidate.write_bytes(array.array("f", (0, 2, 2, 0)).tobytes())
            self.assertEqual(candidate.stat().st_size, control.stat().st_size)
            with self.assertRaisesRegex(ValueError, "candidate consumed logits"):
                gate.measure(control, candidate, 2, 2, expected_sha256=expected)

    def test_interrupted_publication_requires_fresh_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe, model, ids, out, retry = (root / name for name in
                                           ("driver", "model", "ids.json", "out", "retry"))
            exe.write_text(FAKE)
            exe.chmod(0o700)
            model.touch()
            ids.write_text(json.dumps({"prompt_ids": [2, 3], "forced_ids": [0, 1]}))
            child = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import p1_logits_witness as gate
def die_at_publication(temporary, final):
    assert Path(temporary).is_file() and not Path(final).exists()
    os._exit(75)
gate.os.link = die_at_publication
gate.witness(*sys.argv[2:], 10, vocab=4, forced_count=2)
"""
            env = os.environ | {"P1_TEST_MODE": "good"}
            result = subprocess.run([sys.executable, "-c", child,
                                     str(Path(gate.__file__).parent), str(exe),
                                     str(model), str(ids), str(out)], env=env,
                                    timeout=10, check=False)
            self.assertEqual(result.returncode, 75)
            self.assertFalse((out / "result.json").exists())
            # A killed process can leave a complete staging file; despite
            # containing status=pass it isn't the authoritative result.
            staged, = out.glob(".result.*.tmp")
            self.assertEqual(json.loads(staged.read_text())["status"], "pass")
            with self.assertRaises(FileExistsError):
                gate.witness(exe, model, ids, out, 10, vocab=4, forced_count=2)
            with mock.patch.dict(os.environ, {"P1_TEST_MODE": "good"}):
                committed = gate.witness(exe, model, ids, retry, 10, vocab=4, forced_count=2)
            self.assertEqual(committed["status"], "pass")
            self.assertEqual(json.loads((retry / "result.json").read_text()),
                             json.loads(json.dumps(committed)))
            self.assertFalse(list(retry.glob(".result.*.tmp")))

    def test_publish_rejects_existing_receipt_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            gate.publish_result(out, {"status": "invalid"})
            final = out / "result.json"
            before = final.read_bytes()
            with self.assertRaises(FileExistsError):
                gate.publish_result(out, {"status": "pass"})
            self.assertEqual(final.read_bytes(), before)
            self.assertFalse(list(out.glob(".result.*.tmp")))

    def test_unserializable_receipt_does_not_publish_partial_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                gate.publish_result(out, {"status": "pass", "metric": float("nan")})
            self.assertFalse((out / "result.json").exists())
            self.assertFalse(list(out.glob(".result.*.tmp")))

    def test_dangling_output_symlink_is_not_a_fresh_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe, model, ids, out, target = (Path(tmp) / name for name in
                                           ("driver", "model", "ids.json", "out", "target"))
            exe.touch()
            model.touch()
            ids.write_text(json.dumps({"prompt_ids": [2, 3], "forced_ids": [0, 1]}))
            out.symlink_to(target)
            with self.assertRaises(FileExistsError):
                gate.witness(exe, model, ids, out, 10, vocab=4, forced_count=2)
            self.assertTrue(out.is_symlink())
            self.assertFalse(target.exists())

    def test_invalid_witnesses(self):
        for mode in ("control_owner", "missing_read", "wrong_span", "wrong_ids", "wrong_batch",
                     "short_same", "nan", "bad_exit", "merged_prompt", "reverse_layers"):
            with self.subTest(mode=mode):
                self.assertEqual(self.execute(mode)["status"], "invalid")

    def test_rotation_requires_matching_attestation(self):
        self.assertEqual(self.execute("report_rotate", rotate_v=True)["status"], "pass")
        self.assertEqual(self.execute("good", rotate_v=True)["status"], "invalid")
        self.assertEqual(self.execute("wrong_rotate", rotate_v=True)["status"], "invalid")

    def test_q8_ablation_requires_matching_attestation(self):
        self.assertEqual(self.execute("report_q8", q8_v=True)["status"], "pass")
        self.assertEqual(self.execute("good", q8_v=True)["status"], "invalid")
        self.assertEqual(self.execute("wrong_q8", q8_v=True)["status"], "invalid")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.execute("good", q8_v=True, rotate_v=True)

    def test_fine_key_profile_must_attest_group_width(self):
        self.assertEqual(self.execute("report_fine", fine_k=True)["status"], "pass")
        self.assertEqual(self.execute("report_q8", fine_k=True)["status"], "invalid")
        self.assertEqual(self.execute("good", fine_k=True)["status"], "invalid")

    def test_full_q8_must_attest_both_q8_sides(self):
        self.assertEqual(self.execute("report_full_q8", q8_kv=True)["status"], "pass")
        self.assertEqual(self.execute("report_q8", q8_kv=True)["status"], "invalid")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.execute("good", fine_k=True, q8_kv=True)

    def test_tensor_mode_requires_coverage_and_bitwise_native_replay(self):
        good = self.execute("tensor_valid",q8_tensor=True)
        self.assertEqual(good["status"],"pass")
        self.assertTrue(good["native_replay_bitwise"])
        self.assertEqual(good["arms"]["candidate"]["native_tensors"]["max_abs"],0.2)
        self.assertEqual(self.execute("tensor_skip",q8_tensor=True)["status"],"invalid")
        self.assertEqual(self.execute("tensor_nan",q8_tensor=True)["status"],"invalid")
        changed = self.execute("tensor_changed",q8_tensor=True)
        self.assertEqual(changed["status"],"fail")
        self.assertEqual(changed["failed_limits"],["native_replay_bitwise"])

    def test_dense_tensor_requires_complete_fixed_shape_and_bitwise_replay(self):
        good = self.execute("dense_good", dense_k_tensor=True)
        self.assertTrue(good["native_replay_bitwise"])
        self.assertEqual(good["status"], "pass")
        self.assertEqual(good["strata_overrides"], [])
        rows = good["arms"]["candidate"]["dense_k_tensors"]
        self.assertEqual(len(rows), 40)
        self.assertEqual(rows[0]["dense_q8_vs_dense_g64"]["max_abs"], 0.4)
        for mode in ("dense_missing", "dense_wrong_route", "dense_invalid_same", "dense_nan"):
            with self.subTest(mode=mode):
                self.assertEqual(self.execute(mode, dense_k_tensor=True)["status"], "invalid")
        changed = self.execute("dense_changed", dense_k_tensor=True)
        self.assertEqual(changed["failed_limits"], ["native_replay_bitwise"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.execute("dense_good", dense_k_tensor=True, q8_tensor=True)

    def test_native_fine_requires_native_route_receipts(self):
        good = self.execute("fine_native_good",fine_native=True)
        self.assertEqual(good["status"],"pass")
        self.assertEqual(good["arms"]["candidate"]["native_fine_spans"],40)
        self.assertEqual(self.execute("fine_native_missing",fine_native=True)["status"],"invalid")
        self.assertEqual(self.execute("report_fine",fine_native=True)["status"],"invalid")

    def test_quality_fail_is_not_invalid(self):
        result = self.execute("quality")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["failed_limits"], ["mean_kl", "max_kl", "top1"])

    def test_busy_gpu_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            exe, model, ids, out, sensor = (tmp / name for name in ("driver", "model", "ids", "out", "gpu"))
            exe.touch()
            model.touch()
            ids.write_text('{"prompt_ids":[0],"forced_ids":[1]}')
            sensor.write_text(str(gate.VRAM_IDLE_LIMIT))
            result = gate.witness(exe, model, ids, out, 10, vocab=4, forced_count=1, sensor=sensor)
            self.assertEqual(result["status"], "invalid")
            self.assertIn("expected idle GPU", result["error"])
            self.assertFalse((out / "control.stdout").exists())

    def test_token_manifest_negatives(self):
        for text in ('{"prompt_ids":[false],"forced_ids":[0]}', '{"prompt_ids":[4],"forced_ids":[1]}',
                     '{"prompt_ids":[2],"prompt_ids":[0],"forced_ids":[1]}', '{"prompt_ids":[],"forced_ids":[1]}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                gate.tokens(text, 4)

    def test_merged_prompt_at_stage_cutoff_and_reordered_layers_are_invalid(self):
        chunks = [(0, 32), (32, 1), (33, 1)]
        lines = [f"P1_OWNER_{op} layer={layer} pos={pos} rows={n}"
                 for pos, n in chunks for layer in gate.LAYERS for op in ("WRITE", "READ")]
        with self.assertRaisesRegex(ValueError, "teacher-forcing"):
            gate.owner_log(lines, True, 32, 2)
        for prompt_count in (2, 32, 33, 96):
            spans = gate.expected_owner_spans(prompt_count, 32)
            self.assertEqual(spans[0], (gate.LAYERS[0], 0, prompt_count - 1))
            self.assertEqual(spans[10], (gate.LAYERS[0], prompt_count - 1, 1))
            good = [f"P1_OWNER_{op} layer={layer} pos={pos} rows={n}"
                    for layer, pos, n in spans for op in ("WRITE", "READ")]
            self.assertEqual(gate.owner_log(good, True, prompt_count, 32)["reads"], 340)
            with self.assertRaisesRegex(ValueError, "teacher-forcing"):
                gate.owner_log(good[2:4] + good[:2] + good[4:], True, prompt_count, 32)

    def test_marker_cannot_hide_forced_tokens_in_a_batch(self):
        lines = ["P1_OWNER_WRITE layer=3 pos=0 rows=3"]
        with self.assertRaisesRegex(ValueError, "teacher-forcing"):
            gate.owner_log(lines, True, 2, 2)


if __name__ == "__main__":
    unittest.main()
