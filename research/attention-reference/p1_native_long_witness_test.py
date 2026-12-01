import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("p1_native_long_witness.py").absolute()
FAKE = r'''#!/usr/bin/env python3
import hashlib, json, os, struct, sys
from pathlib import Path
arg = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = os.environ.get("P1_FAKE_MODE", "good")
assert not any(k.startswith("HERD_") for k in os.environ)
assert not any(k.startswith("STRATA_") and k != "STRATA_GPU_EXPERTS" for k in os.environ)
assert os.environ["STRATA_GPU_EXPERTS"] == "9200"
assert os.environ["HIP_VISIBLE_DEVICES"] == "0"
context = int(arg["--context"])
p = int(arg["--prompt-count"])
def emit(name, **kwargs):
    print("P1_LONG_"+name, json.dumps(kwargs), flush=True)
def rec(which):
    data = Path(arg["--"+which]).read_bytes()
    return hashlib.sha256(data).hexdigest(), hashlib.sha256(
        b"".join(struct.pack("<I", int(v)) for v in data.rstrip(b"\n").split(b","))).hexdigest()
h1, u1 = rec("prompt")
h2, u2 = rec("forced")
assert arg["--prompt-sha256"] == h1
assert arg["--forced-sha256"] == h2
emit("INPUT", context=context, prompt_count=p, forced_count=32, prompt_sha256=h1,
     forced_sha256=h2, prompt_ids_le32_sha256=u1,
     forced_ids_le32_sha256=u2 if mode != "corrupt_hash" else "0"*64)
second = Path(arg["--out"]).parent.name == "fresh-2"
fnv = "fedcba9876543210" if mode == "expert_drift" and second else "0123456789abcdef"
print(f"strata-poly: cache set 9200 experts fnv {fnv}", file=sys.stderr)
emit("READY", context=context, max_rows=128, batch=(False if mode == "bool_batch" else 0),
     kv_grow=(context != 128 if mode == "effective_grow" else context == 128),
     kv_resident=(16 if mode == "effective_resident" else 0),
     vocab=248320, experts=9200, vram_free_mib=800)
for pos in range(0, p-1, 128):
    rows = min(128, p-1-pos)
    emit("EVAL", pos=pos, rows=rows, logits=0 if mode == "int_logits" else False)
for pos in range(p-1, p+32):
    if mode != "skip_eval" or pos != p+31:
        emit("EVAL", pos=pos, rows=1, logits=True)
    if pos == p-1:
        emit("PHASE", pos=p, phase="prefill", vram_free_mib=700)
    if pos == p+31:
        emit("PHASE", pos=p+32, phase="decode", vram_free_mib=690)
expected = 33*248320*4
with open(arg["--out"], "xb") as file:
    file.truncate(expected + (1 if mode == "extra" else 0))
    if mode == "nan":
        file.write(struct.pack("<f", float("nan")))
    if mode == "drift" and second:
        file.write(struct.pack("<f", 1))
emit("DONE", pos=p+32, samples=33, vocab=248320, bytes=expected)
'''


class TestNativeLongWitness(unittest.TestCase):
    def invoke(self, mode="good", *, busy=False, context=8192):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fixture = tmp / "fake.py"
            fixture.write_text(FAKE)
            fixture.chmod(0o700)
            model, prompt, forced, out, sensor, gtt = (
                tmp / n for n in ("model", "prompt", "forced", "out", "sensor", "gtt"))
            n = 8160 if context == 8192 else 33
            model.touch()
            prompt_data = b"17," * (n - 1) + b"248319\n"
            forced_data = b"2," * 31 + b"0\n"
            prompt.write_bytes(prompt_data)
            forced.write_bytes(forced_data)
            sensor.write_text(str(1 << 30 if busy else 123))
            gtt.write_text("456")
            argv = [sys.executable, str(SCRIPT), "--exe", str(fixture), "--model", str(model),
                    "--prompt", str(prompt), "--forced", str(forced), "--out", str(out),
                    "--prompt-count", str(n), "--context", str(context), "--experts", "9200",
                    "--prompt-sha256", hashlib.sha256(prompt_data).hexdigest(),
                    "--forced-sha256", hashlib.sha256(forced_data).hexdigest(),
                    "--sensor", str(sensor), "--gtt", str(gtt), "--sample-period", "0.05",
                    "--timeout", "10"]
            proc = subprocess.run(argv, capture_output=True, text=True, check=False,
                                  env=os.environ | {"P1_FAKE_MODE": mode, "HERD_KV_P1_OWNER": "1",
                                                    "STRATA_FREEZE_EXPERTS": "0"})
            return proc, json.loads((out / "result.json").read_text())

    def test_both_exact_fresh_at_8192(self):
        proc, result = self.invoke()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["inputs"]["total"], 8192)
        self.assertEqual(len(result["runs"]), 2)
        for arm in result["runs"]:
            self.assertEqual(arm["eval_calls"], 97)
            self.assertEqual(arm["bytes"], 32778240)
            self.assertEqual(arm["engine_phase_vram_free_mib"], {"ready": 800, "prefill": 700, "decode": 690})
            self.assertEqual(arm["memory"]["sampled_device_gtt_max_bytes"], 456)

    def test_short_replay_admitted_separately(self):
        proc, result = self.invoke(context=128)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(result["inputs"]["total"], 65)
        self.assertEqual(result["runs"][0]["eval_calls"], 34)

    def test_valid_but_different_logits_fail(self):
        proc, result = self.invoke("drift")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(result["status"], "fail")

    def test_malformed_receipts_and_logits_rejected(self):
        for mode in ("corrupt_hash", "skip_eval", "nan", "extra", "expert_drift", "bool_batch", "int_logits"):
            with self.subTest(mode=mode):
                proc, result = self.invoke(mode)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(result["status"], "invalid")

    def test_matching_request_does_not_override_post_load_mismatch(self):
        for mode, option in (("effective_grow", "kv_grow"), ("effective_resident", "kv_resident")):
            with self.subTest(mode=mode):
                proc, result = self.invoke(mode)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(result["status"], "invalid")
                self.assertIn(option, result["error"])
                self.assertFalse(result["runs"])

    def test_busy_gpu_no_child_receipt(self):
        proc, result = self.invoke(busy=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("GPU not idle", result["error"])
        self.assertFalse(result["runs"])


if __name__ == "__main__":
    unittest.main()
