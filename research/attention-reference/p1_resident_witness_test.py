import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import p1_resident_witness as witness

FAKE = r'''#!/usr/bin/env python3
import json, os, struct, sys
arg = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = os.environ["FAKE_MODE"]
assert "STRATA_FREEZE_EXPERTS" not in os.environ
assert os.environ["STRATA_GPU_EXPERTS"] == "7"
assert os.environ["HERD_MODULES"] == "kv-p1-trace"
owner = os.getenv("HERD_KV_P1_OWNER") == "1"
warm = "--out-a1" in arg
a = ("--tokens", "--decode")
b = ("--tokens-b", "--decode-b")
cases = [("A1", a, "--out-a1"), ("B", b, "--out-b"), ("A2", a, "--out-a2")] if warm else [
    ("fresh", a, "--out")]
def log(s):
    print(s, file=sys.stderr)
if owner:
    log("P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1")
h = "00fabcdaa01234fa" if not warm or mode != "drift" else "00fabcdaa01234fb"
log("strata-poly: cache set 7 experts fnv "+h)
for label, (pp, ff), oo in cases:
    p, f = [list(map(int, arg[k].split(","))) for k in (pp, ff)]
    if warm:
        log(f"P1_REPLAY_BEGIN case={label} pos=0")
    if owner:
        for pos, n in [(0, len(p)-1)]+[(j,1) for j in range(len(p)-1,len(p)+len(f))]:
            for layer in range(3,40,4):
                route = "staged" if n >= 32 else "short"
                log(f"P1_NATIVE_FINE layer={layer} pos={pos} rows={n} route={route}")
                log(f"P1_OWNER_WRITE layer={layer} pos={pos} rows={n}")
                if not (mode == "missing_owner" and warm and label == "B" and layer == 39):
                    log(f"P1_OWNER_READ layer={layer} pos={pos} rows={n}")
    print("P1_INPUT", json.dumps({"prompt_ids":p,"forced_ids":f,"batch":0}))
    print(f"vocab=4 samples={len(f)+1} output={arg[oo]}")
    with open(arg[oo], "xb") as w:
        v = float(p[0])+0.25*owner+(mode == "mismatch" and owner and label == "A2")
        if mode == "nan" and label == "B":
            v = float("nan")
        w.write(struct.pack("<4f", v, 0., 0., 0.)*(len(f)+1))
    if warm:
        log(f"P1_REPLAY_END case={label} pos={len(p)+len(f)}")
        if label != "A2" and not (mode == "missing_reset" and label == "B"):
            log(f"P1_REPLAY_RESET from={label} pos=0")
'''


class TestResident(unittest.TestCase):
    def execute(self, mode, sensor_val="0"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            exe, model, a, b, out, sensor = (tmp / name for name in
                ("driver", "model", "a.json", "b.json", "out", "sensor"))
            exe.write_text(FAKE)
            exe.chmod(0o700)
            model.touch()
            a.write_text(json.dumps({"prompt_ids": [1, 0], "forced_ids": [0]*32}))
            b.write_text(json.dumps({"prompt_ids": [2]*34, "forced_ids": [3]*32}))
            sensor.write_text(sensor_val)
            with patch.object(witness.paired, "VOCAB", 4), patch.dict(os.environ, {
                    "FAKE_MODE": mode, "STRATA_FREEZE_EXPERTS": "0", "STRATA_GPU_EXPERTS": "9"}):
                result = witness.run(exe, model, a, b, out, sensor, "/dev/null", 7, 15)
            self.assertEqual(result, json.loads((out / "result.json").read_text()))
            return result

    def test_bitwise_within_each_arm_not_between_arms(self):
        result = self.execute("good")
        self.assertEqual(result["status"], "pass")
        n, o = result["arms"]["native"]["warm"], result["arms"]["owner"]["warm"]
        self.assertEqual(n["expert_fnv"], o["expert_fnv"])
        self.assertNotEqual(n["cases"]["B"]["sha256"], o["cases"]["B"]["sha256"])
        self.assertEqual(o["cases"]["B"]["owner_spans"], 340)

    def test_parity_difference_is_failure(self):
        result = self.execute("mismatch")
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["arms"]["owner"]["mismatched"], ["A2"])

    def test_bad_receipts_are_invalid(self):
        for mode in ("drift", "missing_reset", "missing_owner", "nan"):
            with self.subTest(mode=mode):
                self.assertEqual(self.execute(mode)["status"], "invalid")

    def test_busy_gpu_is_invalid(self):
        result = self.execute("good", str(witness.paired.VRAM_IDLE_LIMIT))
        self.assertEqual(result["status"], "invalid")
        self.assertIn("GPU not idle", result["error"])


if __name__ == "__main__":
    unittest.main()
