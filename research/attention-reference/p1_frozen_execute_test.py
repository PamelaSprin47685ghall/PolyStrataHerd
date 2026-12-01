import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import p1_effective_receipt as effective
import p1_frozen_execute as run
import p1_frozen_pair as frozen
import p1_logits_witness as witness
import p1_panel_manifest as panel
from p1_panel_manifest_test import synthetic_manifest


FAKE = r'''
import json, os, sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
assert args["--model"].startswith("/proc/self/fd/")
assert Path(args["--model"]).read_bytes() == b"private synthetic model"
assert os.environ["HIP_VISIBLE_DEVICES"] == "0"
assert os.environ["HERD_MODULES"] == "kv-p1-trace"
assert os.environ["STRATA_GPU_EXPERTS"] == "9500"
assert "STRATA_LEAK" not in os.environ and "HERD_KV_P1_SHADOW" not in os.environ
assert "LD_PRELOAD" not in os.environ
p, f = [list(map(int,args[k].split(","))) for k in ("--tokens","--decode")]
a = os.environ.get("HERD_KV_P1_OWNER") == "1"
role = "candidate" if a else "control"
if a:
    assert os.environ["HERD_KV_P1_NATIVE_FINE"] == "1"
    assert os.environ["HERD_KV_P1_FINE_K"] == "g64"
if mode == "busy_candidate" and not a:
    sensor.write_text(str(512 << 20))
if mode == "driver_failed" and a:
    sys.exit(11)
cfg = common | dict(device=0, gpu_experts=9500, owner="saw" if a else "native-q8",
                    owner_profile="g64-native-reader" if a else "none")
if mode == "effective_mismatch" and a:
    cfg["window"] = 2
fingerprint = "0123456789abcdef" if not a or mode != "fnv_mismatch" else "0000000000000000"
print("strata-poly: cache set 9500 experts fnv " + fingerprint, file=sys.stderr)
print("P1_EFFECTIVE " + json.dumps(cfg), file=sys.stderr)
if a:
    print(saw_marker if mode != "wrong_profile" else "P1_SAW_PROFILE q8_kv=1", file=sys.stderr)
    for pos, rows in [(0,len(p)-1)] + [(i,1) for i in range(len(p)-1, len(p)+len(f))]:
        for layer in layers:
            route = "staged" if rows >= 32 else "short"
            print(f"P1_NATIVE_FINE layer={layer} pos={pos} rows={rows} route={route}", file=sys.stderr)
            print(f"P1_OWNER_WRITE layer={layer} pos={pos} rows={rows}", file=sys.stderr)
            if mode != "sparse_coverage" or layer != 3:
                print(f"P1_OWNER_READ layer={layer} pos={pos} rows={rows}", file=sys.stderr)
if a and mode == "wrong_ids":
    p[-1] = (p[-1] + 1) % vocab
print("P1_INPUT " + json.dumps(dict(prompt_ids=p,forced_ids=f,batch=0)))
out = args["--out"]
if a and mode == "swap_control":
    # Replace four bytes of an already attested arm without changing its
    # file size or finiteness. Exact consumed-byte digest must reject it.
    import struct
    with (Path(out).parent.parent / "control/logits.bin").open("r+b") as stream:
        stream.write(struct.pack("=f", 1.0))
if a and mode == "mutate_model":
    # Even a same-size write to the already opened inode revokes its pin.
    Path(args["--model"]).write_bytes(b"forged! synthetic model")
with open(out,"xb") as stream:
    stream.truncate((len(f)+1)*vocab*4)
print(f"vocab={vocab} samples={len(f)+1} output={out}")
'''


class FrozenExecute(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.exe, self.model, self.manifest, self.sensor = (
            self.base / n for n in ("fake", "model", "manifest", "sensor"))
        self.model.write_bytes(b"private synthetic model")
        self.m = synthetic_manifest()
        self.m["arms"]["candidate"]["profile"] = frozen.PROFILE
        self.m["arms"]["common"]["gpu_experts"] = 9500
        self.m["identities"]["model_sha256"] = hashlib.sha256(self.model.read_bytes()).hexdigest()

    def prepare(self, mode):
        self.sensor.write_text("123")
        self.model.write_bytes(b"private synthetic model")
        script = (f"#!/usr/bin/python3\nfrom pathlib import Path\nmode={mode!r}\n"
                  f"sensor=Path({str(self.sensor)!r})\ncommon={effective.COMMON!r}\n"
                  f"layers={witness.LAYERS!r}\nsaw_marker={run.SAW_MARKER!r}\n"
                  f"vocab={witness.VOCAB!r}\n{FAKE}")
        self.exe.write_text(script)
        self.exe.chmod(0o700)
        self.m["identities"]["executable_sha256"] = hashlib.sha256(self.exe.read_bytes()).hexdigest()
        payload = panel.canonical_bytes(self.m)
        self.manifest.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def attempt(self, mode):
        pin = self.prepare(mode)
        out = self.base / mode
        with mock.patch.dict(os.environ, {"STRATA_LEAK": "1", "HERD_KV_P1_SHADOW": "1",
                                          "LD_PRELOAD": "/not/real"}):
            result = run.execute(self.manifest, pin, "case-8", self.exe, self.model,
                                 out, sensor=self.sensor, rocm=self.base)
        self.assertEqual(json.loads((out / "result.json").read_text())["status"], result["status"])
        return result, out

    def test_serial_success_yields_declaration_not_formal_pass(self):
        result, out = self.attempt("good")
        self.assertEqual(result["status"], "pair-verified", result.get("error"))
        self.assertIs(result["formal_pass"], False)
        dec = result["declaration"]
        self.assertEqual(dec["selected_rows"], self.m["episodes"][8]["selected_rows"])
        self.assertEqual(dec["row_top1_match"], [True] * 33)
        self.assertEqual(dec["row_kl"], [0] * 33)
        for role in run.ROLES:
            self.assertEqual(dec["logits_sha256"][role], witness.digest(out / role / "logits.bin"))
        with self.assertRaises(FileExistsError):
            run.execute(self.manifest, result["plan"]["manifest_sha256"], "case-8", self.exe,
                        self.model, out, sensor=self.sensor)

    def test_fails_closed_without_declaration_even_if_driver_reports_success(self):
        for mode, reason in (("effective_mismatch", "window"), ("fnv_mismatch", "fingerprints"),
                             ("wrong_profile", "profile"), ("wrong_ids", "IDs"),
                             ("sparse_coverage", "owner span"), ("driver_failed", "exited 11"),
                             ("busy_candidate", "expected idle GPU"),
                             ("swap_control", "consumed logits"),
                             ("mutate_model", "identity changed")):
            with self.subTest(mode=mode):
                result, _ = self.attempt(mode)
                self.assertEqual(result["status"], "invalid")
                self.assertIn(reason, result["error"])
                self.assertNotIn("declaration", result)

    def test_rejects_wrong_external_pin_and_unsupported_inventory_before_attempt(self):
        self.m["arms"]["common"]["expert_profile_sha256"] = "a" * 64
        pin = self.prepare("good")
        out = self.base / "preflight-only"
        for key, reason in (("0" * 64, "separately frozen"), (pin, "full expert inventory")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                run.execute(self.manifest, key, "case-8", self.exe, self.model, out,
                            sensor=self.sensor)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
