#!/usr/bin/env python3
"""CPU-only synthetic receipts; no executable or model is launched."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import native_saw_pair_receipt as r


def line(tag, **fields):
    return " ".join([tag, *(f"{k}={v}" for k,v in fields.items())])


def records(exe, output, role):
    fields = dict(role=role, model=r.MODEL, model_sha_pin=r.MODEL_SHA, exe=exe,
                  output=output, output_dev=output.stat().st_dev, output_ino=output.stat().st_ino)
    for label, values in (("exe", r.metadata(exe.stat())), ("model", (1,2,r.MODEL_SIZE,3,4,5,6))):
        fields.update({label + "_" + k: v for k,v in zip(r.STAT_KEYS, values)})
    out = [line("SAW_PAIR_INPUT", **fields),
           line("SAW_PAIR_READY", role=role, fixture=r.FIXTURE, context=128, max_rows=128,
                prompt_batch=128, batch=0, vocab=248320, window=1, kv_grow=1, kv_resident=0,
                graphs=0, draft=0, experts=9500, native_q8=1)]
    for phase, first, accepted in r.SPANS:
        if role == "observer":
            for layer_value in r.LAYERS:
                out.append(line("SAW_PAIR_LAYER", first=first, accepted=accepted, layer=layer_value))
        out.append(line("SAW_PAIR_SPAN", role=role, phase=phase, first=first, accepted=accepted))
    out.append(line("SAW_PAIR_DONE", role=role, fixture=r.FIXTURE, pos=52, samples=33,
                    bytes=r.BYTES, context=128, experts=9500, pristine=int(role == "native")))
    return "\n".join(out) + "\n"


class Pair(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        d = Path(self.directory.name)
        self.exe = d / "fake_exe"
        self.exe.write_bytes(b"not a runnable image")
        self.native, self.observer = d / "native", d / "observer"
        for p in (self.native,self.observer):
            with p.open("wb") as f:
                f.truncate(r.BYTES)
        self.a = records(self.exe,self.native,"native")
        self.b = records(self.exe,self.observer,"observer")

    def tearDown(self):
        self.directory.cleanup()

    def test_positive_and_mismatched_bytes(self):
        d = Path(self.directory.name)
        paths = [d / str(i) for i in range(4)]
        for p, data in zip(paths,[self.a,r.FNV_LINE,self.b,r.FNV_LINE]):
            p.write_text(data)
        args = (self.exe,hashlib.sha256(self.exe.read_bytes()).hexdigest(),
                paths[:2],paths[2:],self.native,self.observer)
        self.assertRegex(r.verify(*args),r"^[0-9a-f]{64}$")
        with self.observer.open("r+b") as f:
            f.seek(r.BYTES-1)
            f.write(b"\x01")
        with self.assertRaisesRegex(ValueError,"bytes differ"):
            r.verify(*args)

    def test_distinct_shadow_receipt_and_schedule(self):
        for bad in (self.b.replace("layer=7\n","layer=3\n",1),
                    self.b.replace("SAW_PAIR_LAYER first=0 accepted=19 layer=7\n","",1),
                    self.b.replace("first=0 accepted=19","first=0 accepted=20",1),
                    self.b.replace("pristine=0","pristine=1",1)):
            with self.assertRaises(ValueError):
                r.parse(bad,r.FNV_LINE,"observer")
        with self.assertRaises(ValueError):
            r.parse(self.a.replace("SAW_PAIR_SPAN","SAW_PAIR_LAYER",1),r.FNV_LINE,"native")
        with self.assertRaises(ValueError):
            r.parse(self.a,r.FNV_LINE+"\n"+r.FNV_LINE,"native")

    def test_hardlink_is_not_two_outputs(self):
        self.observer.unlink()
        self.observer.hardlink_to(self.native)
        s = self.native.stat()
        with self.assertRaisesRegex(ValueError,"distinct"):
            r.stream_pair(self.native,self.observer,(s.st_dev,s.st_ino),(s.st_dev,s.st_ino),r.BYTES)


if __name__ == "__main__":
    unittest.main()
