import json
from pathlib import Path
import struct
import tempfile
import unittest

import replay_control_compare as check
import replay_receipt as receipt


def records(m):
    p=m["prompt_count"]; v=m["vocab"]
    def line(tag,values): return "P1_LONG_"+tag+" "+json.dumps(values)+"\n"
    out=line("INPUT",dict(context=128,prompt_count=p,forced_count=32,
                         prompt_sha256=m["prompt_sha256"],forced_sha256=m["forced_sha256"],
                         prompt_ids_le32_sha256="a"*64,forced_ids_le32_sha256="b"*64))
    out+=line("READY",dict(context=128,max_rows=128,batch=0,kv_grow=True,kv_resident=0,
                          vocab=v,experts=m["experts"],vram_free_mib=900))
    out+=line("EVAL",dict(pos=0,rows=p-1,logits=False))
    out+=line("EVAL",dict(pos=p-1,rows=1,logits=True))
    out+=line("PHASE",dict(phase="prefill",pos=p,vram_free_mib=899))
    for pos in range(p,p+32):
        out+=line("EVAL",dict(pos=pos,rows=1,logits=True))
    out+=line("PHASE",dict(phase="decode",pos=p+32,vram_free_mib=899))
    out+=line("DONE",dict(pos=p+32,samples=33,vocab=v,bytes=33*v*4))
    return out


class TestComparison(unittest.TestCase):
    def test_native_profile_requires_exact_schedule_and_placement(self):
        m=dict(prompt_count=58,vocab=248320,experts=9500,expert_fnv="ae5cad4c13c114c5",
               prompt_sha256="c"*64,forced_sha256="d"*64)
        out=records(m)
        err="strata-poly: cache set 9500 experts fnv ae5cad4c13c114c5\n"
        check.check_native(out,err,m,"a"*64,"b"*64)
        for stdout,stderr in [
            (out,err.replace("9500","9200")), (out,err.replace("ae5c","be5c")),
            (out.replace('"rows": 57','"rows": 56',1),err),
            (out.replace('"kv_grow": true','"kv_grow": false',1),err),
            (out.replace('"batch": 0','"batch": false',1),err),
            (out+"LEAP_PAIR_INPUT forged\n",err), (out,err+err),
        ]:
            with self.subTest(stdout=stdout[:40],stderr=stderr):
                with self.assertRaises(ValueError):
                    check.check_native(stdout,stderr,m,"a"*64,"b"*64)

    def test_byte_comparison_exact_and_finishes_with_difference(self):
        with tempfile.TemporaryDirectory() as base:
            root=Path(base)
            c=root/"c"; n=root/"n"
            ordinary=bytes(33 * 4 * 4)
            c.write_bytes(ordinary); n.write_bytes(ordinary)
            pin=receipt.sha(ordinary)
            self.assertEqual(check.compare_rows(c,n,4,pin),(pin,[]))
            with self.assertRaisesRegex(ValueError,"reused"):
                check.compare_rows(c,c,4,pin)
            with n.open("r+b") as f:
                f.seek(16*12); f.write(struct.pack("<f",1.25))
            native_sha,rows=check.compare_rows(c,n,4,pin)
            self.assertEqual(rows,[12])
            self.assertNotEqual(native_sha,pin)
            with c.open("r+b") as f:
                f.write(struct.pack("<f",7.0))
            with self.assertRaisesRegex(ValueError,"changed"):
                check.compare_rows(c,n,4,pin)
            with n.open("r+b") as f:
                f.write(struct.pack("<f",float("inf")))
            with self.assertRaisesRegex(ValueError,"nonfinite"):
                check.compare_rows(c,n,4,pin)
            n.write_bytes(ordinary[:-4])
            with self.assertRaisesRegex(ValueError,"regular-file size"):
                check.compare_rows(c,n,4,pin)

    def test_external_lineage_pin_and_role_inputs(self):
        with tempfile.TemporaryDirectory() as base:
            path=Path(base)/"lineage"
            good={k:"e"*64 for k in ("old_candidate_sha256","rebuilt_candidate_sha256",
                                      "unhooked_control_sha256")}
            for key, count in (("same_ordered_native_engine_objects",19),
                               ("same_ordered_runtime_libraries",7),
                               ("candidate_only_driver_objects_and_dobby",3),("control_only_driver_object",1)):
                good[key]=[{"path":f"/declared/{key}/{i}","sha256":"f"*64} for i in range(count)]
            lib=good["same_ordered_runtime_libraries"]
            lib.append(dict(lib[-1]))
            raw=json.dumps(good).encode()
            path.write_bytes(raw)
            self.assertEqual(check.read_lineage(path,receipt.sha(raw)),good)
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                check.read_lineage(path,"e"*64)
            del good["same_ordered_native_engine_objects"]
            raw=json.dumps(good).encode(); path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,"lineage schema"):
                check.read_lineage(path,receipt.sha(raw))


if __name__=="__main__":
    unittest.main()
