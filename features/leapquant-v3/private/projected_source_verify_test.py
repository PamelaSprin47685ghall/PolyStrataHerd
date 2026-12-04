import json
import os
from pathlib import Path
from unittest.mock import patch
import struct
import tempfile
import unittest

import projected_source_verify as v
from replay_receipt import sha


class SourceTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.out=self.d/"out"
        self.out.mkdir()
        fixtures={"exe":b"synthetic executable\n", "prefix":(",".join(map(str,range(57)))+"\n").encode(),
                  "link":b'{"synthetic":true}\n'}
        for name,data in fixtures.items():
            (self.d/name).write_bytes(data)
        (self.d/"exe").chmod(0o700)
        for constant,name in (("EXE","exe"),("PREFIX","prefix"),("LINK","link")):
            self.enterContext(patch.object(v, constant, sha(fixtures[name])))
        self.enterContext(patch.object(v, "CAPTURE", v.CAPTURE | {"prefix_sha256":v.PREFIX}))
        self.plan={"schema":"leap-projected-source-policy-v1","job":"test-source","role":v.ROLE,
                   "model_sha256":"a"*64,"exe_sha256":v.EXE,"prefix_sha256":v.PREFIX,
                   "link_sha256":v.LINK,"profile":v.PROFILE}
        self.process=self.plan | {"schema":"leap-projected-source-supervisor-v1",
                                  "wait":{"kind":"exited","code":0},"fresh_output":True}
        self.log="strata-poly: cache set 9500 experts fnv ae5cad4c13c114c5\n"+v.DONE+"\n"
        le=sha(b"".join(struct.pack("<I",int(x)) for x in (self.d/"prefix").read_bytes().strip().split(b",")))
        self.rec=v.CAPTURE | {"device":0,"engine":22,"stream":33,"prefix_ids_le32_sha256":le}
        self.receipt()
        for i,(name,(shape,_)) in enumerate(v.TENSORS.items()):
            (self.out/(name+".f32")).write_bytes(struct.pack("<f",i-0.5)*v.math.prod(shape))

    def receipt(self):
        (self.out/"receipt.json").write_text(json.dumps(self.rec)+"\n")

    def check(self, *, rehash=True, bad_pin=False):
        (self.d/"log").write_text(self.log)
        if rehash:
            self.process["artifacts"]={name:sha((self.out/name).read_bytes()) for name in v.ARTIFACTS}
        self.process["log_sha256"]=sha(self.log.encode())
        pp,jp=self.d/"policy",self.d/"process"
        pp.write_text(json.dumps(self.plan))
        jp.write_text(json.dumps(self.process))
        return v.verify(pp,sha(pp.read_bytes()),jp,"0"*64 if bad_pin else sha(jp.read_bytes()),
                        self.d/"exe",self.d/"prefix",self.d/"link",self.d/"log",self.out)

    def test_valid(self):
        got=self.check()
        self.assertIn("HIP fence event identity",got["unattested"])
        self.assertEqual(got["tensors"]["conv"]["shape"],[8192,4])
        self.assertEqual(got["tensors"]["conv"]["sha256"],sha((self.out/"conv.f32").read_bytes()))

    def test_exit_role_pin(self):
        for field,bad in (("wait",{"kind":"signalled","code":0}),("wait",{"kind":"exited","code":False}),
                          ("role","whole"),("model_sha256","b"*64),("fresh_output",1)):
            ok=self.process[field]
            self.process[field]=bad
            with self.assertRaisesRegex(ValueError,"process identity"): self.check()
            self.process[field]=ok
        with self.assertRaisesRegex(ValueError,"out-of-band"): self.check(bad_pin=True)

    def test_log(self):
        ok=self.log
        for bad in (ok+v.DONE+"\n",ok[:-1],ok.replace("9500","9200"),v.DONE+"\n"+ok.splitlines()[0]+"\n"):
            self.log=bad
            with self.assertRaises(ValueError): self.check()

    def test_receipt(self):
        old=self.rec.copy()
        for field,bad in (("generation",True),("stream",0),("accepted",[1,58]),
                          ("fenced",False),("native_gdn_calls",29),("prefix_ids_le32_sha256","a"*64)):
            self.rec=old | {field:bad}
            self.receipt()
            with self.assertRaisesRegex(ValueError,"aggregate"): self.check()
        (self.out/"receipt.json").write_text('{"fenced":true,"fenced":false}')
        with self.assertRaisesRegex(ValueError,"duplicate"): self.check()

    def test_bytes_and_aliases(self):
        self.check()
        alpha,beta=self.out/"alpha.f32",self.out/"beta.f32"
        a,b=alpha.read_bytes(),beta.read_bytes()
        alpha.write_bytes(b)
        beta.write_bytes(a)
        with self.assertRaisesRegex(ValueError,"does not belong"): self.check(rehash=False)
        alpha.write_bytes(a[:-4])
        with self.assertRaisesRegex(ValueError,"regular-file size"): self.check()
        alpha.write_bytes(struct.pack("<f",float("nan"))+a[4:])
        with self.assertRaisesRegex(ValueError,"nonfinite"): self.check()
        alpha.unlink()
        os.link(beta,alpha)
        with self.assertRaisesRegex(ValueError,"aliased"): self.check()
        alpha.unlink()
        alpha.symlink_to(beta)
        with self.assertRaises(OSError): self.check()
        alpha.unlink()
        alpha.write_bytes(a)
        (self.out/"extra").touch()
        with self.assertRaisesRegex(ValueError,"members"): self.check()


if __name__=="__main__":
    unittest.main()
