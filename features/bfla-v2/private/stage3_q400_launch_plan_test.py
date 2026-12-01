"""Synthetic argv/custody tests; no exec, HIP, or model reads."""
from dataclasses import replace
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import stage3_q400_launch_plan as p
from stage3_q400_acquisition import BorrowedInputs
from stage3_q400_process_binding import BorrowedImage
from stage3_q400_same_run import sha


class NoLaunch(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.fixture, self.model, self.output = (self.root/n for n in ("fixture","model","out"))
        for d in (self.fixture,self.model,self.output):
            d.mkdir(mode=0o700)
        self.image = self.root/"not-an-executable"
        self.image.write_bytes(b"empty fixture content")
        def opened(path):
            fd=os.open(path,os.O_RDONLY)
            self.addCleanup(os.close,fd)
            return fd
        im,m,o = map(opened,(self.image,self.model,self.output))
        self.inputs=BorrowedInputs(BorrowedImage(p._fdpath(im),(im,),"a"*64,"b"*64),
                                   p._fdpath(m)+"/fixture.gguf",m,o,p.profile_sha256())
        expected={}
        fixture=(("prompt.csv","prompt",2),("forced.csv","forced",1))
        for (name,role,count),values in zip(fixture,((10,20),(30,))):
            raw=(",".join(map(str,values))+"\n").encode("ascii")
            (self.fixture/name).write_bytes(raw)
            expected[role+"_sha"]=sha(raw)
            expected[role+"_le32"]=sha(struct.pack(f"<{count}I",*values))
        self.enterContext(patch.object(p,"FIXTURE",fixture))
        self.enterContext(patch.object(p,"IDENTITY",expected))

    def test_fixed_plan_and_closed_identity(self):
        config=p.profile_sha256()
        with p.prepare(self.inputs,self.fixture,approved_config_pin=config) as plan:
            self.assertEqual(plan.argv[0],self.inputs.image.path)
            self.assertEqual(plan.argv[-4:],("--out","observer.logits.bin","--heads-out","observer.heads.json"))
            self.assertEqual(Path(plan.argv[4]).read_bytes(),b"10,20\n")
            self.assertEqual(plan.cwd,p._fdpath(self.inputs.output_directory_fd))
            self.assertEqual(dict(plan.environment)["STRATA_GPU_EXPERTS"],"9200")
            self.assertEqual(plan.effective_config_sha256,config)
        with self.assertRaises(OSError):
            os.fstat(plan.pass_fds[-1])

    def test_wrong_configuration_and_nonanchored_image(self):
        with self.assertRaisesRegex(ValueError,"approved launch profile"):
            with p.prepare(self.inputs,self.fixture,approved_config_pin="f"*64):
                self.fail("wrong config")
        wrong_policy=replace(self.inputs,approved_config_pin="f"*64)
        with self.assertRaisesRegex(ValueError,"approved launch profile"):
            with p.prepare(wrong_policy,self.fixture,approved_config_pin=p.profile_sha256()):
                self.fail("plan differed from acquisition policy")
        wrong=replace(self.inputs,image=replace(self.inputs.image,path=str(self.image)))
        with self.assertRaisesRegex(ValueError,"descriptor-anchored"):
            with p.prepare(wrong,self.fixture,approved_config_pin=p.profile_sha256()):
                self.fail("reopened executable pathname")

    def test_lexical_failures_and_fixture_changed(self):
        config=p.profile_sha256()
        with self.assertRaisesRegex(ValueError,"fixture"):
            with p.prepare(self.inputs,self.fixture,approved_config_pin=config):
                (self.fixture/"forced.csv").write_bytes(b"30\n")
        with self.assertRaisesRegex(ValueError,"token count"):
            data=b"01\n"
            p.token_identity(data,"prompt",1,{"prompt_sha":sha(data)})


if __name__=="__main__":
    unittest.main()
