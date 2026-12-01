import os
from pathlib import Path
import signal
import tempfile
import unittest

import projected_source_run as r


class RunnerTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.stage=self.root/"stage"
        self.stage.mkdir()
        self.model=self.root/"fake-model"
        self.model.write_bytes(b"synthetic model")
        self.prefix=self.stage/"prefix.csv"
        self.prefix.write_bytes(b"synthetic tokens")
        self.link=self.stage/"link.json"
        self.link.write_bytes(b"synthetic linkage")
        self.exe=self.stage/"herd-leap-project-input"
        self.bundle=self.root/"stub"

    def run_stub(self, body, **policy):
        self.exe.write_text("#!/usr/bin/python3\nimport os, sys, signal\nfrom pathlib import Path\n"+body)
        self.exe.chmod(0o700)
        p=r.POLICY | {"job":"stub","model_sha256":r.io.sha(self.model.read_bytes()),
                      "prefix_sha256":r.io.sha(self.prefix.read_bytes()),"link_sha256":r.io.sha(self.link.read_bytes()),
                      "exe_sha256":r.io.sha(self.exe.read_bytes())} | policy
        return r.supervise(self.model,self.bundle,stage=self.stage,policy=p)

    def test_stub_emits_actual_status_and_hashes(self):
        body="""m,t,out=map(Path,sys.argv[2::2])
for p,b in ((m,b'synthetic model'),(t,b'synthetic tokens')):
    f=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    assert os.read(f,128)==b
    os.close(f)
assert os.environ['STRATA_GPU_EXPERTS']=='9500' and 'LD_PRELOAD' not in os.environ
out.mkdir()
for name in """+repr(r.v.ARTIFACTS)+""":
    (out/name).write_text('synthetic: '+name)
print('synthetic stdout')
print('synthetic stderr',file=sys.stderr)
"""
        d=self.run_stub(body)
        self.assertEqual(d["wait"],{"kind":"exited","code":0})
        self.assertEqual(d["artifacts"]["proj.f32"],r.io.sha(b"synthetic: proj.f32"))
        self.assertEqual(d["log_sha256"],r.io.sha((self.bundle/"merged.log").read_bytes()))
        # It is a supervisor unit witness, not a real frozen-input pass.
        self.assertFalse((self.bundle/"frozen-input.json").exists())

    def test_false_success_on_die(self):
        with self.assertRaisesRegex(ValueError,"did not exit zero"):
            self.run_stub("print("+repr(r.v.DONE)+",flush=True)\nos.kill(os.getpid(),signal.SIGTERM)")
        self.assertEqual(r.v.parse((self.bundle/"wait.json").read_bytes()),
                         {"kind":"signalled","signal":signal.SIGTERM})

    def test_transient_name_rebinding(self):
        script="""m=Path(sys.argv[2])
backup=m.with_name('backup')
m.rename(backup)
m.write_text('replacement')
m.unlink()
backup.rename(m)
"""
        with self.assertRaisesRegex(ValueError,"bound input changed"):
            self.run_stub(script)
        self.assertEqual(r.v.parse((self.bundle/"wait.json").read_bytes()),{"kind":"exited","code":0})

    def test_prelaunch_pin_failure(self):
        with self.assertRaisesRegex(ValueError,"launch SHA mismatch"):
            self.run_stub("raise Exception('must not run')",model_sha256="a"*64)
        self.assertFalse(self.bundle.exists())

    def test_existing_bundle(self):
        self.bundle.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_stub("raise Exception('must not run')")


if __name__=="__main__":
    unittest.main()
