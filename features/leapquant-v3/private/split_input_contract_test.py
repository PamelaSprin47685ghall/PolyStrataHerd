import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest

import replay_receipt as io
import split_input_contract as g


def projected_value(row, channel):
    return float(1+row*8192+channel)


class SplitInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root=Path(cls.temp.name)
        cls.plan={"schema":g.SCHEMA,"layer":0,"model_sha256":"a"*64,"exe_sha256":"b"*64,
                  "inputs_sha256":"c"*64,"profile_sha256":"d"*64,
                  "source":{"run":"native-frozen-projection","generation":1,"device":0,"stream":2,"recording":3,
                            "accepted":[0,57],"phase":"post-projection-pre-conv"},
                  "arms":{"whole":{"run":"whole-run","generation":11,"device":0,"stream":12},
                          "split":{"run":"split-run","generation":13,"device":0,"stream":14}},
                  "tensors":{}}
        for k,(shape,layout) in g.TENSORS.items():
            if k=="proj":
                data=b"".join(struct.pack("<8192f",*(projected_value(r,c) for c in range(8192))) for r in range(57))
            else:
                count=1
                for n in shape: count*=n
                data=struct.pack("<f",0.25)*count
            (cls.root/(k+".f32")).write_bytes(data)
            cls.plan["tensors"][k]={"shape":shape,"layout":layout,"dtype":"f32-le","sha256":io.sha(data)}
        g.plan_check(cls.plan)
        cls.raw=g.captured(cls.plan,cls.root)
        common={k:cls.plan[k] for k in ("model_sha256","exe_sha256","inputs_sha256","profile_sha256","layer")}
        weights={k:cls.plan["tensors"][k]["sha256"] for k in g.WEIGHTS}
        cls.transcript={}
        for role, schedule in g.WINDOWS.items():
            last=g.BEFORE
            rec=[]
            for i,(lo,hi) in enumerate(schedule):
                # Independent scalar-value construction, not expected_past().
                past=b"".join(struct.pack("<3f",*(projected_value(r,c) for r in range(hi-3,hi)))
                              for c in range(8192))
                finish={**g.BEFORE,"past_sha256":io.sha(past),
                        "matrix_sha256":io.sha(f"declared state:{role}:{hi}".encode())}
                rec.append({"identity":{**common,**cls.plan["arms"][role],"role":role,"source":cls.plan["source"]},
                            "recording":20+i,"status":"recorded-complete","accepted":[lo,hi],
                            "input_slices":g.slice_pins(cls.raw,lo,hi),"weights":weights,
                            "start_state":last,"end_state":finish})
                last=finish
            cls.transcript[role]=rec

    def test_exact_history_and_window_accounting(self):
        r=g.check(self.plan,self.raw,self.transcript)
        self.assertEqual(r["split_windows"],[[0,19],[19,57]])
        self.assertEqual(r["whole_windows"],[[0,57]])
        self.assertEqual(r["passed_exact_B_past_boundary_hashes"],3)
        self.assertFalse(r["declared_final_matrix_sha256_equal"])
        self.assertFalse(r["formal_pass"])

    def test_finite_same_shape_wrong_split_model_or_accepted_window_rejected(self):
        for field,replacement,pattern in [
            ("identity",{**self.transcript["split"][1]["identity"],"model_sha256":"f"*64},"model/profile"),
            ("accepted",[0,57],"accepted window"),("accepted",[19,56],"accepted window"),
            ("status","not-recorded","ordered completion"),("recording",20,"stale event"),
        ]:
            obs=copy.deepcopy(self.transcript)
            obs["split"][1][field]=replacement
            with self.subTest(field=field,replacement=replacement), self.assertRaisesRegex(ValueError,pattern):
                g.check(self.plan,self.raw,obs)

    def test_mixed_checkpoint_and_stale_past_rejected(self):
        obs=copy.deepcopy(self.transcript)
        obs["split"][1]["start_state"]={**obs["split"][1]["start_state"],"matrix_sha256":"1"*64}
        with self.assertRaisesRegex(ValueError,"mixed or discontinuous"):
            g.check(self.plan,self.raw,obs)
        obs=copy.deepcopy(self.transcript)
        obs["split"][1]["end_state"]["past_sha256"]=obs["split"][0]["end_state"]["past_sha256"]
        with self.assertRaisesRegex(ValueError,"wrong B.past .*57"):
            g.check(self.plan,self.raw,obs)

    def test_raw_bytes_and_shape_rejected(self):
        obs=copy.deepcopy(self.transcript)
        obs["split"][1]["input_slices"]["alpha"]="2"*64
        with self.assertRaisesRegex(ValueError,"wrong frozen"):
            g.check(self.plan,self.raw,obs)
        modified=copy.deepcopy(self.plan)
        modified["tensors"]["conv"]["shape"]=[4,8192]
        with self.assertRaisesRegex(ValueError,"wrong tensor layout"):
            g.plan_check(modified)
        with tempfile.TemporaryDirectory() as other:
            dest=Path(other)
            for k,data in self.raw.items():
                (dest/(k+".f32")).write_bytes(data if k!="beta" else b"\0"*len(data))
            with self.assertRaisesRegex(ValueError,"changed frozen tensor bytes: beta"):
                g.captured(self.plan,dest)

    def test_cli_requires_external_pin_and_receipt(self):
        with tempfile.TemporaryDirectory() as other:
            root=Path(other)
            plan=root/"plan.json"; transcript=root/"transcript.json"
            raw=json.dumps(self.plan).encode()
            plan.write_bytes(raw); transcript.write_text(json.dumps(self.transcript))
            argv=["--plan",str(plan),"--plan-sha256",io.sha(raw),"--tensor-dir",str(self.root),
                  "--transcript",str(transcript)]
            import contextlib
            import io as stdio
            results=stdio.StringIO()
            with contextlib.redirect_stdout(results):
                self.assertEqual(g.main(argv),0)
            self.assertEqual(json.loads(results.getvalue())["status"],"fixed-input-transcript-admitted")
            argv[3]="9"*64
            with contextlib.redirect_stderr(stdio.StringIO()), self.assertRaises(SystemExit) as ctx:
                g.main(argv)
            self.assertEqual(ctx.exception.code,2)


if __name__=="__main__":
    unittest.main()
