import struct
import unittest

import fixed_input_host_driver as h


class HostReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw={k:bytes(h.math.prod(shape)*4) for k,(shape,_) in h.TENSORS.items()}
        # Different rows and channels: correct channel/tap axis cannot pass
        # merely by preserving shape, unordered values, or last rows.
        cls.raw["proj"]=b"".join(struct.pack("<f",r*8192+c) for r in range(57) for c in range(8192))
        cls.spec={k:{"shape":s,"layout":l,"dtype":"f32-le","sha256":h.io.sha(cls.raw[k])}
                  for k,(s,l) in h.TENSORS.items()}

    def adapter(self,w):
        # Synthetic independent mock, does not implement the native recurrence.
        d=dict(w.inputs)
        self.assertEqual(d["proj"],self.raw["proj"][w.lo*32768:w.hi*32768])
        self.assertEqual(d["conv"],self.raw["conv"])
        self.assertEqual(struct.unpack_from("<f",w.state_matrix)[0],w.lo)
        if w.lo==19:
            self.assertEqual(struct.unpack_from("<3f",w.state_past),(16*8192,17*8192,18*8192))
        p=b"".join(struct.pack("<3f",*((w.hi-3+i)*8192+c for i in range(3))) for c in range(8192))
        s=struct.pack("<f",w.hi)+bytes(h.MATRIX_BYTES-4)
        y=b"".join(struct.pack("<f",t)*h.READOUT_WIDTH for t in range(w.lo,w.hi))
        return h.Endpoint(p,s,y)

    def test_carry_and_exact(self):
        res=h.run(self.spec,self.raw,self.adapter)
        self.assertTrue(res["exact"])
        a,b,c=res["receipts"]
        self.assertEqual([x["accepted"] for x in (a,b,c)],[[0,57],[0,19],[19,57]])
        self.assertEqual(b["end"],c["start"])

    def test_same_shape_matrix_drift(self):
        def changed(w):
            e=self.adapter(w)
            if w.lo==19:
                return h.Endpoint(e.past,struct.pack("<f",58)+e.matrix[4:],e.pre_gate)
            return e
        d=h.run(self.spec,self.raw,changed)
        self.assertFalse(d["exact"])
        self.assertTrue(d["agreement"]["B.past"]["exact"])
        self.assertEqual(d["agreement"]["B.s"]["changed_f32"],1)
        self.assertEqual(d["agreement"]["B.s"]["max_abs"],1)

    def test_same_shape_wrong_past_axis(self):
        def wrong(w):
            e=self.adapter(w)
            return h.Endpoint(e.past[4:]+e.past[:4],e.matrix,e.pre_gate)
        with self.assertRaisesRegex(ValueError,"causal channel/tap"):
            h.run(self.spec,self.raw,wrong)

    def test_declared_matrix_rejected(self):
        with self.assertRaisesRegex(ValueError,"actual endpoint"):
            h.run(self.spec,self.raw,lambda w: {"matrix_sha256":"0"*64})
        def wrong(w):
            e=self.adapter(w)
            return h.Endpoint(e.past,h.io.sha(e.matrix),e.pre_gate)
        with self.assertRaisesRegex(ValueError,"B.s.*actual|B.s.*bytes"):
            h.run(self.spec,self.raw,wrong)

    def test_input_hash_mutation(self):
        raw=self.raw | {"beta":struct.pack("<f",1)+self.raw["beta"][4:]}
        with self.assertRaisesRegex(ValueError,"beta.*pin"):
            h.run(self.spec,raw,lambda w: self.fail("called on corrupt frozen input"))


if __name__=="__main__":
    unittest.main()
