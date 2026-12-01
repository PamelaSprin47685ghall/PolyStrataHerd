import struct
import tempfile
from pathlib import Path
import unittest

import sage_eps_qualify as q


def text(b):
    return struct.pack("<Q",len(b))+b


def record(k,t,value):
    return text(k)+struct.pack("<I",t)+value


ARCH=record(b"general.architecture",8,text(b"qwen35moe"))
KEY=b"qwen35moe.attention.layer_norm_rms_epsilon"
BITS=b"\xbd\x37\x86\x35"


def gguf(*kv):
    return b"GGUF"+struct.pack("<IQQ",3,1,len(kv))+b"".join(kv)


class QualificationTest(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p=Path(d.name)/"synthetic.gguf"

    def qualify(self,raw,pin=None):
        self.p.write_bytes(raw)
        return q.check(self.p,q.source.MODEL,pin)

    def test_correct_exact_bytes_and_header_scope(self):
        b=gguf(ARCH,record(KEY,6,BITS))
        out=self.qualify(b+b"not parsed")
        self.assertEqual(out["eps_f32_hex"],"358637bd")
        self.assertEqual(out["metadata_bytes"],len(b))
        self.assertFalse(out["whole_sha256_checked"])
        self.assertEqual(out["metadata_sha256"],q.io.sha(b))

    def test_same_size_substitution(self):
        b=gguf(ARCH,record(KEY,6,BITS))
        tampered=gguf(ARCH,record(KEY,6,BITS[:1]+b"\x38"+BITS[2:]))
        self.assertEqual(len(b),len(tampered))
        self.assertNotEqual(self.qualify(tampered)["eps_f32_hex"],"358637bd")
        with self.assertRaisesRegex(ValueError,"metadata digest"):
            self.qualify(tampered,q.io.sha(b))
        with self.assertRaisesRegex(ValueError,"FLOAT32"):
            self.qualify(gguf(ARCH,record(KEY,4,BITS)),q.io.sha(b))

    def test_duplicate_nonfinite_and_truncation(self):
        r=record(KEY,6,BITS)
        cases=[(gguf(ARCH,r,r),"duplicate"),(gguf(ARCH,record(KEY,6,b"\0\0\x80\x7f")),"invalid epsilon"),
               (gguf(ARCH,r)[:-1],"bound"),(gguf(ARCH,record(b"vec",9,struct.pack("<IQ",8,2**64-1))),"array")]
        for image,msg in cases:
            with self.assertRaisesRegex(ValueError,msg): self.qualify(image)

    def test_literal_external_pin(self):
        with self.assertRaisesRegex(ValueError,"approved exposed"):
            q.check(self.p,"0"*64)


if __name__=="__main__":
    unittest.main()
