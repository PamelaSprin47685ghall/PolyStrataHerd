"""Extract exact Sage RMS epsilon from the bounded GGUF metadata prefix only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import projected_source_run as source
import replay_receipt as io

CAP=32<<20
SIZES={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
SUFFIX=".attention.layer_norm_rms_epsilon"
TARGETS={"general.architecture","qwen35moe"+SUFFIX,"clover_moe"+SUFFIX}


class Meta:
    def __init__(self,f):
        self.f=f
        self.pos=0
        self.remaining=os.fstat(f.fileno()).st_size
        self.hash=hashlib.sha256()

    def take(self,n):
        if not 0<=n<=min(CAP-self.pos,self.remaining):
            raise ValueError("GGUF metadata exceeds file or bound")
        b=self.f.read(n)
        if len(b)!=n:
            raise ValueError("truncated GGUF metadata")
        self.hash.update(b)
        self.pos+=n
        self.remaining-=n
        return b

    def u64(self):
        return struct.unpack("<Q",self.take(8))[0]

    def u32(self):
        return struct.unpack("<I",self.take(4))[0]

    def string(self,cap):
        n=self.u64()
        if n>cap:
            raise ValueError("oversize GGUF string")
        return self.take(n)

    def value(self,t):
        if t==8:
            self.string(CAP)
        elif t==9:
            et,n=self.u32(),self.u64()
            if et in SIZES:
                self.take(n*SIZES[et])
            elif et==8 and n<=1<<20:
                for _ in range(n):
                    self.string(CAP)
            else:
                raise ValueError("unsupported or oversize GGUF array")
        elif t in SIZES:
            self.take(SIZES[t])
        else:
            raise ValueError("unknown GGUF metadata type")

    def extract(self):
        if self.take(4)!=b"GGUF" or self.u32()!=3:
            raise ValueError("expected little-endian GGUF v3")
        tensors,n=self.u64(),self.u64()
        if not 1<=n<=65536 or not 1<=tensors<=1<<20:
            raise ValueError("unsupported GGUF header counts")
        fields={}
        seen=set()
        for _ in range(n):
            key=self.string(65535).decode("utf-8")
            if not key or key in seen or "\0" in key:
                raise ValueError("empty or duplicate GGUF metadata key")
            seen.add(key)
            t=self.u32()
            if key=="general.architecture":
                if t!=8:
                    raise ValueError("architecture is not GGUF STRING")
                fields[key]=self.string(128).decode("ascii")
            elif key in TARGETS:
                if t!=6:
                    raise ValueError("epsilon is not GGUF FLOAT32 (type 6)")
                fields[key]=self.take(4)
            else:
                self.value(t)
        arch=fields.get("general.architecture")
        if arch not in {"qwen35moe","clover_moe"}:
            raise ValueError("not pinned Qwen35 architecture")
        key=arch+SUFFIX
        raw=fields.get(key)
        if raw is None:
            raise ValueError("missing canonical RMS epsilon")
        value=struct.unpack("<f",raw)[0]
        if not math.isfinite(value) or value<=0:
            raise ValueError("invalid epsilon f32")
        return {"architecture":arch,"key":key,"gguf_type":6,"eps_f32_hex":f"{struct.unpack('<I',raw)[0]:08x}",
                "metadata_bytes":self.pos,"metadata_sha256":self.hash.hexdigest()}


def check(path, external_model_sha256, metadata_pin=None):
    if external_model_sha256!=source.MODEL:
        raise ValueError("not the externally approved exposed Sage model pin")
    with io.stable_open(path,1<<40) as f:
        s=os.fstat(f.fileno())
        result=Meta(f).extract()
        if metadata_pin is not None and metadata_pin!=result["metadata_sha256"]:
            raise ValueError("wrong independent GGUF metadata digest")
        return result | {"model_sha256_required":external_model_sha256,"whole_sha256_checked":False,
                         "descriptor":{"dev":s.st_dev,"ino":s.st_ino,"size":s.st_size,
                                       "mtime_ns":s.st_mtime_ns,"ctime_ns":s.st_ctime_ns}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--model-sha256",required=True,help="external policy pin; not recomputed")
    p.add_argument("--metadata-sha256",help="previous independently approved metadata-prefix pin")
    a=p.parse_args()
    try:
        print(json.dumps(check(a.model,a.model_sha256,a.metadata_sha256),sort_keys=True))
    except (OSError,ValueError) as e:
        print(f"Sage epsilon rejected: {e}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
