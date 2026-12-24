#!/usr/bin/env python3
"""Read out one native cyclic initialization attention layer."""
from pathlib import Path
import struct
import sys
import math

import numpy as np

from circular_qsa import prefill, partition


HEAD_V1=struct.Struct("<6I3f")
HEAD_V2=struct.Struct("<9I3f")
MAGIC_V1=0x31415157
MAGIC_V2=0x32415157


def _header(stream):
    magic,=struct.unpack("<I",stream.read(4))
    if magic==MAGIC_V1:
        n,d,nh,nk,rot,ratio,theta,scale,eps=HEAD_V1.unpack(stream.read(HEAD_V1.size))
        return n,d,nh,nk,rot,ratio,0,0,512,theta,scale,eps
    if magic==MAGIC_V2:
        return HEAD_V2.unpack(stream.read(HEAD_V2.size))
    raise ValueError("invalid native cyclic capture marker")


def run(projected,pages,readout):
    with projected.open("rb") as f:
        n,d,nh,nk,rot,ratio,ih,iw,top,theta,scale,eps=_header(f)
        if (not 4<=n<=8192 or not 1<=d<=512 or not 1<=nk<=nh<=256
                or nh%nk or not 1<=ratio<=16 or not np.isfinite(eps) or eps<=0
                or not 1<=top<=8192 or bool(ih)!=bool(iw)
                or not 0<=ih<=256 or not 0<=iw<=256):
            raise ValueError("invalid native circular QSA geometry")
        def value(*shape):
            size=math.prod(shape)*4
            b=f.read(size)
            if len(b)!=size:
                raise ValueError("truncated native circular QSA projections")
            return np.frombuffer(b,"<f4").astype(np.float64).reshape(*shape)
        q,k,v=value(n,nh,2*d)[:,:,:d],value(n,nk,d),value(n,nk,d)
        wq,wk=value(d),value(d)
        raw=(value(n,ih,iw),value(n,iw),value(iw),value(iw)) if ih else None
        if f.read(1):
            raise ValueError("trailing native circular QSA projections")
    lengths=tuple(map(int,pages.read_text().split()))
    def normalize(x,w):
        return x*w/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
    kwargs={}
    complete=len(partition(lengths,ratio).blocks)
    if complete>top:
        if raw is None:
            raise ValueError("native cyclic capture did not provide sparse projections")
        page_ids=pages.with_name("page-ids").read_text().splitlines()
        if len(page_ids)!=len(lengths) or len(set(page_ids))!=len(lengths) or any(
                len(i)!=64 or any(c not in "0123456789abcdef" for c in i) for i in page_ids):
            raise ValueError("cyclic QSA requires collision-free stable page identities")
        iq,ik,iq_norm,ik_norm=raw
        kwargs=dict(index_query=normalize(iq,iq_norm),index_key=ik,index_norm=ik_norm,
                    block_ids=tuple(f"{ident}:{index:08x}" for ident,count in zip(page_ids,lengths,strict=True)
                                    for index in range(count//ratio)))
    out=prefill(normalize(q,wq),normalize(k,wk),v,page_lengths=lengths,rotary=rot,
                ratio=ratio,theta=theta,scale=scale,top_blocks=top,eps=eps,**kwargs).astype("<f4")
    if complete>top:
        print(f"wiki cyclic sparse QSA {projected.name} blocks={complete} selected={top}",
              file=sys.stderr,flush=True)
    with readout.open("xb") as f:
        f.write(out.tobytes())


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
