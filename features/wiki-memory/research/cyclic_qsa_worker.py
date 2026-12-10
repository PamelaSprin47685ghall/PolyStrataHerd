#!/usr/bin/env python3
"""Read out one native cyclic initialization attention layer."""
from pathlib import Path
import struct
import sys
import math

import numpy as np

from circular_qsa import prefill, partition


HEADER=struct.Struct("<7I3f")


def run(projected,pages,readout):
    with projected.open("rb") as f:
        magic,n,d,nh,nk,rot,ratio,theta,scale,eps=HEADER.unpack(f.read(HEADER.size))
        if (magic!=0x31415157 or not 4<=n<=128 or not 1<=d<=512 or not 1<=nk<=nh<=256
                or nh%nk or not 1<=ratio<=16 or not np.isfinite(eps) or eps<=0):
            raise ValueError("invalid native circular QSA geometry")
        def value(*shape):
            size=math.prod(shape)*4
            b=f.read(size)
            if len(b)!=size:
                raise ValueError("truncated native circular QSA projections")
            return np.frombuffer(b,"<f4").astype(np.float64).reshape(*shape)
        q,k,v=value(n,nh,2*d)[:,:,:d],value(n,nk,d),value(n,nk,d)
        wq,wk=value(d),value(d)
        if f.read(1):
            raise ValueError("trailing native circular QSA projections")
    lengths=tuple(map(int,pages.read_text().split()))
    if len(partition(lengths,ratio).blocks)>512:
        raise ValueError("native cyclic capture did not provide sparse projections")
    def normalize(x,w):
        return x*w/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)
    out=prefill(normalize(q,wq),normalize(k,wk),v,page_lengths=lengths,rotary=rot,
                ratio=ratio,theta=theta,scale=scale).astype("<f4")
    with readout.open("xb") as f:
        f.write(out.tobytes())


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
