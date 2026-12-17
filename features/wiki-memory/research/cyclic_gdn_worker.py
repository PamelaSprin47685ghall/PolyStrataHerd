#!/usr/bin/env python3
"""Solve one captured Qwen4 layer. Diagnostic worker; no model retokenization."""
import math
from pathlib import Path
import struct
import sys

import numpy as np

from cyclic_gdn_layer import initialize, project

HEADER = struct.Struct("<6If")


def run(projected, pages, state):
    with projected.open("rb") as f:
        magic,n,width,d,kh,vh,eps = HEADER.unpack(f.read(HEADER.size))
        if (magic != 0x31444757 or not 4 <= n <= 8192 or
                not 0 < d <= 256 or not 0 < kh <= vh <= 256 or
                width != (2*kh+vh)*d or width > 65536 or not math.isfinite(eps) or eps <= 0):
            raise ValueError("invalid native cyclic capture geometry")

        def floats(*shape):
            size=math.prod(shape)*4
            data=f.read(size)
            if len(data)!=size:
                raise ValueError("truncated native cyclic capture")
            return np.frombuffer(data,"<f4").reshape(*shape)

        x,w,a,b,dt,g=(floats(n,width),floats(width,4),floats(n,vh),floats(n,vh),
                      floats(vh),floats(vh))
        if f.read(1):
            raise ValueError("extra native cyclic capture bytes")
    lengths=tuple(map(int,pages.read_text().split()))
    solved=initialize(project(x,w,a,b,dt,g,dim=d,key_heads=kh,eps=eps), lengths, readout=False)
    raw=solved.state.swapaxes(-1,-2).astype("<f4")
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite f32 equilibrium")
    with state.open("xb") as f:
        f.write(raw.tobytes())
    print(f"wiki cyclic GDN {projected.name} residual={solved.residual:.4g}", file=sys.stderr)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
