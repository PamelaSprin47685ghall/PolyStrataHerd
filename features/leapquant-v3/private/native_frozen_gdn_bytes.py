"""Host-only packing and actual split comparison; never runs the executable."""
import fixed_input_host_driver as host

WINDOWS=(("whole",0,57),("split",0,19),("split",19,57))
OBSERVABLE="post-rms-silu-gate-pre-wo"


def pack(frozen,raw):
    host.validate_frozen(frozen,raw)
    return b"".join(raw[name] for name in host.TENSORS)


def compare(frozen,raw,actual):
    host.validate_frozen(frozen,raw)
    p,m=host.PAST_BYTES,host.MATRIX_BYTES
    host.validate_bytes(actual,3*(p+m)+4*2*57*host.READOUT_WIDTH,"actual paired output")
    pos=0
    entries=[]
    for role,lo,hi in WINDOWS:
        readout=4*(hi-lo)*host.READOUT_WIDTH
        past=actual[pos:pos+p]
        matrix=actual[pos+p:pos+p+m]
        gated=actual[pos+p+m:pos+p+m+readout]
        if past!=host.past_plane(raw["proj"],hi):
            raise ValueError(f"{role}:{hi}: actual B.past wrong causal bytes")
        entries.append((past,matrix,gated))
        pos+=p+m+readout
    zero=(host.io.sha(bytes(p)),host.io.sha(bytes(m)))
    pairs=[(host.io.sha(a),host.io.sha(b)) for a,b,_ in entries]
    w,f,s=entries
    measurements={"B.past":host.diff(w[0],s[0]),"B.s":host.diff(w[1],s[1]),
                  OBSERVABLE:host.diff(w[2],f[2]+s[2])}
    def diagnose(lo,hi,split):
        d=host.diff(w[2][4*lo*host.READOUT_WIDTH:4*hi*host.READOUT_WIDTH],split)
        i=d["first_f32"]
        return d | {"accepted":[lo,hi],
                    "first_absolute_row":None if i is None else lo+i//host.READOUT_WIDTH,
                    "first_readout_channel":None if i is None else i%host.READOUT_WIDTH}
    return {
        "readout_windows":[diagnose(0,19,f[2]),diagnose(19,57,s[2])],
        "common_frozen_gate_input_sha256":{k:frozen[k]["sha256"] for k in ("z","alpha","beta","dt","a")},
        "exact":all(v["exact"] for v in measurements.values()),
        "observed":measurements,
        "endpoints":[{"role":role,"accepted":[lo,hi],"end_pair_sha256":pair,
                      "readout_sha256":host.io.sha(entry[2])}
                     for (role,lo,hi),pair,entry in zip(WINDOWS,pairs,entries)],
        # These are implementation bindings, not extra readback samples.
        "declared_start_pair_sha256":[zero,zero,pairs[1]],
    }
