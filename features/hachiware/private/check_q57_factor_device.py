"""Offline checker for the sealed compact-packet q57 factor-device arm."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import struct

import check_q57_device_observation as dense

prior=dense.prior
PREFIX=("HACHI_Q57_FACTOR_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
        "prior=49:57 self=57:58 lease=2 writer=retired scope=detached-factor-direct "
        "h2d=7336 d2h=2056 ")
PATTERN=re.compile(re.escape(PREFIX)+"cpu_factor_sha256="+prior.first.IDENTITY
                   +" device_sha256="+prior.first.IDENTITY+r" device_f64le_hex=([0-9a-f]{4096})"
                   +" source_sha256="+prior.first.IDENTITY+r" source_le_hex=([0-9a-f]{14672})")
ARCHIVED_Q57_HOST={
    "native_full":"24a59b3976cabe8e9c6b9f6b2e31848d0f0fc015b1b5f652fdef80ba79cedb74",
    "exact_retained":"238b9e62679ed8074d24c8a011beeb04c146264acddadf00704a1ec5d9db26e8",
    "factorized_retained":"c3e4035f544e174335c8b092e12cae31efbd316ae3924004fe654b3404e978d6",
}


def recompute(raw,rot,theta):
    e=struct.unpack("<768f528d9If",raw)
    if e[-10:-2]!=tuple(range(49,57)) or e[-2]!=rot or e[-1]!=theta:
        raise ValueError("compact q57 factor geometry/rotation differs from original capture")
    if rot<2 or rot%2 or rot>256 or not 0<theta<=1 or not all(map(math.isfinite,e)):
        raise ValueError("nonfinite or unsupported compact q57 source")
    q,sk,sv=e[:256],e[256:512],e[512:768]
    ak,av=e[768:776],e[776:784]
    bk,bv=e[784:1040],e[1040:1296]
    half=rot//2
    # Expand each rotated K score independently, rather than duplicating
    # the device's shared coefficient-side C/S expression.
    w=[]
    for i,pos in enumerate(range(49,57)):
        k=[ak[i]*x for x in bk]
        for j in range(half):
            angle=pos*theta**j
            c,s=math.cos(angle),math.sin(angle)
            x,y=k[j],k[j+half]
            k[j],k[j+half]=x*c-y*s,x*s+y*c
        w.append(math.fsum(x*y for x,y in zip(q,k,strict=True))/16)
    w.append(math.fsum(x*y for x,y in zip(q,sk,strict=True))/16)
    top=max(w)
    w=[math.exp(x-top) for x in w]
    mass=math.fsum(w)
    if not math.isfinite(mass) or mass<=0:
        raise ValueError("invalid compact source softmax")
    return tuple(math.fsum([w[i]/mass*(av[i]*bv[c]) for i in range(8)]
                           +[w[8]/mass*sv[c]]) for c in range(256))


def check_stdout(stdout,stderr,model,control_capture,*,pattern=PATTERN):
    lines=stdout.splitlines()
    markers=[i for i,line in enumerate(lines) if line.startswith("HACHI_")]
    if len(markers)!=5 or not (m:=pattern.fullmatch(lines[markers[3]])):
        raise ValueError("wrong q57 factor-device scope, transport extents, or retirement facts")
    factor_sha,device_sha,device_hex,source_sha,source_hex=m.groups()
    lines[markers[3]]=dense.PREFIX+f"cpu_factor_sha256={factor_sha} device_sha256={device_sha} device_f64le_hex={device_hex}"
    result=dense.check_stdout("\n".join(lines),stderr,model,control_capture)
    if result["output_sha256"]!=ARCHIVED_Q57_HOST:
        raise ValueError("same-arm host/stock q57 planes differ from qualified archived host evidence")
    raw=bytes.fromhex(source_hex)
    if prior.digest(raw)!=source_sha:
        raise ValueError("compact q57 source digest mismatch")
    capture=next(m for line in stderr.splitlines() if (m:=prior.replay.CAPTURE.fullmatch(line)))
    _,_,rot,theta,_,_=capture.groups()
    theta_f32=struct.unpack("<f",struct.pack("<f",float(theta)))[0]
    rebuilt=recompute(raw,int(rot),theta_f32)
    device=prior.plane(device_hex,device_sha,"d")
    if not all(map(math.isfinite,rebuilt)) or any(abs(x-y)>5e-12*(1+abs(x)) for x,y in zip(rebuilt,device,strict=True)):
        raise ValueError("compact packet independent dense expansion differs from detached device result")
    maximum,l2=prior.norms(rebuilt,device)
    return {**result,"schema":"hachi-q57-factor-device-shadow-v1","source_packet_sha256":source_sha,
            "configured_h2d":7336,"configured_d2h":2056,"host_planes_match_archived_q57":True,
            "device_recomputed_packet_dense_max":str(maximum),"device_recomputed_packet_dense_l2":str(l2),
            "prior_materialized_device_raw_operand_identity_attested":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stdout","stderr","logits","prompt","forced","exit-file","control-stderr"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--independently-verified-model-sha256",required=True)
    p.add_argument("--independently-verified-control-stderr-sha256",required=True)
    a=p.parse_args()
    try:
        if prior.bounded(a.exit_file,2)!=b"0\n":
            raise ValueError("observer process did not record successful actual wait")
        for path,sha,n in ((a.prompt,prior.replay.PROMPT,406),(a.forced,prior.replay.FORCED,224)):
            if prior.digest(prior.bounded(path,n))!=sha:
                raise ValueError("q57 fixture differs from archived original")
        control=prior.bounded(a.control_stderr,1<<20)
        if prior.digest(control)!=a.independently_verified_control_stderr_sha256:
            raise ValueError("archived control stderr pin mismatch")
        captures=[line for line in control.decode("ascii").splitlines() if line.startswith("HACHI_")]
        result=check_stdout(prior.bounded(a.stdout,1<<16).decode("ascii"),prior.bounded(a.stderr,1<<20).decode("ascii"),
                            a.independently_verified_model_sha256,captures)
        got=prior.replay.raw_rows(a.logits)
        if got!=prior.CONTROL:
            raise ValueError("original logits differ from exact archived cross-image control")
        result.update(logits_sha256=got,matched_archived_original_bytes=True,same_image_control=False)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,ArithmeticError,AttributeError,struct.error) as exc:
        p.exit(2,f"Hachi q57 compact factor receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
