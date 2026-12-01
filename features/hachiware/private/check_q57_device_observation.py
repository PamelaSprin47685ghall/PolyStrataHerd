"""Check a detached q57 device output against the same-material CPU vector."""
import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path
import re
import struct

import check_q57_observation as host

prior = host.prior
PREFIX = ("HACHI_Q57_DEVICE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
          "prior=49:57 self=57:58 lease=2 writer=retired scope=detached-private ")
PATTERN = re.compile(re.escape(PREFIX) + "cpu_factor_sha256=" + prior.first.IDENTITY
                     + " device_sha256=" + prior.first.IDENTITY + r" device_f64le_hex=([0-9a-f]{4096})")


def check_stdout(stdout,stderr,model,control_capture):
    lines=stdout.splitlines()
    marks=[i for i,line in enumerate(lines) if line.startswith("HACHI_")]
    if len(marks)!=5 or not (m:=PATTERN.fullmatch(lines.pop(marks[3]))):
        raise ValueError("wrong q57 detached scope, output, or retirement receipt")
    result=host.check_stdout("\n".join(lines),stderr,model,control_capture)
    factor_sha,device_sha,device_hex=m.groups()
    if factor_sha!=result["output_sha256"]["factorized_retained"]:
        raise ValueError("q57 device was not compared to the exact reported CPU plane")
    same=next(host.PATTERN.fullmatch(line) for line in lines if line.startswith("HACHI_Q57_PRE_GATE "))
    cpu=prior.plane(same.groups()[-1],factor_sha,"d")
    device=prior.plane(device_hex,device_sha,"d")
    with localcontext() as ctx:
        ctx.prec=90
        for ref,got in zip(map(Decimal.from_float,cpu),map(Decimal.from_float,device),strict=True):
            if abs(ref-got)>Decimal("5e-12")*(1+abs(ref)):
                raise ValueError("q57 detached device/CPU parity departure")
    maximum,l2=prior.norms(cpu,device)
    return {**result,"schema":"hachi-q57-detached-device-shadow-v1",
            "device_result_sha256":device_sha,"device_cpu_same_material_max":str(maximum),
            "device_cpu_same_material_l2":str(l2),"quality_or_performance_qualified":False}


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
        p.exit(2,f"Hachi q57 detached device receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
