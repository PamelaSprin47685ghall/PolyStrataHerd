"""Check structural input selection; do not treat it as quality acceptance."""
import argparse
import json
import math
from pathlib import Path
import re
import struct

import check_q57_factor_device as compact

prior=compact.prior
PREFIX=("HACHI_Q57_PROJECTION pos=57 layer=39 q_head=9 cells=4096 lease=2 "
        "scope=private-single-selected-head lin_calls=1 writer=retired consumer=retired ")
PATTERN=re.compile(re.escape(PREFIX)+"stock_sha256="+prior.first.IDENTITY+
                   " selected_sha256="+prior.first.IDENTITY+
                   r" stock_f32le_hex=([0-9a-f]{32768}) selected_f32le_hex=([0-9a-f]{32768})")


def projection_inputs(stock, selected):
    size=4096*4
    split=9*256*4
    end=split+256*4
    if len(stock)!=size or len(selected)!=size:
        raise ValueError("wrong full q57 projection input extent")
    if stock[:split]!=selected[:split] or stock[end:]!=selected[end:]:
        raise ValueError("an untouched q57 output head differs bitwise from stock")
    a,b=struct.unpack("<4096f",stock),struct.unpack("<4096f",selected)
    if not all(map(math.isfinite,a+b)):
        raise ValueError("q57 projection input has nonfinite coordinates")
    return sum(stock[i:i+4]!=selected[i:i+4] for i in range(split,end,4))


def check_stdout(stdout,stderr,model,control_capture,*,factor_checker=compact.check_stdout):
    lines=stdout.splitlines()
    marks=[i for i,line in enumerate(lines) if line.startswith("HACHI_")]
    if len(marks)!=6 or not (m:=PATTERN.fullmatch(lines.pop(marks[4]))):
        raise ValueError("wrong exact q57 projection scope, call count, or retirement")
    result=factor_checker("\n".join(lines),stderr,model,control_capture)
    stock_sha,selected_sha,stock_hex,selected_hex=m.groups()
    stock,selected=bytes.fromhex(stock_hex),bytes.fromhex(selected_hex)
    if prior.digest(stock)!=stock_sha or prior.digest(selected)!=selected_sha:
        raise ValueError("q57 prepared projection input digest mismatch")
    changed=projection_inputs(stock,selected)
    return {**result,"schema":"hachi-q57-single-head-projection-structural-v1",
            "original_projection_calls":1,"selected_query_head":9,"untouched_heads_exact":15,
            "selected_head_changed_coordinates":changed,
            "projection_stock_sha256":stock_sha,"projection_selected_sha256":selected_sha,
            "quality_or_performance_qualified":False}


def main(checker=check_stdout):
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
                raise ValueError("projection fixture differs from original")
        control=prior.bounded(a.control_stderr,1<<20)
        if prior.digest(control)!=a.independently_verified_control_stderr_sha256:
            raise ValueError("archived control stderr pin mismatch")
        captures=[line for line in control.decode("ascii").splitlines() if line.startswith("HACHI_")]
        result=checker(prior.bounded(a.stdout,1<<18).decode("ascii"),prior.bounded(a.stderr,1<<20).decode("ascii"),
                            a.independently_verified_model_sha256,captures)
        got=prior.replay.raw_rows(a.logits) # actual selected-head output may legitimately differ
        result.update(logits_sha256=got,matched_archived_original_bytes=(got==prior.CONTROL),
                      same_image_control=False,formal_pass=False)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,ArithmeticError,AttributeError,struct.error) as exc:
        p.exit(2,f"Hachi q57 projection structural receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
