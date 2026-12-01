#!/usr/bin/env python3
"""Host-only admission of a fixed-input Sage GDN p57 replay transcript."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import replay_receipt as io

SCHEMA = "herd-leap-fixed-input-split-v1"
# Shapes specify the raw f32-le layout consumed by pinned Qwen35::gdn.
# Use pre-conv proj_, pre-gate z_/alpha_/beta_; gdn_step mutates gates.
ROWS = {"proj": (8192,"row-channel"), "z": (4096,"row-value"),
        "alpha": (32,"row-head"), "beta": (32,"row-head")}
WEIGHTS = {
    "conv": ([8192,4],"channel-tap-oldest-to-current"),
    "dt": ([32],"head"), "a": ([32],"head"), "o_norm": ([128],"key-channel"),
}
TENSORS = {**{k:([57,n],layout) for k,(n,layout) in ROWS.items()},**WEIGHTS}
PAST_BYTES = 8192*3*4
MATRIX_BYTES = 32*128*128*4
WINDOWS = {"whole":[(0,57)],"split":[(0,19),(19,57)]}
BEFORE = {
    "past_bytes":PAST_BYTES,"matrix_bytes":MATRIX_BYTES,
    "past_sha256":hashlib.sha256(bytes(PAST_BYTES)).hexdigest(),
    "matrix_sha256":hashlib.sha256(bytes(MATRIX_BYTES)).hexdigest(),
}


def exact(a,b):
    if type(a) is not type(b):
        return False
    if type(b) is dict:
        return a.keys()==b.keys() and all(exact(a[k],v) for k,v in b.items())
    if type(b) is list:
        return len(a)==len(b) and all(exact(i,j) for i,j in zip(a,b))
    return a==b


def fields(value, required, label):
    if type(value) is not dict or value.keys()!=set(required):
        raise ValueError(f"wrong {label} schema")


def digest_field(value):
    return type(value) is str and re.fullmatch(io.HEX,value) is not None


def label(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,80}",value) is not None


def positive(value):
    return type(value) is int and 0<value<2**64


def read_json(path, cap=1<<20):
    return io.whole(path,cap)


def parse(raw):
    return json.loads(raw,object_pairs_hook=io.reject_duplicate_keys)


def plan_check(plan):
    fields(plan,{"schema","model_sha256","exe_sha256","inputs_sha256","profile_sha256",
                 "layer","source","arms","tensors"},"split plan")
    if plan["schema"]!=SCHEMA or any(not digest_field(plan[k]) for k in (
        "model_sha256","exe_sha256","inputs_sha256","profile_sha256")):
        raise ValueError("bad split plan identity")
    layer=plan["layer"]
    if type(layer) is not int or not 0<=layer<40 or layer%4==3:
        raise ValueError("not a native GDN layer")
    src=plan["source"]
    fields(src,{"run","generation","device","stream","recording","accepted","phase"},"source projection")
    if (not label(src["run"]) or any(not positive(src[k]) for k in ("generation","stream","recording"))
        or type(src["device"]) is not int or src["device"]<0 or
        not exact(src["accepted"],[0,57]) or src["phase"]!="post-projection-pre-conv"):
        raise ValueError("wrong frozen input capture endpoint")
    arms=plan["arms"]
    fields(arms,WINDOWS,"arms")
    runs={src["run"]}
    for arm in arms.values():
        fields(arm,{"run","generation","device","stream"},"arm identity")
        if (not label(arm["run"]) or arm["run"] in runs or
            not positive(arm["generation"]) or not positive(arm["stream"]) or
            not exact(arm["device"],src["device"])):
            raise ValueError("wrong independent replay arm identity")
        runs.add(arm["run"])
    decl=plan["tensors"]
    fields(decl,TENSORS,"tensor schema")
    for k,(shape,layout) in TENSORS.items():
        d=decl[k]
        fields(d,{"shape","layout","dtype","sha256"},k)
        if not exact(d["shape"],shape) or d["layout"]!=layout or d["dtype"]!="f32-le" or not digest_field(d["sha256"]):
            raise ValueError(f"wrong tensor layout or pin: {k}")


def captured(plan, root):
    raw={}
    for k,(shape,_) in TENSORS.items():
        length=4*math.prod(shape)
        with io.stable_open(root/(k+".f32"),length,exact=length) as f:
            b=f.read(length+1)
            if len(b)!=length or io.sha(b)!=plan["tensors"][k]["sha256"]:
                raise ValueError(f"changed frozen tensor bytes: {k}")
            if any(not math.isfinite(v) for (v,) in struct.iter_unpack("<f",b)):
                raise ValueError(f"nonfinite frozen tensor: {k}")
            raw[k]=b
    return raw


def slice_pins(raw, lo, hi):
    return {k:io.sha(raw[k][lo*width*4:hi*width*4]) for k,(width,_) in ROWS.items()}


def expected_past(proj, pos):
    """Exact native conv4_silu_body: st[channel][oldest..latest], no arithmetic."""
    if not 3<=pos<=57:
        raise ValueError("past witness needs at least three accepted rows")
    row_bytes=8192*4
    rows=[proj[t*row_bytes:(t+1)*row_bytes] for t in range(pos-3,pos)]
    out=bytearray(PAST_BYTES)
    for c in range(8192):
        out[12*c:12*c+12]=b"".join(x[4*c:4*c+4] for x in rows)
    return io.sha(out)


def state_shape(state):
    fields(state,BEFORE,"paired checkpoint")
    if (not exact(state["past_bytes"],PAST_BYTES) or not exact(state["matrix_bytes"],MATRIX_BYTES) or
        not digest_field(state["past_sha256"]) or not digest_field(state["matrix_sha256"])):
        raise ValueError("wrong paired checkpoint spans")


def check(plan, raw, transcript):
    fields(transcript,WINDOWS,"replay transcript")
    common={k:plan[k] for k in ("model_sha256","exe_sha256","inputs_sha256","profile_sha256","layer")}
    weights={k:plan["tensors"][k]["sha256"] for k in WEIGHTS}
    endings={}
    for role, windows in WINDOWS.items():
        records=transcript[role]
        if type(records) is not list or len(records)!=len(windows):
            raise ValueError(f"wrong {role} call coverage")
        identity=common | plan["arms"][role] | {"role":role,"source":plan["source"]}
        previous=BEFORE
        last_recording=0
        for r,(lo,hi) in zip(records,windows):
            fields(r,{"identity","recording","status","accepted","input_slices","weights",
                     "start_state","end_state"},"window")
            if not exact(r["identity"],identity):
                raise ValueError(f"{role} model/profile/source/endpoint identity mismatch")
            if not exact(r["accepted"],[lo,hi]) or r["status"]!="recorded-complete":
                raise ValueError(f"{role} accepted window or ordered completion mismatch")
            if not positive(r["recording"]) or r["recording"]<=last_recording:
                raise ValueError(f"{role} reused or stale event recording")
            last_recording=r["recording"]
            if not exact(r["input_slices"],slice_pins(raw,lo,hi)) or not exact(r["weights"],weights):
                raise ValueError(f"{role} consumed wrong frozen convolution/gate bytes")
            state_shape(r["start_state"]); state_shape(r["end_state"])
            if not exact(r["start_state"],previous):
                raise ValueError(f"{role} mixed or discontinuous paired checkpoint")
            if r["end_state"]["past_sha256"]!=expected_past(raw["proj"],hi):
                raise ValueError(f"{role} wrong B.past channel/tap bytes at position {hi}")
            previous=r["end_state"]
        endings[role]=previous
    return {
        "status":"fixed-input-transcript-admitted","formal_pass":False,
        "whole_windows":[[0,57]],"split_windows":[[0,19],[19,57]],
        "passed_exact_B_past_boundary_hashes":3,
        "declared_final_matrix_sha256_equal":endings["whole"]["matrix_sha256"]==endings["split"]["matrix_sha256"],
        "limits":["runtime consumption and event/window authorization are externally attested",
                  "matrix output hashes are declarations, not native comparison or quality"],
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--tensor-dir",type=Path,required=True)
    p.add_argument("--transcript",type=Path,required=True)
    a=p.parse_args(argv)
    try:
        raw=read_json(a.plan)
        if not digest_field(a.plan_sha256) or io.sha(raw)!=a.plan_sha256:
            raise ValueError("independent split plan digest mismatch")
        plan=parse(raw)
        plan_check(plan)
        print(json.dumps(check(plan,captured(plan,a.tensor_dir),parse(read_json(a.transcript))),sort_keys=True))
    except (OSError,ValueError,RuntimeError) as e:
        p.exit(2,f"Leap fixed input: {e}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
