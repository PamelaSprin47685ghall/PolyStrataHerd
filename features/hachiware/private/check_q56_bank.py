#!/usr/bin/env python3
"""Offline comparison of three exact q56 output planes, not a process supervisor."""
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import check_first_lease as first
import check_replay as replay

MODEL = "6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"
CONTROL = "a7e972e88dd744e8a615ca8324415730f821423b9d859378e426580322e0fd7c"
FNV = "73f0fcdbcfa784f5"
EXPERTS = 9200
PREFIX = ("HACHI_Q56_PRE_GATE pos=56 layer=39 q_head=9 kv_head=1 width=256 "
          "base=0 frontier=57 lease=1 serial=1 scope=original-retained-private-bank ")
METRICS = ("full_native_vs_exact_retained_max", "full_native_vs_exact_retained_l2",
           "exact_vs_factorized_retained_max", "exact_vs_factorized_retained_l2")
PATTERN = re.compile(
    re.escape(PREFIX) + "model_sha256_external=" + first.IDENTITY
    + " vector_sha256=" + first.IDENTITY + " rotary_policy_sha256=" + first.IDENTITY
    + re.escape(" retained=49:57 rank_k=1 rank_v=1")
    + "".join(" " + key + "=" + first.NUMBER for key in METRICS)
    + r" vector_f32le_hex=([0-9a-f]{2048})"
    + " exact_retained_sha256=" + first.IDENTITY + r" exact_retained_f64le_hex=([0-9a-f]{4096})"
    + " factorized_retained_sha256=" + first.IDENTITY + r" factorized_retained_f64le_hex=([0-9a-f]{4096})")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plane(hex_bytes, sha, fmt):
    raw = bytes.fromhex(hex_bytes)
    if digest(raw) != sha:
        raise ValueError("q56 plane digest mismatch")
    out = struct.unpack("<256" + fmt, raw)
    if not all(map(math.isfinite, out)):
        raise ValueError("q56 plane contains nonfinite data")
    return out


def norms(a, b):
    with localcontext() as ctx:
        ctx.prec = 90
        deltas = [abs(Decimal.from_float(x) - Decimal.from_float(y)) for x, y in zip(a, b, strict=True)]
        return max(deltas), sum(d*d for d in deltas).sqrt()


def check_stdout(stdout, stderr, verified_model, control_capture):
    if verified_model != MODEL:
        raise ValueError("open-model evidence must independently qualify the exact approved GGUF")
    lines = stdout.splitlines()
    markers = [i for i, line in enumerate(lines) if line.startswith("HACHI_")]
    if len(markers)!=3 or not (m:=PATTERN.fullmatch(lines.pop(markers[1]))):
        raise ValueError("wrong q56 scope, exact ticket, support, rank, or output record")
    model, native_sha, policy, *rest = m.groups()
    if model != verified_model:
        raise ValueError("q56 model record does not match independently qualified model")
    if replay.records("\n".join(lines),stderr,EXPERTS,0)!=FNV:
        raise ValueError("q56 expert fingerprint differs from archived original")
    captures = [line for line in stderr.splitlines() if line.startswith("HACHI_")]
    if captures != control_capture:
        raise ValueError("q56 layer/rotary/epsilon/section/schedule receipts differ from original")
    _,_,rot,theta,_,_ = replay.CAPTURE.fullmatch(captures[0]).groups()
    theta_bits = int.from_bytes(struct.pack(">f",float(theta)),"big")
    if digest(f"{first.NATIVE}{int(rot)}/theta-f32-bits/{theta_bits}".encode())!=policy:
        raise ValueError("q56 rotary policy hash disagrees with actual accepted capture")
    claimed = tuple(map(Decimal,rest[:4]))
    native_hex, exact_sha, exact_hex, factor_sha, factor_hex = rest[4:]
    original=plane(native_hex,native_sha,"f")
    exact=plane(exact_hex,exact_sha,"d")
    factor=plane(factor_hex,factor_sha,"d")
    independent=norms(original,exact)+norms(exact,factor)
    if any(not got.is_finite() or got<0 or abs(got-want)>want*Decimal("1e-14")
           for got,want in zip(claimed,independent,strict=True)):
        raise ValueError("q56 max/L2 differs from its serialized output planes")
    return {"schema":"hachi-q56-original-retained-bank-v1", "expert_fnv64":FNV,
            "model_sha256_external":model, "rotary_policy_sha256":policy,
            "query":56, "accepted":[0,57], "retained":[49,57], "layer":39,
            "query_head":9,"kv_head":1,"width":256,"ranks":[1,1],
            "output_sha256":{"native_full":native_sha,"exact_retained":exact_sha,"factorized_retained":factor_sha},
            "independently_recomputed":dict(zip(METRICS,map(str,independent),strict=True)),
            "full_vs_retained_mixes_pruning_and_native_packing":True,
            "same_packed_parity":None,"formal_pass":False}


def bounded(path, maximum):
    with path.open("rb") as f:
        data=f.read(maximum+1)
    if len(data)>maximum:
        raise ValueError(f"oversized q56 artifact {path.name}")
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stdout","stderr","logits","prompt","forced","exit-file","control-stderr"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--independently-verified-model-sha256",required=True)
    p.add_argument("--independently-verified-control-stderr-sha256",required=True)
    a=p.parse_args()
    try:
        if bounded(a.exit_file,2)!=b"0\n":
            raise ValueError("observer process did not record a successful actual wait")
        for path,sha,n in ((a.prompt,replay.PROMPT,406),(a.forced,replay.FORCED,224)):
            if digest(bounded(path,n))!=sha:
                raise ValueError("q56 fixture differs from archived original")
        control=bounded(a.control_stderr,1<<20)
        if digest(control)!=a.independently_verified_control_stderr_sha256:
            raise ValueError("archived control stderr pin mismatch")
        control_capture=[line for line in control.decode("ascii").splitlines() if line.startswith("HACHI_")]
        result=check_stdout(bounded(a.stdout,1<<16).decode("ascii"),bounded(a.stderr,1<<20).decode("ascii"),
                            a.independently_verified_model_sha256,control_capture)
        got=replay.raw_rows(a.logits)
        if got!=CONTROL:
            raise ValueError("original logits differ from the fixed independently verified archived control")
        result.update(logits_sha256=got,matched_archived_original_bytes=True, same_image_control=False)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,ArithmeticError,AttributeError,struct.error) as exc:
        p.exit(2,f"Hachi q56 receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
