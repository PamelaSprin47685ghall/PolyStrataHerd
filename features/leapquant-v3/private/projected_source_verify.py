#!/usr/bin/env python3
"""Offline validator; reads data, never runs or opens the model."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys

import replay_receipt as io
from split_input_contract import TENSORS, digest_field, exact, fields, label, parse, positive

EXE = "f4777673ca09da5d49ae3fd8f3adca593878be284b5887a198479d5e9c38792a"
PREFIX = "33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a"
LINK = "b01b8d9d29755b1726c1b891a15ddea942f616fff35c96234a229ab8b862be8f"
ROLE = "frozen-source-post-projection-pre-conv"
PROFILE = {"context":128,"kv":"Q8_0","kv_grow":True,"draft":False,"graphs":False,
           "batch":0,"window":1,"experts":9500,"expert_fnv":"ae5cad4c13c114c5"}
CAPTURE = {"kind":"leap-projected-capture-v1","fenced":True,"layer":0,
           "run":1,"generation":1,"capture_serial":1,"accepted":[0,57],
           "native_gdn_calls":30,"f32_values":737024,"prefix_sha256":PREFIX}
DONE = "LEAP_PROJECTED_CAPTURE_DONE layer=0 pos=57 native_calls=30 f32_values=737024"
ARTIFACTS = (*[k+".f32" for k in TENSORS], "receipt.json")


def verify(policy_path, policy_pin, process_path, process_pin, exe, prefix, link, log, output):
    # Trust is the two out-of-band pins, not anything the candidate prints.
    with ExitStack() as stack:
        used = set()
        def read(path, cap, required=None, executable=False):
            f = stack.enter_context(io.stable_open(path, cap, exact=required))
            s = os.fstat(f.fileno())
            key = s.st_dev, s.st_ino
            if s.st_nlink != 1 or key in used:
                raise ValueError(f"aliased file: {path}")
            used.add(key)
            if executable and not s.st_mode & stat.S_IXUSR:
                raise ValueError("image is not executable")
            data = f.read(cap+1)
            if len(data)!=s.st_size:
                raise ValueError(f"short or changed file: {path}")
            return data

        def pinned(path, pin):
            data = read(path, 1<<14)
            if not digest_field(pin) or io.sha(data)!=pin:
                raise ValueError(f"out-of-band SHA-256 mismatch: {path}")
            return parse(data)

        plan = pinned(policy_path, policy_pin)
        fields(plan, {"schema","role","job","model_sha256","exe_sha256",
                      "prefix_sha256","link_sha256","profile"}, "source policy")
        if (plan["schema"]!="leap-projected-source-policy-v1" or plan["role"]!=ROLE or
            not label(plan["job"]) or not digest_field(plan["model_sha256"]) or
            not exact(plan["profile"],PROFILE) or
            (plan["exe_sha256"],plan["prefix_sha256"],plan["link_sha256"])!=(EXE,PREFIX,LINK)):
            raise ValueError("unsupported frozen-source policy")

        p = pinned(process_path, process_pin)
        fields(p, {"schema","job","role","wait","fresh_output","model_sha256","exe_sha256",
                   "prefix_sha256","link_sha256","profile","log_sha256","artifacts"}, "supervisor")
        fields(p["artifacts"], ARTIFACTS, "supervisor artifacts")
        if (p["schema"]!="leap-projected-source-supervisor-v1" or
            not exact(p["wait"],{"kind":"exited","code":0}) or p["fresh_output"] is not True or
            any(not exact(p[k],plan[k]) for k in
                ("job","role","model_sha256","exe_sha256","prefix_sha256","link_sha256","profile")) or
            not all(digest_field(x) for x in (*p["artifacts"].values(),p["log_sha256"]))):
            raise ValueError("wrong independent process identity or exit")

        if (io.sha(read(exe,128<<20,executable=True))!=EXE or io.sha(read(link,1<<20))!=LINK):
            raise ValueError("staged image/link mismatch")
        raw = read(prefix, 4096)
        if io.sha(raw)!=PREFIX or not re.fullmatch(rb"[0-9]+(?:,[0-9]+){56}\n?",raw):
            raise ValueError("not the exact exposed first57 token CSV")
        le32 = io.sha(b"".join(struct.pack("<I",int(x)) for x in raw.strip().split(b",")))
        logs=read(log,16<<20)
        if io.sha(logs)!=p["log_sha256"] or not logs.endswith(b"\n"):
            raise ValueError("changed or truncated process log")
        lines=logs.decode("utf-8").splitlines()
        done=[line for line in lines if "LEAP_PROJECTED_CAPTURE_DONE" in line]
        cache=[line for line in lines if "strata-poly: cache set" in line]
        if (done!=[DONE] or cache!=["strata-poly: cache set 9500 experts fnv "+PROFILE["expert_fnv"]]
            or lines.index(cache[0])>=lines.index(DONE) or
            any("Leap projected input:" in line for line in lines)):
            raise ValueError("wrong native completion or expert cache receipt")
        # Anchor all outputs to an opened directory. Reject symlinks/hardlinks and
        # verify directory/entry identities again after checks, before returning.
        fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        stack.callback(os.close,fd)
        directory=io.exact_sign(os.fstat(fd))
        if set(os.listdir(fd))!=set(ARTIFACTS):
            raise ValueError("wrong output directory members")
        root=Path(f"/proc/self/fd/{fd}")
        def artifact(name, cap, size=None):
            data=read(root/name,cap,required=size)
            if io.sha(data)!=p["artifacts"][name]:
                raise ValueError(f"output does not belong to the supervised run: {name}")
            return data
        rec=parse(artifact("receipt.json",8192))
        expected=CAPTURE | {"prefix_ids_le32_sha256":le32}
        fields(rec, expected.keys() | {"device","engine","stream"}, "native projection receipt")
        if (any(not exact(rec[k],v) for k,v in expected.items()) or
            type(rec["device"]) is not int or not 0<=rec["device"]<2**32 or
            not all(positive(rec[k]) for k in ("engine","stream"))):
            raise ValueError("wrong aggregate native projection receipt")
        tensors={}
        for k,(shape,layout) in TENSORS.items():
            size=math.prod(shape)*4
            b=artifact(k+".f32",size,size)
            if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f",b)):
                raise ValueError(f"nonfinite native f32: {k}")
            tensors[k]={"shape":shape,"layout":layout,"dtype":"f32-le","sha256":io.sha(b)}
        if (io.exact_sign(os.fstat(fd))!=directory or io.exact_sign(output.lstat())!=directory or
            set(os.listdir(fd))!=set(ARTIFACTS)):
            raise ValueError("projection directory changed while validating")
        return {"schema":"leap-projected-frozen-source-v1","policy_sha256":policy_pin,
                "supervisor_sha256":process_pin,"model_sha256":plan["model_sha256"],
                "exe_sha256":EXE,"inputs_sha256":PREFIX,"prefix_ids_le32_sha256":le32,
                "profile":PROFILE,"role":ROLE,"job":plan["job"],"layer":0,"tensors":tensors,
                "candidate_receipt":rec,"unattested":["per-callback identity","HIP fence event identity",
                      "native tensor semantic axes beyond pinned source and binary layout"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("policy","process","exe","prefix","link","log","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--policy-sha256",required=True)
    p.add_argument("--process-sha256",required=True)
    a=p.parse_args()
    try:
        spec=verify(a.policy,a.policy_sha256,a.process,a.process_sha256,a.exe,a.prefix,a.link,a.log,a.output)
        print(json.dumps(spec,indent=2,allow_nan=False))
    except (ValueError,OSError,OverflowError) as e:
        print(f"projected source rejected: {e}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
