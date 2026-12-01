#!/usr/bin/env python3
"""Offline, same-lineage native logit comparison; never launches an engine."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

import replay_receipt as candidate


def const_fields(actual, expected, extra=()):
    if type(actual) is not dict or actual.keys() != expected.keys() | set(extra):
        raise ValueError("unexpected native receipt schema")
    for key,value in expected.items():
        if type(actual[key]) is not type(value) or actual[key] != value:
            raise ValueError(f"native receipt mismatch: {key}")
    for key in extra:
        if type(actual[key]) is not int or actual[key] < 0:
            raise ValueError(f"invalid native receipt field: {key}")


def check_native(stdout, stderr, m, p_le32, f_le32):
    if not stdout.endswith("\n") or "\x00" in stdout:
        raise ValueError("incomplete or malformed native stdout")
    out,err = stdout.splitlines(),stderr.splitlines()
    if any(line.startswith(("LEAP_PAIR","P1_OWNER","P1_SAW","P1_NATIVE_FINE","P1_TENSOR"))
           for line in out+err):
        raise ValueError("owner or observer receipt in unhooked native arm")
    if any(l.startswith(("P1_LONG","kv-p1 native long:")) for l in err):
        raise ValueError("misplaced native receipt or runtime error")
    cache=[line for line in err if line.startswith("strata-poly: cache set")]
    if len(cache)!=1 or candidate.CACHE.fullmatch(cache[0]) is None or (
        candidate.CACHE.fullmatch(cache[0]).groups()!=(str(m["experts"]),m["expert_fnv"])
    ):
        raise ValueError("wrong or missing native expert placement")
    records=[]
    for l in out:
        if l.startswith("P1_LONG"):
            key,sep,data=l.partition(" ")
            if not sep:
                raise ValueError("malformed native marker")
            records.append((key,json.loads(data,object_pairs_hook=candidate.reject_duplicate_keys)))
    index=0
    def take(tag, expected, extra=()):
        nonlocal index
        if index>=len(records) or records[index][0]!="P1_LONG_"+tag:
            raise ValueError(f"missing or out-of-order native {tag}")
        actual=records[index][1]
        const_fields(actual,expected,extra)
        index+=1
    p=m["prompt_count"]; v=m["vocab"]
    take("INPUT",{"context":128,"prompt_count":p,"forced_count":32,"prompt_sha256":m["prompt_sha256"],
                  "forced_sha256":m["forced_sha256"],"prompt_ids_le32_sha256":p_le32,
                  "forced_ids_le32_sha256":f_le32})
    take("READY",{"context":128,"max_rows":128,"batch":0,"kv_grow":True,"kv_resident":0,
                  "vocab":v,"experts":m["experts"]},("vram_free_mib",))
    take("EVAL",{"pos":0,"rows":p-1,"logits":False})
    take("EVAL",{"pos":p-1,"rows":1,"logits":True})
    take("PHASE",{"phase":"prefill","pos":p},("vram_free_mib",))
    for pos in range(p,p+32):
        take("EVAL",{"pos":pos,"rows":1,"logits":True})
    take("PHASE",{"phase":"decode","pos":p+32},("vram_free_mib",))
    take("DONE",{"pos":p+32,"samples":33,"vocab":v,"bytes":33*v*4})
    if index!=len(records):
        raise ValueError("unexpected extra native receipts")


def read_lineage(path,pin):
    raw=candidate.whole(path,1<<20)
    if candidate.sha(raw)!=pin:
        raise ValueError("independent lineage SHA-256 mismatch")
    x=json.loads(raw,object_pairs_hook=candidate.reject_duplicate_keys)
    fields={"old_candidate_sha256","rebuilt_candidate_sha256","unhooked_control_sha256",
            "same_ordered_native_engine_objects","same_ordered_runtime_libraries",
            "candidate_only_driver_objects_and_dobby","control_only_driver_object"}
    if type(x) is not dict or x.keys()!=fields:
        raise ValueError("wrong lineage schema")
    exact_counts={"same_ordered_native_engine_objects":19,
                  "same_ordered_runtime_libraries":8,
                  "candidate_only_driver_objects_and_dobby":3,"control_only_driver_object":1}
    for key in fields:
        if key.endswith("sha256"):
            if type(x[key]) is not str or not re.fullmatch(candidate.HEX,x[key]):
                raise ValueError("malformed lineage pin: "+key)
        else:
            items=x[key]
            if type(items) is not list or len(items)!=exact_counts[key]:
                raise ValueError("missing role-linked object list: "+key)
            for item in items:
                if (type(item) is not dict or item.keys()!={"path","sha256"} or
                    type(item["path"]) is not str or not Path(item["path"]).is_absolute() or
                    type(item["sha256"]) is not str or not re.fullmatch(candidate.HEX,item["sha256"])):
                    raise ValueError("malformed role-linked object receipt: "+key)
    grouped=[set(y["path"] for y in x[k]) for k in exact_counts]
    # HIP runtime is passed twice in the matched link (same path, same hash).
    if tuple(map(len,grouped))!=(19,7,3,1) or any(
        a & b for i,a in enumerate(grouped) for b in grouped[i+1:]
    ):
        raise ValueError("object paths alias between expected linkage roles")
    libs={}
    for item in x["same_ordered_runtime_libraries"]:
        prior=libs.setdefault(item["path"],item["sha256"])
        if prior!=item["sha256"]:
            raise ValueError("duplicate runtime link argument changed identity")
    return x


def compare_rows(stateful, native, vocab, staged_candidate_sha):
    row_bytes=vocab*4
    hc=hashlib.sha256(); hn=hashlib.sha256(); different=[]
    with candidate.stable_open(stateful,33*row_bytes,exact=33*row_bytes) as c, \
         candidate.stable_open(native,33*row_bytes,exact=33*row_bytes) as n:
        cs,ns=os.fstat(c.fileno()),os.fstat(n.fileno())
        if (cs.st_dev,cs.st_ino)==(ns.st_dev,ns.st_ino):
            raise ValueError("control and candidate reused one logit file")
        for row in range(33):
            cb,nb=c.read(row_bytes),n.read(row_bytes)
            if len(cb)!=row_bytes or len(nb)!=row_bytes:
                raise ValueError("short compared logit row")
            hc.update(cb); hn.update(nb)
            if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f",nb)):
                raise ValueError(f"nonfinite native logits at row {row}")
            if cb!=nb: different.append(row)
        if c.read(1) or n.read(1):
            raise ValueError("extra bytes past compared logits")
    if hc.hexdigest()!=staged_candidate_sha:
        raise ValueError("candidate logits changed after receipt verification")
    return hn.hexdigest(),different


def checked_pair(a):
    m=candidate.load_plan(a.plan,a.plan_sha256)
    lineage=read_lineage(a.lineage,a.lineage_sha256)
    if m["exe_sha256"]!=lineage["rebuilt_candidate_sha256"] or (
        candidate.sha_exe(a.native_exe)!=lineage["unhooked_control_sha256"]
    ):
        raise ValueError("the observed pair does not match the declared common lineage")
    if m["experts"]!=9500 or m["prompt_count"]!=58 or m["expert_fnv"]!="ae5cad4c13c114c5":
        raise ValueError("only the exposed Leap 58+32, 9500-expert engineering profile is admitted")
    previous=candidate.verify(a)
    if candidate.whole(a.native_exit_file,64)!=b"0\n":
        raise ValueError("native control did not return a clean exit")
    ple=candidate.ids_digest(a.prompt,m["prompt_sha256"],58,m["vocab"])
    fle=candidate.ids_digest(a.forced,m["forced_sha256"],32,m["vocab"])
    check_native(candidate.whole(a.native_stdout,1<<20).decode(),
                 candidate.whole(a.native_stderr,8<<20).decode(),m,ple,fle)
    native_sha,different=compare_rows(a.logits,a.native_logits,m["vocab"],previous["logits_sha256"])
    return {"status":"exact-native-logits-match" if not different else "native-logits-differ",
            "formal_pass":False,"compared_rows":33,"different_rows":different,
            "native_logits_sha256":native_sha,"candidate_logits_sha256":previous["logits_sha256"],
            "candidate_captured_state_sha256":previous["state_sha256"],"expert_fnv":m["expert_fnv"],
            "plan_sha256":a.plan_sha256,"lineage_sha256":a.lineage_sha256,
            "limits": ["trusted runner supplies actual executable, model and common runtime provenance",
                       "compares engineering logits; does not verify native restore or quality"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","exe","prompt","forced","exit-file","stdout","stderr","logits","state",
                 "lineage","native-exe","native-exit-file","native-stdout","native-stderr","native-logits"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("plan-sha256","lineage-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--expected-state-sha256")
    p.add_argument("--expected-logits-sha256")
    a=p.parse_args()
    try:
        result=checked_pair(a)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    except (OSError,ValueError,RuntimeError) as e:
        p.exit(2,f"Leap control comparison: {e}\n")
    return 0 if result["status"]=="exact-native-logits-match" else 1

if __name__=="__main__":
    raise SystemExit(main())
