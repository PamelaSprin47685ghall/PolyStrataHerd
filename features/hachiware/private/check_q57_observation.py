"""Offline checker for the one private real-q57 singleton arm."""
import argparse
import json
from pathlib import Path
import re
import struct

import check_q56_bank as prior

PREFIX = ("HACHI_Q57_PRE_GATE pos=57 layer=39 q_head=9 kv_head=1 width=256 "
          "prior=0:57 prior_revision=1 pending=57:58 lease=2 accepted=58 event=retired "
          "retained=49:58 rank_k=1 rank_v=1 scope=ordinary-q8-singleton-private ")
PATTERN = re.compile(
    re.escape(PREFIX) + "model_sha256_external=" + prior.first.IDENTITY
    + " rotary_policy_sha256=" + prior.first.IDENTITY
    + " vector_sha256=" + prior.first.IDENTITY + r" vector_f32le_hex=([0-9a-f]{2048})"
    + " exact_retained_sha256=" + prior.first.IDENTITY + r" exact_retained_f64le_hex=([0-9a-f]{4096})"
    + " factorized_retained_sha256=" + prior.first.IDENTITY + r" factorized_retained_f64le_hex=([0-9a-f]{4096})")
ARCHIVED_PRIOR_PLANES = {
    "native_full": "079c80ec83f58ca6a682a1b767f9fa2c6ff7bdc5e9c57463c31112f20261581a",
    "exact_retained": "3208aa1894300c89d00432e7cb29b3ee0aaf3fd1db8f516d491c9633071ff9fa",
    "factorized_retained": "66878dd96998084fade907d885b5e76234a15bbc204671db808ba1f314600aad",
}


def check_stdout(stdout, stderr, model, control_capture):
    lines = stdout.splitlines()
    markers = [i for i,line in enumerate(lines) if line.startswith("HACHI_")]
    if len(markers)!=4 or not (m:=PATTERN.fullmatch(lines.pop(markers[2]))):
        raise ValueError("wrong q57 scope, pending self, retired ticket, or output record")
    first = prior.check_stdout("\n".join(lines),stderr,model,control_capture)
    if first["output_sha256"]!=ARCHIVED_PRIOR_PLANES:
        raise ValueError("q56 bank prerequisite vectors differ from the verified archive")
    seen_model,rope,native_sha,native_hex,exact_sha,exact_hex,factor_sha,factor_hex = m.groups()
    if seen_model!=model or rope!=first["rotary_policy_sha256"]:
        raise ValueError("q57 model or rotary differs from its already qualified original lease")
    native=prior.plane(native_hex,native_sha,"f")
    exact=prior.plane(exact_hex,exact_sha,"d")
    factor=prior.plane(factor_hex,factor_sha,"d")
    metrics=prior.norms(native,exact)+prior.norms(exact,factor)
    return {"schema":"hachi-q57-ordinary-singleton-shadow-v1","q56_prior_planes_match_archive":True,
            "pending_self":[57,58],"retained":[49,58],"query":57,"layer":39,"width":256,
            "query_head":9,"kv_head":1,"ranks":[1,1],"formal_pass":False,
            "same_packed_parity":None,"full_vs_retained_mixes_pruning_and_packing":True,
            "independently_recomputed":dict(zip(prior.METRICS,map(str,metrics),strict=True)),
            "output_sha256":{"native_full":native_sha,"exact_retained":exact_sha,"factorized_retained":factor_sha}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stdout","stderr","logits","prompt","forced","exit-file","control-stderr"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--independently-verified-model-sha256",required=True)
    p.add_argument("--independently-verified-control-stderr-sha256",required=True)
    a=p.parse_args()
    try:
        if prior.bounded(a.exit_file,2)!=b"0\n":
            raise ValueError("observer process did not record a successful actual wait")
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
            raise ValueError("original logits differ from the exact archived cross-image control")
        result.update(logits_sha256=got,matched_archived_original_bytes=True,same_image_control=False)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,ArithmeticError,AttributeError,struct.error) as exc:
        p.exit(2,f"Hachi q57 receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
