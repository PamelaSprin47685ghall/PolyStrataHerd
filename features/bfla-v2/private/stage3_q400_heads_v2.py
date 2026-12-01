"""Validate a future private q400 V2 sidecar against its already verified V1 log."""
import argparse
from decimal import Decimal, localcontext
import json
from pathlib import Path
import re

from stage3_q400_support_audit import transcript_layout
from stage3_q400_validate import SCOPE, records


SCHEMA = "bfla-q400-omission-heads-v2"
COMPARISON = "same-packed-causal-q8-pregate-f32-kept-vs-full"
PATH = "original-dense-shadow-only"
# A consistency budget for the two binary64 reductions (4096 vs 16x256).
# Not a numerical quality gate or tolerance on q400 output.
REL = Decimal(4096) * Decimal(2) ** -52
FLOAT = re.compile(r"(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d{1,4})?", re.ASCII)


def number(token):
    if len(token) > 32 or not FLOAT.fullmatch(token):
        raise ValueError("not a bounded nonnegative decimal metric")
    x = Decimal(token)
    if x.is_signed() or (x and not -5000 <= x.adjusted() <= 40):
        raise ValueError("metric magnitude outside supported witness")
    return x


def object_unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate sidecar key")
    return result


def integer(x):
    # JSON integers preserve their type separately from real tokens.
    if len(x) > 41 or x.startswith("-"):
        raise ValueError("sidecar integer outside supported witness")
    return int(x)


def metric(value):
    if type(value) is int and value >= 0:
        return Decimal(value)
    if type(value) is not Decimal:
        raise ValueError("expected numeric metric")
    return value


def check(sidecar, observer, *, replacement=False):
    if len(sidecar)>16384 or not sidecar.isascii():
        raise ValueError("not a bounded ASCII receipt")
    d=json.loads(sidecar, parse_float=number, parse_int=integer, parse_constant=number,
                 object_pairs_hook=object_unique)
    expected={"schema", "comparison", "output_path", "kept", "omitted", "aggregate", "heads", *SCOPE}
    if type(d) is not dict or d.keys()!=expected or (d["schema"],d["comparison"],d["output_path"])!=(SCHEMA,COMPARISON,"private-detached-q400-wo" if replacement else PATH):
        raise ValueError("wrong sidecar shape or domain")
    if any(type(d[k]) is not int or str(d[k])!=v for k,v in SCOPE.items()):
        raise ValueError("wrong staged or causal scope")
    layout=transcript_layout(observer, observer=True)
    for name in ("kept", "omitted"):
        spans=d[name]
        if type(spans) is not list or any(type(b) is not list or any(type(i) is not int for i in b) for b in spans):
            raise ValueError("invalid span types")
        if tuple(map(tuple,spans))!=getattr(layout,name):
            raise ValueError("sidecar support does not match exact same-run omission")
    obs=records(observer,"BFLA_Q400_OBS",1)[0]
    mass_fields=obs["omitted_mass"].split(",")
    if len(mass_fields)!=17 or mass_fields[16]:
        raise ValueError("invalid V1 mass field count")
    masses=tuple(map(number,mass_fields[:16]))
    agg=d["aggregate"]
    if type(agg) is not dict or agg.keys()!={"max_abs","rms"}:
        raise ValueError("invalid aggregate shape")
    A,R=metric(agg["max_abs"]),metric(agg["rms"])
    if (A,R)!=(number(obs["kept_max_abs"]),number(obs["kept_rms"])):
        raise ValueError("aggregate differs from same-run kept-versus-full evidence")
    heads=d["heads"]
    if type(heads) is not list or len(heads)!=16:
        raise ValueError("expected exactly 16 query heads")
    with localcontext() as ctx:
        ctx.prec=70
        seen=[]
        for i,h in enumerate(heads):
            if (type(h) is not dict or h.keys()!={"h","mass","max_abs","rms","first_max_channel"}
                    or type(h["h"]) is not int or h["h"]!=i):
                raise ValueError("invalid, duplicate, or reordered head")
            m,a,r=map(metric,(h["mass"],h["max_abs"],h["rms"]))
            if m!=masses[i] or not 0<m<1:
                raise ValueError("head mass differs from same-run evidence")
            c=h["first_max_channel"]
            if (a==0)!=(c is None) or (c is not None and (type(c) is not int or not 0<=c<256)):
                raise ValueError("invalid first maximal channel")
            if not a*(1-REL)/16<=r<=a*(1+REL):
                raise ValueError("impossible head max/RMS")
            seen.append((a,r))
        if A!=max(a for a,_ in seen):
            raise ValueError("inconsistent global maximum")
        combined=sum(r*r for _,r in seen)/16
        if abs(R*R-combined)>REL*max(R*R,combined):
            raise ValueError("inconsistent global RMS")
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sidecar",type=Path)
    p.add_argument("verified_observer_log",type=Path)
    args=p.parse_args()
    try:
        with args.sidecar.open("rb") as f:
            payload=f.read(16385).decode("ascii")
        check(payload,args.verified_observer_log.read_text())
    except (OSError, ValueError, KeyError, RecursionError) as exc:
        p.exit(2,f"q400 V2 rejected: {exc}\n")
    print("BFLA_Q400_HEADS_V2_CONSISTENT_SHADOW_ONLY")


if __name__=="__main__":
    main()
