"""Fixed offline analysis for the warm, balanced stock comparator."""
import argparse
from decimal import Decimal
from pathlib import Path
import re
from statistics import median

ROUTES=("stock","packed_full","packed_kept")
S,F,K=ROUTES
BLOCKS=((S,F,K),(F,S,K),(F,K,S),(K,F,S),(K,S,F),(S,K,F))
HEADER="BFLA_PACKED_WARM_HEADER warmups_per_route=2 balanced_blocks=6 cells_per_publication=524288"
END="BFLA_PACKED_WARM_DONE samples=18 complete_custody=pass"
PAT=re.compile(r"BFLA_PACKED_WARM_SAMPLE block=([0-5]) order=([0-2]) route=(stock|packed_full|packed_kept) ns=([1-9][0-9]{0,14})")
MARGIN=Decimal("0.85")
MIN_WINS=5


def report(log):
    lines=log.splitlines()
    if len(lines)!=20 or lines[0]!=HEADER or lines[-1]!=END:
        raise ValueError("wrong exact warm protocol or missing completed custody")
    paired=[]
    raw={k:[] for k in ROUTES}
    for i, block in enumerate(BLOCKS):
        pair={}
        for j, route in enumerate(block):
            m=PAT.fullmatch(lines[1+i*3+j])
            if not m or m.groups()[:3]!=(str(i),str(j),route):
                raise ValueError("wrong balanced route order")
            pair[route]=int(m[4])
            raw[route].append(int(m[4]))
        paired.append(pair)
    ratios=[Decimal(x[K])/Decimal(x[S]) for x in paired]
    wins=sum(x[K]<x[S] for x in paired)
    centers={route:dict(median_ns=median(v), min_ns=min(v),max_ns=max(v),
                      mad_ns=median([abs(x-median(v)) for x in v])) for route,v in raw.items()}
    return dict(timing_scope="warm fixed synthetic, not model performance; both paths publish identical extent",
        measurements_ns=raw, per_route=centers, paired_kept_to_stock_ratios=[str(x) for x in ratios],
        paired_kept_to_stock_median=str(median(ratios)), kept_faster_blocks=wins,
        predeclared_rule="median paired kept/stock <= 0.85 and kept faster in >=5 of 6 blocks",
        disposition="go for private integration work only" if median(ratios)<=MARGIN and wins>=MIN_WINS
                    else "no-go on this architecture fixture")


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    a=p.parse_args()
    with a.log.open("r",encoding="ascii") as f:
        log=f.read(4097)
    if len(log)>4096:
        raise ValueError("unbounded warm witness")
    print(json.dumps(report(log),indent=2,sort_keys=True))
