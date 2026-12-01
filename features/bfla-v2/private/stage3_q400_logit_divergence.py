"""Diagnostic comparison of the exact frozen BFLA q400 33-row artifacts."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import sys

from stage3_q400_replacement_verify import BASELINE_SHA, LOGITS_BYTES, ROWS, EXTENT, CELLS

ACTUAL_SHA = "805db5681093b93e5b5e2cacfd8568f1d742dff9fddbb9108dbe3162feb88035"


def softmax_parts(x):
    peak = max(x)
    ex = [math.exp(v-peak) for v in x]
    normalizer = math.fsum(ex)
    return peak, ex, normalizer, math.log(normalizer)


def divergences(a,b):
    x,y=array.array("f"),array.array("f")
    x.frombytes(a)
    y.frombytes(b)
    if sys.byteorder!="little":
        x.byteswap()
        y.byteswap()
    if len(x)!=CELLS or len(y)!=CELLS or not all(map(math.isfinite,x)) or not all(map(math.isfinite,y)):
        raise ValueError("incomplete or nonfinite rows")
    ma, p, sa, la=softmax_parts(x)
    mb, q, sb, lb=softmax_parts(y)
    # Compute log p - log q from individually centered log-softmax terms.
    delta=[((v-ma)-la)-((w-mb)-lb) for v,w in zip(x,y)]
    ia,ib=x.index(ma),y.index(mb)  # ties deterministically choose first token ID
    return dict(kl_baseline_to_replacement_nats=math.fsum(v*d for v,d in zip(p,delta))/sa,
                kl_replacement_to_baseline_nats=math.fsum(-v*d for v,d in zip(q,delta))/sb,
                baseline_top1=ia,replacement_top1=ib,top1_agree=ia==ib)


def frozen(p,pin):
    with p.open("rb") as f:
        b=f.read(LOGITS_BYTES+1)
    if len(b)!=LOGITS_BYTES or hashlib.sha256(b).hexdigest()!=pin:
        raise ValueError("wrong fixed q400 logits file")
    return b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("replacement",type=Path)
    a=p.parse_args()
    before,after=frozen(a.baseline,BASELINE_SHA),frozen(a.replacement,ACTUAL_SHA)
    rows=[dict(row=i,**divergences(before[i*EXTENT:(i+1)*EXTENT],after[i*EXTENT:(i+1)*EXTENT])) for i in range(ROWS)]
    summary={}
    for k in ("kl_baseline_to_replacement_nats","kl_replacement_to_baseline_nats"):
        peak=max(rows,key=lambda row:row[k])
        summary[k]=dict(mean=math.fsum(row[k] for row in rows)/ROWS, maximum=peak[k], maximum_row=peak["row"])
    out=dict(scope="single qualified q400 detached replacement versus frozen legacy raw baseline; no quality threshold",
             baseline_sha256=BASELINE_SHA,replacement_sha256=ACTUAL_SHA,top1_matches=sum(r["top1_agree"] for r in rows),
             top1_rows=ROWS,summary=summary,rows=rows)
    print(json.dumps(out,sort_keys=True,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
