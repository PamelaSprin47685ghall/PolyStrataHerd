"""Offline receipt check for one exact cap512 stock-authoritative 129-row probe."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from native_saw_q51_prepared_check import sealed

FIXTURE="cbc954dabd114289bf26ac58b0bfcc336319662032967de1bbd9888590a177d6"
VOCAB=248320
READY=(f"SAW_STAGED512_READY role=observer fixture={FIXTURE} context=512 max_rows=128 "
       "prompt_batch=128 batch=0 vocab=248320 window=1 kv_grow=1 kv_resident=0 "
       "graphs=0 draft=0 experts=9500 native_q8=1")
DONE=(f"SAW_STAGED512_DONE role=observer fixture={FIXTURE} pos=129 samples=1 bytes=993280 "
      "context=512 experts=9500 pristine=0")
SPANS=("SAW_STAGED512_SPAN role=observer first=0 accepted=128 logits=0",
       "SAW_STAGED512_SPAN role=observer first=128 accepted=129 logits=1")


def check(text, logits):
    lines=text.decode("ascii").splitlines()
    def records(marker):
        return [line for line in lines if line.startswith(marker+" ")]
    if (records("SAW_STAGED512_READY")!=[READY] or records("SAW_STAGED512_DONE")!=[DONE]
            or tuple(records("SAW_STAGED512_SPAN"))!=SPANS):
        raise ValueError("wrong fixed cap/append/fixture/accepted stock schedule")
    if len(records("SAW_STAGED512_INPUT"))!=1:
        raise ValueError("missing exact supervisor-bound identity")
    layer_lines=records("SAW_STAGED512_LAYER")
    if len(layer_lines)!=10:
        raise ValueError("requires ten exact prepared layer receipts")
    typed=[line for line in lines if line.startswith("SAW_STAGED512_")]
    if typed!=[*records("SAW_STAGED512_INPUT"),READY,*SPANS,*layer_lines,DONE]:
        raise ValueError("layer verdict before completed advancement or duplicate publication")
    fingerprints=[]
    for line,layer in zip(layer_lines,range(3,40,4)):
        expected=(f"SAW_STAGED512_LAYER layer={layer} first=128 end=129 "
                  "q=16 kv=2 batches=6 projected=stock detached_f32le_fnv64=")
        if not line.startswith(expected):
            raise ValueError("wrong order/extent/route of staged singleton layer")
        arg=line[len(expected):]
        if not arg.isdigit() or len(arg)>20 or not 0<=int(arg)<=2**64-1:
            raise ValueError("invalid detached layer fingerprint")
        fingerprints.append(int(arg))
    if len(logits)!=VOCAB*4 or not all(math.isfinite(x[0]) for x in struct.iter_unpack("<f",logits)):
        raise ValueError("requires exactly one complete finite stock logit row")
    return {"scope":"private-stock-authoritative-129-row-observer-not-parity-or-performance",
            "complete_stock_logits_sha256":hashlib.sha256(logits).hexdigest(),
            "accepted":129,"resident_capacity":512,"max_append":128,
            "returned_stock_logits_rows":1,"layers":list(range(3,40,4)),
            "physical_batch_counts":[6]*10,"pre_gate_fingerprints":fingerprints}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("observer-log","observer-logits"):
        p.add_argument("--"+name,required=True,type=Path)
        p.add_argument("--"+name+"-sha256",required=True)
    a=p.parse_args()
    try:
        out=check(sealed(a.observer_log,a.observer_log_sha256,1024*1024,maximum=True),
                  sealed(a.observer_logits,a.observer_logits_sha256,VOCAB*4))
        print(json.dumps(out,sort_keys=True,separators=(",",":")))
    except (OSError,ValueError) as e:
        p.exit(2,f"staged512 proof refused: {e}\n")


if __name__=="__main__":
    main()
