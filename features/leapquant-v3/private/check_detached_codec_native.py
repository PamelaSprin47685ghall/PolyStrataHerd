#!/usr/bin/env python3
"""Offline receipt comparison for the private fixed p19 codec continuation."""
import argparse
import json
import math
from pathlib import Path
import re
import struct

import fixed_input_host_driver as h
import replay_receipt as io
from stage_detached_codec_native import CONTROL_PIN

P, M = h.PAST_BYTES, h.MATRIX_BYTES
PAIR, READ = P+M, 38*h.READOUT_WIDTH*4
SIZE = 2*PAIR+READ
PAST_PIN = "975822f125751fae84847dd595008aba69fc889695fb399511525089d4612ab5"
ORIGINAL_MATRIX_PIN = "c4deb96e7ab3ac23bfd3f911bf5a09124a3ae21e8b0dadd26a2f83f7cba3208a"
MARKER = ("LEAP_STOCK_GDN_CODEC_DONE pci=0000:07:00.0 range=19:57 "
          "observable=post-rms-silu-gate-pre-wo poison=verified imported_past=original "
          "imported_matrix=decoded state=disjoint events=3 values=1253376 decoded_sha256=")


def log(stdout, stderr, exit_bytes, decoded_pin):
    if (not re.fullmatch(io.HEX, decoded_pin) or decoded_pin in ("0"*64, ORIGINAL_MATRIX_PIN)
        or stdout != (MARKER + decoded_pin + "\n").encode() or stderr or exit_bytes!=b"0\n"):
        raise ValueError("wrong exact output marker, decoded identity, stderr, or exit")


def metrics(a,b):
    d=h.diff(a,b)
    d["rms"]=0.0 if d["exact"] else math.sqrt(math.fsum(
        (x-y)**2 for (x,),(y,) in zip(struct.iter_unpack("<f",a),struct.iter_unpack("<f",b))
    )/(len(a)//4))
    return d


def compare(control, actual, decoded):
    h.validate_bytes(control,SIZE,"exact control")
    h.validate_bytes(actual,SIZE,"codec continuation")
    h.validate_bytes(decoded,M,"decoded matrix")
    if actual[:P]!=control[:P] or actual[P:PAIR]!=decoded:
        raise ValueError("B.past or decoded B.s p19 readback is incorrect")
    if actual[PAIR:PAIR+P]!=control[PAIR:PAIR+P]:
        raise ValueError("unchanged p19 convolution history cannot yield different p57 B.past")
    raw=metrics(control[2*PAIR:],actual[2*PAIR:])
    i=raw["first_f32"]
    raw.update(first_row=None if i is None else 19+i//h.READOUT_WIDTH,
               first_channel=None if i is None else i%h.READOUT_WIDTH)
    return {"p19_past_exact":True,"p19_decoded_matrix_exact":True,"p57_past_exact":True,
            "p57_matrix":metrics(control[PAIR+P:2*PAIR],actual[PAIR+P:2*PAIR]),
            "continuation_post_rms_silu_pre_wo":raw}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("stdout","stderr","exit-file","control","actual","decoded"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--actual-pin",required=True)
    p.add_argument("--decoded-pin",required=True)
    a=p.parse_args()
    try:
        log(io.whole(a.stdout,1024),io.whole(a.stderr,4096),io.whole(a.exit_file,16),a.decoded_pin)
        control,actual,decoded = io.whole(a.control,SIZE),io.whole(a.actual,SIZE),io.whole(a.decoded,M)
        if (io.sha(control)!=CONTROL_PIN or io.sha(actual)!=a.actual_pin or
            io.sha(decoded)!=a.decoded_pin or io.sha(control[:P])!=PAST_PIN or
            io.sha(control[P:PAIR])!=ORIGINAL_MATRIX_PIN):
            raise ValueError("wrong independent control, result or decoded artifact digest")
        print(json.dumps({"schema":"leap-detached-p19-codec-native-v1",
            "decoded_matrix_sha256":a.decoded_pin, "actual_sha256":a.actual_pin,
            "control_sha256":CONTROL_PIN, "window":[19,57],
            "observed":compare(control,actual,decoded), "formal_pass":False},
            sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError,ArithmeticError,struct.error) as exc:
        p.exit(2,f"Leap detached codec receipt: {exc}\n")


if __name__=="__main__":
    raise SystemExit(main())
