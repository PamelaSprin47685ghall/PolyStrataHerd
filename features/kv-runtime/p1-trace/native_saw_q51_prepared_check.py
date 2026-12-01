"""Offline q51 projection receipt: 16 real queries, two packed KV groups."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

import native_saw_q51_packed_oracle as packed
from native_saw_q51_lineage_check import DEVICE_ABS, DEVICE_REL

MAGIC = b"SAWQ51P1"
HEADER = struct.Struct("<8s12Q")
N = 108072
LOGIT_ROW = 248320*4
ROUTES = {"candidate": 1, "native-forced-reject": 2}
FLOATS = struct.Struct("<4096f")


def _sigmoid(x):
    if x >= 0:
        return 1. / (1. + math.exp(-x))
    exp = math.exp(x)
    return exp / (1. + exp)


def check(raw, route):
    if len(raw) != N or route not in ROUTES:
        raise ValueError("wrong prepared q51 sidecar shape or expected mode")
    expected = (MAGIC,ROUTES[route],39,51,52,16,2,256,34,1,33,34,1)
    if HEADER.unpack_from(raw) != expected:
        raise ValueError("wrong exact projection identity, lease, route or invocation count")
    at = HEADER.size

    def take(n):
        nonlocal at
        plane = raw[at:at+n]
        at += n
        return plane

    q, gate = take(FLOATS.size), FLOATS.unpack(take(FLOATS.size))
    groups = [tuple(take(packed.ROWS*w) for w in packed.SLICES) for _ in range(2)]
    before, after = FLOATS.unpack(take(FLOATS.size)), FLOATS.unpack(take(FLOATS.size))
    if not all(math.isfinite(x) for plane in (gate,before,after) for x in plane):
        raise ValueError("nonfinite prepared gate or output")
    assert at == N
    report = []
    for i in range(16):
        # Reuse the independent detached same-packed oracle; the prepared
        # use is a q51-only read, no artificial prefix48 device result.
        ref = packed.evaluate(q[1024*i:1024*(i+1)],groups[i//8])[52]
        k = i*256
        merge_deltas, gate_deltas, bad_merge, bad_gate = [], [], [], []
        for ch in range(256):
            j = k+ch
            output = before[j]*_sigmoid(gate[j])
            dm, dg = abs(before[j]-ref[ch]), abs(after[j]-output)
            merge_deltas.append(dm)
            gate_deltas.append(dg)
            if dm > max(DEVICE_ABS,DEVICE_REL*abs(ref[ch])):
                bad_merge.append(ch)
            if dg > max(DEVICE_ABS,DEVICE_REL*abs(output)):
                bad_gate.append(ch)
        report.append({"query_head":i,"kv_head":i//8,"merge_max_abs":max(merge_deltas),
                       "gate_max_abs":max(gate_deltas),"merge_outside":bad_merge,
                       "gate_outside":bad_gate})
    return {"route":route,"heads":report,
            "matched":not any(r["merge_outside"] or r["gate_outside"] for r in report)}


def sealed(path, digest, size, *, maximum=False):
    if not re.fullmatch("[0-9a-f]{64}",digest):
        raise ValueError("invalid independent SHA")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    with os.fdopen(fd,"rb") as f:
        stamp=lambda s: (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink)
        s=os.fstat(fd)
        if (not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=os.getuid() or
            ((not 0<s.st_size<=size) if maximum else s.st_size!=size)):
            raise ValueError("wrong independently sealed artifact shape")
        raw=f.read(size+1)
        if (len(raw)!=s.st_size or stamp(s)!=stamp(os.fstat(fd)) or
            stamp(s)!=stamp(path.lstat()) or hashlib.sha256(raw).hexdigest()!=digest):
            raise ValueError("not the independently sealed byte snapshot")
    return raw


def control_checks(observer_log, logits, control, route):
    lines=observer_log.decode("ascii").splitlines()
    for prefix,exact in (
        ("SAW_Q51_PREPARED_PROJECTION_V1 ",
         f"SAW_Q51_PREPARED_PROJECTION_V1 route={route} pos=51 heads=16 accepted=52"),
        ("SAW_Q51_PREPARED_SIDECAR_V1 ","SAW_Q51_PREPARED_SIDECAR_V1 bytes=108072"),
    ):
        if [x for x in lines if x.startswith(prefix)] != [exact]:
            raise ValueError("wrong observer route or sidecar marker")
    cut=32*LOGIT_ROW
    if logits[:cut]!=control[:cut]:
        raise ValueError("unexpected change to first 32 logit rows")
    final_same=logits[cut:]==control[cut:]
    if route=="native-forced-reject" and not final_same:
        raise ValueError("force-reject changed original logits")
    return final_same


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route",required=True,choices=ROUTES)
    for name in ("sidecar","observer-log","observer-logits","control-logits"):
        p.add_argument("--"+name,required=True,type=Path)
        p.add_argument("--"+name+"-sha256",required=True)
    a=p.parse_args()
    try:
        report=check(sealed(a.sidecar,a.sidecar_sha256,N),a.route)
        report["final_same_as_cross_image_control"]=control_checks(
            sealed(a.observer_log,a.observer_log_sha256,1024*1024,maximum=True),
            sealed(a.observer_logits,a.observer_logits_sha256,33*LOGIT_ROW),
            sealed(a.control_logits,a.control_logits_sha256,33*LOGIT_ROW),a.route)
        print(json.dumps(report,sort_keys=True,separators=(",",":")))
        if not report["matched"]:
            p.exit(1,"q51 prepared numerical mismatch: preserve original receipt\n")
    except (OSError,ValueError) as e:
        p.exit(2,f"q51 prepared evidence refused: {e}\n")


if __name__=="__main__":
    main()
