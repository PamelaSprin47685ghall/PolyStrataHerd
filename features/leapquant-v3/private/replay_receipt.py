#!/usr/bin/env python3
"""Offline verifier for an isolated native Leap paired-state receipt (no GPU)."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

HEX = r"[0-9a-f]{64}"
FNV = r"[0-9a-f]{16}"
INPUT = re.compile(
    rf"LEAP_PAIR_INPUT layer=(\d+) prompt=(\d+) forced=(\d+) experts=(\d+) "
    rf"prompt_ids_le32_sha256=({HEX}) forced_ids_le32_sha256=({HEX})"
)
DONE = re.compile(
    r"LEAP_PAIR_DONE pos=(\d+) captures=(\d+) samples=(\d+) logits_bytes=(\d+) "
    r"state_images=(\d+) past_floats=(\d+) matrix_floats=(\d+) state_bytes=(\d+)"
)
CACHE = re.compile(rf"strata-poly: cache set (\d+) experts fnv ({FNV})")
FIELDS = {"schema", "exe_sha256", "model_sha256", "layer", "experts", "expert_fnv",
          "prompt_count", "prompt_sha256", "forced_sha256", "dim", "key_heads",
          "value_heads", "vocab"}
SCHEMA = "herd-leap-gdn-exposed-replay-plan-v1"


def reject_duplicate_keys(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError(f"duplicate plan field: {k}")
        result[k] = v
    return result


def exact_sign(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode


@contextmanager
def stable_open(path, max_size, *, exact=None):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_size < 0 or
                before.st_size > max_size or (exact is not None and before.st_size != exact)):
            raise ValueError(f"{path}: unexpected regular-file size")
        yield f
        if (exact_sign(before) != exact_sign(os.fstat(f.fileno())) or
                exact_sign(before) != exact_sign(Path(path).lstat())):
            raise ValueError(f"{path}: changed during verification")


def whole(path, cap):
    with stable_open(path, cap) as f:
        data = f.read(cap+1)
        if len(data)>cap:
            raise ValueError(f"{path}: too much data")
        return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_plan(path, pin):
    raw = whole(path, 8192)
    if not re.fullmatch(HEX, pin) or sha(raw) != pin:
        raise ValueError("external plan SHA-256 mismatch")
    m = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    if type(m) is not dict or m.keys()!=FIELDS or m["schema"]!=SCHEMA:
        raise ValueError("wrong Leap receipt plan schema")
    for key in ("exe_sha256","model_sha256","prompt_sha256","forced_sha256","expert_fnv"):
        if type(m[key]) is not str or not re.fullmatch(FNV if key=="expert_fnv" else HEX,m[key]):
            raise ValueError(f"invalid pinned digest: {key}")
    for key in ("layer","experts","prompt_count","dim","key_heads","value_heads","vocab"):
        if type(m[key]) is not int:
            raise ValueError(f"invalid pinned integer: {key}")
    if not (0<=m["layer"]<40 and m["layer"]%4!=3 and 1<=m["experts"]<=10240 and
            2<=m["prompt_count"]<=96 and
            (m["dim"],m["key_heads"],m["value_heads"],m["vocab"])==(128,16,32,248320)):
        raise ValueError("unsupported Leap receipt plan geometry")
    return m


def sha_exe(path):
    with stable_open(path, 128 * 1024 * 1024) as f:
        if not os.fstat(f.fileno()).st_mode & stat.S_IXUSR:
            raise ValueError("pinned Leap candidate is not executable")
        return hashlib.file_digest(f,"sha256").hexdigest()


def ids_digest(path, raw_sha, n, vocab):
    data = whole(path, n*7)
    if sha(data)!=raw_sha or not re.fullmatch(rb"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*\n",data):
        raise ValueError("token artifact does not match pinned canonical bytes")
    vals = [int(x) for x in data[:-1].split(b",")]
    if len(vals)!=n or any(not 0<=v<vocab for v in vals):
        raise ValueError("token artifact count or ID outside vocabulary")
    return sha(struct.pack("<"+"I"*n,*vals))


def exact_log(stdout, stderr, m, prompt_id_sha, forced_id_sha, expected_done):
    if not stdout.endswith("\n") or "\x00" in stdout:
        raise ValueError("incomplete or malformed Leap stdout")
    native = stdout.splitlines()
    tag = [line for line in native if line.startswith("LEAP_PAIR")]
    if len(tag)!=2:
        raise ValueError("expected exactly two Leap receipt lines")
    initial, final = INPUT.fullmatch(tag[0]), DONE.fullmatch(tag[1])
    if initial is None or final is None:
        raise ValueError("unexpected or out-of-order Leap receipt lines")
    if initial.groups()!=tuple(map(str,(m["layer"],m["prompt_count"],32,m["experts"])))+(
            prompt_id_sha,forced_id_sha):
        raise ValueError("layer or input receipt does not match the declared replay")
    if final.groups()!=tuple(map(str,expected_done)):
        raise ValueError("wrong paired spans, row count, or output bytes in receipt")
    if any(line.startswith("LEAP_PAIR") or line.startswith("Leap GDN pair replay:")
           for line in stderr.splitlines()):
        raise ValueError("misplaced receipt or runtime error on stderr")
    sets = [line for line in stderr.splitlines() if line.startswith("strata-poly: cache set")]
    cache = CACHE.fullmatch(sets[0]) if len(sets)==1 else None
    if cache is None or cache.groups()!=(str(m["experts"]),m["expert_fnv"]):
        raise ValueError("missing, duplicate or mismatching native expert fingerprint")


def scan_blob(path, parts):
    size = sum(count*4 for _,count,_ in parts)
    result = {}
    overall = hashlib.sha256()
    with stable_open(path,size,exact=size) as f:
        for name,count,must_zero in parts:
            digest = hashlib.sha256()
            nonzero = 0
            for at in range(0,count,65536):
                n=min(65536,count-at)*4
                buf=f.read(n)
                if len(buf)!=n:
                    raise ValueError(f"{path}: short {name} span")
                digest.update(buf)
                overall.update(buf)
                if must_zero:
                    # Engine::reset enqueues a byte-zero memset on the same stream.
                    if buf.count(b"\x00")!=len(buf):
                        raise ValueError(f"{path}: cold {name} is not byte-zero")
                else:
                    for (value,) in struct.iter_unpack("<f",buf):
                        if not math.isfinite(value):
                            raise ValueError(f"{path}: nonfinite in {name}")
                        nonzero += value!=0.0
            result[name] = {"floats":count,"sha256":digest.hexdigest(),"nonzero":nonzero}
        if f.read(1):
            raise ValueError(f"{path}: unexpected trailing bytes")
    return overall.hexdigest(),result


def verify(a):
    m=load_plan(a.plan,a.plan_sha256)
    if sha_exe(a.exe)!=m["exe_sha256"]:
        raise ValueError("executable bytes do not match staged plan")
    p=ids_digest(a.prompt,m["prompt_sha256"],m["prompt_count"],m["vocab"])
    f=ids_digest(a.forced,m["forced_sha256"],32,m["vocab"])
    if whole(a.exit_file,64)!=b"0\n":
        raise ValueError("replay does not have a clean exit receipt")
    np=3*(2*m["key_heads"]+m["value_heads"])*m["dim"]
    ns=m["value_heads"]*m["dim"]**2
    expected=(m["prompt_count"]+32,34,33,33*m["vocab"]*4,2,np,ns,2*(np+ns)*4)
    exact_log(whole(a.stdout,1<<20).decode("utf-8"),whole(a.stderr,8<<20).decode("utf-8"),
              m,p,f,expected)
    state_hash,state=scan_blob(a.state,[
        ("initial_past",np,True),("initial_matrix",ns,True),
        ("final_past",np,False),("final_matrix",ns,False),
    ])
    logits_hash,_=scan_blob(a.logits,[("native_logits",33*m["vocab"],False)])
    if a.expected_state_sha256 is not None and state_hash!=a.expected_state_sha256:
        raise ValueError("state bytes disagree with individually pinned evidence")
    if a.expected_logits_sha256 is not None and logits_hash!=a.expected_logits_sha256:
        raise ValueError("logit bytes disagree with individually pinned evidence")
    return {"status":"engineering-receipt-verified","formal_pass":False,"plan_sha256":a.plan_sha256,
            "layer":m["layer"],"position":expected[0],"captures":expected[1],"native_logits_rows":33,
            "expert_fnv":m["expert_fnv"],"state_sha256":state_hash,"state":state,
            "logits_sha256":logits_hash,"model_sha256_declared_not_rehashed":m["model_sha256"],
            "limits":["final layer identity is attested by the driver, not encoded in the raw floats",
                      "cannot distinguish same-shape finite swapped bytes without independently pinned artifacts",
                      "does not certify baseline equality, state replacement, or quality"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","exe","prompt","forced","exit-file","stdout","stderr","logits","state"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--expected-state-sha256")
    p.add_argument("--expected-logits-sha256")
    a=p.parse_args()
    try:
        print(json.dumps(verify(a),sort_keys=True,allow_nan=False))
    except (OSError,ValueError,RuntimeError,UnicodeError) as e:
        p.exit(1,f"Leap receipt: {e}\n")


if __name__=="__main__":
    main()
