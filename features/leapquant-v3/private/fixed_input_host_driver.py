"""Uninstalled CPU orchestration for a borrowed fixed-input recurrent operator.

No GGUF, HIP, native device pointer, or live restore. The operator consumes
immutable f32-le bytes and returns actual complete state/output bytes.
"""
from dataclasses import dataclass
import math
import struct

import replay_receipt as io
from split_input_contract import ROWS, WEIGHTS, TENSORS, PAST_BYTES, MATRIX_BYTES

READOUT_WIDTH=4096  # native recurrent readout before output RMS/gate/projection


@dataclass(frozen=True)
class Window:
    role: str
    lo: int
    hi: int
    state_past: bytes
    state_matrix: bytes
    # Ordered native-named views. Dynamic views contain only the current window.
    inputs: tuple


@dataclass(frozen=True)
class Endpoint:
    past: bytes
    matrix: bytes
    pre_gate: bytes


def validate_bytes(data, length, name):
    if type(data) is not bytes or len(data)!=length:
        raise ValueError(f"{name}: complete immutable raw f32-le bytes required")
    if any(not math.isfinite(x) for (x,) in struct.iter_unpack("<f",data)):
        raise ValueError(f"{name}: nonfinite f32")


def validate_frozen(frozen, raw):
    if set(raw)!=set(TENSORS) or set(frozen)!=set(TENSORS):
        raise ValueError("wrong frozen input inventory")
    for name,(shape,layout) in TENSORS.items():
        validate_bytes(raw[name],math.prod(shape)*4,name)
        if frozen[name]!={"shape":shape,"layout":layout,"dtype":"f32-le","sha256":io.sha(raw[name])}:
            raise ValueError(f"{name}: frozen layout or actual byte pin mismatch")


def past_plane(proj, pos):
    channels=ROWS["proj"][0]
    old=bytearray(PAST_BYTES)
    for c in range(channels):
        for i,t in enumerate(range(pos-3,pos)):
            col=(t*channels+c)*4
            k=c*12+i*4
            old[k:k+4]=proj[col:col+4]
    return bytes(old)


def diff(left,right):
    if left==right:
        digest=io.sha(left)
        return {"exact":True,"changed_f32":0,"first_f32":None,"max_abs":0.0,
                "whole_sha256":digest,"split_sha256":digest}
    n=0
    largest=0.0
    first=None
    for i,((a,),(b,)) in enumerate(zip(struct.iter_unpack("<I",left),struct.iter_unpack("<I",right))):
        if a!=b:
            n+=1
            if first is None:
                first=i
            x=struct.unpack("<f",struct.pack("<I",a))[0]
            y=struct.unpack("<f",struct.pack("<I",b))[0]
            largest=max(largest,abs(x-y))
    return {"exact":not n,"changed_f32":n,"first_f32":first,"max_abs":largest,
            "whole_sha256":io.sha(left),"split_sha256":io.sha(right)}


def run(frozen, raw, operator):
    """Run three borrowed calls; require actual planes, not declared hashes.

    The adapter must obtain/native-fence its returned bytes independently.
    This host code proves array spans/order, causal raw history, and observed
    comparisons only. A fake adapter can fabricate outputs: this is not proof
    of native launch, operator provenance, matrix semantics, or full logits.
    """
    validate_frozen(frozen,raw)
    raw={k:raw[k] for k in TENSORS}
    cold=(bytes(PAST_BYTES),bytes(MATRIX_BYTES))
    receipts=[]
    def call(role,lo,hi,previous):
        inputs=tuple((k,raw[k][lo*width*4:hi*width*4]) for k,(width,_) in ROWS.items())
        inputs+=tuple((k,raw[k]) for k in WEIGHTS)
        e=operator(Window(role,lo,hi,*previous,inputs))
        if type(e) is not Endpoint:
            raise ValueError(f"{role}:{hi}: native adapter did not return actual endpoint")
        validate_bytes(e.past,PAST_BYTES,"B.past")
        validate_bytes(e.matrix,MATRIX_BYTES,"B.s")
        validate_bytes(e.pre_gate,(hi-lo)*READOUT_WIDTH*4,"pre-gate readout")
        if e.past!=past_plane(raw["proj"],hi):
            raise ValueError(f"{role}:{hi}: B.past causal channel/tap bytes disagree")
        receipts.append({"role":role,"accepted":[lo,hi],
                         "inputs":{k:io.sha(v) for k,v in inputs},
                         "start":{"past":io.sha(previous[0]),"matrix":io.sha(previous[1])},
                         "end":{"past":io.sha(e.past),"matrix":io.sha(e.matrix)},
                         "pre_gate_sha256":io.sha(e.pre_gate)})
        return e
    whole=call("whole",0,57,cold)
    first=call("split",0,19,cold)
    last=call("split",19,57,(first.past,first.matrix))
    d={"B.past":diff(whole.past,last.past),"B.s":diff(whole.matrix,last.matrix),
       "pre_gate":diff(whole.pre_gate,first.pre_gate+last.pre_gate)}
    return {"receipts":receipts,"agreement":d,"exact":all(v["exact"] for v in d.values())}
