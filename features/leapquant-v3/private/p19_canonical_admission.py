"""Fixed canonical-codec arm admission and offline comparison, never launches HIP."""
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct

import p19_same_run_admission as base
import p19_same_run_codec_cpu as codec
import projected_source_run as stock
import fixed_input_host_driver as host
import replay_receipt as io

STAGE=base.H/"leap-p19-canonical-active-receipt-link.YUBP93"
IMAGE_SHA="861ff6749abaa5383a5d81a3c68fd798c728ef2cdc73d420fd028329a8bdffe4"
STAGE_SHA="7eeb5b56f09e98cf114492182f9326954959b32d7d24dc0a699adb82123dfbec"
LINK_SHA="2df1c85b0f1952ab2366d1013bdb8aa6ef172e8bcbddfdfb47daf6b55797b5ac"
RUNTIME_SHA="cca85362c9627f76fda68ac8f4533e62851a96041f82cd7258823979f91b6d33"
INPUTS=base.H/"leap-p19-same-run-codec-cpu.4amh241r"
INPUTS_MANIFEST="34910493f188b68ea66ed851ce32464f5fb3783a3b61529c573adae0ca7b7aa0"
DECODED_SHA="0e04668c3d0463671de85c8ca13a2ce24e010ca5cb5fd9d8da80222090b27908"
ORACLE_SHA="4aadf084ab8c972cb7d12fa8f18db69726e3c48c650920e960f1b6afe3d1b680"
RUNTIME_DIR=Path("/opt/rocm/core-10.2/lib")
RUNTIME=(
    ("libhipblas.so.3","libhipblas.so.3.8","08e579984d26ada26cac204752c6e127dc04a87ee284f30b6d20660eea18df1f"),
    ("libamdhip64.so.7","libamdhip64.so.7.17.26434-0000000","3eb7b537d2a45ca1337afd1e9fa3b9106789dc3070087ffb3e36ca5967609f99"),
)
TOTAL=base.PAIR+base.ROW
ROW_ORACLE_CAP=2e-6
MATRIX_DELTA_CAP=2.8e-4
MARK=re.compile(rb"LEAP_P19_CANONICAL_CODEC_DONE scope=isolated_fail_stop prefix=0:19 singleton=19:20 "
    rb"past=24576 matrix=524288 row=4096 stock_Wo=once events=([1-9][0-9]*),([1-9][0-9]*),([1-9][0-9]*)")


@dataclass(frozen=True)
class Scope:
    image: int
    model: int
    prefix: Path
    prefix_dir: int
    native: int
    decoded: int
    oracle: int

    def command(self, output):
        return [f"/proc/self/fd/{self.image}", "--model-fd", str(self.model), "--prefix", str(self.prefix),
                "--native-fd", str(self.native), "--decoded-fd", str(self.decoded),
                "--prediction-fd", str(self.oracle), "--out", os.fspath(output)]

    @property
    def fds(self):
        return (self.image,self.model,self.prefix_dir,self.native,self.decoded,self.oracle)


@contextmanager
def admit():
    """Pin every hosted input and required descriptor through the caller's wait."""
    base.prior_model_proof()
    stock.private_parent(STAGE)
    base.pinned(STAGE/"SHA256SUMS",4096,STAGE_SHA)
    base.pinned(INPUTS/"manifest.json",4096,INPUTS_MANIFEST)
    base.pinned(codec.SOURCE/"manifest.json",4096,codec.SOURCE_MANIFEST_SHA)
    runtime_text=base.pinned(STAGE/"runtime.txt",8192,RUNTIME_SHA)
    with ExitStack() as stack:
        exe,_=stock.digest_open(stack,STAGE/"leap-p19-codec-active",128<<20,IMAGE_SHA,executable=True)
        stock.digest_open(stack,STAGE/"link.json",16384,LINK_SHA)
        prefix,_=stock.digest_open(stack,base.STAGE/"prefix.csv",4096,base.PREFIX_SHA)
        native,_=stock.digest_open(stack,codec.SOURCE/"actual.bin",base.TOTAL,codec.SOURCE_SHA)
        decoded,_=stock.digest_open(stack,INPUTS/"p19.rank2.matrix.f32",base.MATRIX,DECODED_SHA)
        oracle,_=stock.digest_open(stack,INPUTS/"row-pair.f64",4*base.ROW,ORACLE_SHA)
        model=stack.enter_context(io.stable_open(base.MODEL,base.MODEL_STAMP[2],exact=base.MODEL_STAMP[2]))
        base.require(base.exact_model(os.fstat(model.fileno())),"inherited single model differs from streamed stamp")
        watch=stock.BindMonitor(stack)
        model_path,_=stock.bind_path(stack,watch,base.MODEL,model)
        prefix_path,pdir=stock.bind_path(stack,watch,base.STAGE/"prefix.csv",prefix)
        for alias,exact,digest in RUNTIME:
            base.require((b"Shared library: ["+alias.encode()+b"]") in runtime_text and
                         (RUNTIME_DIR/alias).resolve(strict=True)==RUNTIME_DIR/exact,
                         "wrong runtime SONAME mapping")
            runtime,_=stock.digest_open(stack,RUNTIME_DIR/exact,128<<20,digest)
            _,rdir=stock.bind_path(stack,watch,RUNTIME_DIR/exact,runtime)
            watch.pin(rdir,alias)
        yield Scope(exe.fileno(),model.fileno(),prefix_path,pdir,native.fileno(),decoded.fileno(),oracle.fileno())
        base.require(base.exact_model(os.fstat(model.fileno())) and base.exact_model(model_path.lstat()),
                     "model descriptor/path changed before terminal")
        for alias,exact,_ in RUNTIME:
            base.require((RUNTIME_DIR/alias).resolve(strict=True)==RUNTIME_DIR/exact,"runtime alias changed")
        watch.check()


def stats(a,b):
    deltas=tuple(abs(x-y) for x,y in zip(a,b,strict=True))
    return {"max":max(deltas),"rms":math.sqrt(math.fsum(x*x for x in deltas)/len(deltas))}


def check_receipt(bundle,byte_pin):
    bundle=Path(bundle)
    wait=json.loads(io.whole(bundle/"wait.json",1024),object_pairs_hook=io.reject_duplicate_keys)
    base.require(type(wait) is dict and set(wait)=={"kind","code"} and wait["kind"]=="exited" and
                 type(wait["code"]) is int and wait["code"]==0,"no actual successful child wait")
    lines=(io.whole(bundle/"native.stdout",1<<20)+b"\n"+io.whole(bundle/"native.stderr",1<<20)).splitlines()
    done=[x for x in lines if x.startswith(b"LEAP_P19_CANONICAL_CODEC_DONE")]
    m=MARK.fullmatch(done[0]) if len(done)==1 else None
    base.require(m is not None and len(set(m.groups()))==3,"missing or aliased import/terminal/commit recordings")
    cache=[x.groups() for line in lines
           if (x:=re.fullmatch(rb"strata-poly: cache set (\d+) experts fnv ([0-9a-f]{16})",line))]
    base.require(cache==[(b"9500",base.FNV)],"actual expert placement not independently matched")
    raw=base.pinned(bundle/"actual.bin",TOTAL,byte_pin)
    host.validate_bytes(raw,TOTAL,"actual committed canonical state")
    native=base.pinned(codec.SOURCE/"actual.bin",base.TOTAL,codec.SOURCE_SHA)
    oracle=base.pinned(INPUTS/"row-pair.f64",4*base.ROW,ORACLE_SHA)
    end=base.PAIR+base.DYNAMIC+base.STATIC_BYTES
    base.require(raw[:base.PAST]==native[end:end+base.PAST],"canonical p20 B.past differed from native")
    state=codec.floats(raw,base.PAST,524288)
    reference=codec.floats(native,end+base.PAST,524288)
    candidate=codec.floats(raw,base.PAIR,4096)
    exact_row=codec.floats(native,end+base.PAIR,4096)
    predicted=struct.unpack_from("<4096d",oracle,2*base.ROW)
    state_error=stats(state,reference)
    row_error=stats(candidate,predicted)
    base.require(0<state_error["max"]<=MATRIX_DELTA_CAP and row_error["max"]<=ROW_ORACLE_CAP,
                 "fixed canonical codec diagnostic failed")
    return {"scope":"isolated_canonical_codec_not_serving","accepted_endpoint":20,"events":"three_distinct",
            "canonical_past_exact":True,"active_matrix_vs_native":state_error,"active_row_vs_cpu_oracle":row_error,
            "active_row_vs_native":stats(candidate,exact_row),"row_sha256":io.sha(raw[-base.ROW:]),
            "formal_quality":False,"throughput":False}


if __name__=="__main__":
    with admit() as scope:
        assert len(set(scope.fds))==6
        assert scope.prefix.name=="prefix.csv"
    print("LEAP_P19_CANONICAL_ADMISSION_READY fds=6 model_body_reads=0 hip_launches=0")
