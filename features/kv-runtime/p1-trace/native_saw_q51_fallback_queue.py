"""CPU-only queue preflight for the one missing q51 forced fallback arm.

Does not execute the linked candidate, initialize HIP, obtain GPU admission,
read model contents, or authorize the eventual child launch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

from native_saw_q51_prepared_check import LOGIT_ROW, N, sealed

IMAGE_SHA="399efba713e61e5d1db0590960554c3221168b4acb67da39c9a8e6ae71d04edc"
LINK_MANIFEST="ac237bc8a359d6ecd18eb3c66bc6761fbb59aaa84e638d673c4959e60993d55a"
CANDIDATE_MANIFEST="e7f032f932590a621a624696c3d6bc22e7aafc397de7fe283c895cc57616d783"
CANDIDATE_SHA="2e55d9f93d5904d0784f3e306798168c7e703ab55a45a9e72a6b0635fbb2f736"
CANDIDATE_SIDECAR="d640afe648c360e67572bd9104a10bb8eac3efb997ba2cd6161c00425ad1dec6"
CONTROL_MANIFEST="875c2d034a99245c211092a0de7e083f62471b3506214230bf527f7595a15b36"
CONTROL_SHA="73f317922b073cb478d77ecb902b1fa46365da2febce05fc02df2a8fb863b156"
CONTROL_STDOUT="2f0efe72e104c377962c1a05b0629a812c0a25b0fccda0cfd25db208ca8b365f"
MODEL_SHA="6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"
CHECKERS={
    "native_saw_q51_prepared_check.py":"ef1fe29e7a36eca7ab2b71371f6d946946ea563519208da93bf5f149c0d18e58",
    "native_saw_q51_packed_oracle.py":"0a74fb27a12e66ec2994b6c2a1e900f1a7edcde7abd0fa8fcc850a91182833dc",
    "native_saw_q51_lineage_check.py":"21b149632ab63dd1a4d0973cbbf2710e6dcf5af481a60346608ff446971d0735",
    "native_saw_q51_source_oracle.py":"bbb008feba59a547be24c2b8496d0d62c559104b1a2b5632d31f7156f2e6502c",
}


def stamp(s):
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def exact_entry(raw,name):
    matches=[line.split("  ",1)[0] for line in raw.decode("ascii").splitlines()
             if line.endswith("  "+name)]
    if len(matches)!=1:
        raise ValueError(f"missing or repeated pinned evidence: {name}")
    return matches[0]


def qualify(linked,candidate,control,model,fresh):
    small=1024*1024
    def s(path,pin,maxsize):
        return sealed(path,pin,maxsize,maximum=True)
    def same_exit(root,name,manifest):
        if sealed(root/name,exact_entry(manifest,"./"+name),2)!=b"0\n":
            raise ValueError("prior child or verifier did not succeed")
    linked,candidate,control,model,fresh=(p.absolute() for p in (linked,candidate,control,model,fresh))
    linked_manifest=s(linked/"stage-pins.sha256",LINK_MANIFEST,small)
    candidate_manifest=s(candidate/"sha256.txt",CANDIDATE_MANIFEST,small)
    control_manifest=s(control/"sha256.txt",CONTROL_MANIFEST,small)
    exe=linked/"observer-q51-prepared"
    exe_stat=exe.lstat()
    if stat.S_IMODE(exe_stat.st_mode)!=0o500:
        raise ValueError("fixed private image permissions changed")
    if exact_entry(linked_manifest,str(exe))!=IMAGE_SHA:
        raise ValueError("changed linked artifact role")
    s(exe,IMAGE_SHA,32*small)
    for name,pin,n in (
        ("logits.bin",CANDIDATE_SHA,33*LOGIT_ROW),
        ("logits.bin.q51-prepared.bin",CANDIDATE_SIDECAR,N),
    ):
        if exact_entry(candidate_manifest,"./"+name)!=pin:
            raise ValueError("candidate artifact pin role changed")
        sealed(candidate/name,pin,n)
    for name in ("observer.exit","check.exit","suite.exit"):
        same_exit(candidate,name,candidate_manifest)
    for name in ("native/exit.txt","suite.exit"):
        same_exit(control,name,control_manifest)
    if exact_entry(control_manifest,"./native/logits.bin")!=CONTROL_SHA:
        raise ValueError("native control role changed")
    native=control/"native/logits.bin"
    sealed(native,CONTROL_SHA,33*LOGIT_ROW)
    old_log=s(control/"native/stdout",CONTROL_STDOUT,small)
    records=[line for line in old_log.decode("ascii").splitlines() if line.startswith("SAW_PAIR_INPUT ")]
    if len(records)!=1:
        raise ValueError("missing archived model identity")
    fields=dict(z.split("=",1) for z in records[0].split()[1:])
    if fields["role"]!="native" or fields["model"]!=str(model) or fields["model_sha_pin"]!=MODEL_SHA:
        raise ValueError("wrong historical model pin")
    claimed=tuple(int(fields["model_"+k]) for k in ("dev","ino","size","mtime_s","mtime_ns","ctime_s","ctime_ns"))
    dev,ino,size,ms,mn,cs,cn=claimed
    expected=(dev,ino,size,ms*10**9+mn,cs*10**9+cn)
    if s(control/"model-sha256.log",exact_entry(control_manifest,"./model-sha256.log"),1024)!=(str(model)+": OK\n").encode("ascii"):
        raise ValueError("wrong earlier full-stream model record")
    seen=[s(control/("model."+role),exact_entry(control_manifest,"./model."+role),1024)
          for role in ("before","hashed","after")]
    if not seen[0]==seen[1]==seen[2]:
        raise ValueError("unstable earlier full-model file stamp")
    fd=os.open(model,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        now=os.fstat(fd)
        if not stat.S_ISREG(now.st_mode) or stamp(now)!=expected or stamp(model.lstat())!=expected:
            raise ValueError("model differs from earlier streamed descriptor")
    finally:
        os.close(fd)
    checker=Path(__file__).resolve().parent
    for name,pin in CHECKERS.items():
        s(checker/name,pin,small)
    out=os.open(fresh,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_DIRECTORY)
    try:
        outstat=os.fstat(out)
        if outstat.st_uid!=os.getuid() or stat.S_IMODE(outstat.st_mode)!=0o700 or os.listdir(out):
            raise ValueError("expected empty private output directory")
    finally:
        os.close(out)
    if stamp(exe.lstat())!=stamp(exe_stat):
        raise ValueError("image stamp changed")
    return {
        "scope":"cpu-preflight-no-launch",
        "arguments":["--prepared-fallback-out",str(fresh/"logits.bin")],
        "route":"native-forced-reject",
        "expected_all_33_logits_sha256":CONTROL_SHA,
        "sidecar_bytes":N,"projection_count":1,
        "candidate_archive_already_passed":str(candidate),
        "candidate_already_passed_full_logits_sha256":CANDIDATE_SHA,
        "native_control":str(native),"native_control_scope":"cross-image-native",
        "image":str(exe),"image_sha256":IMAGE_SHA,"image_descriptor":stamp(exe_stat),
        "model":str(model),"model_prior_full_sha256":MODEL_SHA,
        "model_descriptor":expected,"model_bytes_read":0,
        "checker_pins":CHECKERS,"fresh_output":str(fresh),
        "requires_coordinated_launch_authorization_and_fresh_gpu_lock_pci_idle":True,
        "claims_only_already_retired_pre_projection_rejection":True,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for path in ("linked","candidate","control","model","fresh"):
        p.add_argument(path,type=Path)
    a=p.parse_args()
    try:
        print(json.dumps(qualify(a.linked,a.candidate,a.control,a.model,a.fresh),
                         sort_keys=True,separators=(",",":")))
    except (OSError,ValueError,KeyError) as e:
        p.exit(2,f"q51 forced fallback preflight refused: {e}\n")


if __name__=="__main__":
    main()
