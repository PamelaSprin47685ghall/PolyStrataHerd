#!/usr/bin/env python3
"""Private one-shot projected-source supervisor; running it opens the GPU."""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import struct
import sys

import projected_source_verify as v
import replay_receipt as io
from split_input_contract import label

STAGE = Path.home()/".cache/polystrataherd/private-leap-replay/projected-source.m4pKUf"
MODEL = "6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"
ENV = {"PATH":"/usr/bin:/bin","LC_ALL":"C","STRATA_GPU_EXPERTS":"9500"}
POLICY = {"schema":"leap-projected-source-policy-v1","job":"leap-exposed-projection-p57-v1",
          "role":v.ROLE,"model_sha256":MODEL,"exe_sha256":v.EXE,"prefix_sha256":v.PREFIX,
          "link_sha256":v.LINK,"profile":v.PROFILE}


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def digest_open(stack, path, cap, expected=None, executable=False):
    f=stack.enter_context(io.stable_open(path,cap))
    st=os.fstat(f.fileno())
    if executable and not st.st_mode & stat.S_IXUSR:
        raise ValueError("staged executable permission lost")
    sha=hashlib.file_digest(f,"sha256").hexdigest()
    if expected is not None and sha!=expected:
        raise ValueError(f"launch SHA mismatch: {path}")
    return f, sha


def fresh_write(path, content):
    with path.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())


def private_parent(path):
    # Trust boundary: same-user authorized runner in a non-shared output parent.
    s=path.stat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode & 0o022:
        raise ValueError("private launch parent required")


class BindMonitor:
    # No polling: collect namespace/write notifications once, after real wait.
    # A queue overflow or directory loss makes the evidence inadmissible.
    WATCH = 0x00000FCE  # attrib/modify/close-write/move/create/delete/self
    EVENT = struct.Struct("iIII")

    def __init__(self, stack):
        lib=ctypes.CDLL(None,use_errno=True)
        self.add=lib.inotify_add_watch
        self.add.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32)
        fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
        if fd<0:
            raise OSError(ctypes.get_errno(),"inotify init unavailable")
        self.fd=fd
        stack.callback(os.close,fd)
        self.names={}

    def pin(self, fd, name):
        wd=self.add(self.fd,os.fsencode(f"/proc/self/fd/{fd}"),self.WATCH)
        if wd<0:
            raise OSError(ctypes.get_errno(),"cannot observe bound input")
        self.names.setdefault(wd,set()).add(os.fsencode(name))

    def check(self):
        while True:
            try:
                raw=os.read(self.fd,65536)
            except BlockingIOError:
                return
            at=0
            while at<len(raw):
                wd,_,_,size=self.EVENT.unpack_from(raw,at)
                at+=self.EVENT.size
                name=raw[at:at+size].split(b"\0",1)[0]
                at+=size
                if wd not in self.names or not name or name in self.names[wd]:
                    raise ValueError("bound input changed or watch lost across child exit")


def bind_path(stack, monitor, path, opened):
    # Candidate opens a regular filename with O_NOFOLLOW. Pin the directory
    # descriptor across exec; require basename to identify the hashed inode now
    # and again after exit. We don't claim tamper resistance against same UID.
    fd=os.open(path.parent,os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_RDONLY)
    stack.callback(os.close,fd)
    monitor.pin(fd,path.name)
    pinned=Path(f"/proc/self/fd/{fd}")/path.name
    if io.exact_sign(pinned.lstat())!=io.exact_sign(os.fstat(opened.fileno())):
        raise ValueError(f"anchored input changed: {path}")
    return pinned,fd


def supervise(model, bundle, *, stage, policy):
    # Production CLI supplies only fixed module constants; tests inject a stub
    # stage and test-only policy here, never via a user-facing override.
    exe, prefix, link=(stage/k for k in ("herd-leap-project-input","prefix.csv","link.json"))
    if not label(policy["job"]) or bundle.name!=policy["job"]:
        raise ValueError("bundle basename must match the authorized fixed job")
    private_parent(bundle.parent)
    with ExitStack() as stack:
        image,_=digest_open(stack,exe,128<<20,policy["exe_sha256"],executable=True)
        tok,_=digest_open(stack,prefix,4096,policy["prefix_sha256"])
        digest_open(stack,link,1<<20,policy["link_sha256"])
        model_fd,_=digest_open(stack,model,(1<<40),policy["model_sha256"])
        monitor=BindMonitor(stack)
        bound_model,m_dir=bind_path(stack,monitor,model,model_fd)
        bound_csv,t_dir=bind_path(stack,monitor,prefix,tok)
        bundle.mkdir(mode=0o700)
        out=bundle/"capture"
        log=bundle/"merged.log"
        fresh_write(bundle/"policy.json",encoded(policy))
        argv=[f"/proc/self/fd/{image.fileno()}","--model",str(bound_model),
              "--prefix",str(bound_csv),"--out",str(out)]
        with log.open("xb") as f:
            # os.wait* status via subprocess, never from a candidate's log.
            rc=subprocess.run(argv,cwd=bundle,env=ENV,stdin=subprocess.DEVNULL,
                              stdout=f,stderr=subprocess.STDOUT,
                              pass_fds=(image.fileno(),m_dir,t_dir),check=False).returncode
            f.flush()
            os.fsync(f.fileno())
        wait={"kind":"exited","code":rc} if rc>=0 else {"kind":"signalled","signal":-rc}
        fresh_write(bundle/"wait.json",encoded(wait))
        if rc!=0:
            raise ValueError(f"candidate did not exit zero: {wait}")
        for bound,original in ((bound_csv,tok),(bound_model,model_fd)):
            if io.exact_sign(bound.lstat())!=io.exact_sign(os.fstat(original.fileno())):
                raise ValueError("bound input changed across child exit")
        monitor.check()

    # No success supervisor pin until every input's stability guard has exited.
    dfd=os.open(out,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    with ExitStack() as artifacts:
        artifacts.callback(os.close,dfd)
        root=Path(f"/proc/self/fd/{dfd}")
        identity=io.exact_sign(os.fstat(dfd))
        if set(os.listdir(dfd))!=set(v.ARTIFACTS):
            raise ValueError("published output inventory is incomplete")
        pins={}
        for name in v.ARTIFACTS:
            f,sha=digest_open(artifacts,root/name,4<<20)
            if os.fstat(f.fileno()).st_nlink!=1:
                raise ValueError(f"published output alias: {name}")
            pins[name]=sha
        if io.exact_sign(out.lstat())!=identity or io.exact_sign(os.fstat(dfd))!=identity:
            raise ValueError("published output directory changed")
        _,log_pin=digest_open(artifacts,log,16<<20)
    return policy | {"schema":"leap-projected-source-supervisor-v1","wait":wait,
                     "fresh_output":True,"log_sha256":log_pin,"artifacts":pins}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--authorized-idle-gpu",action="store_true",required=True)
    a=p.parse_args()
    try:
        job=a.bundle.absolute()
        system=supervise(a.model.absolute(),job,stage=STAGE,policy=POLICY)
        payload=encoded(system)
        # Complete offline structural validation before advertising the receipt.
        draft=job/"supervisor.candidate.json"
        fresh_write(draft,payload)
        pin=io.sha(payload)
        spec=v.verify(job/"policy.json",io.sha(encoded(POLICY)),draft,pin,
                      STAGE/"herd-leap-project-input",STAGE/"prefix.csv",STAGE/"link.json",
                      job/"merged.log",job/"capture")
        fresh_write(job/"supervisor.json",payload)
        fresh_write(job/"frozen-input.json",encoded(spec))
        print(f"policy_sha256={io.sha(encoded(POLICY))} supervisor_sha256={pin}")
    except (OSError,ValueError) as e:
        print(f"projected source supervisor: {e}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
