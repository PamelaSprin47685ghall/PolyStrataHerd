"""Descriptor-only argv/env construction for the one scoped q400 observer.

There is no subprocess call in this module. A trusted fixed supervisor
must hold the acquisition and this plan through actual run/wait.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import struct

from stage3_q400_acquisition import BorrowedInputs
from stage3_q400_direct_model import ModelFD
from stage3_q400_model_binding import FLAGS, _Watch, descriptor
from stage3_q400_process_binding import BorrowedImage
from stage3_q400_same_run import sha
from stage3_q400_validate import IDENTITY

ENVIRONMENT = (
    ("PATH", "/usr/bin:/bin"), ("LC_ALL", "C"), ("HIP_VISIBLE_DEVICES", "0"),
    ("ROCM_PATH", "/opt/rocm/core-10.2"),
    ("LD_LIBRARY_PATH", "/opt/rocm/core-10.2/lib"), ("STRATA_GPU_EXPERTS", "9200"),
)
FIXTURE = (("prompt.csv", "prompt", 8160), ("forced.csv", "forced", 32))
VOCAB = 248320
CANONICAL_ID = re.compile(rb"(?:0|[1-9][0-9]{0,5})")
PROFILE = {
    "schema": "bfla-q400-observer-launch-v1", "gpu_pci": "0000:07:00.0",
    "environment": dict(ENVIRONMENT), "fixture": IDENTITY, "context": 8192,
    "prompt_batch": 128, "kv": "Q8_0", "kv_grow": False, "kv_resident": 0,
    "draft": False, "graphs": False, "batch": 0, "window": 1,
    "cpu_share": 0, "expert_swaps": 0, "vram_reserve_mib": 1024,
    "outputs": ["observer.logits.bin", "observer.heads.json"],
}


def profile_sha256():
    return sha(json.dumps(PROFILE, sort_keys=True, separators=(",", ":")).encode("ascii"))


def direct_ready_profile_sha256(*, replacement=False):
    profile={**PROFILE,"schema":"bfla-q400-observer-direct-fd-ready-v1",
             "model_transport":"held-readonly-file-fd",
             "ready_protocol":{"BFLA_Q400_READY_FD":"bound-ready-writer",
                               "BFLA_Q400_CONTINUE_FD":"bound-continue-reader"}}
    if replacement:
        profile.update(schema="bfla-q400-replacement-scratch-direct-fd-ready-v1",
                       outputs=["replacement.logits.bin","replacement.heads.json","replacement.scratch.f32le"],
                       projection="detached-q400-wo-once")
    return sha(json.dumps(profile,sort_keys=True,separators=(",", ":")).encode("ascii"))


def token_identity(raw, role, count, expected=None):
    # Native reader revalidates exact bytes and feeds retained parsed IDs;
    # this separate small preflight avoids spending GPU time on a bad file.
    want = IDENTITY if expected is None else expected
    if not raw.endswith(b"\n") or not 2*count <= len(raw) <= 7*count or sha(raw) != want[role+"_sha"]:
        raise ValueError("wrong pinned raw fixture")
    ids = raw[:-1].split(b",")
    if len(ids) != count or not all(CANONICAL_ID.fullmatch(x) for x in ids):
        raise ValueError("invalid fixture token count or spelling")
    values = tuple(map(int, ids))
    if any(x >= VOCAB for x in values):
        raise ValueError("fixture token outside Sage vocabulary")
    if sha(struct.pack(f"<{count}I",*values)) != want[role+"_le32"]:
        raise ValueError("wrong pinned parsed fixture")


@dataclass(frozen=True)
class Plan:
    argv: tuple[str, ...]
    cwd: str
    pass_fds: tuple[int, ...]
    environment: tuple[tuple[str, str], ...]
    effective_config_sha256: str


def _fdpath(fd):
    if type(fd) is not int or fd < 3:
        raise ValueError("expected held non-stdio descriptor")
    return f"/proc/self/fd/{fd}"


def _plan(inputs, fixture_fd):
    if type(inputs) is not BorrowedInputs or len(inputs.image.pass_fds) != 1:
        raise ValueError("expected exact scoped q400 borrowed inputs")
    image_fd, = inputs.image.pass_fds
    image, model_dir = _fdpath(image_fd), _fdpath(inputs.model_parent_fd)
    output, fixture = _fdpath(inputs.output_directory_fd), _fdpath(fixture_fd)
    model = inputs.model_path
    if (inputs.image.path != image or not model.startswith(model_dir + "/") or
            "/" in model[len(model_dir)+1:] or not model.endswith(".gguf")):
        raise ValueError("not descriptor-anchored image/model paths")
    fds = (image_fd, inputs.model_parent_fd, inputs.output_directory_fd, fixture_fd)
    if len(set(fds)) != 4 or not stat.S_ISREG(os.fstat(image_fd).st_mode) or not all(
            stat.S_ISDIR(os.fstat(fd).st_mode) for fd in fds[1:]):
        raise ValueError("wrong scope descriptor roles")
    return Plan((image,"--model",model,"--prompt",fixture+"/prompt.csv",
                 "--forced",fixture+"/forced.csv","--out","observer.logits.bin",
                 "--heads-out","observer.heads.json"), output, fds, ENVIRONMENT, profile_sha256())


@contextmanager
def _borrow_fixture(fixture_path):
    with ExitStack() as stack:
        d = os.open(Path(fixture_path), FLAGS | os.O_DIRECTORY)
        stack.callback(os.close,d)
        sd = os.fstat(d)
        if sd.st_uid != os.getuid() or sd.st_mode & 0o077:
            raise ValueError("fixture parent is not private and owned")
        entries = []
        for name, role, count in FIXTURE:
            watch = _Watch(d,name,stack)
            fd = os.open(name,FLAGS,dir_fd=d)
            f = stack.enter_context(os.fdopen(fd,"rb"))
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_uid != sd.st_uid
                    or not 2*count <= before.st_size <= 7*count):
                raise ValueError("wrong fixture extent, role or file identity")
            token_identity(f.read(7*count+1),role,count)
            entries.append((name,fd,descriptor(before),watch))
        def stable():
            for name,fd,stamp,watch in entries:
                def check_watch():
                    try:
                        watch.check()
                    except ValueError as exc:
                        raise ValueError(f"fixture change watch failed: {name}") from exc
                check_watch()
                if (descriptor(os.fstat(fd))!=stamp or
                        descriptor(os.stat(name,dir_fd=d,follow_symlinks=False))!=stamp):
                    raise ValueError("fixture changed across observation")
                check_watch()
        stable()
        yield d
        stable()


@contextmanager
def prepare(inputs, fixture_path, *, approved_config_pin):
    if (type(inputs) is not BorrowedInputs or approved_config_pin != profile_sha256()
            or inputs.approved_config_pin != approved_config_pin):
        raise ValueError("wrong independently approved launch profile")
    with _borrow_fixture(fixture_path) as d:
        yield _plan(inputs,d)


@contextmanager
def prepare_direct_ready(image, model, output_directory_fd, fixture_path, *, approved_config_pin,
                         ready_fds, ready_environment, replacement=False):
    """A separate, independently approved descriptor-only READY plan."""
    if (approved_config_pin!=direct_ready_profile_sha256(replacement=replacement) or type(image) is not BorrowedImage
            or type(model) is not ModelFD or len(image.pass_fds)!=1
            or type(ready_fds) is not tuple or len(ready_fds)!=2):
        raise ValueError("wrong exact direct READY launch plan inputs")
    image_fd,=image.pass_fds
    writer,reader=ready_fds
    for fd in (image_fd,model.fd,output_directory_fd,writer,reader):
        _fdpath(fd)
    if (image.path!=_fdpath(image_fd) or model.path!=_fdpath(model.fd)
            or ready_environment!={"BFLA_Q400_READY_FD":str(writer),"BFLA_Q400_CONTINUE_FD":str(reader)}):
        raise ValueError("wrong direct descriptor path or READY environment")
    if (not stat.S_ISREG(os.fstat(image_fd).st_mode) or not stat.S_ISREG(os.fstat(model.fd).st_mode)
            or not stat.S_ISDIR(os.fstat(output_directory_fd).st_mode)
            or not all(stat.S_ISFIFO(os.fstat(x).st_mode) for x in ready_fds)):
        raise ValueError("wrong exact direct READY descriptor types")
    with _borrow_fixture(fixture_path) as d:
        fds=(image_fd,model.fd,output_directory_fd,d,*ready_fds)
        if len(set(fds))!=len(fds):
            raise ValueError("aliased direct READY descriptor roles")
        fixture=_fdpath(d)
        stem="replacement" if replacement else "observer"
        yield Plan((image.path,"--model",model.path,"--prompt",fixture+"/prompt.csv",
                    "--forced",fixture+"/forced.csv","--out",stem+".logits.bin",
                    "--heads-out",stem+".heads.json"),_fdpath(output_directory_fd),fds,
                   ENVIRONMENT+tuple(sorted(ready_environment.items())),approved_config_pin)
