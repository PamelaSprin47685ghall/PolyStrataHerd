"""Descriptor and raw-wait checks for a fixed private q400 supervisor.

This module neither starts nor waits on any process. The future supervisor
must obtain real waitpid fields outside the child and capture output itself.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import hmac
import os
import stat
import struct
from pathlib import Path

from stage3_q400_model_binding import FLAGS, _Watch, descriptor, descriptor_sha
from stage3_q400_same_run import is_pin

STAGED_NAME = {"observer": "bfla-q400-observer-v2", "control": "bfla-q400-control", "replacement": "bfla-q400-replacement-v2"}
MAX_ELF = 128 << 20
ELF = struct.Struct("<16sHHIQQQIHHHHHH")


@dataclass(frozen=True)
class BorrowedImage:
    path: str               # exec pathname; never re-open the staging name
    pass_fds: tuple[int]    # for a separate fixed-launch policy's exec
    sha256: str
    descriptor_sha256: str


def _native_elf(header):
    if len(header) != ELF.size:
        return False
    ident, kind, machine, version, _, _, _, _, size, *_ = ELF.unpack(header)
    return (ident[:7] == b"\x7fELF\x02\x01\x01" and kind in (2, 3)
            and machine == 62 and version == 1 and size == ELF.size)


@contextmanager
def borrow_image(stage, *, role, approved_image_pin):
    """Borrow a fixed-role x86-64 ELF verified by its independent SHA-256.

    The stage is a private directory prepared by the supervisor. A caller can
    execute only from the yielded path while borrowing, and may treat the
    identity as accepted only after normal context exit. Hash validation and
    nofollow origin are not dynamic-loader or mapped-image observations.
    """
    if type(role) is not str or role not in STAGED_NAME or not is_pin(approved_image_pin):
        raise ValueError("missing approved fixed q400 image role or pin")
    name = STAGED_NAME[role]
    with ExitStack() as stack:
        parent = os.open(Path(stage), FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        dp = os.fstat(parent)
        if dp.st_uid != os.getuid() or dp.st_mode & 0o077:
            raise ValueError("stage must be private and owned by supervisor")
        watch = _Watch(parent, name, stack)
        file = os.open(name, FLAGS, dir_fd=parent)
        try:
            stream = os.fdopen(file, "rb")
        except BaseException:
            os.close(file)
            raise
        stack.enter_context(stream)
        first = os.fstat(file)
        initial = descriptor(first)
        if (not stat.S_ISREG(first.st_mode) or not ELF.size <= first.st_size <= MAX_ELF
                or first.st_nlink != 1 or first.st_uid != dp.st_uid
                or not first.st_mode & stat.S_IXUSR
                or first.st_mode & (0o022 | stat.S_ISUID | stat.S_ISGID)):
            raise ValueError("unsafe q400 image type, extent, permissions, or alias")
        if not _native_elf(stream.read(ELF.size)):
            raise ValueError("expected a native x86-64 ELF image header")
        stream.seek(0)
        hash_ = hashlib.sha256()
        left = first.st_size
        while left:
            chunk = stream.read(min(65536, left))
            if not chunk:
                raise ValueError("q400 image changed while hashing")
            hash_.update(chunk)
            left -= len(chunk)
        pin = hash_.hexdigest()
        if stream.read(1) or not hmac.compare_digest(pin, approved_image_pin):
            raise ValueError("q400 image differs from approved binary SHA")

        def check():
            watch.check()
            named = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if descriptor(os.fstat(file)) != initial or descriptor(named) != initial:
                raise ValueError("borrowed q400 image identity changed")
            watch.check()

        check()
        yield BorrowedImage(f"/proc/self/fd/{file}", (file,), pin, descriptor_sha(initial))
        check()


def exact_wait(*, expected_pid, waited_pid, raw_status):
    """Convert trusted terminal Linux waitpid fields, rejecting other PIDs/stops.

    A signalled or nonzero normal exit is diagnostic. Only the exact
    {kind: exited, code: 0} result is accepted by the offline outer verifier.
    """
    if (type(expected_pid) is not int or not 0 < expected_pid < 2**31
            or type(waited_pid) is not int or waited_pid != expected_pid
            or type(raw_status) is not int or not 0 <= raw_status <= 0xffff):
        raise ValueError("wait is not a bounded raw status for this exact child")
    if raw_status & 255 == 0 and os.WIFEXITED(raw_status):
        return {"kind": "exited", "code": os.WEXITSTATUS(raw_status)}
    if raw_status < 256 and os.WIFSIGNALED(raw_status) and 0 < os.WTERMSIG(raw_status) <= 64:
        return {"kind": "signalled", "signal": os.WTERMSIG(raw_status),
                "core_dumped": os.WCOREDUMP(raw_status)}
    raise ValueError("wait is not a terminal normal or signal exit")
