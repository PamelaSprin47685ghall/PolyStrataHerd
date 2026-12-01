"""Scoped readonly model FD based on independently pinned historical fields."""
from contextlib import contextmanager
from dataclasses import dataclass
import datetime
import os
from pathlib import Path
import re
import stat

from stage3_q400_model_binding import FLAGS, descriptor, descriptor_sha
from stage3_q400_same_run import is_pin, pinned

TS = rb"([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2})\.([0-9]{9}) ([+-][0-9]{4})"
STAMP = re.compile(rb"([0-9]+):([0-9]+):([0-9]+):"+TS+rb":"+TS+rb"\n")
EPOCH = datetime.datetime(1970,1,1,tzinfo=datetime.timezone.utc)


def prior_tuple(raw):
    if type(raw) is not bytes or len(raw)>256 or not (m:=STAMP.fullmatch(raw)):
        raise ValueError("expected bounded exact archival GNU stat tuple")
    dev,ino,size,t,frac,tz,c,cfrac,ctz=m.groups()
    def ns(time,precision,zone):
        d=datetime.datetime.strptime((time+b" "+zone).decode("ascii"),"%Y-%m-%d %H:%M:%S %z")
        delta=d-EPOCH
        return (delta.days*86400+delta.seconds)*10**9+int(precision)
    return int(dev),int(ino),int(size),ns(t,frac,tz),ns(c,cfrac,ctz)


@dataclass(frozen=True)
class ModelFD:
    fd: int
    path: str
    sha256: str
    current_descriptor_sha256: str


@contextmanager
def borrow_file(path, *, approved_sha, historical_stat, historical_stat_pin,
                checksum_log, checksum_log_pin, approved_effective_single_file):
    """Borrow a held kernel object, not its model directory.

    The old tuple did not record uid/mode/gid/link count; these remain
    explicitly current, not reconstructed historical claims. Authority
    still comes from the earlier externally verified streamed SHA and
    scoped pinned single-file engine observation, not this local helper.
    """
    if not is_pin(approved_sha) or approved_effective_single_file is not True:
        raise ValueError("missing qualified single-file model/hash policy")
    path=Path(path)
    if not path.is_absolute() or not path.name.endswith(".gguf") or "-00001-of-" in path.name:
        raise ValueError("expected fixed known single-file model path")
    if type(checksum_log) is not bytes or len(checksum_log)>512:
        raise ValueError("wrong bounded model checksum log")
    pinned(checksum_log,checksum_log_pin,"archived checksum log")
    if checksum_log!=os.fsencode(path)+b": OK\n":
        raise ValueError("archived full checksum did not cover this model path")
    if type(historical_stat) is not bytes or len(historical_stat)>256:
        raise ValueError("wrong bounded historical model stat")
    pinned(historical_stat,historical_stat_pin,"archived model stat")
    approved=prior_tuple(historical_stat)
    fd=os.open(path,FLAGS)
    try:
        s=os.fstat(fd)
        now=descriptor(s)
        if (not stat.S_ISREG(s.st_mode) or s.st_size<=0 or s.st_mode&0o022
                or s.st_nlink!=1 or (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)!=approved):
            raise ValueError("model FD differs from qualified archived object")
        if descriptor(os.stat(path,follow_symlinks=False))!=now:
            raise ValueError("source name did not initially designate the borrowed model fd")
        yield ModelFD(fd,f"/proc/self/fd/{fd}",approved_sha,descriptor_sha(now))
        if descriptor(os.fstat(fd))!=now:
            raise ValueError("opened model object changed across consumer retirement")
        # Name reuse is not part of child resolution; a changed local label
        # is still grounds to refuse the scoped current identity claim.
        if descriptor(os.stat(path,follow_symlinks=False))!=now:
            raise ValueError("source name changed across consumer retirement")
    finally:
        os.close(fd)
