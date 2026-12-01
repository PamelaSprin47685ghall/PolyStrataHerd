"""Validate bounded read-only snapshots from one trusted paused q400 child.

No proc reads, PID discovery, process launch, barrier, or qualified evidence
is provided by this parser. Its caller must bind snapshots to the actual
supervised child while that child is stopped at the approved boundary.
"""
from dataclasses import dataclass
import os
import re

MAX_MAPS = 1 << 20
LINE = re.compile(rb"([a-f0-9]+)-([a-f0-9]+) ([r-][w-][x-][ps]) ([a-f0-9]+) "
                  rb"([a-f0-9]+):([a-f0-9]+) ([0-9]+)(?: +([^\n]*))?")
FLAGS = re.compile(rb"flags:\t([0-7]+)")


@dataclass(frozen=True)
class Mapped:
    device_inode: tuple[int,int,int]
    start: int
    end: int
    file_offset: int
    permissions: bytes
    path: bytes


def identity_from_stat(dev, ino):
    return os.major(dev), os.minor(dev), ino


def parse_maps(raw):
    if type(raw) is not bytes or not raw or len(raw)>MAX_MAPS or not raw.endswith(b"\n"):
        raise ValueError("need a complete bounded child maps snapshot")
    out = []
    high = 0
    for line in raw.splitlines():
        m = LINE.fullmatch(line)
        if m is None:
            raise ValueError("unknown child mapping shape")
        lo,hi,perm,offset,major,minor,inode,path = m.groups()
        lo,hi,offset,major,minor = (int(x,16) for x in (lo,hi,offset,major,minor))
        inode = int(inode,10)
        if not high<=lo<hi<=1<<64:
            raise ValueError("overlapping or invalid address regions")
        high = hi
        out.append(Mapped((major,minor,inode),lo,hi,offset,perm,path or b""))
    return out


def assert_fd_read_only(raw):
    if type(raw) is not bytes or not raw or len(raw)>4096 or not raw.endswith(b"\n"):
        raise ValueError("expected a bounded complete model fdinfo snapshot")
    flags = [m.group(1) for line in raw.splitlines() if (m:=FLAGS.fullmatch(line))]
    if len(flags)!=1 or int(flags[0],8)&(os.O_ACCMODE|os.O_PATH):
        raise ValueError("observed model fd is not one readable readonly descriptor")


def _compare(raw, *, executable, approved_exec_files, model, size, model_fds, exact):
    """Check file-backed exec identities and mapped model coverage.

    Identities are (hex device major, minor, decimal inode), as integers,
    from separately held approved descriptors. `model_fds` contains
    separate (identity, exact-fdinfo-bytes) captured from the child.
    This check never establishes file contents; unresolved/deleted paths
    are rejected, and non-file-backed executable pages are outside scope.
    """
    if type(size) is not int or size<=0 or executable==model or executable in approved_exec_files or model in approved_exec_files:
        raise ValueError("wrong bound image, dependency set, or model extent")
    want = {executable, *approved_exec_files}
    seen, extent, model_seen, unqualified = set(), [], False, set()
    for row in parse_maps(raw):
        key = row.device_inode
        if not key[2]:
            continue
        if b"x" in row.permissions or key==model:
            if not row.path.startswith(b"/") or row.path.endswith(b" (deleted)"):
                raise ValueError("unresolved/deleted required file mapping")
        if b"x" in row.permissions:
            if b"w" in row.permissions or (exact and key not in want):
                raise ValueError("unexpected/writable executable file mapping")
            seen.add(key)
            if key not in want:
                unqualified.add((key,row.path))
        if key==model:
            if row.permissions!=b"r--p":
                raise ValueError("model mapping not private and readonly")
            extent.append((row.file_offset,row.file_offset+row.end-row.start))
    if not want<=seen:
        raise ValueError("required executable or dependency is not mapped")
    for key, info in model_fds:
        if key==model:
            assert_fd_read_only(info)
            model_seen=True
    covered = 0
    for lo,hi in sorted(extent):
        if lo>covered:
            break
        covered=max(covered,hi)
    if not model_seen or covered<size:
        raise ValueError("model fd or full readonly mapping is absent")
    return tuple(sorted(unqualified))


def compare_snapshot(raw, *, executable, approved_exec_files, model, size, model_fds):
    """Require the exact approved file-backed executable set at this instant."""
    _compare(raw,executable=executable,approved_exec_files=approved_exec_files,
             model=model,size=size,model_fds=model_fds,exact=True)


def compare_required_snapshot(raw, *, executable, required_exec_files, model, size, model_fds):
    """Scoped READY validation; return other mapped file identities as unqualified."""
    return _compare(raw,executable=executable,approved_exec_files=required_exec_files,
                    model=model,size=size,model_fds=model_fds,exact=False)
