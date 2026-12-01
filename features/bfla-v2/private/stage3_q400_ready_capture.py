"""One read-only kernel snapshot of the actual bound child at READY."""
from contextlib import ExitStack
from dataclasses import dataclass
import os
import select

from stage3_q400_boundary_maps import MAX_MAPS, identity_from_stat, compare_snapshot, compare_required_snapshot
from stage3_q400_model_binding import FLAGS


def _read(name, parent, cap):
    fd=os.open(name,FLAGS,dir_fd=parent)
    with os.fdopen(fd,"rb") as f:
        contents=f.read(cap+1)
    if not contents or len(contents)>cap:
        raise ValueError("incomplete q400 kernel snapshot")
    return contents


@dataclass(frozen=True)
class ReadySnapshot:
    executable: tuple[int,int,int]
    maps: bytes
    known_open_model_fds: tuple


def capture_paused_child(pid, pidfd, *, model_identity, inherited_model_source_fd=None):
    """Use only from once-qualified READY callback holding exact spawn pidfd.

    This obtains kernel files (not child-authored diagnostics). The trusted
    runner still owns the phase and may only invoke it at the blocking
    boundary for its fixed child. It captures no GGUF file contents.
    """
    if type(pid) is not int or pid<=0 or type(pidfd) is not int or pidfd<3:
        raise ValueError("missing exact child identity")
    if not isinstance(model_identity, tuple) or len(model_identity)!=3 or not all(
            type(x) is int and x>=0 for x in model_identity) or model_identity[-1]==0:
        raise ValueError("missing approved model descriptor identity")
    if inherited_model_source_fd is not None and (
            type(inherited_model_source_fd) is not int or inherited_model_source_fd<3):
        raise ValueError("wrong inherited model source descriptor")
    with ExitStack() as stack:
        selfinfo=os.open("/proc/self/fdinfo",FLAGS | os.O_DIRECTORY)
        stack.callback(os.close,selfinfo)
        info=_read(str(pidfd),selfinfo,4096)
        pid_lines=[line for line in info.splitlines() if line.startswith(b"Pid:")]
        if pid_lines!=[f"Pid:\t{pid}".encode("ascii")] or select.select((pidfd,),(),(),0)[0]:
            raise ValueError("READY pidfd is not the live expected child")
        proc=os.open(f"/proc/{pid}",FLAGS | os.O_DIRECTORY)
        stack.callback(os.close,proc)
        fds=os.open("fd",FLAGS | os.O_DIRECTORY,dir_fd=proc)
        stack.callback(os.close,fds)
        fdinfo=os.open("fdinfo",FLAGS | os.O_DIRECTORY,dir_fd=proc)
        stack.callback(os.close,fdinfo)
        exe=os.stat("exe",dir_fd=proc)
        snapshot=_read("maps",proc,MAX_MAPS)
        listing=os.listdir(fds)
        if len(listing)>4096 or any(not name.isascii() or not name.isdecimal() for name in listing):
            raise ValueError("wrong bounded child descriptor listing")
        observed=[]
        source_seen=inherited_model_source_fd is None
        for name in listing:
            st=os.stat(name,dir_fd=fds)
            key=identity_from_stat(st.st_dev,st.st_ino)
            if inherited_model_source_fd is not None and name==str(inherited_model_source_fd):
                if key!=model_identity:
                    raise ValueError("inherited model source fd identity changed")
                source_seen=True
                continue
            if key==model_identity:
                observed.append((key,_read(name,fdinfo,4096)))
        if not source_seen:
            raise ValueError("inherited model source fd absent at READY")
        if select.select((pidfd,),(),(),0)[0]:
            raise ValueError("READY child disappeared during kernel snapshot")
        return ReadySnapshot(identity_from_stat(exe.st_dev,exe.st_ino),
                             snapshot,tuple(observed))


def verify_known_mappings(snapshot, *, executable, approved_exec_files, model, size):
    if snapshot.executable!=executable:
        raise ValueError("kernel child executable differs from approved file")
    compare_snapshot(snapshot.maps,executable=executable,approved_exec_files=approved_exec_files,
                     model=model,size=size,model_fds=snapshot.known_open_model_fds)


def verify_required_mappings(snapshot, *, executable, required_exec_files, model, size):
    """One READY scoped check, explicitly not the strict runtime digest."""
    if snapshot.executable!=executable:
        raise ValueError("kernel child executable differs from approved file")
    return compare_required_snapshot(snapshot.maps,executable=executable,
                                    required_exec_files=required_exec_files,model=model,
                                    size=size,model_fds=snapshot.known_open_model_fds)
