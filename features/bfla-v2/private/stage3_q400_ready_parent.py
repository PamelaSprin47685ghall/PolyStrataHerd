"""Parent end of a fixed two-pipe READY/continue rendezvous; never spawns."""
from contextlib import ExitStack, contextmanager
import os
import select
import time

READY_ENV = "BFLA_Q400_READY_FD"
CONTINUE_ENV = "BFLA_Q400_CONTINUE_FD"


class Rendezvous:
    def __init__(self, stack, ready_r, ready_w, cont_r, cont_w, deadline):
        self._stack = stack
        self._fds = {"ready_r": ready_r, "ready_w": ready_w, "cont_r": cont_r,
                     "cont_w": cont_w}
        self._deadline = deadline
        self._pid = self._pidfd = None
        self._phase = "new"
        self._stack.callback(self._close_all)

    def _close(self, role):
        fd=self._fds.pop(role,None)
        if fd is not None:
            os.close(fd)

    def _close_all(self):
        for role in tuple(self._fds):
            self._close(role)

    def child_pipes(self):
        if self._phase!="new":
            raise ValueError("child pipes already consumed")
        r,c=(self._fds[x] for x in ("ready_w","cont_r"))
        return ((r,c), {READY_ENV:str(r),CONTINUE_ENV:str(c)})

    def bind_spawn(self, trusted_pid):
        """Call immediately after trusted fixed spawn, before any wait."""
        if (self._phase!="new" or type(trusted_pid) is not int or trusted_pid<=0
                or time.monotonic()>=self._deadline):
            raise ValueError("missing one timely fixed child PID")
        self._close("ready_w")
        self._close("cont_r")
        self._pidfd=os.pidfd_open(trusted_pid,0)
        self._fds["pidfd"]=self._pidfd
        self._pid=trusted_pid
        self._phase="bound"

    def _remaining(self):
        remaining=self._deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError("q400 one-shot READY deadline")
        return remaining

    def await_and_inspect(self, bounded_inspector):
        """Observe READY pipe EOF then inspect once before releasing child.

        A trusted inspector receives the actual spawn PID and pidfd; it
        must do only its own bounded acquisition and reject unexpected
        identities. Returning is not evidence unless it validated the
        independently approved snapshot. This helper cannot preempt an
        inspector blocking in a syscall, but refuses over-deadline release.
        """
        if self._phase!="bound":
            raise ValueError("not a fresh bound READY rendezvous")
        self._phase="observing"
        r=self._fds["ready_r"]
        data=b""
        while True:
            available,_,_=select.select((r,self._pidfd),(),(),self._remaining())
            if self._pidfd in available:
                raise ValueError("q400 child exited before approved release")
            if r not in available:
                raise TimeoutError("q400 one-shot READY deadline")
            piece=os.read(r,2)
            if not piece:
                break
            data+=piece
            if data!=b"R":
                raise ValueError("q400 READY protocol is not one exact byte")
        self._close("ready_r")
        if data!=b"R":
            raise ValueError("q400 READY absent before pipe close")
        out=bounded_inspector(self._pid,self._pidfd)
        self._remaining()
        # One liveness check at the release boundary, not periodic polling.
        if select.select((self._pidfd,),(),(),0)[0]:
            raise ValueError("q400 child exited during boundary inspection")
        self._phase="qualified"
        return out

    def release(self):
        if self._phase!="qualified":
            raise ValueError("cannot release before one qualified READY inspection")
        self._remaining()
        self._phase="released"
        try:
            if os.write(self._fds["cont_w"],b"C")!=1:
                raise OSError("short q400 continue write")
        finally:
            self._close("cont_w")


@contextmanager
def prepare_ready(*, timeout_seconds):
    """Own only parent-side rendezvous; caller always reaps its exact child."""
    if type(timeout_seconds) not in (int,float) or not 0<timeout_seconds<=600:
        raise ValueError("READY deadline must be positive and bounded")
    with ExitStack() as stack:
        ready_r,ready_w=os.pipe2(os.O_CLOEXEC)
        try:
            cont_r,cont_w=os.pipe2(os.O_CLOEXEC)
        except BaseException:
            os.close(ready_r)
            os.close(ready_w)
            raise
        yield Rendezvous(stack,ready_r,ready_w,cont_r,cont_w,time.monotonic()+timeout_seconds)
