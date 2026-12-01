"""Private, read-only q400 model admission using an already streamed SHA pin.

No model parsing, mapped-loader claim, launch, or fallback rehash.
"""
from contextlib import contextmanager, ExitStack
import ctypes
import json
import os
import stat
import struct
from pathlib import Path

from stage3_q400_same_run import is_pin, object_json, pinned, sha

SCHEMA = "bfla-q400-stable-single-model-v1"
FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
DESCRIPTOR = ("st_dev", "st_ino", "st_size", "st_mode", "st_uid", "st_gid",
              "st_nlink", "st_mtime_ns", "st_ctime_ns")


def descriptor(s):
    return {k: getattr(s, k) for k in DESCRIPTOR}


def descriptor_sha(d):
    return sha(json.dumps(d, sort_keys=True, separators=(",", ":")).encode("ascii"))


class _Watch:
    # Writes, final-close on write, chmod, moves, create, delete, and
    # self namespace changes, but not read-only opens or close events.
    CHANGE = 0x0FCE
    EVENT = struct.Struct("iIII")

    def __init__(self, parent, name, stack):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes = (ctypes.c_int,)
        libc.inotify_add_watch.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32)
        self.fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "cannot create model watch")
        stack.callback(os.close, self.fd)
        self.wd = libc.inotify_add_watch(self.fd, os.fsencode(f"/proc/self/fd/{parent}"), self.CHANGE)
        if self.wd < 0:
            raise OSError(ctypes.get_errno(), "cannot watch model directory")
        self.name = os.fsencode(name)

    def check(self):
        # Drain once at check boundaries, not a poll. Empty names include
        # watch loss/overflow or a self event; fail closed for them.
        while True:
            try:
                data = os.read(self.fd, 65536)
            except BlockingIOError:
                return
            for offset in self._offsets(data):
                wd, _, _, size = self.EVENT.unpack_from(data, offset)
                start = offset + self.EVENT.size
                name = data[start:start + size].partition(b"\x00")[0]
                if wd != self.wd or not name or name == self.name:
                    raise ValueError("model namespace or write watch changed")

    @classmethod
    def _offsets(cls, data):
        offset = 0
        while offset < len(data):
            if len(data) - offset < cls.EVENT.size:
                raise ValueError("incomplete model watch header")
            _, _, _, size = cls.EVENT.unpack_from(data, offset)
            end = offset + cls.EVENT.size + size
            if end > len(data):
                raise ValueError("incomplete model watch event")
            yield offset
            offset = end


@contextmanager
def borrow(path, *, prior_record, prior_pin, approved_model_pin):
    """Yield (anchored pathname, inherited directory fd, descriptor SHA).

    The trusted earlier receipt must have streamed the whole single GGUF
    and independently established there are no derived shard files.
    Caller must not treat the yielded values as accepted until normal
    context exit. Consume this pathname only with a fixed trusted reader
    and under the same-user/private filesystem assumptions.
    """
    if not is_pin(approved_model_pin) or type(prior_record) is not bytes or len(prior_record) > 16384:
        raise ValueError("missing independently approved bounded model evidence")
    pinned(prior_record, prior_pin, "prior model receipt")
    doc = object_json(prior_record, {"schema", "model_sha256", "split_count", "descriptor"}, "model receipt")
    d = doc["descriptor"]
    if (doc["schema"] != SCHEMA or doc["model_sha256"] != approved_model_pin
            or type(doc["split_count"]) is not int or doc["split_count"] != 1
            or type(d) is not dict or set(d) != set(DESCRIPTOR)
            or any(type(x) is not int for x in d.values())):
        raise ValueError("prior model receipt does not qualify the exact single GGUF")
    path = Path(path)
    name = path.name
    if not name.endswith(".gguf") or name.startswith("-") or "\r" in name or "\n" in name:
        raise ValueError("expected fixed model GGUF basename")
    with ExitStack() as stack:
        parent = os.open(path.parent, FLAGS | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        dir_stat = os.fstat(parent)
        if dir_stat.st_uid not in (os.getuid(), 0) or dir_stat.st_mode & 0o022:
            raise ValueError("untrusted model parent")
        watch = _Watch(parent, name, stack)
        file = os.open(name, FLAGS, dir_fd=parent)
        stack.callback(os.close, file)
        if not stat.S_ISREG(d["st_mode"]) or d["st_size"] <= 0 or d["st_mode"] & 0o022:
            raise ValueError("unexpected model type, permission, or extent")

        def check():
            watch.check()
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if descriptor(os.fstat(file)) != d or descriptor(current) != d:
                raise ValueError("model differs from independently streamed descriptor")
            watch.check()

        check()
        yield f"/proc/self/fd/{parent}/{name}", parent, descriptor_sha(d)
        check()
