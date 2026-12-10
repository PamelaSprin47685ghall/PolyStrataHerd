"""Private names for exact native session archives; canonical Wiki lives elsewhere."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile


def token_digest(ids):
    digest = hashlib.sha256()
    for token in ids:
        if type(token) is not int or not 0 <= token <= 0x7fff_ffff:
            raise ValueError("invalid native token ID")
        digest.update(struct.pack("<I", token))
    return digest.hexdigest()


class Archives:
    """One trusted process owns the directory; engine SAVE writes only inside it."""

    def __init__(self, root, engine_identity, *, max_bytes=4 * 1024**3):
        root = Path(root).absolute()
        if any(c.isspace() or c == "\x00" for c in str(root)):
            raise ValueError("native archive path must not contain whitespace or NUL")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        meta = root.lstat()
        if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            raise ValueError("archive directory must be private and owned by this process user")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("archive limit must be a positive byte count")
        self.root = root
        self.max_bytes = max_bytes
        # The launcher must supply the complete measured engine, weights, template
        # and inference-configuration identity. Do not use a model name as identity.
        if not isinstance(engine_identity, dict) or set(engine_identity) != {
            "engine", "weights", "renderer", "config"
        } or any(not isinstance(d, str) or len(d) != 64 or
                 any(c not in "0123456789abcdef" for c in d) for d in engine_identity.values()):
            raise ValueError("four SHA-256 digests are required for native state identity")
        self.engine_identity = dict(engine_identity)

    def path(self, namespace, revision, tokens):
        # None is a disjoint domain for validated immutable token prefixes.
        # Unlike a full Wiki snapshot, an exact prefix can survive a revision.
        valid_revision = revision is None or (type(revision) is int and revision >= 0)
        if not isinstance(namespace, str) or not namespace or not valid_revision:
            raise ValueError("archive owner and valid revision required")
        if not tokens:
            raise ValueError("archive prefix cannot be empty")
        key = json.dumps([1, self.engine_identity, namespace, revision, len(tokens),
                          token_digest(tokens)], sort_keys=True, separators=(",", ":"))
        return self.root / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".state")

    def get(self, namespace, revision, tokens):
        path = self.path(namespace, revision, tokens)
        try:
            meta = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077 or not meta.st_size:
            return None
        return path

    def _make_room(self, target, added):
        if added > self.max_bytes:
            raise ValueError("native archive exceeds local cache limit")
        entries = []
        used = added
        for path in self.root.glob("*.state"):
            if path == target or len(path.stem) != 64 or any(c not in "0123456789abcdef" for c in path.stem):
                continue
            try:
                meta = path.lstat()
            except FileNotFoundError:
                continue
            if (stat.S_ISREG(meta.st_mode) and meta.st_uid == os.getuid()
                    and not meta.st_mode & 0o077):
                entries.append((meta.st_mtime_ns, path, meta.st_size))
                used += meta.st_size
        for _, path, size in sorted(entries):
            if used <= self.max_bytes:
                break
            path.unlink(missing_ok=True)
            used -= size

    def save(self, namespace, revision, tokens, writer):
        path = self.path(namespace, revision, tokens)
        with tempfile.TemporaryDirectory(prefix="write-", dir=self.root) as tmp:
            staging = Path(tmp) / "native.state"
            receipt = writer(staging)
            meta = staging.lstat()
            if (not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077 or
                    meta.st_uid != os.getuid() or receipt["tokens"] != len(tokens) or
                    receipt["bytes"] != meta.st_size or not meta.st_size):
                raise ValueError("native SAVE receipt did not match the requested archive")
            with staging.open("rb") as file:
                os.fsync(file.fileno())
            self._make_room(path, meta.st_size)
            os.replace(staging, path)
            fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return path
