"""Authoritative Wiki state. Model caches are never authoritative."""
from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


class Conflict(RuntimeError):
    """The Wiki changed after this request's snapshot."""


@dataclass
class Snapshot:
    revision: int
    pages: dict[str, str]


class Store:
    def __init__(self, path: Path):
        self.path = path
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki (
                namespace TEXT PRIMARY KEY, revision INTEGER NOT NULL, pages TEXT NOT NULL
            )""")

    def connect(self):
        return sqlite3.connect(self.path, isolation_level=None, timeout=10)

    def read(self, namespace: str) -> Snapshot:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT revision, pages FROM wiki WHERE namespace=?", (namespace,)
            ).fetchone()
        return Snapshot(row[0], json.loads(row[1])) if row else Snapshot(0, {})

    def commit(self, namespace: str, original: Snapshot, pages: dict[str, str]):
        if pages == original.pages:
            return
        payload = json.dumps(pages, ensure_ascii=False, separators=(",", ":"))  # retain insertion order
        if len(payload.encode()) > 2 * 1024 * 1024:
            raise ValueError("Wiki exceeds the reference backend's 2 MiB cap")
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision FROM wiki WHERE namespace=?", (namespace,)
            ).fetchone()
            revision = row[0] if row else 0
            if revision != original.revision:
                raise Conflict("Wiki changed concurrently; start a fresh request")
            db.execute(
                """INSERT INTO wiki (namespace, revision, pages) VALUES (?, ?, ?)
                   ON CONFLICT(namespace) DO UPDATE SET
                   revision=excluded.revision, pages=excluded.pages""",
                (namespace, revision + 1, payload),
            )
            db.commit()


class Keys:
    """Pre-provisioned SHA-256 digests of high-entropy API keys -> memory IDs."""

    def __init__(self, mapping: dict[str, str]):
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("provide a nonempty key map")
        for digest, namespace in mapping.items():
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("key map entries must be lowercase SHA-256 hex digests")
            if not isinstance(namespace, str) or not namespace or len(namespace) > 200:
                raise ValueError("invalid memory ID")
        self.mapping = dict(mapping)

    def resolve(self, header: str) -> str | None:
        kind, _, key = header.partition(" ")
        if kind.lower() != "bearer" or not key or len(key) > 1024:
            return None
        digest = hashlib.sha256(key.encode()).hexdigest()
        return next((ns for d, ns in self.mapping.items() if hmac.compare_digest(d, digest)), None)
