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
    model_image: str | None = None


class Store:
    def __init__(self, path: Path):
        self.path = path
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki (
                namespace TEXT PRIMARY KEY, revision INTEGER NOT NULL, pages TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki_model (
                namespace TEXT PRIMARY KEY, revision INTEGER NOT NULL, image TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS wiki_operations (
                namespace TEXT NOT NULL, revision INTEGER NOT NULL,
                idx INTEGER NOT NULL, operation TEXT NOT NULL, page_key TEXT NOT NULL,
                PRIMARY KEY (namespace,revision,idx)
            )""")

    def connect(self):
        return sqlite3.connect(self.path, isolation_level=None, timeout=10)

    def read(self, namespace: str) -> Snapshot:
        with closing(self.connect()) as db:
            row = db.execute(
                """SELECT wiki.revision, wiki.pages, wiki_model.image
                FROM wiki LEFT JOIN wiki_model ON wiki.namespace=wiki_model.namespace
                AND wiki.revision=wiki_model.revision WHERE wiki.namespace=?""", (namespace,)
            ).fetchone()
        return Snapshot(row[0], json.loads(row[1]), row[2]) if row else Snapshot(0, {})

    def commit(self, namespace: str, original: Snapshot, pages: dict[str, str], *,
               model_image: str | None = None, audit=()):
        """Publish text and the prepared immutable image pointer together.

        The caller must durably stage and validate the content-addressed image
        before passing its digest here. The SQL transaction makes only the
        winning, revision-matched pointer visible; readers never observe new
        text with older model bytes. A text-only commit invalidates the image.
        """
        changed = tuple(pages.items()) != tuple(original.pages.items())
        if model_image is not None and (not isinstance(model_image, str)
                or len(model_image) != 64 or any(c not in "0123456789abcdef" for c in model_image)):
            raise ValueError("model image must be a SHA-256 digest")
        audit=tuple(audit)
        if audit and (not changed or model_image is None or any(
                op not in ("create","replace","delete") or not isinstance(page,str) or not page
                for op,page in audit)):
            raise ValueError("invalid native Wiki mutation journal")
        if not changed and model_image is None:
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
            current_image = db.execute(
                "SELECT image FROM wiki_model WHERE namespace=? AND revision=?",
                (namespace, revision),
            ).fetchone()
            if (current_image[0] if current_image else None) != original.model_image:
                raise Conflict("Wiki model image changed concurrently; start a fresh request")
            revision += int(changed)
            db.execute(
                """INSERT INTO wiki (namespace, revision, pages) VALUES (?, ?, ?)
                   ON CONFLICT(namespace) DO UPDATE SET
                   revision=excluded.revision, pages=excluded.pages""",
                (namespace, revision, payload),
            )
            if model_image is None:
                db.execute("DELETE FROM wiki_model WHERE namespace=?", (namespace,))
            else:
                db.execute(
                    """INSERT INTO wiki_model (namespace, revision, image) VALUES (?, ?, ?)
                    ON CONFLICT(namespace) DO UPDATE SET revision=excluded.revision, image=excluded.image""",
                    (namespace, revision, model_image),
                )
            for i,(op,page) in enumerate(audit):
                # The durable audit records operation and key, not deleted
                # text, model output, or user chat transcripts.
                page_key=hashlib.sha256(
                    b"poly-wiki-page-key\0"+namespace.encode()+b"\0"+page.encode()).hexdigest()
                db.execute("INSERT INTO wiki_operations VALUES (?,?,?,?,?)",
                           (namespace,revision,i,op,page_key))
            db.commit()

    def audit(self,namespace,revision):
        with closing(self.connect()) as db:
            return tuple(db.execute(
                """SELECT operation,page_key FROM wiki_operations
                WHERE namespace=? AND revision=? ORDER BY idx""",(namespace,revision)))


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
