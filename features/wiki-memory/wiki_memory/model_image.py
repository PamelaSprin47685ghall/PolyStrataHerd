"""Immutable model images beneath the authoritative SQLite Wiki revision."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .row_map import Layout


HEX = re.compile(r"[a-f0-9]{64}")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def key(value):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError("invalid model object digest")
    return value


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False).encode()


@dataclass(frozen=True)
class PageData:
    rows: int
    kv: str
    index: str


@dataclass(frozen=True)
class ModelImage:
    layout: Layout
    pages: dict[str, PageData]
    recurrent: str
    token_digest: str
    model: str
    revision: int
    raw_tail: str | None = None


class Images:
    """Stage private immutable objects before publishing a SQLite pointer.

    A read validates actual bytes and per-key/model/revision binding before
    giving an object to the engine. Unreferenced blobs from crashed writers
    are safe; collection must coordinate with SQLite and live readers.
    """

    def __init__(self, path: Path, namespace: str, *, blob_limit=1 << 35):
        self.base = Path(path)
        if not isinstance(namespace,str) or not namespace or not isinstance(blob_limit,int) or blob_limit < 1:
            raise ValueError("invalid model image depot configuration")
        self.base.mkdir(mode=0o700,parents=True,exist_ok=True)
        self._private(self.base)
        self.scope = digest(b"poly-wiki-image-owner\0" + namespace.encode())
        self.root = self.base/self.scope
        self.root.mkdir(mode=0o700,exist_ok=True)
        self._private(self.root)
        self.limit=blob_limit
        self._sync(self.base)

    @staticmethod
    def _private(path):
        st=path.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
            raise ValueError("model image depot must be owned and private")

    @staticmethod
    def _sync(path):
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @contextmanager
    def open(self, sha, *, size=None):
        fd=os.open(self.root/key(sha),os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o277
                    or not 1<=st.st_size<=self.limit or (size is not None and st.st_size!=size)
                    or hashlib.file_digest(f,"sha256").hexdigest()!=sha):
                raise ValueError("corrupt or incorrectly bound Wiki object")
            f.seek(0)
            yield f

    def put(self, source):
        """One external stream, one identity, never replace an existing object."""
        h=hashlib.sha256()
        fd,tmp=tempfile.mkstemp(prefix=".stage-",dir=self.root)
        total=0
        try:
            with os.fdopen(fd,"wb") as f:
                while data:=source.read(1<<20):
                    total+=len(data)
                    if total>self.limit:
                        raise ValueError("model image object exceeds configured bound")
                    h.update(data)
                    f.write(data)
                if not total:
                    raise ValueError("empty model image object")
                f.flush()
                os.fchmod(f.fileno(),0o400)
                os.fsync(f.fileno())
            name=h.hexdigest()
            try:
                os.link(tmp,self.root/name,follow_symlinks=False)
            except FileExistsError:
                with self.open(name,size=total):
                    pass
            self._sync(self.root)
            return name
        finally:
            Path(tmp).unlink(missing_ok=True)

    def put_bytes(self,data):
        return self.put(io.BytesIO(data))

    def seal(self, image:ModelImage):
        if type(image.revision) is not int or image.revision<0:
            raise ValueError("invalid Wiki image revision")
        pages = {}
        for page_id, page in image.pages.items():
            entry = [page.rows,key(page.kv),key(page.index)]
            if type(page.rows) is not int or page.rows < 1 or key(page_id) != digest(canonical(entry)):
                raise ValueError("physical page identity must bind exact objects and length")
            pages[page_id]=entry
        # Ensures no missing/surplus physical pages and no stale span offsets.
        if set(pages)!={span.artifact for span in image.layout.spans}:
            raise ValueError("durable image must bind precisely its reachable pages")
        if Layout.from_manifest(image.layout.manifest(), {p:x[0] for p,x in pages.items()}) != image.layout:
            raise ValueError("invalid Wiki image layout")
        referenced = {key(image.recurrent)} | {v for entry in pages.values() for v in entry[1:]}
        if image.raw_tail is not None:
            referenced.add(key(image.raw_tail))
        for sha in referenced:
            with self.open(sha):
                pass
        result=canonical({"format":1,"scope":self.scope,"revision":image.revision,
                          "model":key(image.model),"token_digest":key(image.token_digest),
                          "recurrent":image.recurrent,"raw_tail":image.raw_tail,
                          "pages":pages,"layout":image.layout.manifest()})
        if len(result)>8<<20:
            raise ValueError("oversize model image manifest")
        return self.put_bytes(result)

    def load(self, sha, *, revision, model, token_digest):
        with self.open(sha) as f:
            data=f.read((8<<20)+1)
        if len(data)>8<<20:
            raise ValueError("oversize model image manifest")
        doc=json.loads(data)
        if (not isinstance(doc,dict) or data!=canonical(doc)
                or set(doc)!={"format","scope","revision","model","token_digest","pages","recurrent","raw_tail","layout"}
                or doc["format"]!=1 or doc["scope"]!=self.scope
                or type(revision) is not int or doc["revision"]!=revision
                or doc["model"]!=key(model) or doc["token_digest"]!=key(token_digest)
                or not isinstance(doc["pages"],dict)):
            raise ValueError("Wiki model image identity does not match the request")
        pages={}
        for page_id,v in doc["pages"].items():
            if (not isinstance(v,list) or len(v)!=3 or type(v[0]) is not int or v[0]<1
                    or key(page_id)!=digest(canonical(v))):
                raise ValueError("invalid physical page binding")
            pages[page_id]=PageData(v[0],key(v[1]),key(v[2]))
        layout=Layout.from_manifest(doc["layout"],{p:v.rows for p,v in pages.items()})
        if set(pages)!={span.artifact for span in layout.spans}:
            raise ValueError("unexpected physical page in manifest")
        state=key(doc["recurrent"])
        tail=key(doc["raw_tail"]) if doc["raw_tail"] is not None else None
        objects={state} | {sha for p in pages.values() for sha in (p.kv,p.index)}
        if tail is not None:
            objects.add(tail)
        for blob in objects:
            with self.open(blob):
                pass
        return ModelImage(layout,pages,state,token_digest,model,revision,tail)
