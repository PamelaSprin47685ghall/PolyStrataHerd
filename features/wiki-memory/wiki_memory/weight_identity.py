"""Archive identity for the exact ordered GGUF set opened by native Shards."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat


def _fingerprint(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def identity(path, metadata):
    """Use split.count from the first file, not directory or filename guesses."""
    path=Path(path).resolve(strict=True)
    before=_fingerprint(path.stat())
    root=metadata(path)
    count=root.get("split.count",1)
    first=root.get("split.no",0)
    if type(count) is not int or not 1<=count<=99999 or type(first) is not int or first!=0:
        raise ValueError("invalid GGUF split metadata or non-first GGUF path")
    suffix=f"-00001-of-{count:05d}.gguf"
    names=(path,)
    if count>1:
        if not path.name.endswith(suffix):
            raise ValueError("GGUF first shard name disagrees with split.count")
        stem=path.name[:-len(suffix)]
        names=tuple(path.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1,count+1))
    records=[]
    observed=[]
    for i, shard in enumerate(names):
        with shard.open("rb") as f:
            import os
            st=os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("GGUF shard is not a regular file")
            mark=_fingerprint(st)
            if i==0 and mark!=before:
                raise ValueError("GGUF first shard changed after header read")
            if i:
                md=metadata(shard)
                if (type(md.get("split.no")) is not int or md["split.no"]!=i
                        or type(md.get("split.count")) is not int or md["split.count"]!=count):
                    raise ValueError("GGUF sibling metadata disagrees with first shard")
            digest=hashlib.file_digest(f,"sha256").hexdigest()
            if _fingerprint(os.fstat(f.fileno()))!=mark:
                raise ValueError("GGUF shard changed during hashing")
        observed.append(mark)
        records.append([i,st.st_size,digest])
    if any(_fingerprint(p.stat())!=m for p,m in zip(names,observed,strict=True)):
        raise ValueError("GGUF weights were replaced during set identification")
    # Keep the existing validated single-file cache identity. Split sets are
    # domain separated and ordered exactly as in the pinned native loader.
    if len(records)==1:
        return records[0][2]
    payload=json.dumps(records,separators=(",",":")).encode()
    return hashlib.sha256(b"poly-wiki-gguf-shards-v1\0"+payload).hexdigest()
