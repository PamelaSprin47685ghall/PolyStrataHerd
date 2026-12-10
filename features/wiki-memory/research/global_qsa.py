"""Sharded Qwen4 index selection using absolute, not resident, row addresses."""
from dataclasses import dataclass
import heapq
from math import sqrt

import numpy as np


@dataclass(frozen=True)
class IndexShard:
    """Consecutive complete pooled blocks in the same logical snapshot."""
    first_block: int
    pooled: np.ndarray
    visible: np.ndarray | None = None  # optional tombstone mask before ranking


def select(query, shards, *, visible_rows, ratio, top_blocks, chunk=4096, ordered=False):
    """Return shortlisted absolute rows in native ordering, followed by raw tail.

    Each shard may live in a separate mmap/file. Only its local winners enter
    the global heap; a local loser cannot be a global winner. The host uses
    Qwen's exact score formula, not a byte-for-byte CUDA reduction oracle.
    """
    query = np.asarray(query,dtype=np.float32)
    if (query.ndim!=2 or not all(query.shape) or not np.isfinite(query).all()
            or any(type(v) is not int for v in (visible_rows,ratio,top_blocks,chunk))
            or visible_rows<0 or min(ratio,top_blocks,chunk)<1):
        raise ValueError("invalid QSA shortlist")
    complete, remainder = divmod(visible_rows,ratio)
    scale = np.float32(1/sqrt(query.shape[1]))
    heap=[]
    last=0
    for shard in shards if ordered else sorted(shards,key=lambda x:x.first_block):
        if type(shard.first_block) is not int or shard.first_block<last:
            raise ValueError("overlapping or invalid QSA shard")
        if shard.pooled.ndim!=2 or shard.pooled.shape[1]!=query.shape[1]:
            raise ValueError("QSA shard projection geometry")
        n=len(shard.pooled)
        mask=None if shard.visible is None else np.asarray(shard.visible)
        if mask is not None and (mask.dtype!=np.bool_ or mask.shape!=(n,)):
            raise ValueError("invalid QSA visibility mask")
        last=shard.first_block+n
        for off in range(0,min(n,max(0,complete-shard.first_block)),chunk):
            length=min(chunk,n-off,complete-shard.first_block-off)
            positions=np.arange(off,off+length,dtype=np.int64)
            if mask is not None:
                positions=positions[mask[positions]]
            if not len(positions):
                continue
            index=np.asarray(shard.pooled[positions],dtype=np.float32)
            scores=np.maximum(index @ query.T,0).sum(axis=-1,dtype=np.float32)*scale
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite live QSA score")
            winners = np.lexsort((positions,-scores))[:top_blocks]
            for i in winners:
                item=(float(scores[i]),-(shard.first_block+int(positions[i])))
                if len(heap)<top_blocks:
                    heapq.heappush(heap,item)
                elif item>heap[0]:
                    heapq.heapreplace(heap,item)
    chosen=sorted(-negative for _,negative in heap)
    return tuple(row for b in chosen for row in range(b*ratio,(b+1)*ratio)) + \
           tuple(range(complete*ratio,complete*ratio+remainder))
