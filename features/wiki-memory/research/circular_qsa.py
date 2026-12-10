"""Circular initialization attention with page-stable sparse neighborhoods."""
from dataclasses import dataclass
import heapq
import numpy as np

from qsa_edit import rotate


@dataclass(frozen=True)
class Neighborhood:
    blocks: tuple[tuple[int, ...], ...]
    tail: tuple[int, ...]


def partition(page_lengths, ratio):
    if (type(ratio) is not int or ratio<1 or not page_lengths or
            any(type(n) is not int or n<1 for n in page_lengths)):
        raise ValueError("invalid circular QSA pages")
    offset=0
    complete=[]
    tail=[]
    for n in page_lengths:
        end=offset+n//ratio*ratio
        complete.extend(tuple(range(row,row+ratio)) for row in range(offset,end,ratio))
        tail.extend(range(end,offset+n))
        offset+=n
    return Neighborhood(tuple(complete),tuple(tail))


def prefill(q,k,v,*, page_lengths, rotary,theta,scale,ratio=4,top_blocks=512,
            index_query=None,index_key=None,index_norm=None,eps=1e-5,block_ids=None):
    """Attention rows in cycle order; ring distance is (query-key) modulo N.

    Projections enter before any position rotation (Q and K already
    head-normalized). Complete index blocks are page-local, making arbitrary
    whole-page rotations preserve the partition. Incomplete tails are kept.
    A stable logical block ID breaks ties without introducing a cycle origin.
    """
    q,k,v=[np.asarray(a,dtype=np.float64) for a in (q,k,v)]
    page_lengths=tuple(page_lengths)
    if (q.ndim!=3 or k.ndim!=3 or k.shape!=v.shape or not all(q.shape) or not all(k.shape)
            or len(q)!=len(k) or sum(page_lengths)!=len(q) or q.shape[-1]!=k.shape[-1]
            or q.shape[1]%k.shape[1] or type(top_blocks) is not int or top_blocks<1
            or not np.isfinite(scale) or scale<=0
            or not all(np.isfinite(a).all() for a in (q,k,v))):
        raise ValueError("invalid circular attention geometry")
    neighborhood=partition(page_lengths,ratio)
    count=len(neighborhood.blocks)
    sparse=count>top_blocks
    if sparse:
        iq,ik,w=[np.asarray(a,dtype=np.float64) for a in (index_query,index_key,index_norm)]
        if (iq.ndim!=3 or ik.ndim!=2 or len(iq)!=len(q) or len(ik)!=len(q)
                or iq.shape[-1]!=ik.shape[-1] or w.shape!=ik.shape[1:] or not all(iq.shape)
                or not all(np.isfinite(a).all() for a in (iq,ik,w))
                or block_ids is None or len(block_ids)!=count or len(set(block_ids))!=count
                or any(not isinstance(i,str) for i in block_ids) or not np.isfinite(eps) or eps<=0):
            raise ValueError("invalid circular QSA index")
        blocks=neighborhood.blocks
        first=np.asarray([block[0] for block in blocks],dtype=np.int64)
        pool=np.stack([ik[list(block)].mean(axis=0) for block in blocks])
        pool=pool*w/np.sqrt(np.mean(pool**2,axis=-1,keepdims=True)+eps)
    n,h,d=q.shape
    out=np.empty_like(q)
    gqa=np.arange(h)//(h//k.shape[1])
    for pos in range(n):
        positions=np.arange(n,dtype=np.int64)
        if sparse:
            relative=-((pos-first)%n)
            index=rotate(pool,relative,n_rot=rotary,theta_scale=theta)
            scores=np.maximum(index @ iq[pos].T,0).sum(axis=-1)/np.sqrt(index.shape[-1])
            winners=heapq.nsmallest(top_blocks,range(len(scores)),key=lambda i:(-scores[i],block_ids[i]))
            positions=np.asarray(sorted(row for i in winners for row in blocks[i])+
                                 list(neighborhood.tail),dtype=np.int64)
        # Fixed summation order relative to the query. A physical cycle
        # rotation otherwise changes floating-point reduction order, which
        # can tip quantization or MoE routing in a later layer.
        age=(pos-positions)%n
        order=np.argsort(age)
        positions=positions[order]
        key=k[positions][:,gqa,:]
        distance=np.repeat(-age[order],h)
        key=rotate(key.reshape(-1,d),distance,n_rot=rotary,theta_scale=theta).reshape(-1,h,d)
        score=np.einsum("rhd,hd->rh",key,q[pos])*scale
        weight=np.exp(score-score.max(axis=0))
        out[pos]=np.einsum("rh,rhd->hd",weight,v[positions][:,gqa,:])/weight.sum(axis=0)[:,None]
    return out
