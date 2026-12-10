"""Byte-anchored donor planning; no guessing a repeated replacement span."""
from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class Transfer:
    """A contiguous native receipt range for a contiguous revised Wiki range."""
    target: int
    source: int
    count: int


@dataclass(frozen=True)
class Donor:
    reuse: Transfer | None
    local_prefix: tuple[int,...]
    local_suffix: tuple[int,...]


def _interval(ids, token_bytes, span):
    pieces=[token_bytes(t) for t in ids]
    if any(not isinstance(b,bytes) or not b for b in pieces):
        raise ValueError("invalid native token byte mapping")
    ends=list(accumulate((0,*(len(b) for b in pieces))))
    low,high=span
    if (type(low) is not int or type(high) is not int or not 0<=low<=high<=ends[-1]):
        raise ValueError("donor byte span outside rendered input")
    return ends,pieces


def plan(target, receipt, target_span, receipt_span, token_bytes):
    """Reuse the maximal run of identically placed token IDs within both spans.

    Spans are byte offsets in the *final* rendered sequences, not Unicode
    indices, nor the first raw-text match. Actual serialization must give
    identical bytes inside the marked payload (otherwise donor is invalid).
    Exposes boundary-only clips explicitly; callers must locally encode
    those token rows before publication, never silently graft wrong IDs.
    """
    target,receipt=tuple(target),tuple(receipt)
    t,tp=_interval(target,token_bytes,target_span)
    s,sp=_interval(receipt,token_bytes,receipt_span)
    tl,th=target_span
    sl,sh=receipt_span
    if b"".join(tp)[tl:th]!=b"".join(sp)[sl:sh]:
        raise ValueError("rendered Wiki and maintenance payload bytes differ")
    if tl==th:
        return Donor(None,(),())
    # Include any target row touched by payload. A subword crossing one
    # edge cannot be donated even if some of its bytes are in the payload.
    changed=[i for i in range(len(target)) if tl<t[i+1] and t[i]<th]
    if not changed:
        return Donor(None,(),())
    from_source={a-sl:(j,b-sl) for j,(a,b) in enumerate(zip(s[:-1],s[1:],strict=True))
                 if sl<=a<b<=sh}
    runs=[]
    for i in changed:
        src=from_source.get(t[i]-tl)
        if (src is None or t[i]<tl or t[i+1]>th or
                src[1]!=t[i+1]-tl or target[i]!=receipt[src[0]]):
            continue
        j,_=src
        if runs and runs[-1].target+runs[-1].count==i and runs[-1].source+runs[-1].count==j:
            last=runs[-1]
            runs[-1]=Transfer(last.target,last.source,last.count+1)
        else:
            runs.append(Transfer(i,j,1))
    first,last=changed[0],changed[-1]+1
    if not runs:
        return Donor(None,target[first:last],())
    best=max(runs,key=lambda r:r.count)
    return Donor(best,target[first:best.target],target[best.target+best.count:last])
