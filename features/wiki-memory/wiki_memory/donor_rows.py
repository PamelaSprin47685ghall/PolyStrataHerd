"""Plan target-ordered grafts without guessing between repeated native rows."""
from .donor_span import plan as byte_donor


def _unique(haystack,needle):
    first=haystack.find(needle)
    if first<0 or haystack.find(needle,first+1)>=0:
        return None
    return first,first+len(needle)


def rows(target, interval, receipt, read_interval, base, *, payload, token_bytes, limit=128):
    """Return donors in target order and the exact missing Wiki token IDs.

    Source offsets are relative to the exported suffix. Repair rows follow the
    real rendered receipt in that artifact; they never affect its saved state.
    """
    left,right=interval
    start,stop=read_interval
    if not (0<=left<=right<=len(target) and 0<=base<=start<=stop<=len(receipt)):
        raise ValueError("invalid native donor scope")
    wanted=tuple(target[left:right])
    if not wanted:
        return (),()
    witness=tuple(receipt[start:stop])
    for_search=range(len(witness)-len(wanted)+1)
    exact=[j for j in for_search if witness[j:j+len(wanted)]==wanted]
    if len(exact)==1:
        return ((start+exact[0]-base,len(wanted)),),()
    spans=[]
    missing=[]
    # Restrict byte evidence to the exact canonical page and verified donor
    # read, never to the full Wiki or an arbitrary copy of replacement text.
    tlo,thi=payload[0]
    t=target[tlo:thi]
    needle=payload[1]
    tp=_unique(b"".join(map(token_bytes,t)),needle) if needle else None
    sp=_unique(b"".join(map(token_bytes,witness)),needle) if needle else None
    shared=None
    if tp is not None and sp is not None:
        match=byte_donor(t,witness,tp,sp,token_bytes).reuse
        if match is not None:
            i,j,n=tlo+match.target,start+match.source,match.count
            lo,hi=max(i,left),min(i+n,right)
            if lo<hi:
                shared=lo,hi,j+lo-i-base

    def repair(lo,hi):
        if lo<hi:
            spans.append((len(receipt)-base+len(missing),hi-lo))
            missing.extend(target[lo:hi])

    if shared is None:
        repair(left,right)
    else:
        lo,hi,source=shared
        repair(left,lo)
        spans.append((source,hi-lo))
        repair(hi,right)
    if len(missing)>limit:
        raise ValueError("local Wiki token repair exceeds the seam bound")
    return tuple(spans),tuple(missing)
