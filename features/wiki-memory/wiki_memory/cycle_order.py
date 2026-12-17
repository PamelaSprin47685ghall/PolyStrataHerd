"""Reproducible computational origin for a cycle of stable Wiki page IDs."""
from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class CycleOrder:
    indices: tuple[int, ...]
    spans: tuple[tuple[int,int], ...]


def canonical_cycle(pages):
    """Rotate (stable page ID, token count) to a reproducible compute order.

    This does not sort the cycle or give one page special modeling behavior.
    The same relative ring and page identity survive a different requested
    start. Execute native kernels on the same row order to avoid triggering
    quantizer/MoE discontinuities from rotation-dependent float reductions.
    """
    pages=tuple(pages)
    if not pages or any(not isinstance(k,str) or not k or type(n) is not int or n<1
                        for k,n in pages):
        raise ValueError("invalid Wiki cycle pages")
    if len({k for k,_ in pages})!=len(pages):
        raise ValueError("cycle requires unique stable page IDs")
    anchor=min(range(len(pages)),key=lambda i:pages[i][0])
    order=tuple(range(anchor,len(pages)))+tuple(range(anchor))
    ends=tuple(accumulate((0,*(pages[i][1] for i in order))))
    spans=[None]*len(pages)
    for logical,physical in enumerate(order):
        spans[physical]=(ends[logical],ends[logical+1])
    return CycleOrder(order,tuple(spans))
