"""Immutable logical Wiki row map: splices never relocate physical K/V."""
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
import re


_ID = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Span:
    """Rows of an immutable artifact and the RoPE position of its first row."""
    artifact: str
    first: int
    count: int
    rope: int

    def __post_init__(self):
        if (not isinstance(self.artifact, str) or not _ID.fullmatch(self.artifact)
                or any(type(n) is not int for n in (self.first, self.count, self.rope))
                or min(self.first, self.rope) < 0 or self.count < 1):
            raise ValueError("invalid physical Wiki span")

    def sub(self, lo, hi):
        if any(type(n) is not int for n in (lo, hi)) or not 0 <= lo < hi <= self.count:
            raise ValueError("invalid local Wiki span")
        if lo == 0 and hi == self.count:
            return self
        return Span(self.artifact, self.first + lo, hi - lo, self.rope + lo)

    def merged(self, next_span):
        if (self.artifact == next_span.artifact
                and self.first + self.count == next_span.first
                and self.rope + self.count == next_span.rope):
            return Span(self.artifact, self.first, self.count+next_span.count, self.rope)
        return None


@dataclass(frozen=True)
class Layout:
    """Persistent logical row order. Adjacent spans coalesce without copying."""
    spans: tuple[Span, ...] = ()
    _ends: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        out = []
        for span in self.spans:
            if not isinstance(span, Span):
                raise TypeError("expected physical Wiki spans")
            if out and (joined := out[-1].merged(span)) is not None:
                out[-1] = joined
            else:
                out.append(span)
        object.__setattr__(self, "spans", tuple(out))
        object.__setattr__(self, "_ends", tuple(accumulate(s.count for s in out)))

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def locate(self, logical):
        if type(logical) is not int or not 0 <= logical < len(self):
            raise IndexError("logical Wiki row is not visible")
        i = bisect_right(self._ends, logical)
        span = self.spans[i]
        start = self._ends[i] - span.count
        offset = logical-start
        return span.artifact, span.first+offset, logical-(span.rope+offset)

    def between(self, first, end):
        if (any(type(n) is not int for n in (first, end)) or
                not 0 <= first <= end <= len(self)):
            raise ValueError("invalid logical Wiki interval")
        i = bisect_right(self._ends, first)
        while first < end:
            span = self.spans[i]
            offset = first - (self._ends[i]-span.count)
            stop = min(end, self._ends[i])
            yield span.sub(offset, offset+stop-first)
            first = stop
            i += 1

    def splice(self, first, end, donor=()):
        before = tuple(self.between(0, first))
        if not first <= end:
            raise ValueError("invalid logical Wiki edit")
        return Layout((*before, *donor, *self.between(end,len(self))))

    def manifest(self):
        return [[s.artifact,s.first,s.count,s.rope] for s in self.spans]

    @classmethod
    def from_manifest(cls, manifest, artifact_lengths):
        if not isinstance(manifest, list):
            raise ValueError("invalid Wiki row manifest")
        spans=[]
        for entry in manifest:
            if not isinstance(entry, list) or len(entry)!=4:
                raise ValueError("malformed Wiki row manifest entry")
            span=Span(*entry)
            length=artifact_lengths.get(span.artifact)
            if type(length) is not int or span.first+span.count>length:
                raise ValueError("Wiki row manifest references absent physical rows")
            spans.append(span)
        return cls(tuple(spans))
