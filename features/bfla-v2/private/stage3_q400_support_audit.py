"""Independent structural proof for the q400 transcript (not the run checker).

There is no model/output reader, metric evaluation, or ranking attestation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    kept: tuple
    omitted: tuple
    visible: int


def exact_layout(spans_text, *, query=400, first=384, rows=128):
    """Fixed experimental policy: B128, fraction 3/4, sink1, local128×1."""
    if type(query) is not int or not first <= query < first + rows:
        raise ValueError("query outside eval")
    visible = query + 1
    current = query // 128
    quota = ((3 * visible + 3) // 4 + 127) // 128
    fields = spans_text.split(",")
    if len(fields) != quota + 1 or fields[-1]:
        raise ValueError("incorrect quota or canonical delimiter")
    kept = []
    for spec in fields[:-1]:
        parts = spec.split(":")
        if len(parts) != 3 or any(not p.isascii() or not p.isdecimal() or len(p) > 4 or
                                  (len(p) > 1 and p[0] == "0") for p in parts):
            raise ValueError("noncanonical span encoding")
        b, start, end = map(int, parts)
        if not 0 <= b <= current or (kept and kept[-1][0] >= b) or start != b * 128 or (
                end != min(start + 128, visible)):
            raise ValueError("duplicate, reordered, future, or noncanonical occupancy")
        kept.append((b, start, end))
    ids = {b for b, _, _ in kept}
    if not {0, current} <= ids:
        raise ValueError("missing sink/local/current")
    omitted = tuple((b, b * 128, min((b + 1) * 128, visible))
                    for b in range(current + 1) if b not in ids)
    return Layout(tuple(kept), omitted, visible)


def transcript_layout(output, *, observer):
    markers = ("BFLA_Q400_READY", "BFLA_Q400_OBS", "BFLA_Q400_DONE")
    expected = [markers[0], markers[1], markers[2]] if observer else [markers[0], markers[2]]
    seen = []
    witness = None
    for line in output.splitlines():
        parts = line.split()
        # Reject marker substring on noncanonical runtime lines rather than
        # counting a producer's nested, prefixed diagnostic as an arm receipt.
        tags = [m for m in markers if m in line]
        if not tags:
            continue
        if (len(tags) != 1 or not parts or parts[0] != tags[0] or
                not line.startswith(tags[0] + " ")):
            raise ValueError("noncanonical marker line")
        marker = parts[0]
        seen.append(marker)
        if marker != markers[1]:
            continue
        pairs = [item.split("=", 1) for item in parts[1:]]
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate receipt fields")
        required = {"layer": "3", "begin": "384", "rows": "128", "query": "400",
                    "staged_exclusive": "512", "causal_exclusive": "401",
                    "protected_start": "8096", "omitted_rows": "128", "forced_captures": "0"}
        if any(fields.get(k) != v for k, v in required.items()):
            raise ValueError("wrong declared capture/omission scope")
        witness = exact_layout(fields.get("spans", ""))
        if len(witness.omitted) != 1 or witness.omitted[0][0] not in (1, 2) or sum(
                end - start for _, start, end in witness.omitted) != 128:
            raise ValueError("not an exact authorized omission")
    if seen != expected:
        raise ValueError("invalid receipt sequencing")
    return witness
