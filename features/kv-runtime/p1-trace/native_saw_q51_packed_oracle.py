"""Independent host contraction of the q51 bridge's exact packed bytes."""
import math
import struct

ROWS = 52
DIM = 256
SLICES = (128, 8, 256, 16)
PREFIXES = (48, 52)


def _half(scale, *, zero):
    if scale >= 0x7c00 or (scale == 0 and not zero):
        raise ValueError("invalid packed scale")
    mantissa = scale & 1023
    exp = scale >> 10
    return math.ldexp(mantissa if exp == 0 else 1024 + mantissa,
                      -24 if exp == 0 else exp - 25)


def _f16(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError as exc:
        raise ValueError("K inverse cannot materialize a finite F16") from exc


def _decode_key(codes, scales):
    signed = []
    for b in codes:
        for nibble in (b & 15, b >> 4):
            if nibble == 8:
                raise ValueError("invalid packed K code")
            signed.append(nibble - 16 if nibble > 8 else nibble)
    scales = [_half(x, zero=False) for x in struct.unpack("<4H", scales)]
    # Direct Walsh signs, not the GPU butterfly. Every 16-channel group
    # shares a half scale: integer accumulation is exact, then one F16
    # rounding after the common scale and 1/4 inverse normalization.
    return [_f16(scales[base // 64] * sum(
        (-1 if (j & i).bit_count() & 1 else 1) * signed[base + j]
        for j in range(16)) / 4) for base in range(0, DIM, 16) for i in range(16)]


def _decode_value(codes, scales):
    signed = struct.unpack("<256b", codes)
    if -128 in signed:
        raise ValueError("invalid packed V code")
    scales = [_half(x, zero=True) for x in struct.unpack("<8H", scales)]
    return [x * scales[i // 32] for i, x in enumerate(signed)]


def _read_query(query_le_f32):
    if len(query_le_f32) != DIM * 4:
        raise ValueError("exact packed query geometry required")
    query = struct.unpack("<256f", query_le_f32)
    if not all(map(math.isfinite, query)):
        raise ValueError("nonfinite query")
    return query


def _decode_planes(planes, rows, visible):
    if (len(planes) != len(SLICES) or any(
            len(p) != rows * width for p, width in zip(planes, SLICES))):
        raise ValueError("exact packed geometry required")
    keys, values = [], []
    for row in range(visible):
        kc, ks, vc, vs = (plane[row*w:(row+1)*w] for plane, w in zip(planes, SLICES))
        keys.append(_decode_key(kc, ks))
        values.append(_decode_value(vc, vs))
    return keys, values


def _contract(query, keys, values, prefixes):
    scores = [math.fsum(q*k for q, k in zip(query, key)) / 16 for key in keys]
    result = {}
    for end in prefixes:
        origin = max(scores[:end])
        weights = [math.exp(s-origin) for s in scores[:end]]
        mass = math.fsum(weights)
        result[end] = tuple(math.fsum(weights[i]*values[i][c] for i in range(end))/mass
                            for c in range(DIM))
    return result


def evaluate_heads(queries, planes, rows, prefixes):
    """Shared decode for 1–8 same-physical-head queries and exact prefix scopes.

    All byte identities, grouping and row order are responsibilities of the
    caller. Packed values after the latest evaluated prefix are not used.
    This is the independent host contraction, not a producer/source audit.
    """
    queries = tuple(queries)
    prefixes = tuple(prefixes)
    if (type(rows) is not int or not 1 <= rows <= 640 or not prefixes
            or any(type(p) is not int or not 1 <= p <= rows for p in prefixes)
            or any(a >= b for a,b in zip(prefixes,prefixes[1:]))
            or not 1 <= len(queries) <= 8):
        raise ValueError("invalid packed prefix scope")
    queries = tuple(map(_read_query, queries))
    keys, values = _decode_planes(planes, rows, prefixes[-1])
    return tuple(_contract(q, keys, values, prefixes) for q in queries)


def evaluate_prefixes(query_le_f32, planes, rows, prefixes):
    return evaluate_heads((query_le_f32,), planes, rows, prefixes)[0]


def evaluate(query_le_f32, planes):
    """The original fixed q51 Q15 checker at 48 and 52 rows."""
    return evaluate_prefixes(query_le_f32, planes, ROWS, PREFIXES)
