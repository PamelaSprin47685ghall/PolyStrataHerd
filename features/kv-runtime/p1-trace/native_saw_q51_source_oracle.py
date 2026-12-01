"""Source-to-packed q51 comparison, independent of the packed attention oracle."""
import math
import struct

from native_saw_q51_packed_oracle import DIM, ROWS, SLICES


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError as exc:
        raise ValueError("source arithmetic outside finite F32") from exc


def half_bits(x):
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError as exc:
        raise ValueError("source scale outside finite F16") from exc


def key_row(src):
    work = list(src)
    # FP32 materialization at each stage is part of the encoder, not
    # equivalent to widening the source and doing one exact WHT.
    for step in (1, 2, 4, 8):
        prior = work
        work = [f32(prior[i ^ step] - v if i & step else v + prior[i ^ step])
                for i, v in enumerate(prior)]
    work = [f32(v / 4) for v in work]
    codes, words = [], []
    for start in range(0, DIM, 64):
        group = work[start:start+64]
        peak = max(map(abs, group))
        bits = max(1, half_bits(peak / 7)) if peak else 0x3c00
        word = struct.pack("<H", bits)
        words.append(word)
        scale = struct.unpack("<e", word)[0]
        # Binary32 channel and binary16 scale. Thresholds of the form
        # (n+1/2)*scale are exact in FP32, so ties really are ties here.
        for x in group:
            mag = abs(x)
            code = next((i for i in range(7) if mag < (i+.5)*scale
                         or (mag == (i+.5)*scale and i % 2 == 0)), 7)
            codes.append((-code if x < 0 else code) & 15)
    return bytes(a | b << 4 for a,b in zip(codes[::2],codes[1::2])), b"".join(words)


def value_row(src):
    vals, words = [], []
    for start in range(0, DIM, 32):
        group = src[start:start+32]
        d = f32(max(map(abs, group)) / 127)
        reciprocal = f32(1/d) if d > 0 else 0.
        words.append(struct.pack("<H", half_bits(d)))
        vals.extend(max(-127,min(127,round(f32(x*reciprocal)))) for x in group)
    return struct.pack("<256b", *vals),b"".join(words)


def compare(source_k, source_v, packed):
    """Return mismatched (absolute row, plane index) units, not a pass claim.

    Inputs are exact little-endian FP32 source planes and consumer-independent
    packed planes. Validate identities and stability outside this function.
    This predicts IEEE/RN operations; an actual discrepancy needs collection
    versus arithmetic diagnosis, particularly device denormal/reciprocal rules.
    """
    plane_size = ROWS*DIM*4
    if (len(source_k)!=plane_size or len(source_v)!=plane_size or len(packed)!=len(SLICES)
            or any(len(p)!=ROWS*width for p,width in zip(packed,SLICES))):
        raise ValueError("exact q51 source and packed geometry required")
    mismatches = []
    for row in range(ROWS):
        k = struct.unpack_from("<256f",source_k,row*DIM*4)
        v = struct.unpack_from("<256f",source_v,row*DIM*4)
        if not all(map(math.isfinite,k+v)):
            raise ValueError("nonfinite q51 source")
        expected = (*key_row(k),*value_row(v))
        for i,(plane,width,want) in enumerate(zip(packed,SLICES,expected)):
            if plane[row*width:(row+1)*width]!=want:
                mismatches.append((row,i))
    return tuple(mismatches)
