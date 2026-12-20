#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build & verify frequency-sorted Compact Draft lm_head int32 remap table (.bin).

Output format:
  Raw little-endian int32 array of length K (4 * K bytes), where:
    - K > 0, K <= n_vocab, (K % 64) == 0
    - Every entry tid satisfies 0 <= tid < n_vocab
    - All K entries are strictly unique (no duplicates)

Ranking priority (highest first):
  1. Optional explicit corpus / token-ID frequency counts (--counts-json or --ids-file)
  2. Core low-ID BPE byte/ASCII/punctuation/common tokens (preserving base vocabulary)
  3. High-frequency CJK / English / code / whitespace / digit tokens scored from GGUF
     `tokenizer.ggml.tokens` (pure-Python GGUF v2/v3 KV reader, zero external deps)
  4. Deterministic tie-break by ascending original token ID.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (gguf_metadata_value_type)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_SIZES = {
    _GGUF_TYPE_UINT8: 1,
    _GGUF_TYPE_INT8: 1,
    _GGUF_TYPE_UINT16: 2,
    _GGUF_TYPE_INT16: 2,
    _GGUF_TYPE_UINT32: 4,
    _GGUF_TYPE_INT32: 4,
    _GGUF_TYPE_FLOAT32: 4,
    _GGUF_TYPE_BOOL: 1,
    _GGUF_TYPE_UINT64: 8,
    _GGUF_TYPE_INT64: 8,
    _GGUF_TYPE_FLOAT64: 8,
}

def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf

def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]

def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]

def _read_gguf_string(f) -> str:
    n = _read_u64(f)
    if n > 10 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {n}")
    raw = _read_exact(f, n)
    return raw.decode("utf-8", errors="replace")

def _skip_gguf_value(f, vtype: int) -> None:
    if vtype in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[vtype], 1)
        return
    if vtype == _GGUF_TYPE_STRING:
        n = _read_u64(f)
        f.seek(n, 1)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

def read_gguf_tokens(gguf_path: Path) -> List[str]:
    """Pure-Python reader extracting `tokenizer.ggml.tokens` from a GGUF v2/v3 file."""
    with open(gguf_path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        _tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            vtype = _read_u32(f)
            if key == "tokenizer.ggml.tokens":
                if vtype != _GGUF_TYPE_ARRAY:
                    raise ValueError("tokenizer.ggml.tokens is not an array")
                elem_type = _read_u32(f)
                if elem_type != _GGUF_TYPE_STRING:
                    raise ValueError("tokenizer.ggml.tokens elements are not strings")
                count = _read_u64(f)
                return [_read_gguf_string(f) for _ in range(count)]
            _skip_gguf_value(f, vtype)
    raise ValueError(f"tokenizer.ggml.tokens not found in {gguf_path}")

def _heuristic_token_priority(tid: int, tok: str, base_keep: int) -> Tuple[int, int]:
    """Return descending priority tuple (tier, score) for a BPE token.

    Lower token IDs in BPE tokenizers (like Qwen) reflect earlier merge rank (higher
    corpus frequency). We preserve the first `base_keep` low-ID tokens at highest
    heuristic tier, then boost short common CJK/ASCII/code tokens, then fall back to
    BPE merge order (smaller tid = higher priority).
    """
    if tid < base_keep:
        return (3, -tid)
    if not tok:
        return (0, -tid)
    # Check if token is compact CJK / common ASCII / code / punctuation
    is_ascii = all(ord(c) < 128 for c in tok)
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in tok)
    if (is_ascii and len(tok) <= 8) or (has_cjk and len(tok) <= 3):
        return (2, -tid)
    return (1, -tid)

def build_remap_table(
    n_vocab: int,
    k: int,
    tokens: Optional[Sequence[str]] = None,
    freq_counts: Optional[Counter[int]] = None,
    base_keep: int = 4096,
) -> List[int]:
    """Construct a validated K-length int32 remap table."""
    if n_vocab <= 0:
        raise ValueError(f"n_vocab must be positive, got {n_vocab}")
    if k <= 0 or k > n_vocab or (k & 63) != 0:
        raise ValueError(f"K must satisfy 0 < K <= n_vocab and K % 64 == 0, got K={k}, n_vocab={n_vocab}")
    if tokens is not None and len(tokens) != n_vocab:
        raise ValueError(f"tokens length {len(tokens)} != n_vocab {n_vocab}")

    counts = freq_counts or Counter()
    eff_base = min(max(0, base_keep), k)

    scored = []
    for tid in range(n_vocab):
        c = counts.get(tid, 0)
        if c > 0:
            key = (4, c, -tid)
        elif tokens is not None:
            tier, sc = _heuristic_token_priority(tid, tokens[tid], eff_base)
            key = (tier, sc, -tid)
        else:
            tier = 3 if tid < eff_base else 1
            key = (tier, -tid, -tid)
        scored.append((key, tid))

    scored.sort(key=lambda x: x[0], reverse=True)
    remap = [tid for _, tid in scored[:k]]
    ok, reason = validate_remap_table(remap, k, n_vocab)
    if not ok:
        raise RuntimeError(f"Internal error: generated remap failed self-check: {reason}")
    return remap

def validate_remap_table(remap: Sequence[int], expected_k: int, n_vocab: int) -> Tuple[bool, str]:
    """Fail-closed validator matching the C++ runtime contract."""
    if n_vocab <= 0:
        return False, "invalid_n_vocab"
    if expected_k <= 0 or expected_k > n_vocab or (expected_k & 63) != 0:
        return False, "invalid_k"
    if len(remap) != expected_k:
        return False, "length_mismatch"
    seen = set()
    for tid in remap:
        if not isinstance(tid, int) or tid < 0 or tid >= n_vocab:
            return False, "out_of_range"
        if tid in seen:
            return False, "duplicate_token"
        seen.add(tid)
    return True, "ok"

def write_remap_bin(path: Path, remap: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = struct.pack(f"<{len(remap)}i", *remap)
    path.write_bytes(data)

def read_remap_bin(path: Path) -> List[int]:
    raw = path.read_bytes()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise ValueError(f"Invalid remap binary byte length: {len(raw)}")
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}i", raw))

def _load_counts(counts_json: Optional[Path], ids_file: Optional[Path], n_vocab: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    if counts_json is not None:
        obj = json.loads(counts_json.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("--counts-json must be a JSON object mapping token_id -> count")
        for k_str, val in obj.items():
            tid = int(k_str)
            cnt = int(val)
            if 0 <= tid < n_vocab and cnt > 0:
                counts[tid] += cnt
    if ids_file is not None:
        for tok in ids_file.read_text(encoding="utf-8").split():
            tid = int(tok)
            if 0 <= tid < n_vocab:
                counts[tid] += 1
    return counts

def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build/verify Compact Draft lm_head int32 remap table (.bin)")
    ap.add_argument("--gguf", type=Path, default=None, help="Path to GGUF file (reads tokenizer.ggml.tokens)")
    ap.add_argument("--n-vocab", type=int, default=0, help="Vocab size (required when --gguf is omitted)")
    ap.add_argument("-k", "--vocab-k", type=int, default=32768, help="Compact draft vocab K (multiple of 64)")
    ap.add_argument("--base-keep", type=int, default=4096, help="Low-ID base BPE tokens to prioritize")
    ap.add_argument("--counts-json", type=Path, default=None, help="Optional JSON dict {token_id: count}")
    ap.add_argument("--ids-file", type=Path, default=None, help="Optional whitespace-separated token IDs file")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output .bin path")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing .bin file and exit")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.verify is not None:
        if args.n_vocab <= 0:
            print("ERROR: --verify requires --n-vocab > 0", file=sys.stderr)
            return 2
        try:
            remap = read_remap_bin(args.verify)
        except Exception as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        ok, reason = validate_remap_table(remap, args.vocab_k, args.n_vocab)
        if not ok:
            print(f"FAIL: {reason} (len={len(remap)}, expected_k={args.vocab_k}, n_vocab={args.n_vocab})", file=sys.stderr)
            return 1
        print(f"OK: {args.verify} valid (K={len(remap)}, n_vocab={args.n_vocab}, bytes={4*len(remap)})")
        return 0

    if args.output is None:
        print("ERROR: --output is required unless --verify is used", file=sys.stderr)
        return 2

    tokens: Optional[List[str]] = None
    n_vocab = args.n_vocab
    if args.gguf is not None:
        tokens = read_gguf_tokens(args.gguf)
        n_vocab = len(tokens)
    elif n_vocab <= 0:
        print("ERROR: specify either --gguf or --n-vocab > 0", file=sys.stderr)
        return 2

    counts = _load_counts(args.counts_json, args.ids_file, n_vocab)
    remap = build_remap_table(
        n_vocab=n_vocab,
        k=args.vocab_k,
        tokens=tokens,
        freq_counts=counts,
        base_keep=args.base_keep,
    )
    write_remap_bin(args.output, remap)
    # Round-trip self-check
    rt = read_remap_bin(args.output)
    ok, reason = validate_remap_table(rt, args.vocab_k, n_vocab)
    if not ok or rt != remap:
        print(f"FAIL: round-trip verification failed: {reason}", file=sys.stderr)
        return 1
    print(f"WROTE {args.output} (K={len(remap)}, n_vocab={n_vocab}, bytes={4*len(remap)}, unique_counts={len(counts)})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
