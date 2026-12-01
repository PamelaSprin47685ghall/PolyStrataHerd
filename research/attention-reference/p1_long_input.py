#!/usr/bin/env python3
"""CPU-only token artifact preflight; does not qualify an engine or a long-context run.

Format: canonical ASCII decimal IDs separated by commas and one final LF.
No CR, spaces, signs, leading zeroes (except ID 0), or empty fields.
Raw SHA-256 covers all bytes including the LF. Parsed SHA-256 covers IDs
as unsigned little-endian 32-bit integers in file order (no LF or header).
"""

import argparse
import array
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


VOCAB = 248_320
MAX_CONTEXT = 524_288
TOKEN = re.compile(rb"(?:0|[1-9][0-9]{0,5})")
RAW_HASH = re.compile(r"[0-9a-f]{64}")


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_regular(path, count):
    # A canonical artifact uses between two and seven bytes per token.
    # O_NONBLOCK avoids hanging before fstat() if handed a FIFO. The final
    # path component cannot be a symlink; read from the checked open file.
    limit = 7 * count
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("expected a regular file")
        if not 2 * count <= before.st_size <= limit:
            raise ValueError("file size incompatible with declared token count")
        data = f.read(limit + 1)
        after = os.fstat(f.fileno())
        if len(data) != before.st_size or _signature(before) != _signature(after):
            raise ValueError("file changed while being read")
    return data


def check_file(path, count, raw_sha256):
    if type(count) is not int or not 1 <= count <= MAX_CONTEXT:
        raise ValueError("declared token count out of bounds")
    if type(raw_sha256) is not str or RAW_HASH.fullmatch(raw_sha256) is None:
        raise ValueError("raw SHA-256 must be exactly 64 lowercase hex digits")
    data = _read_regular(path, count)
    if hashlib.sha256(data).hexdigest() != raw_sha256:
        raise ValueError("raw SHA-256 differs from the declared digest")
    if not data.endswith(b"\n"):
        raise ValueError("expected one final LF")
    fields = data[:-1].split(b",")
    if len(fields) != count:
        raise ValueError(f"expected {count} tokens, found {len(fields)}")
    values = array.array("I")
    if values.itemsize != 4:
        raise ValueError("native unsigned integer storage is not 32 bits")
    for index, field in enumerate(fields):
        if not TOKEN.fullmatch(field):
            raise ValueError(f"noncanonical token at index {index}")
        value = int(field)
        if value >= VOCAB:
            raise ValueError(f"token at index {index} is outside vocabulary [0,{VOCAB})")
        values.append(value)
    if sys.byteorder != "little":
        values.byteswap()
    return {"count": count, "bytes": len(data), "raw_sha256": raw_sha256,
            "ids_le32_sha256": hashlib.sha256(values).hexdigest()}


def verify(prompt, forced, prompt_count, forced_count, prompt_sha256, forced_sha256, context_cap):
    if type(context_cap) is not int or not 2 <= context_cap <= MAX_CONTEXT:
        raise ValueError(f"context cap must be in [2,{MAX_CONTEXT}]")
    if any(type(n) is not int or not 1 <= n <= context_cap for n in (prompt_count, forced_count)):
        raise ValueError("both declared token counts must be positive and within the context cap")
    total = prompt_count + forced_count
    if total > context_cap:
        raise ValueError(f"prompt + forced exceeds context cap: {total} > {context_cap}")
    records = {}
    for label, path, count, raw_sha256 in (
            ("prompt", prompt, prompt_count, prompt_sha256),
            ("forced", forced, forced_count, forced_sha256)):
        try:
            records[label] = check_file(path, count, raw_sha256)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{label}: {exc}") from exc
    return {"kind": "p1-long-token-input-v1", "vocab": VOCAB, "context_cap": context_cap,
            "total": total, **records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("prompt", "forced"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-count", type=int, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--context-cap", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify(args.prompt, args.forced, args.prompt_count, args.forced_count,
                        args.prompt_sha256, args.forced_sha256, args.context_cap)
    except ValueError as exc:
        print(f"p1 long-input preflight: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
