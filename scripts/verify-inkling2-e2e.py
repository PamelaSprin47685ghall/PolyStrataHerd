#!/usr/bin/env python3
"""Run deterministic text/image/text requests against the local OpenAI-compatible service.

Start scripts/serve-inkling2-mini.sh first. The two generated PNGs have equal dimensions
and opposite dominant colors; responses are printed for human semantic/cache inspection.
"""
from __future__ import annotations
import base64
import json
import os
import struct
import urllib.error
import urllib.request
import zlib

HOST = os.environ.get("INKLING_HOST", "127.0.0.1")
PORT = os.environ.get("INKLING_PORT", "8080")
MODEL = os.environ.get("INKLING_MODEL", "inkling-2-mini")
URL = f"http://{HOST}:{PORT}/v1/chat/completions"

def png(rgb: tuple[int, int, int]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    width = height = 64
    raw = b"".join(b"\0" + bytes(rgb) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

def ask(content: list[dict] | str) -> str:
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}],
                       "temperature": 0, "max_tokens": 80}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error
    return data["choices"][0]["message"]["content"]

def image_part(rgb: tuple[int, int, int]) -> dict:
    data = base64.b64encode(png(rgb)).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}

if __name__ == "__main__":
    for label, content in (
        ("text-before", "Reply with exactly READY."),
        ("image-A-red", [{"type": "text", "text": "What is the dominant color? Answer one color."}, image_part((240, 20, 20))]),
        ("image-B-green", [{"type": "text", "text": "What is the dominant color? Answer one color."}, image_part((20, 220, 20))]),
        ("text-after", "Reply with exactly READY."),
    ):
        print(f"{label}: {ask(content)}", flush=True)
