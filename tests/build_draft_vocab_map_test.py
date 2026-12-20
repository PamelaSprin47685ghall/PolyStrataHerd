#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for tools/build_draft_vocab_map.py."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_draft_vocab_map as bvm  # noqa: E402

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def _write_synthetic_gguf(path: Path, tokens: list[str]) -> None:
    """Write a minimal valid GGUF v3 file with scalar, string, array, and tokens KVs."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version 3
    buf += struct.pack("<Q", 0)  # tensor_count
    buf += struct.pack("<Q", 4)  # kv_count

    # KV 1: uint32 scalar
    buf += _pack_gguf_str("general.architecture_id")
    buf += struct.pack("<I", 4)  # UINT32
    buf += struct.pack("<I", 42)

    # KV 2: string
    buf += _pack_gguf_str("general.name")
    buf += struct.pack("<I", 8)  # STRING
    buf += _pack_gguf_str("synthetic-qwen4")

    # KV 3: float32 array (tests skipping non-target array)
    buf += _pack_gguf_str("tokenizer.ggml.scores")
    buf += struct.pack("<I", 9)  # ARRAY
    buf += struct.pack("<I", 6)  # FLOAT32
    buf += struct.pack("<Q", 3)
    buf += struct.pack("<3f", 0.1, 0.2, 0.3)

    # KV 4: tokenizer.ggml.tokens (string array)
    buf += _pack_gguf_str("tokenizer.ggml.tokens")
    buf += struct.pack("<I", 9)  # ARRAY
    buf += struct.pack("<I", 8)  # STRING
    buf += struct.pack("<Q", len(tokens))
    for t in tokens:
        buf += _pack_gguf_str(t)

    path.write_bytes(bytes(buf))

class BuildDraftVocabMapTest(unittest.TestCase):
    def test_01_gguf_reader_and_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bvm_test_") as tmp:
            td = Path(tmp)
            n_vocab = 256
            tokens = [f"tok_{i}" for i in range(n_vocab)]
            tokens[200] = "中文"
            tokens[250] = "def"
            gguf = td / "synth.gguf"
            _write_synthetic_gguf(gguf, tokens)

            parsed = bvm.read_gguf_tokens(gguf)
            self.assertEqual(parsed, tokens)

            counts_path = td / "counts.json"
            counts_path.write_text(json.dumps({"250": 999, "200": 500}), encoding="utf-8")
            out_bin = td / "remap.bin"

            rc = bvm.main([
                "--gguf", str(gguf),
                "-k", "128",
                "--base-keep", "32",
                "--counts-json", str(counts_path),
                "-o", str(out_bin),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(out_bin.stat().st_size, 128 * 4)

            remap = bvm.read_remap_bin(out_bin)
            # Highest frequency tokens must come first
            self.assertEqual(remap[0], 250)
            self.assertEqual(remap[1], 200)
            # Base low-ID tokens [0..31] preserved next
            self.assertEqual(remap[2:34], list(range(32)))

            rc_v = bvm.main(["--verify", str(out_bin), "-k", "128", "--n-vocab", str(n_vocab)])
            self.assertEqual(rc_v, 0)

    def test_02_failclosed_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bvm_bad_") as tmp:
            td = Path(tmp)
            # Unaligned K
            with self.assertRaises(ValueError):
                bvm.build_remap_table(n_vocab=256, k=63)
            # Duplicate token in binary
            bad_dup = td / "dup.bin"
            bad_dup.write_bytes(struct.pack("<64i", *([0] * 64)))
            self.assertEqual(bvm.main(["--verify", str(bad_dup), "-k", "64", "--n-vocab", "256"]), 1)
            # Out of range token in binary
            bad_oob = td / "oob.bin"
            vals = list(range(64))
            vals[10] = 256
            bad_oob.write_bytes(struct.pack("<64i", *vals))
            self.assertEqual(bvm.main(["--verify", str(bad_oob), "-k", "64", "--n-vocab", "256"]), 1)
            # Truncated binary
            bad_trunc = td / "trunc.bin"
            bad_trunc.write_bytes(b"\x00\x01\x02")
            self.assertEqual(bvm.main(["--verify", str(bad_trunc), "-k", "64", "--n-vocab", "256"]), 1)
            # Bad GGUF magic
            bad_gguf = td / "bad.gguf"
            bad_gguf.write_bytes(b"NOPE" + b"\x00" * 32)
            with self.assertRaises(ValueError):
                bvm.read_gguf_tokens(bad_gguf)

if __name__ == "__main__":
    unittest.main()
