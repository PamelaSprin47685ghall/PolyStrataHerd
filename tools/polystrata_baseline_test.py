#!/usr/bin/env python3
"""Host-only tests for the P0 collector (no real weights or GPU required)."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import polystrata_baseline as baseline


def scalar(fmt, value):
    return struct.pack("<" + fmt, value)


def string(v):
    value = v.encode()
    return scalar("Q", len(value)) + value


def field(key, kind, value):
    return string(key) + scalar("I", kind) + value


def gguf(*fields):
    def tensor(name):
        return string(name) + struct.pack("<IQIQ", 1, 8, 8, 0)
    tensors = b"".join(map(tensor, ("blk.0.attn_qkv.weight", "blk.1.attn_q.weight",
                                   "blk.1.attn_k.weight", "blk.1.attn_v.weight")))
    return b"GGUF" + struct.pack("<IQQ", 3, 4, len(fields)) + b"".join(fields) + tensors


def model_bytes():
    return gguf(
        field("general.architecture", 8, string("qwen35moe")),
        field("qwen35moe.block_count", 4, scalar("I", 40)),
        field("qwen35moe.rope.freq_base", 6, scalar("f", 1e7)),
        field("qwen35moe.rope.dimension_sections", 9, struct.pack("<IQIIII", 4, 4, 11, 11, 10, 0)),
        field("general.description", 8, string("sensitive-model-description")),
        field("tokenizer.ggml.tokens", 9,
              struct.pack("<IQ", 8, 2) + string("secret-entry") + string("hidden")),
    )


class Baseline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model.gguf"

    def test_header_metadata_uses_allowlist(self):
        self.model.write_bytes(model_bytes())
        meta = baseline.gguf_geometry(self.model)
        self.assertEqual(meta["tensor_count"], 4)
        self.assertEqual(meta["qwen35_tensor_directory_layers"]["gdn"], [0])
        self.assertEqual(meta["qwen35_tensor_directory_layers"]["full_attention"], [1])
        self.assertEqual(meta["qwen35_tensor_directory_layers"]["ambiguous_or_missing"], list(range(2, 40)))
        self.assertEqual(meta["ggml_type_id_counts"], {8: 4})
        self.assertEqual(meta["fields"], {
            "general.architecture": "qwen35moe",
            "qwen35moe.block_count": 40,
            "qwen35moe.rope.freq_base": 1e7,
            "qwen35moe.rope.dimension_sections": [11, 11, 10, 0],
            "tokenizer.ggml.tokens": {"entries": 2},
        })

    def test_truncated_and_duplicate_headers_fail(self):
        for payload in (model_bytes()[:-3], gguf(
            field("general.architecture", 8, string("qwen35moe")),
            field("general.architecture", 8, string("qwen35moe")))):
            with self.subTest(payload=payload):
                self.model.write_bytes(payload)
                with self.assertRaises(ValueError):
                    baseline.gguf_geometry(self.model)

    def test_config_args_filter_and_fail_on_bad_known_values(self):
        self.assertEqual(baseline.selected_args([
            "--api-key=secret", "--max-context=524288", "--kv", "q8_0", "--no-graphs"]),
            {"--max-context": "524288", "--kv": "q8_0", "--no-graphs": True})
        for bad in (["--batch", "--expert-gpu-reserve-mib"], ["--max-context=oops"],
                    ["--batch=2", "--batch=3"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                baseline.selected_args(bad)

    def git(self, *args, path=None):
        return subprocess.check_output(["git", "-C", str(path or self.root), *args],
                                       stderr=subprocess.STDOUT, text=True).strip()

    def init_repo(self, path):
        path.mkdir(exist_ok=True, parents=True)
        self.git("init", "-q", path=path)
        self.git("config", "user.name", "Fixture", path=path)
        self.git("config", "user.email", "fixture@localhost", path=path)
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "fixture", "--allow-empty", path=path)

    def test_cli_capture_from_pinned_fixture_and_reject_turbo_as_native(self):
        self.init_repo(self.root)
        upstream = self.root / "third_party/upstream"
        self.init_repo(upstream)
        pin = self.git("rev-parse", "HEAD", path=upstream)
        self.git("update-index", "--add", "--cacheinfo", f"160000,{pin},third_party/upstream")
        self.model.write_bytes(model_bytes())
        binary = self.root / "binary"
        binary.write_bytes(b"deliberately not executable")
        config = self.root / "serve.json"
        config.write_text(json.dumps({
            "args": ["--model", "model.gguf", "--batch", "2", "--api-key", "private-fixture-value"],
            "tokenizer": "tokenizer", "exe": "binary", "api_key": "field-secret",
        }))
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer.json").write_bytes(b"test tokenizer")
        self.git("add", "serve.json", "model.gguf", "binary", "tokenizer")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "fixtures")
        cli = [sys.executable, baseline.__file__, "--root", str(self.root), "--config", "serve.json"]
        good = subprocess.run(cli + ["--profile", "native", "--modules", "none", "--tq-kv",
                                     "none", "--yarn-factor", "none", "--hash-gguf", "--hash-tokenizer"],
                              check=True, text=True, capture_output=True)
        receipt = json.loads(good.stdout)
        self.assertTrue(receipt["git"]["root_clean"])
        self.assertEqual(receipt["git"]["pinned_upstream_commit"], pin)
        self.assertEqual(receipt["git"]["upstream"]["status"], "matches_pin")
        self.assertEqual(receipt["model"]["sha256"], hashlib.sha256(model_bytes()).hexdigest())
        self.assertEqual(receipt["binary"]["sha256"], hashlib.sha256(binary.read_bytes()).hexdigest())
        self.assertIsNotNone(receipt["tokenizer"]["files"][0]["sha256"])
        for forbidden in ("sensitive-model-description", "secret-entry", "private-fixture-value",
                          "field-secret", "fixture@localhost", str(self.root)):
            self.assertNotIn(forbidden, good.stdout)
        bad = subprocess.run(cli + ["--profile", "native", "--modules", "turboquant-kv", "--tq-kv",
                                    "turbo4k3v", "--yarn-factor", "2.0"], text=True, capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertFalse(bad.stdout.strip())


if __name__ == "__main__":
    unittest.main()
