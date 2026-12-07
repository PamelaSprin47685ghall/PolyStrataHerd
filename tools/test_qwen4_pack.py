#!/usr/bin/env python3
"""Unit and numerical-equivalence tests for tools/qwen4_pack.py."""
from __future__ import annotations

import hashlib
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "upstream" / "terminal" / "tools"))

import gguf_reader as G  # noqa: E402
import qwen4_pack as QP  # noqa: E402
import qwen4_mtp_pack as MTP  # noqa: E402

REAL_MODEL_DIR = pathlib.Path("/home/kunweiz/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M")
REAL_SHARD1 = REAL_MODEL_DIR / "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"


def _make_q8_0_rows(n_rows: int, ne0: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build valid Q8_0 raw bytes (34 bytes per 32 elems) and return (raw_u8, ref_f32)."""
    assert ne0 % 32 == 0
    n_blocks = n_rows * (ne0 // 32)
    scales = rng.uniform(0.01, 0.25, size=n_blocks).astype(np.float16)
    qs = rng.integers(-127, 128, size=(n_blocks, 32), dtype=np.int8)
    raw = np.empty((n_blocks, 34), dtype=np.uint8)
    raw[:, :2] = scales.view(np.uint8).reshape(n_blocks, 2)
    raw[:, 2:] = qs.view(np.uint8)
    ref = (scales.astype(np.float32)[:, None] * qs.astype(np.float32)).reshape(n_rows, ne0)
    return raw.reshape(-1), ref


def _pack_kv_u32(key: str, val: int) -> tuple[str, int, bytes]:
    return (key, 4, struct.pack("<I", val))


def _pack_kv_str(key: str, val: str) -> tuple[str, int, bytes]:
    b = val.encode("utf-8")
    return (key, 8, struct.pack("<Q", len(b)) + b)


def _pack_kv_bool_arr(key: str, vals: list[bool]) -> tuple[str, int, bytes]:
    return (key, 9, struct.pack("<IQ", 7, len(vals)) + bytes(1 if v else 0 for v in vals))


def _pack_kv_u32_arr(key: str, vals: list[int]) -> tuple[str, int, bytes]:
    return (key, 9, struct.pack("<IQ", 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals))


class TestQwen4PackUnit(unittest.TestCase):
    def test_mtp_does_not_publish_when_source_changes_during_pack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            source, out = root / 'mtp.gguf', root / 'pack'
            source.write_bytes(b'original')
            reader = mock.Mock(tensors=[], data_start=0)

            def write_experts(_reader, _mm, _names, path):
                path.write_bytes(b'experts')
                source.write_bytes(b'changed source')
                return {'gu_type': 8, 'd_type': 8, 'blob_bytes': 1}

            with mock.patch.object(MTP.G, 'GGUFFile', return_value=reader), \
                 mock.patch.object(QP, 'validate_shards'), \
                 mock.patch.object(MTP, 'validate_source', return_value={}), \
                 mock.patch.object(MTP, 'write_native_experts', side_effect=write_experts), \
                 mock.patch.object(MTP, 'dense_specs', return_value=[]):
                with self.assertRaisesRegex(ValueError, 'source shards changed during MTP pack'):
                    MTP.pack_qwen4_mtp(source, out, 'q8')
            self.assertFalse(out.exists())

    def test_mtp_rejects_bad_trusted_source_digest_before_publication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            source, out = root / 'mtp.gguf', root / 'pack'
            source.write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                MTP.pack_qwen4_mtp(source, out, 'q8', source_sha256=['0' * 64])
            self.assertFalse(out.exists())

    def test_mtp_records_verified_digest_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            source, out = root / 'mtp.gguf', root / 'pack'
            source.write_bytes(b'original')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            reader = mock.Mock(tensors=[], data_start=0)

            def write_experts(_reader, _mm, _names, path):
                path.write_bytes(b'experts')
                return {'gu_type': 8, 'd_type': 8, 'blob_bytes': 1}

            with mock.patch.object(MTP.G, 'GGUFFile', return_value=reader), \
                 mock.patch.object(QP, 'validate_shards'), \
                 mock.patch.object(MTP, 'validate_source', return_value={}), \
                 mock.patch.object(MTP, 'write_native_experts', side_effect=write_experts), \
                 mock.patch.object(MTP, 'dense_specs', return_value=[]):
                manifest = MTP.pack_qwen4_mtp(source, out, 'q8', source_sha256=[digest.upper()])
            self.assertEqual(manifest['source_sha256'], [digest])
            self.assertEqual((out / 'experts.bin').read_bytes(), b'experts')

    def test_mtp_q8_oracle_uses_each_blocks_own_scale(self) -> None:
        codes = bytes(range(32))
        raw = b"".join(struct.pack("<e", scale) + codes for scale in (0.25, 1.5, 0.125))
        expected = np.arange(32, dtype=np.float32) * np.array([0.25, 1.5, 0.125], dtype=np.float32)[:, None]
        np.testing.assert_array_equal(MTP.dequant_q8_0(np.frombuffer(raw, dtype="u1")), expected.ravel())

    def test_q8_0_row_split_bit_exact_and_dequant_exact(self) -> None:
        rng = np.random.default_rng(42)
        raw, ref = _make_q8_0_rows(260, 128, rng)
        raw_down, raw_inject = QP.split_quant_rows(raw, [128, 260], "Q8_0", 256, 4)
        self.assertEqual(raw_down.nbytes, 256 * (128 // 32) * 34)
        self.assertEqual(raw_inject.nbytes, 4 * (128 // 32) * 34)
        self.assertTrue(np.array_equal(np.concatenate([raw_down, raw_inject]), raw))

        dq_down = QP.dequantize_f32(raw_down, "Q8_0").reshape(256, 128)
        dq_inject = QP.dequantize_f32(raw_inject, "Q8_0").reshape(4, 128)
        self.assertLess(float(np.max(np.abs(dq_down - ref[:256]))), 1e-6)
        self.assertLess(float(np.max(np.abs(dq_inject - ref[256:]))), 1e-6)

    def test_q4_k_row_split_bit_exact(self) -> None:
        rng = np.random.default_rng(7)
        ne0 = 512  # 2 Q4_K blocks per row = 288 bytes/row
        rb = QP.row_bytes_for(ne0, "Q4_K")
        self.assertEqual(rb, 288)
        raw = rng.integers(0, 256, size=12 * rb, dtype=np.uint8)
        raw_qkv, raw_gate = QP.split_quant_rows(raw, [ne0, 12], "Q4_K", 8, 4)
        self.assertEqual(raw_qkv.nbytes, 8 * rb)
        self.assertEqual(raw_gate.nbytes, 4 * rb)
        self.assertTrue(np.array_equal(raw_qkv, raw[: 8 * rb]))
        self.assertTrue(np.array_equal(raw_gate, raw[8 * rb :]))

    def test_split_quant_rows_rejects_misaligned_and_bad_sum(self) -> None:
        buf = np.zeros(100, dtype=np.uint8)
        with self.assertRaises(ValueError):
            QP.split_quant_rows(buf, [2048, 64], "Q8_0", 30, 30)
        with self.assertRaises(ValueError):
            QP.split_quant_rows(buf, [30, 2], "Q8_0", 1, 1)

    def test_synthetic_end_to_end_trunk_mtp_separation(self) -> None:
        """Build a tiny 4+1 layer GGUF with fused tensors + blk.4 MTP and verify full pack."""
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "synth-00001-of-00001.gguf"
            out = root / "pack"

            # 4 trunk layers (blk.0..3, blk.3 is QSA) + 1 MTP layer (blk.4)
            n_trunk, n_mtp = 4, 1
            kv = [
                _pack_kv_str("general.architecture", "qwen4exp"),
                _pack_kv_u32("qwen4exp.block_count", n_trunk + n_mtp),
                _pack_kv_u32("qwen4exp.nextn_predict_layers", n_mtp),
                _pack_kv_u32("qwen4exp.full_attention_interval", 4),
                _pack_kv_bool_arr("qwen4exp.attention.recurrent_layers", [True, True, True, False, False]),
                _pack_kv_u32_arr("qwen4exp.attention.compress_ratios", [0, 0, 0, 4, 4]),
                _pack_kv_u32("split.no", 0),
                _pack_kv_u32("split.count", 1),
            ]
            # Minimal tensors covering fused splits, BF16 PLE, experts, and blk.4 MTP
            tensors: list[tuple[str, list[int], int, np.ndarray]] = []
            # Use small ne0 where possible, and full ne1 for fused splits
            q4k_row = QP.row_bytes_for(256, "Q4_K")
            q8_row = QP.row_bytes_for(32, "Q8_0")
            qkv_gate_bytes = rng.integers(0, 256, size=12288 * q4k_row, dtype=np.uint8)
            ba_bytes, _ = _make_q8_0_rows(64, 32, rng)
            hc_bytes, _ = _make_q8_0_rows(260, 32, rng)
            exp_q8 = np.zeros(2 * 2 * 34, dtype=np.uint8)
            f32_router = np.zeros((2, 32), dtype=np.float32).view(np.uint8).reshape(-1)
            f32_vec = np.ones(32, dtype=np.float32).view(np.uint8)
            bf16_ple = np.zeros((32, 32), dtype=np.uint16).view(np.uint8).reshape(-1)

            for l in range(n_trunk + n_mtp):
                tensors.append((f"blk.{l}.ffn_gate_inp.weight", [32, 2], 0, f32_router))
                tensors.append((f"blk.{l}.hc_attn_norm.weight", [32], 0, f32_vec))
                tensors.append((f"blk.{l}.hc_attn_down_inject.weight", [32, 260], 8, hc_bytes))
                tensors.append((f"blk.{l}.hc_ffn_down_inject.weight", [32, 260], 8, hc_bytes))
                tensors.append((f"blk.{l}.ffn_gate_exps.weight", [32, 2, 2], 8, exp_q8))
                tensors.append((f"blk.{l}.ffn_up_exps.weight", [32, 2, 2], 8, exp_q8))
                tensors.append((f"blk.{l}.ffn_down_exps.weight", [32, 2, 2], 8, exp_q8))
                if l < 3:
                    tensors.append((f"blk.{l}.attn_qkv_gate.weight", [256, 12288], 12, qkv_gate_bytes))
                    tensors.append((f"blk.{l}.ssm_beta_alpha.weight", [32, 64], 8, ba_bytes))
                if l == 1:
                    tensors.append(("blk.1.ple_key.weight", [32, 32], 30, bf16_ple))
                    tensors.append(("blk.1.ple_value.weight", [32, 32], 30, bf16_ple))
                if l == 4:
                    tensors.append(("blk.4.nextn.hnorm.weight", [32], 0, f32_vec))

            shard1 = src.with_name("synth-00001-of-00002.gguf")
            shard2 = src.with_name("synth-00002-of-00002.gguf")
            shard_kv = [_pack_kv_u32("split.count", 2), _pack_kv_u32("split.tensors.count", len(tensors))]
            moved = {"blk.2.ffn_gate_exps.weight", "blk.2.ffn_down_exps.weight"}
            head, tail = [t for t in tensors if t[0] not in moved], [t for t in tensors if t[0] in moved]
            QP.write_gguf_v3(shard1, kv[:-2] + shard_kv + [_pack_kv_u32("split.no", 0)], head)
            QP.write_gguf_v3(shard2, shard_kv + [_pack_kv_u32("split.no", 0)], tail)
            with self.assertRaisesRegex(ValueError, "inconsistent GGUF split metadata"):
                QP.pack_qwen4(shard1, out)
            self.assertFalse(out.exists())
            QP.write_gguf_v3(shard2, shard_kv + [_pack_kv_u32("split.no", 1)], tail)
            with self.assertRaisesRegex(ValueError, "expected the first shard"):
                QP.pack_qwen4(shard2, out)
            digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (shard1, shard2)]
            manifest = QP.pack_qwen4(shard1, out, source_sha256=digests)
            self.assertEqual(manifest["n_trunk_layers"], 4)
            self.assertEqual(manifest["n_mtp_layers_excluded"], 1)

            # Check trunk-native.gguf metadata and tensors
            tg = G.GGUFFile(out / "trunk-native.gguf")
            self.assertEqual(tg.metadata["qwen4exp.block_count"], 4)
            self.assertNotIn("qwen4exp.nextn_predict_layers", tg.metadata)
            self.assertNotIn("split.count", tg.metadata)
            self.assertEqual(len(tg.metadata["qwen4exp.attention.compress_ratios"]), 4)
            self.assertEqual(len(tg.metadata["qwen4exp.attention.recurrent_layers"]), 4)
            tnames = {t.name for t in tg.tensors}
            self.assertIn("blk.0.attn_qkv.weight", tnames)
            self.assertIn("blk.0.attn_gate.weight", tnames)
            self.assertNotIn("blk.0.attn_qkv_gate.weight", tnames)
            self.assertFalse(any(n.startswith("blk.4.") for n in tnames))

            # Verify bit-exact Q4_K split inside trunk-native.gguf
            tmm = np.memmap(out / "trunk-native.gguf", dtype=np.uint8, mode="r")
            t_qkv = next(t for t in tg.tensors if t.name == "blk.0.attn_qkv.weight")
            t_gate = next(t for t in tg.tensors if t.name == "blk.0.attn_gate.weight")
            got_qkv = tmm[tg.data_start + t_qkv.offset : tg.data_start + t_qkv.offset + t_qkv.expected_bytes()]
            got_gate = tmm[tg.data_start + t_gate.offset : tg.data_start + t_gate.offset + t_gate.expected_bytes()]
            self.assertTrue(np.array_equal(got_qkv, qkv_gate_bytes[: 8192 * q4k_row]))
            self.assertTrue(np.array_equal(got_gate, qkv_gate_bytes[8192 * q4k_row :]))

            # Verify index.txt has no blk.4 and has BF16 ple_key/ple_value as kind 4
            idx_lines = [ln for ln in (out / "index.txt").read_text().splitlines() if not ln.startswith("#")]
            idx_map = {ln.split()[0]: ln.split() for ln in idx_lines}
            self.assertFalse(any(k.startswith("blk.4.") for k in idx_map))
            self.assertEqual(idx_map["blk.1.ple_key.weight"][2], "4")
            self.assertEqual(idx_map["blk.1.ple_value.weight"][2], "4")
            self.assertEqual(idx_map["blk.0.ssm_beta.weight"][2], "4")
            self.assertEqual(idx_map["blk.0.ssm_alpha.weight"][2], "4")
            self.assertEqual(idx_map["blk.0.hc_attn_down.weight"][2], "4")
            self.assertEqual(idx_map["blk.0.hc_attn_inject.weight"][2], "4")

            # Verify native_experts.txt has exactly 4 layers (0..3) and no blk.4
            exp_lines = [ln for ln in (out / "native_experts.txt").read_text().splitlines() if not ln.startswith("#")]
            self.assertEqual(len(exp_lines), 4)
            self.assertEqual([int(ln.split()[0]) for ln in exp_lines], [0, 1, 2, 3])

            # Verify STRP v1 profile.bin header and pair count
            prof = (out / "profile.bin").read_bytes()
            self.assertEqual(prof[:4], b"STRP")
            ver, nl, ne, want, n_ranked = struct.unpack("<5I", prof[4:24])
            self.assertEqual((ver, nl, ne, want, n_ranked), (1, 4, 2, 8, 8))
            self.assertEqual(len(prof), 24 + 8 * 4)

            # The consumer opens the exact shard named in the expert table.
            row = exp_lines[2].split()
            referenced = [out / name for name in row[-1].split(',')]
            self.assertEqual([link.resolve() for link in referenced], [shard2, shard1, shard2])
            for i, link in enumerate(referenced):
                with link.open('rb') as stream:
                    stream.seek(int(row[5 + i]))
                    self.assertEqual(stream.read(exp_q8.nbytes), exp_q8.tobytes())
            linked = referenced[0]
            linked.unlink()
            linked.symlink_to(shard1)
            QP.pack_qwen4(shard1, out)
            self.assertEqual(linked.resolve(), shard2)
            with shard2.open('r+b') as stream:
                stream.seek(G.GGUFFile(shard2).data_start)
                stream.write(b'\x01')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                QP.pack_qwen4(shard1, out, source_sha256=digests)
            self.assertNotEqual(QP.pack_qwen4(shard1, out)['source_shards'], manifest['source_shards'])
            shard2.write_bytes(shard2.read_bytes()[:G.GGUFFile(shard2).data_start + 1])
            with self.assertRaisesRegex(ValueError, "truncated tensor"):
                QP.pack_qwen4(shard1, out)


@unittest.skipUnless(REAL_SHARD1.is_file(), "Real Qwen4-35B-A3B GGUF not present on this machine")
class TestQwen4PackRealWeights(unittest.TestCase):
    def test_embedded_mtp_accepts_the_published_indexer_norms(self) -> None:
        g = G.GGUFFile(REAL_SHARD1)
        by_name = MTP.validate_source(g, "embedded")
        for name in ("blk.40.indexer.q_norm.weight", "blk.40.indexer.k_norm.weight"):
            info = by_name[name]
            self.assertEqual((info.type_name, tuple(info.shape)), ("F32", (128,)))

    def test_real_fused_tensors_bit_exact_and_bf16_precision(self) -> None:
        g = G.GGUFFile(REAL_SHARD1)
        mm = np.memmap(REAL_SHARD1, dtype=np.uint8, mode="r")
        by_name = {t.name: t for t in g.tensors}

        # 1. attn_qkv_gate (Q4_K): bit-exact row split & zero dequant error
        for layer in (0, 1, 38):
            t = by_name[f"blk.{layer}.attn_qkv_gate.weight"]
            raw = mm[g.data_start + t.offset : g.data_start + t.offset + t.expected_bytes()]
            raw_qkv, raw_gate = QP.split_quant_rows(raw, t.shape, t.type_name, 8192, 4096)
            self.assertTrue(np.array_equal(np.concatenate([raw_qkv, raw_gate]), raw))
            # Check first & last row dequant equivalence against full tensor slice
            rb = QP.row_bytes_for(2048, "Q4_K")
            dq_full_head = QP.dequantize_f32(raw[:rb], "Q4_K")
            dq_qkv_head = QP.dequantize_f32(raw_qkv[:rb], "Q4_K")
            dq_full_cut = QP.dequantize_f32(raw[8192 * rb : 8193 * rb], "Q4_K")
            dq_gate_head = QP.dequantize_f32(raw_gate[:rb], "Q4_K")
            self.assertEqual(float(np.max(np.abs(dq_full_head - dq_qkv_head))), 0.0)
            self.assertEqual(float(np.max(np.abs(dq_full_cut - dq_gate_head))), 0.0)

        # 2. ssm_beta_alpha (Q8_0) & hc_{attn,ffn}_down_inject (Q8_0): bit-exact row split & dequant exact
        for name, r_a, r_b in [
            ("blk.0.ssm_beta_alpha.weight", 32, 32),
            ("blk.0.hc_attn_down_inject.weight", 256, 4),
            ("blk.39.hc_ffn_down_inject.weight", 256, 4),
        ]:
            t = by_name[name]
            raw = mm[g.data_start + t.offset : g.data_start + t.offset + t.expected_bytes()]
            raw_a, raw_b = QP.split_quant_rows(raw, t.shape, t.type_name, r_a, r_b)
            self.assertTrue(np.array_equal(np.concatenate([raw_a, raw_b]), raw))
            dq_full = QP.dequantize_f32(raw, "Q8_0").reshape(t.shape[1], t.shape[0])
            dq_a = QP.dequantize_f32(raw_a, "Q8_0").reshape(r_a, t.shape[0])
            dq_b = QP.dequantize_f32(raw_b, "Q8_0").reshape(r_b, t.shape[0])
            self.assertEqual(float(np.max(np.abs(dq_full[:r_a] - dq_a))), 0.0)
            self.assertEqual(float(np.max(np.abs(dq_full[r_a:] - dq_b))), 0.0)
            # BF16 RNE conversion check: finite, relative error bounded by BF16 machine eps (~3.9e-3)
            bf16_a = QP.f32_to_bf16_rne(dq_a)
            back_a = (np.frombuffer(bf16_a, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(r_a, t.shape[0])
            self.assertTrue(np.isfinite(back_a).all())
            denom = np.maximum(np.abs(dq_a), 1e-6)
            self.assertLess(float(np.max(np.abs(back_a - dq_a) / denom)), 4e-3)


if __name__ == "__main__":
    unittest.main()
