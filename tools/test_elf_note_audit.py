#!/usr/bin/env python3
"""Synthetic tests for tools/elf_note_audit.py (no real mp21 objects)."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "elf_note_audit.py"
sys.path.insert(0, str(HERE))

import elf_note_audit as audit  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal msgpack encoder (test-local, mirrors the documented note shape)
# ---------------------------------------------------------------------------

def _enc_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    n = len(raw)
    if n < 32:
        return bytes([0xA0 | n]) + raw
    if n < 256:
        return b"\xd9" + bytes([n]) + raw
    return b"\xda" + struct.pack(">H", n) + raw


def _enc_int(v: int) -> bytes:
    if -32 <= v < 0:
        return bytes([v & 0xFF])                      # negative fixint
    if -128 <= v < -32:
        return b"\xd0" + struct.pack(">b", v)
    if -32768 <= v < 0:
        return b"\xd1" + struct.pack(">h", v)
    if v < 0:
        return b"\xd2" + struct.pack(">i", v)
    if 0 <= v < 128:
        return bytes([v])
    if 0 <= v < 256:
        return b"\xcc" + bytes([v])
    if 0 <= v < 65536:
        return b"\xcd" + struct.pack(">H", v)
    return b"\xce" + struct.pack(">I", v)


def _enc(obj) -> bytes:
    if obj is None:
        return b"\xc0"
    if obj is True:
        return b"\xc3"
    if obj is False:
        return b"\xc2"
    if isinstance(obj, int):
        return _enc_int(obj)
    if isinstance(obj, str):
        return _enc_str(obj)
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        head = bytes([0x90 | n]) if n < 16 else b"\xdc" + struct.pack(">H", n)
        return head + b"".join(_enc(x) for x in obj)
    if isinstance(obj, dict):
        n = len(obj)
        head = bytes([0x80 | n]) if n < 16 else b"\xde" + struct.pack(">H", n)
        return head + b"".join(_enc(k) + _enc(v) for k, v in obj.items())
    raise TypeError(type(obj))


def make_object(payload_obj, prefix: bytes = b"\x7fELF-synthetic") -> bytes:
    return prefix + b"MTGPU\x00" + _enc(payload_obj)


def make_padded_object(payload_obj, pad_len: int,
                       prefix: bytes = b"\x7fELF-synthetic") -> bytes:
    """Marker + ``pad_len`` ELF alignment zero bytes + msgpack payload.

    Real mp_21 objects show exactly this shape: ``MTGPU\\x00`` then
    ``00 00`` then the fixmap (``82 ad "mtgpu.kernels"...``).  Decoding
    the first padding byte yields int(0), which is the defect under test.
    """
    return prefix + b"MTGPU\x00" + b"\x00" * pad_len + _enc(payload_obj)


def good_payload():
    return {
        "mtgpu": {
            "kernels": [
                {
                    "name": "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_kernel_256t",
                    ".temp_reg_count": 48,
                    ".shared_memory_size": 2580,
                    ".private_memory_size": 0,
                    ".global_atomic_count": 0,
                },
                {
                    "name": "leap_q4_gdn_fp16_head32_512_seqs4_kernel",
                    "temp_reg_count": 123,
                    "shared_memory_size": 2644,
                    "private_memory_size": 0,
                    "global_atomic_count": 0,
                },
            ]
        }
    }


def run_tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True, text=True, timeout=60)


class DecoderTests(unittest.TestCase):
    def test_builtin_decoder_roundtrip_all_shapes(self):
        # Force the built-in decoder regardless of environment msgpack.
        obj = {"a": [1, 300, True, None, "x" * 40], "b": {"c": -5}}
        raw = _enc(obj)
        dec = audit._Decoder(raw)
        self.assertEqual(dec.decode(), obj)

    def test_normalize_dotted_aliases(self):
        records = audit.normalize_kernels(good_payload())
        self.assertEqual(len(records), 2)
        r0 = records[0]
        self.assertEqual((r0["vgpr"], r0["smem"], r0["priv"], r0["atom"]),
                         (48, 2580, 0, 0))
        self.assertEqual(r0["threads"], 256)
        self.assertEqual(records[1]["threads"], 512)
        self.assertEqual(r0[".temp_reg_count"], 48)

    def test_normalize_bare_list_and_symbol_alias(self):
        payload = [{"symbol": "k_128t", "vgpr": 100, "smem": 100}]
        records = audit.normalize_kernels(payload)
        self.assertEqual(records[0]["name"], "k_128t")
        self.assertEqual(records[0]["priv"], 0)   # cdm15d default
        self.assertEqual(records[0]["atom"], 0)
        # 128T cliff is 128, so vgpr=100 must NOT be judged over.
        result = audit.audit_kernels(records)
        self.assertFalse(result["failed"])
        self.assertEqual(result["vgpr_over_cliff"], [])

    def test_missing_vgpr_fails_closed(self):
        with self.assertRaises(audit.NoteError):
            audit.normalize_kernels([{"name": "k", "smem": 10}])

    def test_empty_name_falls_back_to_symbol(self):
        # name:"" must not shadow symbol (consumer or-chain parity);
        # numeric 0 stays a valid value after the name-only fix.
        payload = [{"name": "", "symbol": "k_sym_128t",
                    "vgpr": 0, "smem": 2580, "priv": 0, "atom": 0}]
        records = audit.normalize_kernels(payload)
        self.assertEqual(records[0]["name"], "k_sym_128t")
        self.assertEqual(records[0]["threads"], 128)  # inferred from symbol
        self.assertEqual(records[0]["vgpr"], 0)

    def test_all_missing_or_empty_names_fails_closed(self):
        for rec in ({"vgpr": 1, "smem": 1},
                    {"name": "", ".name": "", "symbol": ""},
                    {"name": "", "symbol": None}):
            rec.setdefault("vgpr", 1)
            rec.setdefault("smem", 1)
            with self.assertRaises(audit.NoteError):
                audit.normalize_kernels([rec])

    def test_no_kernels_fails_closed_with_summary(self):
        with self.assertRaises(audit.NoteError) as ctx:
            audit.normalize_kernels({"mtgpu": {"other": 1}})
        self.assertIn("dict", str(ctx.exception))


class AuditRuleTests(unittest.TestCase):
    def _one(self, **kw):
        rec = {"name": "zz_kernel_256t", "vgpr": 40, "smem": 1000,
               "priv": 0, "atom": 0, "threads": 256}
        rec.update(kw)
        return rec

    def test_priv_mutant(self):
        r = audit.audit_kernels([self._one(priv=24)])
        self.assertTrue(r["failed"])
        self.assertEqual(r["violations"][0]["rule"], "PRIV_NONZERO")

    def test_smem_mutant(self):
        r = audit.audit_kernels([self._one(smem=3073)])
        self.assertEqual(r["violations"][0]["rule"], "SMEM_OVER_3072")

    def test_atom_mutant(self):
        r = audit.audit_kernels([self._one(atom=1)])
        self.assertEqual(r["violations"][0]["rule"], "ATOM_NONZERO")

    def test_vgpr_cliff_per_thread_block_not_blanket_64(self):
        # 512T vgpr=100 exceeds 64 but is under the 124 cliff: clean.
        rec512 = self._one(name="h_512t", vgpr=100, threads=512)
        self.assertFalse(audit.audit_kernels([rec512])["failed"])
        # 256T vgpr=65 exceeds the 64 cliff: counted, not a hard violation.
        r = audit.audit_kernels([self._one(vgpr=65)])
        self.assertEqual(len(r["vgpr_over_cliff"]), 1)
        self.assertTrue(r["failed"])

    def test_unknown_threads_not_judged(self):
        rec = {"name": "mystery_kernel", "vgpr": 200, "smem": 10,
               "priv": 0, "atom": 0, "threads": None}
        r = audit.audit_kernels([rec])
        self.assertEqual(r["vgpr_unknown"], ["mystery_kernel"])
        self.assertFalse(r["failed"])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def test_a_normal_multikernel_and_json(self):
        obj = self._write("decode.cu.o", make_object(good_payload()))
        out_json = self.dir / "out.json"
        proc = run_tool("--json", str(out_json), "--audit", str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("imma_u4_moe_decode_gu_sk2", proc.stdout)
        data = json.loads(out_json.read_text())
        self.assertIn("decode", data)
        kernels = data["decode"]["kernels"]
        self.assertEqual(len(kernels), 2)
        self.assertEqual(kernels[0]["vgpr"], 48)
        self.assertEqual(kernels[0][".temp_reg_count"], 48)
        self.assertEqual(data["decode"]["summary"]["count"], 2)

    def test_b_audit_mutants_caught(self):
        cases = [
            ("priv", {"priv": 8}),
            ("smem", {"smem": 4096}),
            ("atom", {"atom": 2}),
        ]
        for label, patch in cases:
            payload = good_payload()
            payload["mtgpu"]["kernels"][0].update(patch)
            obj = self._write(f"mut_{label}.o", make_object(payload))
            proc = run_tool("--audit", str(obj))
            self.assertEqual(proc.returncode, 1, (label, proc.stdout, proc.stderr))
            self.assertIn("AUDIT_FAIL", proc.stdout)

    def test_c_no_marker_nonzero(self):
        obj = self._write("plain.o", b"\x7fELF" + b"\x00" * 64)
        proc = run_tool(str(obj))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("MTGPU", proc.stderr)

    def test_d_truncated_payload_nonzero(self):
        full = make_object(good_payload())
        obj = self._write("trunc.o", full[:len(full) // 2])
        proc = run_tool(str(obj))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error", proc.stderr.lower())

    def test_e_empty_payload_nonzero(self):
        obj = self._write("bare.o", b"\x7fELF" + b"MTGPU\x00")
        proc = run_tool(str(obj))
        self.assertNotEqual(proc.returncode, 0)

    def test_missing_file_nonzero(self):
        proc = run_tool(str(self.dir / "does_not_exist.o"))
        self.assertNotEqual(proc.returncode, 0)

    def test_short_name_mapping(self):
        self.assertEqual(audit.short_object_name(Path("x/decode.cu.o")), "decode")
        self.assertEqual(audit.short_object_name(Path("x/saw4.hip.o")), "saw4")
        self.assertEqual(audit.short_object_name(Path("x/gdn_leap.hip.o")), "gdn_leap")
        self.assertEqual(audit.short_object_name(Path("x/qsa_fp16.hip.o")), "qsa_fp16")


class PaddingTests(unittest.TestCase):
    """ELF note alignment zero-padding between marker and payload."""

    def test_pad0_regression_still_works(self):
        # 0-byte padding: the original (pre-fix) shape must not break.
        data = make_padded_object(good_payload(), 0)
        self.assertEqual(len(audit.extract_kernels(data)), 2)

    def test_pad2_real_shape_works(self):
        # The exact field shape: MTGPU\x00 + 00 00 + fixmap.
        data = make_padded_object(good_payload(), 2)
        self.assertEqual(data.split(b"MTGPU\x00", 1)[1][:2], b"\x00\x00")
        records = audit.extract_kernels(data)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["vgpr"], 48)

    def test_pad1_and_pad4_work(self):
        for pad in (1, 4):
            with self.subTest(pad=pad):
                data = make_padded_object(good_payload(), pad)
                self.assertEqual(len(audit.extract_kernels(data)), 2)

    def test_pad8_boundary_works(self):
        # MAX_NOTE_PADDING itself is still accepted.
        data = make_padded_object(good_payload(), 8)
        self.assertEqual(len(audit.extract_kernels(data)), 2)

    def test_pad_over_max_fails_closed(self):
        # 9+ zero bytes exceed the bounded scan: must fail closed, and
        # the error must summarize the per-offset attempts.
        for pad in (9, 16):
            with self.subTest(pad=pad):
                data = make_padded_object(good_payload(), pad)
                with self.assertRaises(audit.NoteError) as ctx:
                    audit.extract_kernels(data)
                msg = str(ctx.exception)
                self.assertIn("+0:", msg)
                self.assertIn("+8:", msg)

    def test_pure_zero_padding_fails_closed(self):
        # Marker + zeros only (no payload at all): fail closed.
        for pad in (1, 2, 4, 8, 32):
            with self.subTest(pad=pad):
                data = b"\x7fELF" + b"MTGPU\x00" + b"\x00" * pad
                with self.assertRaises(audit.NoteError):
                    audit.extract_payload_object(data)

    def test_lone_int0_payload_fails_closed(self):
        # A payload that is genuinely just int(0) must never be swallowed
        # as success by the padding skip (normalize gate still applies).
        data = b"\x7fELF" + b"MTGPU\x00" + b"\x00"
        with self.assertRaises(audit.NoteError) as ctx:
            audit.extract_kernels(data)
        self.assertIn("no kernel records", str(ctx.exception))

    def test_pad_then_truncated_payload_fails_closed(self):
        # Padding present but payload truncated afterwards: fail closed.
        full = make_padded_object(good_payload(), 2)
        truncated = full[:len(full) // 2]
        with self.assertRaises(audit.NoteError):
            audit.extract_kernels(truncated)

    def test_pad_cli_exit_codes(self):
        # CLI level: padded-good exits 0, padded-truncated exits 2.
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "padgood.o"
            good.write_bytes(make_padded_object(good_payload(), 2))
            proc = run_tool(str(good))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("int(0)", proc.stderr)

            full = make_padded_object(good_payload(), 2)
            bad = Path(tmp) / "padtrunc.o"
            bad.write_bytes(full[:len(full) // 2])
            proc = run_tool(str(bad))
            self.assertEqual(proc.returncode, 2, proc.stdout)
            self.assertIn("error", proc.stderr.lower())


class MutationSelfCheckTests(unittest.TestCase):
    """Self-check: killing the padding skip must kill the pad2 case."""

    def test_old_behavior_kills_pad2_case(self):
        # Simulate the pre-fix extractor (MAX_NOTE_PADDING pinned to 0,
        # i.e. decode at the marker offset only) in-process.
        old_max = audit.MAX_NOTE_PADDING
        try:
            audit.MAX_NOTE_PADDING = 0
            data = make_padded_object(good_payload(), 2)
            with self.assertRaises(audit.NoteError) as ctx:
                audit.extract_kernels(data)
            self.assertIn("int(0)", str(ctx.exception))
        finally:
            audit.MAX_NOTE_PADDING = old_max
        # Restored: the same object extracts again.
        self.assertEqual(len(audit.extract_kernels(
            make_padded_object(good_payload(), 2))), 2)

    def test_vgpr_zero_and_empty_name_fallback_survive_padding(self):
        # Zero-alias (vgpr=0) and empty-string name fallback must keep
        # working through the padded path (no truthiness swallowing).
        payload = [{"name": "", "symbol": "k_sym_128t",
                    "vgpr": 0, "smem": 2580, "priv": 0, "atom": 0}]
        data = make_padded_object(payload, 2)
        records = audit.extract_kernels(data)
        self.assertEqual(records[0]["name"], "k_sym_128t")
        self.assertEqual(records[0]["vgpr"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
