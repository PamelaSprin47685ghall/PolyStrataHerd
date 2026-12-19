#!/usr/bin/env python3
"""侧车专测：tools/elf_note_audit.py 的 --threads-json（方案 B 最小切片）。

锁死以下行为（既有 test_elf_note_audit.py / keyunion 两文件断言不改）：

1. 无侧车（默认路径）逐字不变：``threads == infer_threads(name)`` 仍成立，
   载荷 thread-like 键（``threads``/``block_size``）仍不被采信。
2. 侧车命中优先于 infer，按原始核名精确匹配；未命中回落 infer 不变。
3. UNKNOWN 核被侧车显式定到 256 后进入 cliff 判定（离开 vgpr_unknown）。
4. 侧车加载失败 fail-closed：文件缺失 / JSON 损坏 / 非对象 / 非整数 /
   bool / 越界值（不在 {128,256,512}）/ 空核名 → 具名 stderr + 退出码 2，
   绝不静默回落 infer 继续审计。
5. 空对象 ``{}`` 是合法 no-op 侧车（与无侧车等价）。
"""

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
# Minimal msgpack encoder (test-local, mirrors test_elf_note_audit.py)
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
        return bytes([v & 0xFF])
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


def run_tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True, text=True, timeout=60)


def payload_with_mystery(vgpr=200):
    """一条名无线程提示的核（infer=None）+ 一条可推断核（256t）。"""
    return {
        "mtgpu": {
            "kernels": [
                {"name": "mystery_kernel_xyz", "vgpr": vgpr, "smem": 10,
                 "priv": 0, "atom": 0},
                {"name": "k_known_256t", "vgpr": 40, "smem": 100,
                 "priv": 0, "atom": 0},
            ]
        }
    }


class SidecarNormalizeTests(unittest.TestCase):
    """normalize_kernels(threads_sidecar=...) 内存级合同。"""

    def test_no_sidecar_is_verbatim_default(self):
        payload = payload_with_mystery()
        base = audit.normalize_kernels(payload)
        explicit_none = audit.normalize_kernels(
            payload, threads_sidecar=None)
        empty = audit.normalize_kernels(payload, threads_sidecar={})
        self.assertEqual(base, explicit_none)
        self.assertEqual(base, empty)
        for rec in base:
            self.assertEqual(rec["threads"],
                             audit.infer_threads(rec["name"]))

    def test_hit_overrides_infer_and_unknown_enters_cliff(self):
        records = audit.normalize_kernels(
            payload_with_mystery(vgpr=200),
            threads_sidecar={"mystery_kernel_xyz": 256})
        self.assertEqual(records[0]["threads"], 256)
        result = audit.audit_kernels(records)
        # 离开 UNKNOWN：256T cliff=64，vgpr=200 必须判超限。
        self.assertEqual(result["vgpr_unknown"], [])
        self.assertEqual(
            [v["name"] for v in result["vgpr_over_cliff"]],
            ["mystery_kernel_xyz"])
        self.assertEqual(result["vgpr_over_cliff"][0]["cliff"], 64)
        self.assertTrue(result["failed"])

    def test_sidecar_can_move_kernel_to_wider_cliff(self):
        # 名提示 256t 但发射点实际 512t：侧车 512 后 vgpr=100 不再超限。
        payload = [{"name": "k_known_256t", "vgpr": 100, "smem": 10,
                    "priv": 0, "atom": 0}]
        without = audit.audit_kernels(audit.normalize_kernels(payload))
        self.assertEqual(len(without["vgpr_over_cliff"]), 1)
        with_sc = audit.audit_kernels(audit.normalize_kernels(
            payload, threads_sidecar={"k_known_256t": 512}))
        self.assertEqual(with_sc["vgpr_over_cliff"], [])
        self.assertFalse(with_sc["failed"])

    def test_miss_falls_back_to_infer_unchanged(self):
        records = audit.normalize_kernels(
            payload_with_mystery(),
            threads_sidecar={"some_other_kernel": 512})
        self.assertIsNone(records[0]["threads"])
        self.assertEqual(records[1]["threads"], 256)

    def test_payload_threads_key_still_not_trusted_with_sidecar(self):
        # 载荷自带 threads=128 陷阱键：无侧车命中时仍为 infer 结果。
        payload = [{"name": "k_plain", "vgpr": 1, "smem": 1, "threads": 128}]
        recs = audit.normalize_kernels(payload, threads_sidecar={})
        self.assertIsNone(recs[0]["threads"])
        recs2 = audit.normalize_kernels(
            payload, threads_sidecar={"k_plain": 512})
        self.assertEqual(recs2[0]["threads"], 512)
        self.assertIn("threads", recs2[0]["raw_keys"])

    def test_extract_kernels_sidecar_passthrough(self):
        data = make_object(payload_with_mystery())
        records = audit.extract_kernels(
            data, threads_sidecar={"mystery_kernel_xyz": 128})
        self.assertEqual(records[0]["threads"], 128)


class SidecarLoadTests(unittest.TestCase):
    """load_threads_sidecar 校验矩阵：坏值一律 NoteError（fail-closed）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, text: str) -> Path:
        p = self.dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_missing_file_fails_closed(self):
        with self.assertRaises(audit.NoteError) as ctx:
            audit.load_threads_sidecar(self.dir / "nope.json")
        self.assertIn("--threads-json", str(ctx.exception))

    def test_corrupt_json_fails_closed(self):
        p = self._write("bad.json", "{not json")
        with self.assertRaises(audit.NoteError) as ctx:
            audit.load_threads_sidecar(p)
        self.assertIn("--threads-json", str(ctx.exception))

    def test_non_object_fails_closed(self):
        for text in ("[1, 2]", '"x"', "42", "null"):
            with self.subTest(text=text):
                p = self._write("shape.json", text)
                with self.assertRaises(audit.NoteError):
                    audit.load_threads_sidecar(p)

    def test_bad_values_fail_closed(self):
        cases = [
            ('{"k": 64}', "out-of-set value"),
            ('{"k": 0}', "zero value"),
            ('{"k": "256"}', "string value"),
            ('{"k": 256.0}', "float value"),
            ('{"k": true}', "bool value"),
            ('{"k": null}', "null value"),
            ('{"": 256}', "empty kernel name"),
        ]
        for text, label in cases:
            with self.subTest(label=label):
                p = self._write("badval.json", text)
                with self.assertRaises(audit.NoteError) as ctx:
                    audit.load_threads_sidecar(p)
                self.assertIn("--threads-json", str(ctx.exception))

    def test_good_sidecar_loads_and_empty_object_ok(self):
        p = self._write("good.json", json.dumps(
            {"mystery_kernel_xyz": 256, "k_known_256t": 512}))
        self.assertEqual(audit.load_threads_sidecar(p),
                         {"mystery_kernel_xyz": 256, "k_known_256t": 512})
        empty = self._write("empty.json", "{}")
        self.assertEqual(audit.load_threads_sidecar(empty), {})


class SidecarCliTests(unittest.TestCase):
    """CLI 级：默认路径零变化 + 侧车对照 + 坏侧车 exit 2。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _obj(self, name="decode.cu.o", vgpr=200) -> Path:
        p = self.dir / name
        p.write_bytes(make_object(payload_with_mystery(vgpr)))
        return p

    def _sidecar(self, obj_dict, name="threads.json") -> Path:
        p = self.dir / name
        p.write_text(json.dumps(obj_dict), encoding="utf-8")
        return p

    def test_default_path_unknown_unchanged(self):
        obj = self._obj()
        proc = run_tool("--audit", str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VGPR_UNKNOWN: mystery_kernel_xyz", proc.stdout)

    def test_sidecar_cli_moves_unknown_into_cliff(self):
        obj = self._obj()
        sc = self._sidecar({"mystery_kernel_xyz": 256})
        proc = run_tool("--audit", "--threads-json", str(sc), str(obj))
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertNotIn("VGPR_UNKNOWN", proc.stdout)
        self.assertIn("AUDIT_VGPR_CLIFF: mystery_kernel_xyz", proc.stdout)

    def test_sidecar_cli_json_carries_threads(self):
        obj = self._obj()
        sc = self._sidecar({"mystery_kernel_xyz": 512})
        out = self.dir / "out.json"
        proc = run_tool("--json", str(out), "--threads-json", str(sc),
                        str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(out.read_text())
        kernels = {k["name"]: k for k in data["decode"]["kernels"]}
        self.assertEqual(kernels["mystery_kernel_xyz"]["threads"], 512)
        self.assertEqual(kernels["k_known_256t"]["threads"], 256)

    def test_bad_sidecar_cli_exit2_named_stderr(self):
        obj = self._obj()
        cases = []
        missing = self.dir / "absent.json"
        cases.append(("missing", str(missing)))
        corrupt = self.dir / "corrupt.json"
        corrupt.write_text("{oops", encoding="utf-8")
        cases.append(("corrupt", str(corrupt)))
        badval = self._sidecar({"mystery_kernel_xyz": 42}, "badval.json")
        cases.append(("badval", str(badval)))
        for label, path in cases:
            with self.subTest(label=label):
                proc = run_tool("--audit", "--threads-json", path, str(obj))
                self.assertEqual(proc.returncode, audit.EXIT_ERROR)
                self.assertIn("--threads-json", proc.stderr)
                # fail-closed：不得静默回落 infer 继续审计出表。
                self.assertNotIn("VGPR_UNKNOWN", proc.stdout)
                self.assertNotIn("AUDIT", proc.stdout)

    def test_empty_sidecar_cli_equals_default(self):
        obj = self._obj()
        sc = self._sidecar({})
        proc = run_tool("--audit", "--threads-json", str(sc), str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VGPR_UNKNOWN: mystery_kernel_xyz", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
