#!/usr/bin/env python3
"""对抗性契约测试：锁定 tools/elf_note_audit.py 的 raw_keys 观测行为。

本文件只读被测工具，不修改任何实现源码。契约要点（以当前工具源码
现场复核为准）：

1. 归一化：每条记录含排序去重的 ``raw_keys``，值等于该原始记录的键
   集合（``str(k)`` 归一）；对象级 union 为全部记录键集的排序并集。
2. 同源输出：``--json`` 每对象条目的 ``raw_keys`` 与 CLI 表格汇总行
   打印的并集同源一致（同一 ``object_raw_keys`` 变量）；无 ``--json``
   时表格汇总行仍打印 ``raw_keys``。
3. 兼容不变：归一化字段集、退出码口径（0/1/2）、阈值常量
   （SMEM 3072、cliff {256:64, 512:124, 128:128}）不变；``threads``
   仍只来自 ``infer_threads(name)``，不得按载荷键猜测裁决。

语义边界（写死在本测试的 docstring，供后来者勿越界）：

- ``raw_keys`` 仅观测，不产生 PASS 结论：它不参与阈值、审计裁决或
  退出码；键集齐全/缺失既不能把失败洗成通过，也不能把通过判成失败。
- UNKNOWN 维持不判不清零：``threads`` 无法从 kernel 名推断时，
  VGPR 只记 ``VGPR_UNKNOWN``、不判超限、不计 failed；即使载荷里出现
  thread-like 键（如 ``threads``/``block_size``），也不得据此裁决或
  清零未知状态。
- 最终以远端 ELF 原件键全集为准：本测试中的合成载荷只用于构造
  异构键集、冲突键与边界值的验证场景，合成键全集不冒充真实
  ``mp_21`` 对象原件的键全集；原件键全集须以远端实物复核。
"""

import ast
import copy
import inspect
import json
import re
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
# Minimal msgpack encoder (test-local; mirrors test_elf_note_audit.py)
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


# ---------------------------------------------------------------------------
# Oracles / evaluators
# ---------------------------------------------------------------------------

EXPECTED_FIELD_SET = {
    "name", "vgpr", "smem", "priv", "atom",
    ".temp_reg_count", ".shared_memory_size",
    ".private_memory_size", ".global_atomic_count",
    "threads", "raw_keys",
}


def hetero_payload():
    """三条记录，键集互不相同，且埋 thread-like 冲突键陷阱。

    R0: dotted 全字段，名含 256t。
    R1: undotted 别名 + symbol 128t，另带 block_size=512（与名推断 128
        冲突）与自创键 vendor_trace。
    R2: 名无线程提示，载荷带 threads=256 陷阱键与非字符串键 7；
        threads 必须仍为 None（UNKNOWN），不得按载荷键裁决。
    """
    return {
        "mtgpu": {
            "kernels": [
                {
                    "name": "k_a_256t",
                    ".temp_reg_count": 48,
                    ".shared_memory_size": 2580,
                    ".private_memory_size": 0,
                    ".global_atomic_count": 0,
                },
                {
                    "symbol": "k_b_128t",
                    "vgpr": 100,
                    "smem": 1000,
                    "priv": 0,
                    "atom": 0,
                    "block_size": 512,
                    "vendor_trace": 1,
                },
                {
                    "name": "k_c_mystery",
                    "vgpr": 200,
                    "smem": 10,
                    "priv": 0,
                    "atom": 0,
                    "threads": 256,
                    7: "int-key",
                },
            ]
        }
    }


def expected_per_record_keys(payload):
    recs = payload["mtgpu"]["kernels"]
    return [sorted({str(k) for k in rec.keys()}) for rec in recs]


def expected_union(payload):
    union = set()
    for keys in expected_per_record_keys(payload):
        union.update(keys)
    return sorted(union)


def evaluate_records(records, per_record_keys):
    """契约评估器（纯断言）：字段集 / raw_keys / threads 来源 / 别名一致。

    任一项不合契约即抛 AssertionError，供真工具断言与变异体判红共用。
    """
    assert len(records) == len(per_record_keys), (
        f"记录数 {len(records)} != 期望 {len(per_record_keys)}")
    for i, (rec, exp_keys) in enumerate(zip(records, per_record_keys)):
        assert "raw_keys" in rec, f"记录 #{i} 缺 raw_keys 字段: {sorted(rec)}"
        assert set(rec.keys()) == EXPECTED_FIELD_SET, (
            f"记录 #{i} 字段集 {sorted(rec.keys())} != 期望 "
            f"{sorted(EXPECTED_FIELD_SET)}")
        assert rec["raw_keys"] == exp_keys, (
            f"记录 #{i} raw_keys {rec['raw_keys']} != 原始键集 {exp_keys}")
        assert rec["raw_keys"] == sorted(set(rec["raw_keys"])), (
            f"记录 #{i} raw_keys 未排序去重: {rec['raw_keys']}")
        assert rec["threads"] == audit.infer_threads(rec["name"]), (
            f"记录 #{i} threads={rec['threads']!r} 应只来自 "
            f"infer_threads({rec['name']!r})="
            f"{audit.infer_threads(rec['name'])!r}")
        assert rec[".temp_reg_count"] == rec["vgpr"], f"记录 #{i} vgpr 别名不一致"
        assert rec[".shared_memory_size"] == rec["smem"], f"记录 #{i} smem 别名不一致"
        assert rec[".private_memory_size"] == rec["priv"], f"记录 #{i} priv 别名不一致"
        assert rec[".global_atomic_count"] == rec["atom"], f"记录 #{i} atom 别名不一致"


def evaluate_object_union(records, object_raw_keys, payload):
    exp = expected_union(payload)
    assert object_raw_keys == exp, (
        f"对象级 union {object_raw_keys} != 期望并集 {exp}")
    assert object_raw_keys == audit.raw_keys_union(records), (
        "对象级 union 与 raw_keys_union(records) 不一致")
    assert object_raw_keys == sorted(set(object_raw_keys)), "union 未排序去重"


def parse_table_raw_keys(stdout: str):
    """解析 CLI 表格汇总行打印的 raw_keys 列表；缺失即判红。"""
    for line in stdout.splitlines():
        m = re.search(r"raw_keys=(\[.*\])\s*$", line.strip())
        if m:
            return ast.literal_eval(m.group(1))
    raise AssertionError(f"表格汇总行未打印 raw_keys:\n{stdout}")


def evaluate_cli(stdout: str, json_entry, payload):
    """CLI 同源评估：json 条目 raw_keys == 表格并集 == 期望并集。"""
    per_rec = expected_per_record_keys(payload)
    exp_union = expected_union(payload)
    table_union = parse_table_raw_keys(stdout)
    assert table_union == exp_union, (
        f"表格 raw_keys {table_union} != 期望并集 {exp_union}")
    records = None
    if json_entry is not None:
        assert "raw_keys" in json_entry, "--json 对象条目缺 raw_keys"
        assert json_entry["raw_keys"] == table_union, (
            f"json raw_keys {json_entry['raw_keys']} 与表格并集 "
            f"{table_union} 不同源不一致")
        records = json_entry["kernels"]
        evaluate_records(records, per_rec)
        evaluate_object_union(records, json_entry["raw_keys"], payload)
    return table_union


def run_tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True, text=True, timeout=60)


def run_script(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True, text=True, timeout=60)


# ---------------------------------------------------------------------------
# 1. 归一化 raw_keys 与对象级 union
# ---------------------------------------------------------------------------

class NormalizeRawKeysTests(unittest.TestCase):
    def test_per_record_raw_keys_equal_original_key_set_sorted(self):
        payload = hetero_payload()
        records = audit.normalize_kernels(payload)
        evaluate_records(records, expected_per_record_keys(payload))

    def test_int_key_normalized_to_str_in_raw_keys(self):
        payload = hetero_payload()
        records = audit.normalize_kernels(payload)
        self.assertIn("7", records[2]["raw_keys"])
        self.assertNotIn(7, records[2]["raw_keys"])

    def test_object_union_merges_heterogeneous_key_sets(self):
        payload = hetero_payload()
        records = audit.normalize_kernels(payload)
        evaluate_object_union(records, audit.raw_keys_union(records), payload)
        # 并集必须含第二、三条记录独有的键（只取首记录键的并集形态必红）。
        union = audit.raw_keys_union(records)
        first_only = sorted(records[0]["raw_keys"])
        self.assertNotEqual(union, first_only)
        for lone in ("block_size", "vendor_trace", "threads", "7", "symbol"):
            self.assertIn(lone, union)

    def test_single_record_union_equals_its_raw_keys(self):
        payload = [{"name": "solo_256t", "vgpr": 10, "smem": 20}]
        records = audit.normalize_kernels(payload)
        self.assertEqual(records[0]["raw_keys"], ["name", "smem", "vgpr"])
        self.assertEqual(audit.raw_keys_union(records), records[0]["raw_keys"])

    def test_extract_path_preserves_raw_keys(self):
        data = make_object(hetero_payload())
        records = audit.extract_kernels(data)
        evaluate_records(records, expected_per_record_keys(hetero_payload()))


# ---------------------------------------------------------------------------
# 2. --json 与表格同源；无 --json 表格仍打印
# ---------------------------------------------------------------------------

class CliSameSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, payload) -> Path:
        p = self.dir / name
        p.write_bytes(make_object(payload))
        return p

    def test_json_raw_keys_same_source_as_table_summary(self):
        payload = hetero_payload()
        obj = self._write("decode.cu.o", payload)
        out_json = self.dir / "out.json"
        proc = run_tool("--json", str(out_json), "--audit", str(obj))
        # R2 为 UNKNOWN（不判），其余在阈值内：审计退出码须为 0。
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VGPR_UNKNOWN: k_c_mystery", proc.stdout)
        data = json.loads(out_json.read_text())
        self.assertIn("decode", data)
        evaluate_cli(proc.stdout, data["decode"], payload)

    def test_table_still_prints_raw_keys_without_json(self):
        payload = hetero_payload()
        obj = self._write("decode.cu.o", payload)
        proc = run_tool(str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        table_union = parse_table_raw_keys(proc.stdout)
        self.assertEqual(table_union, expected_union(payload))

    def test_main_uses_single_object_raw_keys_variable(self):
        # 静态同源锁：main 内恰以单个 object_raw_keys 变量同时喂表格
        # 与 json 条目；_print_table 仅在未传参时才回退自算 union。
        main_src = inspect.getsource(audit.main)
        self.assertIn("object_raw_keys = raw_keys_union(records)", main_src)
        self.assertRegex(main_src, r"_print_table\([^)]*object_raw_keys")
        self.assertIn('"raw_keys": object_raw_keys', main_src)
        table_src = inspect.getsource(audit._print_table)
        self.assertIn("if raw_keys is None:", table_src)
        self.assertIn("raw_keys = raw_keys_union(records)", table_src)


# ---------------------------------------------------------------------------
# 3. 兼容不变：字段集 / 退出码 / 阈值常量 / threads 来源
# ---------------------------------------------------------------------------

class CompatibilityTests(unittest.TestCase):
    def test_default_field_set_exact(self):
        records = audit.normalize_kernels(hetero_payload())
        for rec in records:
            self.assertEqual(set(rec.keys()), EXPECTED_FIELD_SET)

    def test_threshold_constants(self):
        self.assertEqual(audit.SMEM_CLIFF, 3072)
        self.assertEqual(audit.VGPR_CLIFF_BY_THREADS,
                         {256: 64, 512: 124, 128: 128})
        self.assertEqual((audit.EXIT_OK, audit.EXIT_AUDIT_FAIL, audit.EXIT_ERROR),
                         (0, 1, 2))

    def test_smem_boundary_3072_pass_3073_fail(self):
        def rec(smem):
            return {"name": "k_256t", "vgpr": 10, "smem": smem,
                    "priv": 0, "atom": 0, "threads": 256}
        self.assertFalse(audit.audit_kernels([rec(3072)])["failed"])
        r = audit.audit_kernels([rec(3073)])
        self.assertTrue(r["failed"])
        self.assertEqual(r["violations"][0]["rule"], "SMEM_OVER_3072")

    def test_vgpr_cliff_boundaries_per_thread_block(self):
        # (threads, cliff)：cliff 本身须过，cliff+1 须判超限。
        for threads, cliff in ((256, 64), (512, 124), (128, 128)):
            with self.subTest(threads=threads):
                base = {"name": f"k_{threads}t", "smem": 10,
                        "priv": 0, "atom": 0, "threads": threads}
                ok = audit.audit_kernels([{**base, "vgpr": cliff}])
                self.assertFalse(ok["failed"])
                self.assertEqual(ok["vgpr_over_cliff"], [])
                over = audit.audit_kernels([{**base, "vgpr": cliff + 1}])
                self.assertTrue(over["failed"])
                self.assertEqual(over["vgpr_over_cliff"][0]["cliff"], cliff)

    def test_unknown_threads_not_judged_not_cleared(self):
        # UNKNOWN 维持不判不清零：单条未知时 failed=False 且名册保留；
        # 载荷 thread-like 键不得改变该状态（见 threads 来源矩阵）。
        rec = {"name": "mystery_kernel", "vgpr": 999, "smem": 10,
               "priv": 0, "atom": 0, "threads": None}
        r = audit.audit_kernels([rec])
        self.assertEqual(r["vgpr_unknown"], ["mystery_kernel"])
        self.assertFalse(r["failed"])
        mixed = audit.audit_kernels(
            [rec, {**rec, "name": "bad_256t", "vgpr": 10,
                   "threads": 256, "priv": 4}])
        self.assertEqual(mixed["vgpr_unknown"], ["mystery_kernel"])
        self.assertTrue(mixed["failed"])  # 仅因 priv 违规，未知仍不判

    def test_threads_only_from_infer_threads_matrix(self):
        # CCT 矩阵：名提示 × 载荷 thread-like 键，threads 恒为名推断。
        cases = [
            ({"name": "k_256t", "vgpr": 1, "smem": 1, "block_size": 512}, 256),
            ({"name": "k_plain", "vgpr": 1, "smem": 1, "threads": 256}, None),
            ({"name": "k_plain", "vgpr": 1, "smem": 1, "thread_block": 128}, None),
            ({"symbol": "k_128t", "vgpr": 1, "smem": 1, "block_size": 512}, 128),
            ({"name": "head32_512_x", "vgpr": 1, "smem": 1, "threads": 128}, 512),
        ]
        for rec_in, exp_threads in cases:
            with self.subTest(rec=sorted(str(k) for k in rec_in), exp=exp_threads):
                records = audit.normalize_kernels([dict(rec_in)])
                self.assertEqual(records[0]["threads"], exp_threads)
                self.assertEqual(records[0]["threads"],
                                 audit.infer_threads(records[0]["name"]))

    def test_normalize_source_never_reads_payload_thread_keys(self):
        src = inspect.getsource(audit.normalize_kernels)
        self.assertIn("infer_threads(name)", src)
        for banned in ('rec.get("threads"', 'rec.get("block_size"',
                       'rec.get("thread_block"', '"threads"]',
                       'rec["threads"]'):
            self.assertNotIn(banned, src)

    def test_exit_codes_0_1_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            good = d / "good.cu.o"
            good.write_bytes(make_object(
                [{"name": "k_256t", "vgpr": 10, "smem": 3073,
                  "priv": 0, "atom": 0}]))
            # 无 --audit：仅打印，退出 0（raw_keys 不参与退出码）。
            self.assertEqual(run_tool(str(good)).returncode, 0)
            # --audit 且 smem=3073 越界：退出 1。
            proc1 = run_tool("--audit", str(good))
            self.assertEqual(proc1.returncode, 1, proc1.stdout)
            self.assertIn("SMEM_OVER_3072", proc1.stdout)
            # 错误路径（缺 marker）：退出 2。
            bad = d / "bad.cu.o"
            bad.write_bytes(b"\x7fELF" + b"\x00" * 64)
            self.assertEqual(run_tool(str(bad)).returncode, 2)
            self.assertEqual(run_tool(str(d / "nope.cu.o")).returncode, 2)

    def test_raw_keys_observation_only_never_changes_audit(self):
        # 同一违规记录：增删自创键改变 raw_keys，结果不得改变（不洗白、
        # 不误判）；键集齐全也不能把失败洗成通过。
        base = {"name": "k_256t", "vgpr": 10, "smem": 3073,
                "priv": 0, "atom": 0}
        r1 = audit.audit_kernels(audit.normalize_kernels([dict(base)]))
        rich = {**base, "vendor_trace": 1, "extra_key": 2, "threads": 512}
        r2 = audit.audit_kernels(audit.normalize_kernels([rich]))
        self.assertTrue(r1["failed"] and r2["failed"])
        self.assertEqual([v["rule"] for v in r1["violations"]],
                         [v["rule"] for v in r2["violations"]])
        clean = {"name": "k_256t", "vgpr": 10, "smem": 100,
                 "priv": 0, "atom": 0}
        self.assertFalse(
            audit.audit_kernels(audit.normalize_kernels([dict(clean)]))["failed"])
        self.assertFalse(audit.audit_kernels(
            audit.normalize_kernels([{**clean, "whatever": 9}]))["failed"])


# ---------------------------------------------------------------------------
# 4. 变异体（内存副本 + 临时源码副本）逐个须被杀
# ---------------------------------------------------------------------------

class InMemoryMutantTests(unittest.TestCase):
    """对真记录的内存副本施加变异，评估器须判红（抛 AssertionError）。"""

    def setUp(self):
        self.payload = hetero_payload()
        self.per_rec = expected_per_record_keys(self.payload)
        self.records = audit.normalize_kernels(self.payload)

    def test_mutant_delete_raw_keys_outputs_killed(self):
        mutant = copy.deepcopy(self.records)
        for rec in mutant:
            del rec["raw_keys"]
        with self.assertRaises(AssertionError):
            evaluate_records(mutant, self.per_rec)

    def test_mutant_first_record_only_union_killed(self):
        mutant_union = sorted(self.records[0]["raw_keys"])
        with self.assertRaises(AssertionError):
            evaluate_object_union(self.records, mutant_union, self.payload)

    def test_mutant_threads_from_payload_key_killed(self):
        mutant = copy.deepcopy(self.records)
        # 模拟“threads 改读载荷键”：R1 取 block_size=512、R2 取 threads=256。
        mutant[1]["threads"] = 512
        mutant[2]["threads"] = 256
        with self.assertRaises(AssertionError):
            evaluate_records(mutant, self.per_rec)

    def test_mutant_threshold_constant_killed(self):
        rec3073 = {"name": "k_256t", "vgpr": 10, "smem": 3073,
                   "priv": 0, "atom": 0, "threads": 256}
        old = audit.SMEM_CLIFF
        try:
            audit.SMEM_CLIFF = 4096  # 变异：放宽 SMEM 悬崖
            with self.assertRaises(AssertionError):
                result = audit.audit_kernels([rec3073])
                assert result["failed"], "3073 在 4096 阈值下被误判通过"
        finally:
            audit.SMEM_CLIFF = old
        # 恢复后真阈值重新判红。
        self.assertTrue(audit.audit_kernels([rec3073])["failed"])

    def test_old_behavior_without_raw_keys_judged_red(self):
        # 旧行为负例：pre-raw_keys 归一化记录（无 raw_keys 字段、仅旧
        # 字段集）拿去走当前评估器必须判红，不得被当成通过。
        old_records = []
        for rec in self.records:
            legacy = {k: v for k, v in rec.items() if k != "raw_keys"}
            old_records.append(legacy)
        with self.assertRaises(AssertionError):
            evaluate_records(old_records, self.per_rec)


class SourceCopyMutantTests(unittest.TestCase):
    """临时副本源码变异：逐个跑变异后 CLI，契约评估须判红。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.tool_text = TOOL.read_text(encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _mutant_script(self, label: str, replacements):
        text = self.tool_text
        for old, new, count in replacements:
            self.assertEqual(
                text.count(old), count,
                f"变异 {label} 锚点命中 {text.count(old)} 次 != 期望 "
                f"{count}，工具源码已漂移，须复核后更新锚点: {old!r}")
            text = text.replace(old, new)
        script = self.dir / f"mutant_{label}.py"
        script.write_text(text, encoding="utf-8")
        return script

    def _write_obj(self, name: str, payload) -> Path:
        p = self.dir / name
        p.write_bytes(make_object(payload))
        return p

    def test_mutant_delete_raw_keys_output_killed(self):
        script = self._mutant_script("del_raw_keys", [
            ('            "raw_keys": record_raw_keys,\n', "", 1),
            ('            "raw_keys": object_raw_keys,\n', "", 1),
        ])
        payload = hetero_payload()
        obj = self._write_obj("decode.cu.o", payload)
        out_json = self.dir / "mut.json"
        proc = run_script(script, "--json", str(out_json), str(obj))
        entry = None
        if out_json.exists():
            entry = json.loads(out_json.read_text()).get("decode")
        with self.assertRaises(AssertionError):
            evaluate_cli(proc.stdout, entry, payload)

    def test_mutant_union_first_record_only_killed(self):
        script = self._mutant_script("first_only", [
            ('    return sorted({key for rec in records '
             'for key in rec.get("raw_keys", [])})',
             '    return sorted(records[0].get("raw_keys", [])) '
             'if records else []', 1),
        ])
        payload = hetero_payload()
        obj = self._write_obj("decode.cu.o", payload)
        out_json = self.dir / "mut.json"
        proc = run_script(script, "--json", str(out_json), str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = json.loads(out_json.read_text())["decode"]
        with self.assertRaises(AssertionError):
            evaluate_cli(proc.stdout, entry, payload)

    def test_mutant_threads_from_payload_killed(self):
        # 锚点随 --threads-json 侧车实现更新：infer 回落分支仍在
        # 条件表达式的 else 槽内；变异须替换整段 threads 表达式
        # 为读载荷键的版本（契约不变：threads 不得来自载荷键）。
        script = self._mutant_script("threads_payload", [
            ('            "threads": (threads_sidecar.get(name, '
             'infer_threads(name))\n'
             '                        if threads_sidecar is not None\n'
             '                        else infer_threads(name)),',
             '            "threads": rec.get("threads", '
             'rec.get("block_size")),', 1),
        ])
        payload = hetero_payload()
        obj = self._write_obj("decode.cu.o", payload)
        out_json = self.dir / "mut.json"
        proc = run_script(script, "--json", str(out_json), str(obj))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = json.loads(out_json.read_text())["decode"]
        with self.assertRaises(AssertionError):
            evaluate_cli(proc.stdout, entry, payload)

    def test_mutant_threshold_constant_killed(self):
        script = self._mutant_script("smem_cliff", [
            ("SMEM_CLIFF = 3072", "SMEM_CLIFF = 4096", 1),
        ])
        payload = [{"name": "k_256t", "vgpr": 10, "smem": 3073,
                    "priv": 0, "atom": 0}]
        obj = self._write_obj("decode.cu.o", payload)
        proc = run_script(script, "--audit", str(obj))
        with self.assertRaises(AssertionError):
            assert proc.returncode == 1, (
                f"变异阈值 4096 下 3073 应判失败(1)，实际 {proc.returncode}")
            assert "SMEM_OVER_3072" in proc.stdout


if __name__ == "__main__":
    unittest.main(verbosity=2)
