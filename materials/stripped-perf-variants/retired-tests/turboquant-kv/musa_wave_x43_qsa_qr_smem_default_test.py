#!/usr/bin/env python3
"""``HERD_MUSA_QSA_QR_SMEM`` 解析与消费门控的静态合同（对抗性，Wave X43）。

现场形态（``features/turboquant-kv/src/attention_overhaul.hip``，单解析站，无 abort）：
  ``ov_musa_qsa_qr_smem_enabled()`` 内 ``static const bool`` 惰性初始化，
  ``std::getenv("HERD_MUSA_QSA_QR_SMEM")`` 后直接 ``return v && v[0] == '1';``——
  这是**布尔首字符解析**，不是数值解析：无 atoi/strtol、无末尾校验、无钳制、
  无 fail-closed。任何首字符为 ``'1'`` 的值（含 ``"10"``/``"1x"``/``"11"``）均开，
  其余（含 unset/空串/``"0"``/``"2"``/``"01"``/``"abc"``/``" 1"``/``"true"``）均关。
  本文件只锁**当前语义**与计数基线，不主张收紧、改界或翻默认，不验真机行为。

与兄弟开关无关：本文件只锚 ``HERD_MUSA_QSA_QR_SMEM`` 一条 env；与
``HERD_MUSA_QSA_DIRECT_QGROUPS``（另有合同域）、``HERD_MUSA_QSA_DIRECT_MAX_KEYS``、
``HERD_MUSA_QSA_SPLIT_STEP`` 无任何耦合断言，变异亦只动本开关解析切片。

与既有覆盖分工：``musa_wave_qsa_sargs_park_query_test.py:209-210`` 仅以裸正则锚
``return v && v[0] == '1';`` 并入五门控默认值组，无语义表、无计数、无变异体，
不构成"锁"；``musa_wave_m4a_*`` 中 ``qr_smem`` 是其参考模型的内部布尔坐标，
不触本 env 解析点。本文件补齐：编译截取真解析体的 CCT 语义表、全文计数基线、
消费点门控锚与 ≥3 个切片变异体（含剥离负例）。

坐标轴（Algorithm G / CCT）：env 值形态（unset × 空串 × 首字符 '1' × 首字符非
'1' × '1' 后缀任意）× 解析形态（首字符/整串/数值 × 末尾校验在/删）× 消费点在/删。
同一"开/关"结果在不同坐标可达，合同逐坐标给出可观察签名（返回码/失败码），
不以单次绿灯代替坐标覆盖。
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
ENV_NAME = "HERD_MUSA_QSA_QR_SMEM"
FUNC = "ov_musa_qsa_qr_smem_enabled"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_QR_SMEM")'
RETURN_FORM = r"return\s+v\s*&&\s+v\[0\]\s*==\s*'1'\s*;"

# 当前锁定语义（布尔首字符形态，注释即判定标准）：
#   ON  ⟺ v != nullptr && v[0] == '1'   （无末尾校验："10"/"1x"/"11" 亦 ON）
#   OFF ⟺ 其余一切（含 unset、""、"0"、"2"、"01"、"abc"、" 1"、"true"、"-1"）
# 全程不 abort、不写 stderr（编译子进程 rc==0 且 stdout 可解析为 0/1）。
SEMANTIC_CASES: list[tuple[str | None, int]] = [
    (None, 0),      # unset
    ("", 0),        # 空串：v[0]=='\0' != '1'
    ("0", 0),
    ("1", 1),
    ("2", 0),       # 非 '1' 首字符
    ("10", 1),      # 无末尾校验：'1' 后任意后缀仍 ON（与整串/数值形态的区分用例）
    ("01", 0),      # 首字符 '0'；数值解析会判 1，此行区分二者
    ("abc", 0),
    (" 1", 0),      # 首字符为空格
    ("true", 0),
    ("1x", 1),      # 无末尾校验的第二见证
    ("11", 1),
    ("-1", 0),
]

# 消费点锚（只读本文件）：解析结果在热尾分发处的门控形态。
CONSUME_ASSIGN = "const bool qr_smem = ov_musa_qsa_qr_smem_enabled();"
CONSUME_COLD_GATE = "const bool cold_dp4a = ov_musa_qsa_cold_dp4a_enabled() && !qr_smem;"


def parse_slice(src: str) -> str:
    """按花括号平衡截取解析函数切片；定位失败返回空串（合同判红，不臆测）。"""
    m = re.search(rf"static\s+inline\s+bool\s+{FUNC}\s*\(\s*\)\s*(?:noexcept\s*)?\{{", src)
    if not m:
        return ""
    depth, i = 1, m.end()
    while i < len(src) and depth:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    if depth:
        return ""
    return src[m.start():i]


def evaluate(src: str) -> list[str]:
    """在给定源码字符串上跑全部静态合同，返回失败码（空 = 全过）。"""
    fails: list[str] = []
    sl = parse_slice(src)
    if not sl:
        return ["PARSE_SLICE_NOT_FOUND"]
    # 1. getenv 原文锚与单站计数（限本文件全文）
    if GETENV_ANCHOR not in sl:
        fails.append("GETENV_ANCHOR_MISSING")
    if src.count(f'getenv("{ENV_NAME}")') != 1:
        fails.append(f"GETENV_COUNT_NOT_1:{src.count(chr(103)+'etenv(' + chr(34) + ENV_NAME + chr(34) + ')')}")
    # 2. 返回形态逐字锚（布尔首字符；无末尾 v[1] 校验、无 atoi/strtol）
    if not re.search(RETURN_FORM, sl):
        fails.append("RETURN_FORM_MISMATCH")
    if re.search(r"v\[1\]", sl):
        fails.append("UNEXPECTED_TAIL_CHECK")
    if re.search(r"\b(atoi|strtol|strtoul|atol)\s*\(", sl):
        fails.append("UNEXPECTED_NUMERIC_PARSE")
    # 3. 非法值基线：当前锁定语义为静默回落 OFF，解析切片内不得有 abort
    if re.search(r"\babort\s*\(", sl):
        fails.append("QR_SMEM_ABORT_PRESENT")
    # 4. 消费点门控锚与调用计数（定义 1 + 调用 1 = 2）
    if CONSUME_ASSIGN not in src:
        fails.append("CONSUME_ASSIGN_MISSING")
    if CONSUME_COLD_GATE not in src:
        fails.append("CONSUME_COLD_GATE_MISSING")
    n_calls = len(re.findall(rf"\b{FUNC}\s*\(", src))
    if n_calls != 2:
        fails.append(f"ENABLED_CALL_COUNT_NOT_2:{n_calls}")
    if "if (qr_smem)" not in src or "qr_smem ||" not in src:
        fails.append("CONSUME_BRANCH_MISSING")
    return fails


def compile_slice(slice_src: str, workdir: Path) -> Path:
    """把截取的真解析体原样拼进最小 harness 编译；编译失败抛 AssertionError。"""
    if not slice_src:
        raise AssertionError("解析切片为空，无法编译")
    exe = workdir / "qr_smem_probe"
    code = (
        "#include <cstdlib>\n#include <cstdio>\n"
        + slice_src
        + "\nint main() { std::printf(\"%d\\n\", ov_musa_qsa_qr_smem_enabled() ? 1 : 0); return 0; }\n"
    )
    cpp = workdir / "probe.cpp"
    cpp.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(cpp)],
        capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise AssertionError(f"解析体编译失败 rc={proc.returncode}: {proc.stderr[:2000]}")
    return exe


def run_semantics(exe: Path) -> dict[str | None, tuple[int, str, str]]:
    """子进程逐项实测语义表：返回 {env 原值: (rc, stdout, stderr)}。"""
    out: dict[str | None, tuple[int, str, str]] = {}
    for val, _exp in SEMANTIC_CASES:
        env = dict(os.environ)
        env.pop(ENV_NAME, None)
        if val is not None:
            env[ENV_NAME] = val
        proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        out[val] = (proc.returncode, proc.stdout.strip(), proc.stderr)
    return out


def mutated_slice(transform) -> str:
    """在内存副本的解析切片上做单点变异后拼回全源（不落盘，兄弟开关零触碰）。"""
    src = SRC.read_text(encoding="utf-8")
    sl = parse_slice(src)
    if not sl:
        raise AssertionError("现场解析切片未找到，变异前提不成立")
    new_sl = transform(sl)
    if new_sl == sl:
        raise AssertionError("变异为空转（切片未改变）")
    return src.replace(sl, new_sl, 1)


def sub_once(text: str, pat: str, repl: str) -> str:
    new, n = re.subn(pat, repl, text, count=1)
    if n != 1:
        raise AssertionError(f"变异未命中（n={n}）: {pat!r}")
    return new


class QsaQrSmemDefaultContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.src = SRC.read_text(encoding="utf-8")

    # ---- 现场静态合同 ----
    def test_live_static_contract_all_green(self) -> None:
        self.assertEqual([], evaluate(self.src))

    def test_live_counts_baseline(self) -> None:
        # 精确 getenv 在本文件全文恰 1 处；enabled 定义+调用恰 2 处。
        self.assertEqual(1, self.src.count(GETENV_ANCHOR))
        self.assertEqual(1, self.src.count(f'getenv("{ENV_NAME}")'))
        self.assertEqual(2, len(re.findall(rf"\b{FUNC}\s*\(", self.src)))

    # ---- 编译截取真解析体的 CCT 语义表 ----
    def test_semantic_table_compiled_from_live_slice(self) -> None:
        sl = parse_slice(self.src)
        self.assertTrue(sl, "解析切片截取失败")
        self.assertIn(GETENV_ANCHOR, sl)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_slice(sl, Path(td))
            got = run_semantics(exe)
        for val, exp in SEMANTIC_CASES:
            rc, stdout, stderr = got[val]
            self.assertEqual(0, rc, f"env={val!r}: rc={rc}（当前语义不 abort）stderr={stderr!r}")
            self.assertEqual(str(exp), stdout, f"env={val!r}: 期望 {exp} 实际 {stdout!r}")
            self.assertEqual("", stderr, f"env={val!r}: 不应有 stderr 拒绝输出，实际 {stderr!r}")

    # ---- 变异体：逐个须判红且失败码/区分用例精确 ----
    def test_mutant_flip_default_killed(self) -> None:
        # 翻转缺省：unset 由 OFF 变 ON（!v 并入为真分支）。
        mut = mutated_slice(lambda s: sub_once(
            s, r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;",
            "return !v || v[0] == '1';"))
        self.assertIn("RETURN_FORM_MISMATCH", evaluate(mut))
        with tempfile.TemporaryDirectory() as td:
            exe = compile_slice(parse_slice(mut), Path(td))
            got = run_semantics(exe)
        # 区分用例：unset 期望 0、变异体为 1。
        self.assertEqual("1", got[None][1])

    def test_mutant_add_tail_check_killed(self) -> None:
        # 删"无末尾校验"语义：加 v[1]=='\0' 后 "10"/"1x" 由 ON 变 OFF。
        mut = mutated_slice(lambda s: sub_once(
            s, r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;",
            r"return v && v[0] == '1' && v[1] == '\\0';"))
        fails = evaluate(mut)
        self.assertIn("RETURN_FORM_MISMATCH", fails)
        self.assertIn("UNEXPECTED_TAIL_CHECK", fails)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_slice(parse_slice(mut), Path(td))
            got = run_semantics(exe)
        self.assertEqual("0", got["10"][1])  # 区分用例：期望 1（无末尾校验）

    def test_mutant_numeric_parse_killed(self) -> None:
        # 改解析方式为数值：atoi(v)!=0 使 "2"/"01" 由 OFF 变 ON。
        mut = mutated_slice(lambda s: sub_once(
            s, r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;",
            "return v && std::atoi(v) != 0;"))
        fails = evaluate(mut)
        self.assertTrue(
            "RETURN_FORM_MISMATCH" in fails or "UNEXPECTED_NUMERIC_PARSE" in fails, fails)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_slice(parse_slice(mut), Path(td))
            got = run_semantics(exe)
        self.assertEqual("1", got["2"][1])   # 区分用例：期望 0（首字符非 '1'）
        self.assertEqual("1", got["01"][1])  # 区分用例：期望 0（首字符 '0'）

    def test_mutant_change_first_char_killed(self) -> None:
        # 改首字符判据 '1'→'0'：ON/OFF 全反转。
        mut = mutated_slice(lambda s: sub_once(s, r"v\[0\]\s*==\s*'1'", "v[0] == '0'"))
        self.assertIn("RETURN_FORM_MISMATCH", evaluate(mut))
        with tempfile.TemporaryDirectory() as td:
            exe = compile_slice(parse_slice(mut), Path(td))
            got = run_semantics(exe)
        self.assertEqual("0", got["1"][1])  # 区分用例：期望 1

    # ---- 剥离负例：解析点/消费点删除后必须判红（非空转） ----
    def test_negative_delete_getenv_line_rejected(self) -> None:
        def tr(s: str) -> str:
            return sub_once(s, r".*std::getenv.*\n", "")
        mut = mutated_slice(tr)
        fails = evaluate(mut)
        self.assertTrue(
            "GETENV_ANCHOR_MISSING" in fails or "GETENV_COUNT_NOT_1" in fails
            or any(f.startswith("GETENV_COUNT") for f in fails), fails)

    def test_negative_delete_consume_assign_rejected(self) -> None:
        mut = self.src.replace(CONSUME_ASSIGN, "const bool qr_smem = false; (void)0;", 1)
        self.assertNotEqual(self.src, mut, "消费点删除变异为空转")
        self.assertIn("CONSUME_ASSIGN_MISSING", evaluate(mut))


if __name__ == "__main__":
    unittest.main(verbosity=2)
