#!/usr/bin/env python3
"""对抗性静态合同测试：HERD_MUSA_PROFILE_QSA 解析缺省语义（当前锁定语义）。

只锁当前诊断开关语义，不验真机、不主张收紧 fail-closed 或翻默认：
- 解析点：seams_cuda.cpp:2014-2016，`QsaProf::init(cudaStream_t, int)` 函数内
  内联守卫（非独立 helper、非 lambda）：
  2015: `const char* env = std::getenv("HERD_MUSA_PROFILE_QSA");`
  2016: `if (!env || !(env[0] == '1' && env[1] == '\\0') || rows < 2) return;`
- 判定形态（当前锁定语义，逐字以现场为准）：精确判定——仅 env 存在且逐字
  等于 "1"（首字符 '1' 且次字符 '\\0'）且 rows>=2 时继续；其余一切
  （unset/空串/"0*"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）一律提前 return
  落 OFF（`active` 保持 false，零事件创建/记录/打印）。
- 非法值处理：精确形态无 abort、无具名拒绝、无 stderr——解析切片内 abort
  基线 0；非法值不报错，只提前 return 静默落 OFF（本文件只锁此现状，
  不主张改 fail-closed）。

消费门控（限 seams_cuda.cpp 本文件）：init 守卫（2016）放行后才有
capture 检查（2021-2025）与 5 事件创建，置 `active=true`（2035）；
`mark()` 仅 `if (active)` 时记录（2038）；`finish()` 非 active/reported
时早退（2040）。false 时 active 恒 false，零诊断。init 调用恰 1 处
（2057 `qprof.init(...)`）、finish 恰 1 处（2286）、mark(0) 恰 1 处（2058）。
计数基线（全文，限本文件）：`"HERD_MUSA_PROFILE_QSA"` 精确字面量恰
1 处（2015 行）；`std::getenv("HERD_MUSA_PROFILE_QSA")` 恰 1 处；
`[herd-prof-qsa]` 诊断打印恰 1 处（2051 行）；本文件无
HERD_MUSA_PROFILE_GDN_STEP / HERD_MUSA_PROFILE_GDN /
HERD_MUSA_PROFILE_GR 兄弟开关字面量（计数天然隔离）。

独立性：与 HERD_MUSA_PROFILE_GDN（seams_qwen4.cpp，松散首字符，合同见
musa_wave_x43_profile_gdn_default_test.py）、HERD_MUSA_PROFILE_GDN_STEP
（gdn_leap.hip，松散首字符）、HERD_MUSA_PROFILE_GR（imma_repack.hip
两站点松散首字符）相邻但合同独立，禁止混写；本文件只读
seams_cuda.cpp 本文件，锚限定解析切片（2015-2016），禁止全文 replace
波及兄弟开关。

与既有覆盖分工（已精读定性，非缺省全锁）：
- features/turboquant-kv/tests/musa_wave_x31b_profile_qsa_test.py:7-9 已钉
  完整 QsaProf 事件生命周期合同（24 静态 + 6 行为变异体）；其 CCT 表
  （:587 起）以 rows=16/1 测 unset/""/"0" 与坏串、静态核查 env[0]/env[1]
  形态异变（M02 :700 删 `env[1]=='\\0'`、M01 :698 改 env 名）。缺口：
  无把缺省翻转（根守卫改永真/恒假）编译坐实为判红的翻转缺省变异体，
  无以独立谓词从零锁定 2015-2016 两行缺省形态与精确语义表 12 项
  （"00"/"0x"/"1abc"/"2" 等未逐项编译值表）——故本域继续新建。
- features/leapquant-v3/tests/musa_wave_x43_profile_gdn_default_test.py:205、
  musa_wave_x43_profile_gdn_step_default_test.py:194 仅断言各自文件无
  本 env 字面量（隔离计数），非本 env 已锁；
  features/grouped-moe/tests/musa_wave_x43_profile_gr_default_test.py:18
  仅口头提及本 env 名无关，非本 env 已锁。
本域补：逐字三锚（getenv 行 + 精确双判守卫行 + rows 门）、编译截取真解析体
守卫的独立谓词 CCT 语义表 12 项逐项实测（区分精确/松散形态的 "10"/"1abc"
用例）、翻转缺省/改判据字符/删尾随校验/注入 abort/剥离解析行变异体、
消费门控与全文计数基线。全部变异限解析切片作用域内存副本，不改被测源码。

运行：PYTHONDONTWRITEBYTECODE=1 python3 \
  features/turboquant-kv/tests/musa_wave_x43_profile_qsa_default_test.py
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src" / "seams_cuda.cpp"
ENV_NAME = "HERD_MUSA_PROFILE_QSA"

# ---- 现场锚（2026-12-17 复核，以 grep 逐字为准）----
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_PROFILE_QSA")'  # seams_cuda.cpp:2015
ANCHOR_GUARD = "if (!env || !(env[0] == '1' && env[1] == '\\0') || rows < 2) return;"  # :2016
ANCHOR_ENV_NAME = '"HERD_MUSA_PROFILE_QSA"'
ANCHOR_FIRST_CHAR = "env[0] == '1'"
ANCHOR_TAIL_CHAR = "env[1] == '\\0'"
GETENV_LINE = f"            const char* env = {ANCHOR_GETENV};\n"  # :2015 整行（12 空格）
GUARD_LINE = f"            {ANCHOR_GUARD}\n"  # :2016 整行（12 空格）
GATE_ANCHOR = "qprof.init(static_cast<cudaStream_t>(e->st_), n)"  # :2057
PRINT_ANCHOR = "[herd-prof-qsa]"  # :2051

# ---- 语义表（当前锁定语义：精确判定，仅逐字 "1" 且 rows>=2 为真）----
# rows 恒 2（满足下限），仅隔离 env 轴：unset -> false；仅 "1" -> true；
# 其余一切 -> false（无 abort）。
SEMANTIC_CASES: list[tuple[str, str | None, bool]] = [
    ("unset", None, False),
    ("empty", "", False),
    ("zero", "0", False),
    ("double_zero", "00", False),
    ("zero_x", "0x", False),
    ("one", "1", True),
    ("one_zero", "10", False),        # 精确区分用例：松散形态此处应 true
    ("one_abc", "1abc", False),       # 精确区分用例：松散形态此处应 true
    ("abc", "abc", False),
    ("space_one", " 1", False),
    ("true_word", "true", False),
    ("two", "2", False),
]

HARNESS_PRELUDE = r"""
#include <cstdio>
#include <cstdlib>
"""

HARNESS_MAIN = r"""
int main() {
    std::printf("en=%d\n", prof_en ? 1 : 0);
    return 0;
}
"""


def slice_span(text: str) -> tuple[int, int]:
    """解析切片跨度：getenv 行起点到守卫行终点；缺失则 (-1,-1)。"""
    i = text.find(GETENV_LINE)
    if i < 0:
        return -1, -1
    j = text.find(ANCHOR_GUARD, i)
    if j < 0:
        return -1, -1
    return i, j + len(ANCHOR_GUARD)


def extract_slice(text: str) -> str:
    """截取解析切片文本（2015-2016 两行）；缺失则空串。"""
    i, j = slice_span(text)
    if i < 0:
        return ""
    return text[i:j]


def build_predicate(slice_text: str) -> str:
    """由真解析切片派生独立谓词体：env 读取保留，守卫 return 改为赋值 false。"""
    pred = "static bool prof_en = []() -> bool {\n"
    pred += slice_text + "\n"
    pred += "            return true;\n"
    pred += "        }();\n"
    return pred.replace("|| rows < 2) return;", "|| 2 < 2) return;", 1).replace(
        ") return;", ") { return false; }")


def evaluate_static(text: str) -> list[str]:
    """静态评估器：返回违规规则 ID 列表（空 = 通过）。供变异体判红复用。"""
    bad: list[str] = []
    sl = extract_slice(text)
    if not sl:
        # 切片收尾锚（守卫原文）被变异替换时，按 getenv 行后 400 字符估算切片，
        # 仍逐项判定守卫形态——翻转/改判据变异体由此命中 R1/R2 而非笼统 R4。
        gi = text.find(GETENV_LINE)
        if gi < 0:
            bad.append("R4_PARSE_SLICE_MISSING")
            return bad
        sl = text[gi:gi + 400]
        if ANCHOR_GUARD not in text:
            bad.append("R1_DEFAULT_FORM_MISSING")
        if ANCHOR_FIRST_CHAR not in sl:
            bad.append("R2_FIRST_CHAR_MISSING")
        if ANCHOR_TAIL_CHAR not in sl:
            bad.append("R2_TAIL_CHAR_MISSING")
        if "!env ||" not in sl:
            bad.append("R1_NULL_GUARD_MISSING")
        if "rows < 2" not in sl:
            bad.append("R2_ROWS_GATE_MISSING")
        if "abort" in sl:
            bad.append("R3_UNEXPECTED_ABORT")
        lit = text.count(f'"{ENV_NAME}"')
        if lit != 1:
            bad.append(f"R4_LITERAL_COUNT:{lit}!=1")
        ge = text.count(ANCHOR_GETENV)
        if ge != 1:
            bad.append(f"R4_GETENV_COUNT:{ge}!=1")
        if text.count(GATE_ANCHOR) != 1:
            bad.append(f"R5_GATE_COUNT:{text.count(GATE_ANCHOR)}!=1")
        if text.count(PRINT_ANCHOR) != 1:
            bad.append(f"R5_PRINT_COUNT:{text.count(PRINT_ANCHOR)}!=1")
        if text.count("qprof.finish(") != 1:
            bad.append("R5_FINISH_COUNT")
        if text.count("bool active = false;") != 1:
            bad.append("R5_ACTIVE_DEFAULT_COUNT")
        p_guard = text.find(ANCHOR_GUARD)
        p_init = text.find(GATE_ANCHOR)
        p_print = text.find(PRINT_ANCHOR)
        if p_guard < 0 or p_init < 0 or p_print < 0 or not (p_guard < p_print < p_init):
            bad.append("R5_GATE_ORDER_BAD")
        return bad
    # R4：getenv 原文锚（现场为 init 内联守卫，无独立 helper，故锚切片单处）
    if ANCHOR_GETENV not in sl:
        bad.append("R4_GETENV_ANCHOR_MISSING")
    # R1：缺省 + 精确双判逐字形态（空指针守卫 && 首字符 '1' && 次字符 '\0'）
    if ANCHOR_GUARD not in sl:
        bad.append("R1_DEFAULT_FORM_MISSING")
    if ANCHOR_FIRST_CHAR not in sl:
        bad.append("R2_FIRST_CHAR_MISSING")
    if ANCHOR_TAIL_CHAR not in sl:
        bad.append("R2_TAIL_CHAR_MISSING")
    if "!env ||" not in sl:
        bad.append("R1_NULL_GUARD_MISSING")
    if "rows < 2" not in sl:
        bad.append("R2_ROWS_GATE_MISSING")
    # R3：精确形态——切片内不得出现 abort（基线 0）
    if "abort" in sl:
        bad.append("R3_UNEXPECTED_ABORT")
    # R4：全文计数基线（限本文件；锚均为 PROFILE_QSA 专属字面量，不波及兄弟开关）
    lit = text.count(f'"{ENV_NAME}"')
    if lit != 1:
        bad.append(f"R4_LITERAL_COUNT:{lit}!=1")
    ge = text.count(ANCHOR_GETENV)
    if ge != 1:
        bad.append(f"R4_GETENV_COUNT:{ge}!=1")
    # R5：消费门控——init 调用唯一、finish 唯一、打印唯一、active 默认 false、顺序 guard<print<init（打印在 struct 定义内）
    if text.count(GATE_ANCHOR) != 1:
        bad.append(f"R5_GATE_COUNT:{text.count(GATE_ANCHOR)}!=1")
    if text.count(PRINT_ANCHOR) != 1:
        bad.append(f"R5_PRINT_COUNT:{text.count(PRINT_ANCHOR)}!=1")
    if text.count("qprof.finish(") != 1:
        bad.append("R5_FINISH_COUNT")
    if text.count("bool active = false;") != 1:
        bad.append("R5_ACTIVE_DEFAULT_COUNT")
    p_guard, p_init, p_print = text.find(ANCHOR_GUARD), text.find(GATE_ANCHOR), text.find(PRINT_ANCHOR)
    if p_guard < 0 or p_init < 0 or p_print < 0 or not (p_guard < p_print < p_init):
        bad.append("R5_GATE_ORDER_BAD")
    return bad


def compile_harness(predicate_text: str, tmpdir: Path) -> Path:
    src = tmpdir / "harness.cpp"
    exe = tmpdir / "harness"
    src.write_text(HARNESS_PRELUDE + predicate_text + HARNESS_MAIN, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=60,
    )
    if comp.returncode != 0:
        raise AssertionError(f"harness 编译失败：\n{comp.stderr[-3000:]}")
    return exe


def run_cases(exe: Path, cases: list[tuple[str, str | None, bool]]) -> dict[str, tuple[int, bool | None, str]]:
    """逐项子进程实测：返回 {label:(returncode, prof_en 或 None, stderr)}。"""
    out: dict[str, tuple[int, bool | None, str]] = {}
    for label, val, _exp in cases:
        env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
        if val is not None:
            env[ENV_NAME] = val
        p = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        en: bool | None = None
        if p.returncode == 0:
            m = re.search(r"en=(\d)", p.stdout)
            en = m.group(1) == "1" if m else None
        out[label] = (p.returncode, en, p.stderr)
    return out


class TestProfileQsaDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8", errors="replace")
        cls.slice_text = extract_slice(cls.text)

    # ---- 核查项 1/3/4：静态形态锚、非法值基线（精确：abort 计数为 0）、计数与门控 ----
    def test_static_anchors_counts_and_gate(self) -> None:
        self.assertTrue(SRC.is_file(), f"被测源码缺失：{SRC}")
        bad = evaluate_static(self.text)
        self.assertEqual(bad, [], f"静态锚/计数/门控违规：{bad}")
        lines = self.text.splitlines()
        self.assertTrue(any(ANCHOR_GETENV in ln for ln in lines), "R4: getenv 行缺失（:2015）")
        self.assertTrue(any(ANCHOR_GUARD in ln for ln in lines), "R1: 精确双判守卫行缺失（:2016）")
        # 精确形态基线：切片内必有末尾校验 env[1]=='\0'，且 abort 基线为 0
        self.assertIn(ANCHOR_TAIL_CHAR, self.slice_text, "R2: 现场应有末尾校验 env[1]=='\\0'")
        self.assertNotIn("abort", self.slice_text, "R3: 精确形态切片内 abort 基线应为 0")
        # 独立性基线：本文件无 GDN_STEP / GDN / GR 字面量，计数天然隔离、不互杀
        self.assertEqual(self.text.count("HERD_MUSA_PROFILE_GDN_STEP"), 0, "兄弟开关 GDN_STEP 不应出现于本文件")
        self.assertEqual(self.text.count("HERD_MUSA_PROFILE_GDN"), 0, "兄弟开关 GDN 不应出现于本文件")
        self.assertEqual(self.text.count("HERD_MUSA_PROFILE_GR"), 0, "兄弟开关 GR 不应出现于本文件")

    # ---- 核查项 2：编译截取真解析体守卫的独立谓词 CCT 语义表逐项实测 ----
    def test_semantic_table_compiled_from_real_slice(self) -> None:
        self.assertTrue(self.slice_text, "R4: 解析切片为空，无法编译实测")
        predicate = build_predicate(self.slice_text)
        with tempfile.TemporaryDirectory(prefix="prof-qsa-") as td:
            exe = compile_harness(predicate, Path(td))
            res = run_cases(exe, SEMANTIC_CASES)
        for label, val, exp in SEMANTIC_CASES:
            rc, en, err = res[label]
            self.assertEqual(rc, 0,
                             f"语义表 {label}={val!r} 应正常退出（精确形态无 abort），实得 rc={rc} err={err[-400:]!r}")
            self.assertEqual(en, exp,
                             f"语义表 {label}={val!r} 期望 en={exp}，实得 {en}（err={err[-400:]!r}）")

    # ---- 核查项 5：变异体（内存副本，限解析切片作用域）----
    def test_mutants_killed(self) -> None:
        base = self.text
        sl = self.slice_text
        self.assertEqual(evaluate_static(base), [], "基线静态评估必须先全绿（变异判红前提）")

        def splice(new_slice: str) -> str:
            i, j = slice_span(base)
            self.assertGreaterEqual(i, 0, "splice: 解析点缺失")
            self.assertGreater(j, i, "splice: 解析切片收尾缺失")
            return base[:i] + new_slice + base[j:]

        mutants: list[tuple[str, str, str, str]] = [
            # (mid, 期望规则 ID 子串, old, new) —— old/new 均限解析切片内形态
            ("M1_FLIP_DEFAULT", "R1_DEFAULT_FORM_MISSING",
             ANCHOR_GUARD, "if (false) return;"),
            ("M2_FIRST_CHAR_9", "R2_FIRST_CHAR_MISSING",
             ANCHOR_FIRST_CHAR, "env[0] == '9'"),
            ("M3_DROP_TAIL_CHECK", "R2_TAIL_CHAR_MISSING",
             ANCHOR_GUARD, "if (!env || !(env[0] == '1') || rows < 2) return;"),
            ("M4_INJECT_ABORT", "R3_UNEXPECTED_ABORT",
             ANCHOR_GUARD, "if (!env) std::abort();\n            " + ANCHOR_GUARD),
        ]
        for mid, expect_id, old, new in mutants:
            self.assertIn(old, sl, f"{mid}: 切片未找到变异锚 {old!r}（现场漂移需复核）")
            mutated = splice(sl.replace(old, new, 1))
            bad = evaluate_static(mutated)
            self.assertTrue(bad, f"{mid}: 变异体存活（评估器未判红），期望 {expect_id}")
            self.assertTrue(any(expect_id in b for b in bad),
                            f"{mid}: 期望规则 {expect_id}，实得 {bad}")

        # 语义坐实（区分用例）：编译截取变异切片谓词，逐项断言翻转——证明静态判红非空转
        # M1 翻转缺省：守卫恒假 -> unset 应由 false 翻 true
        m1 = sl.replace(ANCHOR_GUARD, "if (!env || !(env[0] == '1' && env[1] == '\\0') || false) return;", 1)
        with tempfile.TemporaryDirectory(prefix="prof-qsa-m1-") as td:
            res = run_cases(compile_harness(build_predicate(m1), Path(td)),
                            [("unset", None, False), ("one", "1", True)])
        self.assertEqual(res["unset"][1], False, f"M1b: rows 门失效后 unset 应仍 false，实得 {res['unset']}")
        self.assertEqual(res["one"][1], True, f"M1b: '1' 应保持 true，实得 {res['one']}")
        m1f = sl.replace(ANCHOR_GUARD, "if (false) return;", 1)
        with tempfile.TemporaryDirectory(prefix="prof-qsa-m1f-") as td:
            res = run_cases(compile_harness(build_predicate(m1f), Path(td)),
                            [("unset", None, True), ("zero", "0", True)])
        self.assertEqual(res["unset"][1], True, f"M1: 翻转缺省后 unset 应为 true，实得 {res['unset']}")
        self.assertEqual(res["zero"][1], True, f"M1: 翻转缺省后 '0' 应为 true，实得 {res['zero']}")
        # M2 改首字符：'1' 用例翻转 false、'9' 用例翻转 true
        m2 = sl.replace(ANCHOR_FIRST_CHAR, "env[0] == '9'", 1)
        with tempfile.TemporaryDirectory(prefix="prof-qsa-m2-") as td:
            res = run_cases(compile_harness(build_predicate(m2), Path(td)),
                            [("one", "1", False), ("nine", "9", True)])
        self.assertEqual(res["one"][1], False, f"M2: 改首字符后 '1' 应翻 false，实得 {res['one']}")
        self.assertEqual(res["nine"][1], True, f"M2: 改首字符后 '9' 应翻 true，实得 {res['nine']}")
        # M3 删末尾校验：精确区分用例 '10'/'1abc' 由 false 翻 true，'1' 保持 true
        m3 = sl.replace(ANCHOR_GUARD, "if (!env || !(env[0] == '1') || rows < 2) return;", 1)
        with tempfile.TemporaryDirectory(prefix="prof-qsa-m3-") as td:
            res = run_cases(compile_harness(build_predicate(m3), Path(td)),
                            [("one", "1", True), ("one_zero", "10", True), ("one_abc", "1abc", True)])
        self.assertEqual(res["one"][1], True, f"M3: 松散形态 '1' 应仍 true，实得 {res['one']}")
        self.assertEqual(res["one_zero"][1], True, f"M3: 删末尾校验后 '10' 应翻 true，实得 {res['one_zero']}")
        self.assertEqual(res["one_abc"][1], True, f"M3: 删末尾校验后 '1abc' 应翻 true，实得 {res['one_abc']}")

        # M0 剥离负例：删解析行（getenv 整行移除，守卫行留）后判红非空转
        self.assertIn(GETENV_LINE, sl, "M0: getenv 行形态漂移需复核")
        stripped = splice(sl.replace(GETENV_LINE, "", 1))
        self.assertNotEqual(stripped, base, "M0: 剥离锚未命中（现场漂移需复核）")
        bad0 = evaluate_static(stripped)
        self.assertTrue(bad0, "M0: 删解析点后评估器必须判红（防空转）")
        self.assertTrue(any(b.startswith("R4_") for b in bad0), f"M0: 期望 R4 规则，实得 {bad0}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
