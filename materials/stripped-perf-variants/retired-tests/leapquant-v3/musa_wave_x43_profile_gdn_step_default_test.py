#!/usr/bin/env python3
"""对抗性静态合同测试：HERD_MUSA_PROFILE_GDN_STEP 解析缺省语义（当前锁定语义）。

只锁当前诊断开关语义，不验真机、不主张收紧 fail-closed 或翻默认：
- 解析点：gdn_leap.hip:10262-10265 函数体内内联只读 lambda
  `static const bool prof_step = []() noexcept -> bool { ... }();`
  （非独立 helper 函数，无 helper 定义/调用两处锚；以 lambda 切片单处为准）；
  10263: `const char* v = std::getenv("HERD_MUSA_PROFILE_GDN_STEP");`
  10264: `return v && v[0] == '1';`
- 判定形态（当前锁定语义，逐字以现场为准）：松散首字符判定——无末尾
  `v[1]=='\\0'` 校验。合法 true 当且仅当 env 非空且首字符 == '1'；
  其余一切（unset/空串/"0*"/"abc"/" 1"/"true"）-> false。
- 非法值处理：松散形态无 abort、无具名拒绝、无 stderr——切片内
  abort 基线 0；非法值不报错而静默落 false（本文件只锁此现状，
  不主张改 fail-closed）。

消费门控（限 gdn_leap.hip 本文件）：10269 `if (prof_step)` 为唯一
门控；true 且未捕获且未超 34 次上限时置 do_pstep 并发 cudaEvent；
false 时 do_pstep 保持默认 false，零诊断（零事件创建/记录/打印）。
计数基线（全文，限本文件）：`"HERD_MUSA_PROFILE_GDN_STEP"` 精确
字面量恰 1 处（10263 行）；`if (prof_step)` 恰 1 处（10269 行）；
`[herd-prof-gdn-step]` 诊断打印恰 1 处（10493 行）；本文件无
HERD_MUSA_PROFILE_GR / HERD_MUSA_PROFILE_QSA 兄弟开关字面量。

独立性：与 HERD_MUSA_PROFILE_GR（imma_repack.hip 的 GR 诊断开关）、
HERD_MUSA_PROFILE_QSA 相邻但合同独立，禁止混写；本文件只读
gdn_leap.hip 本文件，锚限定解析切片，禁止全文 replace 波及兄弟开关。

与既有覆盖分工（已精读定性，非已锁）：
- features/grouped-moe/tests/musa_wave_x30d_gdn_conv_vgpr64_test.py:233-235
  仅断言字面量存在、getenv 调用存在、capture 守卫、事件三件套、限额 34；
  其变异体 M14/M15（944-947 行附近）仅把 env 名改名 BROKEN，不锁
  v[0]=='1' 首字符判定、缺省 false、末尾校验有无与语义表。
本域补：编译截取真解析体 lambda 的 CCT 语义表子进程逐项实测（含
"10"/"1abc" 区分松散/精确形态、" 1"/"true" 首字符≠'1' 用例）、
翻转缺省/改首字符 '1'→'9'/注入末尾校验/注入 abort/剥离解析点
变异体、门控顺序与全文计数基线。全部变异限解析切片作用域内存副本，
不改被测源码。
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src" / "gdn_leap.hip"
ENV_NAME = "HERD_MUSA_PROFILE_GDN_STEP"

# ---- 现场锚（2026-12-17 复核，以 grep 逐字为准） ----
SLICE_START = "static const bool prof_step = []() noexcept -> bool {"
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_PROFILE_GDN_STEP")'  # gdn_leap.hip:10263
ANCHOR_RETURN = "return v && v[0] == '1';"  # gdn_leap.hip:10264（松散首字符，无末尾校验）
ANCHOR_FIRST_CHAR = "v[0] == '1'"
GATE_ANCHOR = "if (prof_step)"  # gdn_leap.hip:10269
PRINT_ANCHOR = "[herd-prof-gdn-step]"  # gdn_leap.hip:10493

# ---- 语义表（当前锁定语义：松散首字符）----
# unset/空串 -> false；首字符 '1' -> true；其余 -> false（无 abort）。
SEMANTIC_CASES: list[tuple[str, str | None, bool]] = [
    ("unset", None, False),
    ("empty", "", False),
    ("zero", "0", False),
    ("double_zero", "00", False),
    ("zero_x", "0x", False),
    ("one", "1", True),
    ("one_zero", "10", True),        # 松散区分用例：精确形态此处应 false
    ("one_abc", "1abc", True),        # 松散区分用例：精确形态此处应 false
    ("abc", "abc", False),
    ("space_one", " 1", False),
    ("true_word", "true", False),
]

HARNESS_PRELUDE = r"""
#include <cstdio>
#include <cstdlib>
"""

HARNESS_MAIN = r"""
int main() {
    std::printf("prof_step=%d\n", prof_step ? 1 : 0);
    return 0;
}
"""


def extract_slice(text: str) -> str:
    """截取解析 lambda 切片：SLICE_START 到首个 `}();`；缺失则空串。"""
    i = text.find(SLICE_START)
    if i < 0:
        return ""
    j = text.find("}();", i)
    if j < 0:
        return ""
    return text[i : j + 4]


def evaluate_static(text: str) -> list[str]:
    """静态评估器：返回违规规则 ID 列表（空 = 通过）。供变异体判红复用。"""
    bad: list[str] = []
    sl = extract_slice(text)
    if not sl:
        bad.append("R4_PARSE_SLICE_MISSING")
        return bad
    # R4：getenv 原文锚（现场为内联 lambda，无独立 helper，故锚切片单处）
    if ANCHOR_GETENV not in sl:
        bad.append("R4_GETENV_ANCHOR_MISSING")
    # R1：缺省 + 首字符判定逐字形态（空指针守卫 && 首字符 '1'）
    if ANCHOR_RETURN not in sl:
        bad.append("R1_DEFAULT_FORM_MISSING")
    if ANCHOR_FIRST_CHAR not in sl:
        bad.append("R2_FIRST_CHAR_MISSING")
    if "v &&" not in sl:
        bad.append("R1_NULL_GUARD_MISSING")
    # R3：松散形态——切片内不得出现末尾校验（v[1] 读取）与 abort（基线 0）
    if "v[1]" in sl:
        bad.append("R3_TAIL_CHECK_INJECTED")
    if "abort" in sl:
        bad.append("R3_UNEXPECTED_ABORT")
    # R4：全文计数基线（限本文件；锚均为 GDN_STEP 专属字面量，不波及兄弟开关）
    lit = text.count(f'"{ENV_NAME}"')
    if lit != 1:
        bad.append(f"R4_LITERAL_COUNT:{lit}!=1")
    ge = text.count(ANCHOR_GETENV)
    if ge != 1:
        bad.append(f"R4_GETENV_COUNT:{ge}!=1")
    # R5：消费门控——唯一 gate、诊断打印唯一、do_pstep 默认 false、顺序 gate<create<print
    if text.count(GATE_ANCHOR) != 1:
        bad.append(f"R5_GATE_COUNT:{text.count(GATE_ANCHOR)}!=1")
    if text.count(PRINT_ANCHOR) != 1:
        bad.append(f"R5_PRINT_COUNT:{text.count(PRINT_ANCHOR)}!=1")
    if text.count("bool do_pstep = false;") != 1:
        bad.append("R5_DOPSTEP_DEFAULT_COUNT")
    p_gate, p_create, p_print = (
        text.find(GATE_ANCHOR), text.find("cudaEventCreate(&pev0)"), text.find(PRINT_ANCHOR))
    if p_gate < 0 or p_create < 0 or p_print < 0 or not (p_gate < p_create < p_print):
        bad.append("R5_GATE_ORDER_BAD")
    return bad


def compile_harness(slice_text: str, tmpdir: Path) -> Path:
    src = tmpdir / "harness.cpp"
    exe = tmpdir / "harness"
    src.write_text(HARNESS_PRELUDE + slice_text + HARNESS_MAIN, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=60,
    )
    if comp.returncode != 0:
        raise AssertionError(f"harness 编译失败：\n{comp.stderr[-3000:]}")
    return exe


def run_cases(exe: Path, cases: list[tuple[str, str | None, bool]]) -> dict[str, tuple[int, bool | None, str]]:
    """逐项子进程实测：返回 {label:(returncode, prof_step 或 None, stderr)}。"""
    out: dict[str, tuple[int, bool | None, str]] = {}
    for label, val, _exp in cases:
        env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
        if val is not None:
            env[ENV_NAME] = val
        p = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        en: bool | None = None
        if p.returncode == 0:
            m = re.search(r"prof_step=(\d)", p.stdout)
            en = m.group(1) == "1" if m else None
        out[label] = (p.returncode, en, p.stderr)
    return out


class TestProfileGdnStepDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8", errors="replace")
        cls.slice_text = extract_slice(cls.text)

    # ---- 核查项 1/3/4：静态形态锚、非法值基线（松散：abort 计数为 0）、计数与门控 ----
    def test_static_anchors_counts_and_gate(self) -> None:
        self.assertTrue(SRC.is_file(), f"被测源码缺失：{SRC}")
        self.assertIn(SLICE_START, self.text, "R4: prof_step 解析 lambda 缺失")
        bad = evaluate_static(self.text)
        self.assertEqual(bad, [], f"静态锚/计数/门控违规：{bad}")
        lines = self.text.splitlines()
        self.assertTrue(any(ANCHOR_GETENV in ln for ln in lines), "R4: getenv 行缺失")
        self.assertTrue(any(ANCHOR_RETURN in ln for ln in lines), "R1: 首字符判定行缺失")
        # 松散形态基线：切片内末尾校验与 abort 双双为 0（现场实测，非臆造精确形态）
        self.assertNotIn("v[1]", self.slice_text, "R3: 现场不应有末尾校验 v[1]")
        self.assertNotIn("abort", self.slice_text, "R3: 松散形态切片内 abort 基线应为 0")
        # 独立性基线：本文件无 PROFILE_GR / PROFILE_QSA 字面量，计数天然隔离、不互杀
        self.assertEqual(self.text.count("HERD_MUSA_PROFILE_GR"), 0, "兄弟开关 GR 不应出现于本文件")
        self.assertEqual(self.text.count("HERD_MUSA_PROFILE_QSA"), 0, "兄弟开关 QSA 不应出现于本文件")

    # ---- 核查项 2：编译截取真解析体 CCT 语义表逐项实测 ----
    def test_semantic_table_compiled_from_real_slice(self) -> None:
        self.assertTrue(self.slice_text, "R4: 解析切片为空，无法编译实测")
        with tempfile.TemporaryDirectory(prefix="prof-gdn-step-") as td:
            exe = compile_harness(self.slice_text, Path(td))
            res = run_cases(exe, SEMANTIC_CASES)
        for label, val, exp in SEMANTIC_CASES:
            rc, en, err = res[label]
            self.assertEqual(rc, 0,
                             f"语义表 {label}={val!r} 应正常退出（松散形态无 abort），实得 rc={rc} err={err[-400:]!r}")
            self.assertEqual(en, exp,
                             f"语义表 {label}={val!r} 期望 prof_step={exp}，实得 {en}（err={err[-400:]!r}）")

    # ---- 核查项 5：变异体（内存副本，限解析切片作用域）----
    def test_mutants_killed(self) -> None:
        base = self.text
        sl = self.slice_text
        self.assertEqual(evaluate_static(base), [], "基线静态评估必须先全绿（变异判红前提）")

        def splice(new_slice: str) -> str:
            i = base.find(SLICE_START)
            j = base.find("}();", i)
            self.assertGreaterEqual(i, 0, "splice: 解析点缺失")
            self.assertGreater(j, i, "splice: 解析切片收尾缺失")
            return base[:i] + new_slice + base[j + 4:]

        mutants: list[tuple[str, str, str, str]] = [
            # (mid, 期望规则 ID 子串, old, new) —— old/new 均限解析切片内形态
            ("M1_FLIP_DEFAULT", "R1_DEFAULT_FORM_MISSING",
             ANCHOR_RETURN, "return true;"),
            ("M2_FIRST_CHAR_9", "R2_FIRST_CHAR_MISSING",
             ANCHOR_FIRST_CHAR, "v[0] == '9'"),
            ("M3_INJECT_TAIL_CHECK", "R3_TAIL_CHECK_INJECTED",
             ANCHOR_RETURN, "return v && v[0] == '1' && v[1] == '\\0';"),
            ("M4_INJECT_ABORT", "R3_UNEXPECTED_ABORT",
             ANCHOR_RETURN, "if (!v) std::abort();\n        " + ANCHOR_RETURN),
        ]
        for mid, expect_id, old, new in mutants:
            self.assertIn(old, sl, f"{mid}: 切片未找到变异锚 {old!r}（现场漂移需复核）")
            mutated = splice(sl.replace(old, new, 1))
            bad = evaluate_static(mutated)
            self.assertTrue(bad, f"{mid}: 变异体存活（评估器未判红），期望 {expect_id}")
            self.assertTrue(any(expect_id in b for b in bad),
                            f"{mid}: 期望规则 {expect_id}，实得 {bad}")

        # 语义坐实（区分用例）：编译截取变异切片，逐项断言翻转——证明静态判红非空转
        # M1 翻转缺省：unset 应由 false 翻 true
        m1 = sl.replace(ANCHOR_RETURN, "return true;", 1)
        with tempfile.TemporaryDirectory(prefix="prof-gdn-m1-") as td:
            res = run_cases(compile_harness(m1, Path(td)),
                            [("unset", None, True), ("zero", "0", True)])
        self.assertEqual(res["unset"][1], True, f"M1: 翻转缺省后 unset 应为 true，实得 {res['unset']}")
        self.assertEqual(res["zero"][1], True, f"M1: 翻转缺省后 '0' 应为 true，实得 {res['zero']}")
        # M2 改首字符：'1' 用例翻转 false、'9' 用例翻转 true
        m2 = sl.replace(ANCHOR_FIRST_CHAR, "v[0] == '9'", 1)
        with tempfile.TemporaryDirectory(prefix="prof-gdn-m2-") as td:
            res = run_cases(compile_harness(m2, Path(td)),
                            [("one", "1", False), ("nine", "9abc", True)])
        self.assertEqual(res["one"][1], False, f"M2: 改首字符后 '1' 应翻 false，实得 {res['one']}")
        self.assertEqual(res["nine"][1], True, f"M2: 改首字符后 '9abc' 应翻 true，实得 {res['nine']}")
        # M3 注入末尾校验：松散区分用例 '10'/'1abc' 由 true 翻 false，'1' 保持 true
        m3 = sl.replace(ANCHOR_RETURN, "return v && v[0] == '1' && v[1] == '\\0';", 1)
        with tempfile.TemporaryDirectory(prefix="prof-gdn-m3-") as td:
            res = run_cases(compile_harness(m3, Path(td)),
                            [("one", "1", True), ("one_zero", "10", False), ("one_abc", "1abc", False)])
        self.assertEqual(res["one"][1], True, f"M3: 精确形态 '1' 应仍 true，实得 {res['one']}")
        self.assertEqual(res["one_zero"][1], False, f"M3: 注入末尾校验后 '10' 应翻 false，实得 {res['one_zero']}")
        self.assertEqual(res["one_abc"][1], False, f"M3: 注入末尾校验后 '1abc' 应翻 false，实得 {res['one_abc']}")

        # M0 剥离负例：删解析点（getenv 行整行移除）后判红非空转
        self.assertIn(f"        const char* v = {ANCHOR_GETENV};\n", sl, "M0: getenv 行形态漂移需复核")
        stripped = splice(sl.replace(f"        const char* v = {ANCHOR_GETENV};\n", "", 1))
        self.assertNotEqual(stripped, base, "M0: 剥离锚未命中（现场漂移需复核）")
        bad0 = evaluate_static(stripped)
        self.assertTrue(bad0, "M0: 删解析点后评估器必须判红（防空转）")
        self.assertTrue(any(b.startswith("R4_") for b in bad0), f"M0: 期望 R4 规则，实得 {bad0}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
