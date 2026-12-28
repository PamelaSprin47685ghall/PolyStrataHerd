#!/usr/bin/env python3
"""Wave X43 — HERD_MUSA_GDN_SKIP_WO_Q8 parse contract (default ON, loose first-char).

现场锚（2026-12-17 复核，features/leapquant-v3/src/seams_qwen4.cpp）:
  - 函数 `bool musa_gdn_skip_wo_q8(...)` 定义于 :216，解析切片 :217-220:
        static const bool env_on = [] {
            const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
            return !(v && v[0] == '0');
        }();
    松散首字符判定：仅查 v[0]=='0'，无 v[1]=='\\0' 末尾校验，无 abort/具名拒绝。
    本文件只锁当前语义；是否收紧为精确单字符/fail-closed 待产品裁决，非本域修复。
  - 缺省（unset / ""）→ true（ON）；首字符 '0' 族（"0"/"00"/"0x"）→ false；
    其余一切非空非'0'开头（"1abc"/"abc"/" 1"/"true"/"2"）→ true。见动态 CCT 表实测。
  - 切片 abort/拒绝计数基线 = 0（松散形态预期）。

分工与边界（与既有覆盖不重复）:
  - 既有 m10a2 (musa_wave_m10a2_gdn_vgpr64_skipq8_seqs8_test.py:420-424,1304):
    仅静态断言 getenv 存在 + '0' 出现 + M06 删开关变异体 (R1_ENV_GUARD)；
    无缺省翻转语义表。本域补：解析缺省/合法分支语义表（编译截取真解析体
    子进程实测）、翻转缺省变异体、改首字符判据变异体、注入末尾校验变异体、
    getenv/消费点计数基线。不冒充首锁派发形态（n∈[1,31]、b.wo 守卫、weak
    符号序等仍归 m10a2 / l4a）。
  - x41_gdn_vsplit_failclosed: HERD_MUSA_GDN_SKIP_WO_Q8 仅作兄弟开关噪声
    (SIBLING_OFF/ON="0"/"1")，未测其自身缺省语义。本域独立，不混写。
  - l4a_oproj_weak (grouped-moe/tests:738): 仅断言 env 名出现在函数内。
  - 与 HERD_MUSA_GDN_RAW_FP16（:188）、HERD_MUSA_WO_PERHEAD128*（:288/:320）、
    HERD_LEAP 相邻但独立：全文精确 env 名独立行计数锚定，禁止子串混写；
    本域不验其语义，不改源码、不连远端、不验真机、不主张收紧或翻默认。
  - 只读被测文件 features/leapquant-v3/src/seams_qwen4.cpp；
    禁止读/写 features/grouped-moe/src/seams.cpp。

规则 ID:
  R1_PARSE_ANCHOR   解析点存在 + getenv 原文锚 + 松散首字符逐字形态（无 v[1] 校验）
  R2_SEMANTICS_CCT  语义表动态实测（unset/""/0族/非0族 共 12 项）
  R3_NO_ABORT       解析切片 abort/具名拒绝计数基线 0
  R4_CONSUME_GATE   消费点门控 8 处三元式 + getenv 全文计数基线 1
  M_FLIP_DEFAULT    变异体：翻转缺省 true→false（unset 用例翻转）
  M_FIRSTCHAR       变异体：'0'→'1'（0族与1族用例翻转，区分用例 "0"/"1"）
  M_TAILCHECK       变异体：注入末尾校验 v[1]=='\\0'（"00" 用例由 false 翻 true）
  M_STRIP_PARSE     剥离负例：删解析点后判红非空转
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "features/leapquant-v3/src/seams_qwen4.cpp"
ENV = "HERD_MUSA_GDN_SKIP_WO_Q8"

# 现场基线（grep 复核 2026-12-17）：全文 getenv 精确行 1 处；
# 消费三元式 `musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8` 8 处
# （:1049/:1127/:1228/:1314/:1349/:1541/:1631/:1747）。
GETENV_BASELINE = 1
CONSUME_BASELINE = 8
ABORT_BASELINE = 0  # 解析切片内 abort / invalid 具名拒绝计数

PARSE_ANCHOR = 'std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8")'
PARSE_RETURN = "return !(v && v[0] == '0');"
CONSUME_ANCHOR = "musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8"

# CCT 语义表：(用例名, env 值或 None=unset, 期望 ON?)
# 松散首字符现场语义：仅首字符 '0' → false，其余（含 unset/""）→ true。
SEMANTIC_ROWS: Tuple[Tuple[str, Optional[str], bool], ...] = (
    ("unset", None, True),
    ("empty", "", True),
    ("zero", "0", False),
    ("double_zero", "00", False),
    ("zero_x", "0x", False),
    ("one", "1", True),
    ("one_zero", "10", True),
    ("one_abc", "1abc", True),
    ("abc", "abc", True),
    ("lead_space_1", " 1", True),
    ("true_word", "true", True),
    ("two", "2", True),
)

# 评估器返回的违规规则 ID 集合（静态侧）
def evaluate(src: str) -> List[str]:
    v: List[str] = []
    # R1: 函数定义 + 解析切片逐字锚（限 musa_gdn_skip_wo_q8 函数切片）
    m = re.search(r"\bbool\s+musa_gdn_skip_wo_q8\s*\(", src)
    if m is None:
        return ["R1_PARSE_ANCHOR: musa_gdn_skip_wo_q8 definition missing"]
    # 切片：函数定义起到下一个同级 bool 函数定义止（粗界，含解析 lambda）
    tail = src[m.start():]
    nxt = re.search(r"\nbool\s+musa_gdn_fuse_conv_epilogue_enabled\s*\(", tail)
    slc = tail[: nxt.start()] if nxt else tail[:4000]
    if PARSE_ANCHOR not in slc:
        v.append("R1_PARSE_ANCHOR: getenv anchor missing in parse slice")
    if PARSE_RETURN not in slc:
        v.append("R1_PARSE_ANCHOR: loose first-char return missing/wrong")
    # 无末尾校验：切片内不得出现 v[1] 判定（现场形态；M_TAILCHECK 变异据此判红）
    if re.search(r"v\[1\]", slc):
        v.append("R1_PARSE_ANCHOR: unexpected v[1] tail check in loose parse slice")
    # R3: 切片 abort/具名拒绝基线 0
    n_abort = len(re.findall(r"\babort\s*\(", slc)) + len(
        re.findall(r"invalid\s+HERD_MUSA_GDN_SKIP_WO_Q8", slc))
    if n_abort != ABORT_BASELINE:
        v.append(f"R3_NO_ABORT: parse slice abort/reject count={n_abort} != {ABORT_BASELINE}")
    # R4: getenv 全文计数基线 + 消费点门控计数基线（精确字符串，限本文件）
    n_env = src.count(PARSE_ANCHOR)
    if n_env != GETENV_BASELINE:
        v.append(f"R4_CONSUME_GATE: getenv count={n_env} != {GETENV_BASELINE}")
    n_cons = src.count(CONSUME_ANCHOR)
    if n_cons != CONSUME_BASELINE:
        v.append(f"R4_CONSUME_GATE: consume ternary count={n_cons} != {CONSUME_BASELINE}")
    # 兄弟开关独立性哨兵：精确 env 独立行不得被误删/串扰（RAW_FP16/PERHEAD128 各在）
    if 'std::getenv("HERD_MUSA_GDN_RAW_FP16")' not in src:
        v.append("R4_CONSUME_GATE: sibling HERD_MUSA_GDN_RAW_FP16 getenv missing (cross-talk?)")
    if src.count('std::getenv("HERD_MUSA_WO_PERHEAD128")') < 1:
        v.append("R4_CONSUME_GATE: sibling HERD_MUSA_WO_PERHEAD128 getenv missing (cross-talk?)")
    else:
        # 精确独立行：PERHEAD128_R16 不得计入 PERHEAD128 计数（全文精确串核对）
        if 'std::getenv("HERD_MUSA_WO_PERHEAD128_R16")' in src and \
           src.count('std::getenv("HERD_MUSA_WO_PERHEAD128")') != 1:
            v.append("R4_CONSUME_GATE: HERD_MUSA_WO_PERHEAD128 exact count != 1 (R16 substring leak?)")
    return v


CPP_TEMPLATE = r"""
#include <cstdlib>
#include <cstdio>
static bool parse_env() {
    const char* v = std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8");
    __PARSE_RETURN__
}
int main() { std::printf("%d\n", parse_env() ? 1 : 0); return 0; }
"""


def compile_and_run(parse_return: str, env_val: Optional[str]) -> int:
    """编译截取真解析判定子进程并返回 ON(1)/OFF(0)；崩溃 abort 记为 -1。"""
    code = CPP_TEMPLATE.replace("__PARSE_RETURN__", parse_return)
    with tempfile.TemporaryDirectory() as td:
        srcf = Path(td) / "p.cpp"
        exef = Path(td) / "p"
        srcf.write_text(code)
        c = subprocess.run(["c++", "-std=c++17", "-O0", "-o", str(exef), str(srcf)],
                           capture_output=True, text=True, timeout=60)
        if c.returncode != 0:
            raise AssertionError(f"compile failed: {c.stderr[:500]}")
        env = dict(os.environ)
        env.pop(ENV, None)
        if env_val is not None:
            env[ENV] = env_val
        r = subprocess.run([str(exef)], capture_output=True, text=True,
                           env=env, timeout=10)
        if r.returncode != 0:
            return -1
        return int(r.stdout.strip())


def true_return_from(src: str) -> str:
    m = re.search(r"return\s+!\(v\s*&&\s*v\[0\]\s*==\s*'0'\);", src)
    if m is None:
        # 回退：截取锚行原文
        for line in src.splitlines():
            if PARSE_RETURN in line:
                return PARSE_RETURN
        raise AssertionError("true parse return not found in source")
    return m.group(0)


class TestGdnSkipWoQ8ParseContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert SRC.is_file(), f"missing source {SRC}"
        cls.src = SRC.read_text(errors="replace")

    # ---- R1/R3/R4 静态合同 ----
    def test_r1_r3_r4_evaluator_clean(self) -> None:
        v = evaluate(self.src)
        self.assertEqual(v, [], f"评估器判红: {v}")

    def test_r1_parse_anchor_lines(self) -> None:
        lines = self.src.splitlines()
        env_lines = [i + 1 for i, ln in enumerate(lines) if PARSE_ANCHOR in ln]
        self.assertEqual(env_lines, [218], f"getenv 行号漂移: {env_lines}")
        fn_lines = [i + 1 for i, ln in enumerate(lines)
                    if re.search(r"\bbool\s+musa_gdn_skip_wo_q8\s*\(", ln)]
        self.assertEqual(fn_lines, [216], f"函数定义行漂移: {fn_lines}")
        self.assertIn(PARSE_RETURN, self.src)

    def test_r4_consume_lines(self) -> None:
        lines = self.src.splitlines()
        got = [i + 1 for i, ln in enumerate(lines) if CONSUME_ANCHOR in ln]
        self.assertEqual(got, [1049, 1127, 1228, 1314, 1349, 1541, 1631, 1747],
                         f"消费点行号漂移: {got}")

    # ---- R2 语义表动态 CCT（编译截取真解析体） ----
    def test_r2_semantic_table_true_source(self) -> None:
        ret = true_return_from(self.src)
        for name, val, expect_on in SEMANTIC_ROWS:
            got = compile_and_run(ret, val)
            want = 1 if expect_on else 0
            self.assertEqual(got, want,
                             f"CCT[{name}] env={val!r} got={got} want={want} (ret={ret})")

    # ---- 变异体（内存副本，限解析切片内替换） ----
    # 注：同一 return 形态在 :189 (HERD_MUSA_GDN_RAW_FP16 解析) 与 :219 本域各一处，
    # 全文首替会误中兄弟开关，故变异必须限 musa_gdn_skip_wo_q8 切片内。
    def _slice_bounds(self, text: str) -> Tuple[int, int]:
        m = re.search(r"\bbool\s+musa_gdn_skip_wo_q8\s*\(", text)
        self.assertIsNotNone(m, "musa_gdn_skip_wo_q8 missing")
        assert m is not None
        tail = text[m.start():]
        nxt = re.search(r"\nbool\s+musa_gdn_fuse_conv_epilogue_enabled\s*\(", tail)
        end = m.start() + (nxt.start() if nxt else 4000)
        return m.start(), end

    def _mut(self, old: str, new: str) -> str:
        s0, s1 = self._slice_bounds(self.src)
        slc = self.src[s0:s1]
        self.assertIn(old, slc, f"变异锚不在解析切片内: {old!r}")
        return self.src[:s0] + slc.replace(old, new, 1) + self.src[s1:]

    def test_m_flip_default_killed(self) -> None:
        # 翻转缺省：!(v && v[0]=='0') → (v && v[0]=='0')；区分用例 unset。
        mut = self._mut(PARSE_RETURN, "return (v && v[0] == '0');")
        # 静态评估器须判红（逐字形态变化）
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        # 动态：unset 由 true 翻 false
        self.assertEqual(compile_and_run("return (v && v[0] == '0');", None), 0, "M_FLIP_DEFAULT 动态未翻转 unset")

    def test_m_firstchar_killed(self) -> None:
        # 改首字符判据 '0'→'1'；区分用例 "0"（false→true）与 "1"（true→false）。
        mut = self._mut(PARSE_RETURN, "return !(v && v[0] == '1');")
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run("return !(v && v[0] == '1');", "0"), 1)
        self.assertEqual(compile_and_run("return !(v && v[0] == '1');", "1"), 0)

    def test_m_tailcheck_killed(self) -> None:
        # 注入末尾校验：仅精确 "0" 关闭；区分用例 "00"（现场 false → 变异 true）。
        mut_ret = "return !(v && v[0] == '0' && v[1] == '\\0');"
        mut = self._mut(PARSE_RETURN, mut_ret)
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run(mut_ret, "00"), 1, "M_TAILCHECK 应使 \"00\" 翻 true")
        self.assertEqual(compile_and_run(mut_ret, "0"), 0)

    def test_m_strip_parse_negative(self) -> None:
        # 剥离负例：删解析点后评估器必须判红（非空转）。
        mut = self._mut(PARSE_ANCHOR, "nullptr")
        v = evaluate(mut)
        self.assertTrue(v, "删 getenv 后评估器空转未判红")
        self.assertTrue(any("R1_PARSE_ANCHOR" in x or "R4_CONSUME_GATE" in x for x in v), v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
