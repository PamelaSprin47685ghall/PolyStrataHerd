#!/usr/bin/env python3
"""Wave X43 — HERD_MUSA_GDN_FUSE_CONV_EPILOGUE parse contract (default ON, loose first-char).

现场锚（2026-12-17 复核，features/leapquant-v3/src/seams_qwen4.cpp，只读）:
  - 函数 `bool musa_gdn_fuse_conv_epilogue_enabled() noexcept` 定义于 :236，
    解析切片 :237-240（位于 `#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)` 内）:
        static const bool env_on = [] {
            const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
            return !v || v[0] != '0';
        }();
    松散首字符判定：仅查 v[0]，无 v[1]=='\\0' 末尾校验，无 abort/具名拒绝。
    与盘点一致（缺省 ON、`!v||v[0]!='0'` 形态、空串亦 ON、宽松无 abort）。
    本文件只锁当前语义；是否收紧为精确单字符/fail-closed 待产品裁决，
    非本域修复（缺口只标注，不在此改源码求「正确」形态）。
  - 缺省（unset / ""）→ true（ON）；首字符 '0' 族（"0"/"00"/"0x"）→ false；
    其余一切非空非'0'开头（"1"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）→ true。
    见动态 CCT 语义表逐项实测。注：空串 v[0]=='\\0' != '0'，故 "" → true（ON），
    与 unset 同为缺省开通，与相邻 R8 开关「""→并入 ON 档」的 fail-closed 形态不同，
    本域只锁本函数现状，不横向统一。
  - 解析切片 abort/具名拒绝计数基线 = 0（松散形态预期）。

分工与去重（前置检索 features/leapquant-v3/tests + features/grouped-moe/tests）:
  - musa_wave_m1_o07_gdn_conv_epilogue_test.py:621 (R2-EXPORT-ENV) 锁的是
    grouped-moe 导出侧 `herd_imma_gdn_mixed2_conv_gates_r1`（seams.cpp，本域禁读）
    的同名 env 门，其合成体形态为 `!(v && v[0]=='0')`；该文件对本函数只有
    :657-658 的静态存在性断言（env 名全文出现），无缺省语义表、无翻转缺省变异体。
    导出侧同名门不在本文件，不读 features/grouped-moe/src/seams.cpp。
  - musa_wave_m4b_o07_r2_gdn_epilogue_test.py:1681 仅 ENV-GATE 名称清单；
    musa_wave_x40_gdn_r8_cliff_test.py 抽取真函数动态验证 `=0` 主开关阻断
    n=4/n=5..8 两臂（:1528-1544），但不测 unset/""/"00"/"1abc" 等缺省与宽松族，
    亦无翻转缺省变异体；grouped-moe/tests 的 m10d/o20r2/x10b2/x40 仅名称/导出侧断言。
  - 既有覆盖无一「同时断言本函数缺省 ON + 合法分支语义（含现场等价形态）
    + 含翻转缺省 (ON→OFF) 变异体」，故本文件新建非重复，补：解析缺省语义表
    （编译截取真解析体子进程实测）、翻转缺省/首字符/末尾校验变异体、
    getenv 精确计数与消费点计数基线。不冒充首锁派发形态（n/raw_fp16 守卫等归 m1_o07）。
  - 与相邻兄弟开关独立，禁止子串混写（精确 env 名独立行核对）：
    HERD_MUSA_GDN_FUSE_CONV_R8（:250，fail-closed 精确形态，另有合同域在跑、
    本文件仅作切片边界与独立性哨兵）、HERD_MUSA_GDN_FUSE_CONV_SEQS4
    （本文件全文 0 处）、HERD_MUSA_PLE_FUSED_GATE_CONV（:887，另有合同域在跑）。
    本域不验其语义，不改源码、不连远端、不验真机、不主张收紧或翻默认。
  - 只读被测文件 features/leapquant-v3/src/seams_qwen4.cpp；
    禁止读/写 features/grouped-moe/src/seams.cpp。

消费点门控（解析结果三处引用，含函数定义行共 4 处 `..._enabled()`）:
  - :984 单序列块（`#if defined(__MUSA_BUILD__)`）：true 走 mixed2 融合 epilogue
    （r1..rN/r8 weak ABI），false 回退既有 lin_mixed/lin 路径；
  - :1169 HIP 多序列块（n∈[2,16]）：true 走 seqs 融合 conv，false 回退 seqs4/标准路径；
  - :1254 MUSA 多序列块（n∈[2,8]）：true 走 seqs4 融合，false 回退标准路径。
  三处均为 `... && musa_gdn_fuse_conv_epilogue_enabled() &&` 与
  `leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` 并列的与门条件。

规则 ID:
  R1_PARSE_ANCHOR   解析点存在 + getenv 原文锚 + 松散首字符逐字形态（无 v[1] 校验）
  R2_SEMANTICS_CCT  语义表动态实测（unset/""/0族/非0族 共 12 项）
  R3_NO_ABORT       解析切片 abort/具名拒绝计数基线 0
  R4_CONSUME_GATE   getenv 全文计数基线 1 + 调用计数基线 4（定义1+消费3）+ 兄弟哨兵
  M_FLIP_DEFAULT    变异体：翻转缺省/整体取反（unset 用例翻转）
  M_FIRSTCHAR       变异体：'0'→'1'（区分用例 "0" false→true、"1" true→false）
  M_TAILCHECK       变异体：注入末尾校验 v[1]=='\\0'（"00" 由 false 翻 true）
  M_STRIP_PARSE     剥离负例：删解析点后判红非空转
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "features/leapquant-v3/src/seams_qwen4.cpp"
ENV = "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE"

# 现场基线（grep + 精确计数复核 2026-12-17）：
# 全文 getenv 精确串 1 处（:238）；`musa_gdn_fuse_conv_epilogue_enabled()` 共 4 处
# （定义 :236 + 消费 :984/:1169/:1254）。
GETENV_BASELINE = 1
CALL_BASELINE = 4  # 定义 1 + 消费 3
ABORT_BASELINE = 0  # 解析切片内 abort / invalid 具名拒绝计数

PARSE_ANCHOR = 'std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE")'
PARSE_RETURN = "return !v || v[0] != '0';"
FN_NAME = "musa_gdn_fuse_conv_epilogue_enabled"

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


def evaluate(src: str) -> List[str]:
    """静态合同评估器，返回违规规则 ID 列表（空 = 通过）。"""
    v: List[str] = []
    # R1: 函数定义 + 解析切片逐字锚
    m = re.search(r"\bbool\s+musa_gdn_fuse_conv_epilogue_enabled\s*\(", src)
    if m is None:
        return ["R1_PARSE_ANCHOR: musa_gdn_fuse_conv_epilogue_enabled definition missing"]
    tail = src[m.start():]
    nxt = re.search(r"\nbool\s+musa_gdn_fuse_conv_r8_enabled\s*\(", tail)
    slc = tail[: nxt.start()] if nxt else tail[:4000]
    if PARSE_ANCHOR not in slc:
        v.append("R1_PARSE_ANCHOR: getenv anchor missing in parse slice")
    if PARSE_RETURN not in slc:
        v.append("R1_PARSE_ANCHOR: loose first-char return missing/wrong")
    if re.search(r"v\[1\]", slc):
        v.append("R1_PARSE_ANCHOR: unexpected v[1] tail check in loose parse slice")
    # R3: 切片 abort/具名拒绝基线 0（注：切片止于 R8 函数定义行，不含其 abort）
    n_abort = len(re.findall(r"\babort\s*\(", slc)) + len(
        re.findall(r"invalid\s+HERD_MUSA_GDN_FUSE_CONV_EPILOGUE", slc))
    if n_abort != ABORT_BASELINE:
        v.append(f"R3_NO_ABORT: parse slice abort/reject count={n_abort} != {ABORT_BASELINE}")
    # R4: getenv 全文计数基线 + 调用计数基线（精确字符串，限本文件）
    n_env = src.count(PARSE_ANCHOR)
    if n_env != GETENV_BASELINE:
        v.append(f"R4_CONSUME_GATE: getenv count={n_env} != {GETENV_BASELINE}")
    n_call = src.count(FN_NAME + "()")
    if n_call != CALL_BASELINE:
        v.append(f"R4_CONSUME_GATE: {FN_NAME}() count={n_call} != {CALL_BASELINE} (def+3 consume)")
    # 兄弟开关独立性哨兵：精确 env 名不得被误杀/串扰（R8 精确 getenv 串、PLE env 名本位）
    if 'std::getenv("HERD_MUSA_GDN_FUSE_CONV_R8")' not in src:
        v.append("R4_CONSUME_GATE: sibling HERD_MUSA_GDN_FUSE_CONV_R8 getenv missing (cross-talk?)")
    if "HERD_MUSA_PLE_FUSED_GATE_CONV" not in src:
        v.append("R4_CONSUME_GATE: sibling HERD_MUSA_PLE_FUSED_GATE_CONV missing (cross-talk?)")
    return v


CPP_TEMPLATE = r"""
#include <cstdlib>
#include <cstdio>
static bool parse_env() {
    const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
    __PARSE_RETURN__
}
int main() { std::printf("%d\n", parse_env() ? 1 : 0); return 0; }
"""


def compile_and_run(parse_return: str, env_val: Optional[str]) -> int:
    """编译截取真解析判定子进程并返回 ON(1)/OFF(0)；崩溃/abort 记为 -1。"""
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
    m = re.search(r"return\s+!v\s*\|\|\s*v\[0\]\s*!=\s*'0'\s*;", src)
    if m is None:
        # 回退：截取锚行原文（保留现场空格形态）
        for line in src.splitlines():
            if PARSE_RETURN in line:
                return PARSE_RETURN
        raise AssertionError("true parse return not found in source")
    return m.group(0)


class TestGdnFuseConvEpilogueParseContract(unittest.TestCase):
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
        self.assertEqual(env_lines, [364], f"getenv 行号漂移: {env_lines}")
        fn_lines = [i + 1 for i, ln in enumerate(lines)
                    if re.search(r"\bbool\s+musa_gdn_fuse_conv_epilogue_enabled\s*\(", ln)]
        self.assertEqual(fn_lines, [362], f"函数定义行漂移: {fn_lines}")
        self.assertIn(PARSE_RETURN, self.src)

    def test_r4_consume_lines(self) -> None:
        lines = self.src.splitlines()
        got = [i + 1 for i, ln in enumerate(lines) if FN_NAME + "()" in ln]
        self.assertEqual(got, [362, 1352, 1606, 1691],
                         f"定义+消费行号漂移: {got}")

    # ---- R2 语义表动态 CCT（编译截取真解析体逐项实测） ----
    def test_r2_semantic_table_true_source(self) -> None:
        ret = true_return_from(self.src)
        for name, val, expect_on in SEMANTIC_ROWS:
            got = compile_and_run(ret, val)
            want = 1 if expect_on else 0
            self.assertEqual(got, want,
                             f"CCT[{name}] env={val!r} got={got} want={want} (ret={ret})")

    # ---- 变异体（内存副本，精确串替换；逐个断言判红并写明期望规则 ID） ----
    def _mut(self, old: str, new: str) -> str:
        self.assertIn(old, self.src, f"变异锚缺失: {old!r}")
        return self.src.replace(old, new, 1)

    def test_m_flip_default_killed(self) -> None:
        # M_FLIP_DEFAULT：整体取反 `!v||v[0]!='0'` → `v&&v[0]=='0'`。
        # 区分用例 unset（true→false）、"0"（false→true）；期望 R1_PARSE_ANCHOR 判红。
        mut_ret = "return v && v[0] == '0';"
        mut = self._mut(PARSE_RETURN, mut_ret)
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run(mut_ret, None), 0, "M_FLIP_DEFAULT 应使 unset 翻 false")
        self.assertEqual(compile_and_run(mut_ret, "0"), 1, "M_FLIP_DEFAULT 应使 \"0\" 翻 true")

    def test_m_firstchar_killed(self) -> None:
        # M_FIRSTCHAR：首字符判据 '0'→'1'。
        # 区分用例 "0"（false→true）与 "1"（true→false）；期望 R1_PARSE_ANCHOR 判红。
        mut_ret = "return !v || v[0] != '1';"
        mut = self._mut(PARSE_RETURN, mut_ret)
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run(mut_ret, "0"), 1)
        self.assertEqual(compile_and_run(mut_ret, "1"), 0)

    def test_m_tailcheck_killed(self) -> None:
        # M_TAILCHECK：注入末尾校验，仅精确 "0" 关闭。
        # 区分用例 "00"（现场 false → 变异 true）；期望 R1_PARSE_ANCHOR 判红
        #（切片出现 v[1] 且逐字形态变化）。
        mut_ret = "return !v || v[0] != '0' || v[1] != '\\0';"
        mut = self._mut(PARSE_RETURN, mut_ret)
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run(mut_ret, "00"), 1, "M_TAILCHECK 应使 \"00\" 翻 true")
        self.assertEqual(compile_and_run(mut_ret, "0"), 0)

    def test_m_strip_parse_negative(self) -> None:
        # M_STRIP_PARSE 剥离负例：删解析点（getenv→nullptr）后评估器必须判红（非空转）。
        mut = self._mut(PARSE_ANCHOR, "nullptr")
        v = evaluate(mut)
        self.assertTrue(v, "删 getenv 后评估器空转未判红")
        self.assertTrue(any("R1_PARSE_ANCHOR" in x or "R4_CONSUME_GATE" in x for x in v), v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
