#!/usr/bin/env python3
"""Wave X43 — HERD_MUSA_GDN_RAW_FP16 parse contract (default ON, loose first-char).

现场锚（2026-12-17 复核，features/leapquant-v3/src/seams_qwen4.cpp）:
  - 函数 `bool musa_gdn_raw_fp16_enabled(const Qwen4* e)` 定义于 :185，
    MUSA 解析切片 :187-190:
        static const bool env_on = [] {
            const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
            return !(v && v[0] == '0');
        }();
    松散首字符判定：仅查 v[0]=='0'，无 v[1]=='\\0' 末尾校验，无 abort/具名拒绝。
    本文件只锁当前语义；是否收紧为精确单字符/fail-closed 待产品裁决，非本域修复。
  - 缺省（unset / ""）→ true（ON）；首字符 '0' 族（"0"/"00"/"0x"）→ false；
    其余一切非空非'0'开头（"1abc"/"abc"/" 1"/"true"/"2"）→ true。见动态 CCT 表实测。
  - 解析切片 abort/拒绝计数基线 = 0（松散形态预期）。
  - 函数内 `#elif defined(STRATA_USE_HIP)` 分支走 ROCm 兄弟解析
    `rocm_gdn_raw_fp16_env()`（HERD_ROCM_GDN_RAW_FP16，严格 0/1），
    与本域 MUSA env 不同，禁止混写；本域只锁 MUSA 切片。

分工与边界（与既有覆盖不重复，去重后保留新建的理由）:
  - 既有 musa_wave_k_raw_fp16_gdn_test.py R7a（:670-683）仅静态窗检：
    窗口内出现 v[0]=='0' 类形态 + 无 opt-in-'1' 返回；其 R7 CCT（:1030）
    用 Python 镜像 `env_raw.startswith("0")` 自证，未编译真解析体；
    变异体仅 raw_fp16_defaults_off 一例（:985-992）。无编译截取真解析体
    的 12 项语义表、无 "00"/"0x" 首字符族 vs 精确族区分用例、
    无改首字符/注入末尾校验变异体、无行号/计数基线。本域补之，
    不冒充首锁消费门控形态（s_dim/v_heads/batch<=16/split 守卫、
    recurrent/save/gdn 一致性仍归 k_raw_fp16）。
  - 同族 musa_wave_x43_gdn_skip_wo_q8_default_test.py 锁 HERD_MUSA_GDN_SKIP_WO_Q8
    （:218 解析、:219 同形 return、8 处三元消费点），env/函数/消费点皆不同，
    本域独立不混写；变异限 musa_gdn_raw_fp16_enabled 切片内替换，
    防全文 replace 误杀同形 return（:189 本域 / :219 兄弟各一处）。
  - 与 HERD_MUSA_WO_PERHEAD128*、HERD_LEAP 相邻但独立：全文精确 env 名
    独立计数锚定，禁止子串混写；本域不验其语义，不改源码、不连远端、
    不验真机、不主张收紧或翻默认。
  - 只读被测文件 features/leapquant-v3/src/seams_qwen4.cpp；
    禁止读/写 features/grouped-moe/src/seams.cpp、imma_u4_experts.hip、
    imma_repack.hip。

规则 ID:
  R1_PARSE_ANCHOR   解析点存在 + getenv 原文锚 + 松散首字符逐字形态（无 v[1] 校验）
  R2_SEMANTICS_CCT  语义表动态实测（unset/""/0族/非0族 共 12 项）
  R3_NO_ABORT       解析切片 abort/具名拒绝计数基线 0
  R4_CONSUME_GATE   消费点门控 8 处调用 + getenv 全文计数基线 1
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
ENV = "HERD_MUSA_GDN_RAW_FP16"

# 现场基线（grep 复核 2026-12-17）：全文 getenv 精确行 1 处（:188）；
# 消费调用 `musa_gdn_raw_fp16_enabled(e)` 4 处（:435/:512/:523/:968）+
# `musa_gdn_raw_fp16_enabled(&e)` 4 处（:1866/:1898/:1919/:1934）共 8 处。
GETENV_BASELINE = 1
CONSUME_E_BASELINE = 4
CONSUME_REF_BASELINE = 4
ABORT_BASELINE = 0  # 解析切片内 abort / invalid 具名拒绝计数

PARSE_ANCHOR = 'std::getenv("HERD_MUSA_GDN_RAW_FP16")'
PARSE_RETURN = "return !(v && v[0] == '0');"
CONSUME_E = "musa_gdn_raw_fp16_enabled(e)"
CONSUME_REF = "musa_gdn_raw_fp16_enabled(&e)"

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


def _fn_slice(src: str) -> Optional[str]:
    m = re.search(r"\bbool\s+musa_gdn_raw_fp16_enabled\s*\(", src)
    if m is None:
        return None
    tail = src[m.start():]
    nxt = re.search(r"\nbool\s+musa_gdn_skip_wo_q8\s*\(", tail)
    return tail[: nxt.start()] if nxt else tail[:4000]


def evaluate(src: str) -> List[str]:
    v: List[str] = []
    slc = _fn_slice(src)
    if slc is None:
        return ["R1_PARSE_ANCHOR: musa_gdn_raw_fp16_enabled definition missing"]
    if PARSE_ANCHOR not in slc:
        v.append("R1_PARSE_ANCHOR: getenv anchor missing in parse slice")
    if PARSE_RETURN not in slc:
        v.append("R1_PARSE_ANCHOR: loose first-char return missing/wrong")
    if re.search(r"v\[1\]", slc):
        v.append("R1_PARSE_ANCHOR: unexpected v[1] tail check in loose parse slice")
    # MUSA 切片须以 #elif STRATA_USE_HIP 收口（ROCm 兄弟分支不得吞入本域解析）
    if "#elif defined(STRATA_USE_HIP)" not in slc:
        v.append("R1_PARSE_ANCHOR: MUSA slice #elif STRATA_USE_HIP boundary missing")
    n_abort = len(re.findall(r"\babort\s*\(", slc)) + len(
        re.findall(r"invalid\s+HERD_MUSA_GDN_RAW_FP16", slc))
    if n_abort != ABORT_BASELINE:
        v.append(f"R3_NO_ABORT: parse slice abort/reject count={n_abort} != {ABORT_BASELINE}")
    n_env = src.count(PARSE_ANCHOR)
    if n_env != GETENV_BASELINE:
        v.append(f"R4_CONSUME_GATE: getenv count={n_env} != {GETENV_BASELINE}")
    n_e = src.count(CONSUME_E)
    if n_e != CONSUME_E_BASELINE:
        v.append(f"R4_CONSUME_GATE: consume (e) count={n_e} != {CONSUME_E_BASELINE}")
    n_ref = src.count(CONSUME_REF)
    if n_ref != CONSUME_REF_BASELINE:
        v.append(f"R4_CONSUME_GATE: consume (&e) count={n_ref} != {CONSUME_REF_BASELINE}")
    if 'std::getenv("HERD_MUSA_GDN_SKIP_WO_Q8")' not in src:
        v.append("R4_CONSUME_GATE: sibling HERD_MUSA_GDN_SKIP_WO_Q8 getenv missing (cross-talk?)")
    return v


CPP_TEMPLATE = r"""
#include <cstdlib>
#include <cstdio>
static bool parse_env() {
    const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
    __PARSE_RETURN__
}
int main() { std::printf("%d\n", parse_env() ? 1 : 0); return 0; }
"""


def compile_and_run(parse_return: str, env_val: Optional[str]) -> int:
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
    slc = _fn_slice(src)
    assert slc is not None, "musa_gdn_raw_fp16_enabled missing"
    m = re.search(r"return\s+!\(v\s*&&\s*v\[0\]\s*==\s*'0'\);", slc)
    if m is None:
        for line in slc.splitlines():
            if PARSE_RETURN in line:
                return PARSE_RETURN
        raise AssertionError("true parse return not found in source slice")
    return m.group(0)


class TestGdnRawFp16ParseContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert SRC.is_file(), f"missing source {SRC}"
        cls.src = SRC.read_text(errors="replace")

    def test_r1_r3_r4_evaluator_clean(self) -> None:
        v = evaluate(self.src)
        self.assertEqual(v, [], f"评估器判红: {v}")

    def test_r1_parse_anchor_lines(self) -> None:
        lines = self.src.splitlines()
        env_lines = [i + 1 for i, ln in enumerate(lines) if PARSE_ANCHOR in ln]
        self.assertEqual(env_lines, [188], f"getenv 行号漂移: {env_lines}")
        fn_lines = [i + 1 for i, ln in enumerate(lines)
                    if re.search(r"\bbool\s+musa_gdn_raw_fp16_enabled\s*\(", ln)]
        self.assertEqual(fn_lines, [185], f"函数定义行漂移: {fn_lines}")
        self.assertIn(PARSE_RETURN, self.src)

    def test_r4_consume_lines(self) -> None:
        lines = self.src.splitlines()
        got_e = [i + 1 for i, ln in enumerate(lines) if CONSUME_E in ln]
        got_ref = [i + 1 for i, ln in enumerate(lines) if CONSUME_REF in ln]
        self.assertEqual(got_e, [435, 512, 523, 968], f"消费点 (e) 行号漂移: {got_e}")
        self.assertEqual(got_ref, [1866, 1898, 1919, 1934],
                         f"消费点 (&e) 行号漂移: {got_ref}")

    def test_r2_semantic_table_true_source(self) -> None:
        ret = true_return_from(self.src)
        for name, val, expect_on in SEMANTIC_ROWS:
            got = compile_and_run(ret, val)
            want = 1 if expect_on else 0
            self.assertEqual(got, want,
                             f"CCT[{name}] env={val!r} got={got} want={want} (ret={ret})")

    # 同一 return 形态在 :189 (本域) 与 :219 (SKIP_WO_Q8) 各一处，
    # 变异必须限 musa_gdn_raw_fp16_enabled 切片内，防全文首替误中兄弟。
    def _slice_bounds(self, text: str) -> Tuple[int, int]:
        m = re.search(r"\bbool\s+musa_gdn_raw_fp16_enabled\s*\(", text)
        self.assertIsNotNone(m, "musa_gdn_raw_fp16_enabled missing")
        assert m is not None
        tail = text[m.start():]
        nxt = re.search(r"\nbool\s+musa_gdn_skip_wo_q8\s*\(", tail)
        end = m.start() + (nxt.start() if nxt else 4000)
        return m.start(), end

    def _mut(self, old: str, new: str) -> str:
        s0, s1 = self._slice_bounds(self.src)
        slc = self.src[s0:s1]
        self.assertIn(old, slc, f"变异锚不在解析切片内: {old!r}")
        return self.src[:s0] + slc.replace(old, new, 1) + self.src[s1:]

    def test_m_flip_default_killed(self) -> None:
        mut = self._mut(PARSE_RETURN, "return (v && v[0] == '0');")
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run("return (v && v[0] == '0');", None), 0,
                         "M_FLIP_DEFAULT 动态未翻转 unset")

    def test_m_firstchar_killed(self) -> None:
        mut = self._mut(PARSE_RETURN, "return !(v && v[0] == '1');")
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run("return !(v && v[0] == '1');", "0"), 1)
        self.assertEqual(compile_and_run("return !(v && v[0] == '1');", "1"), 0)

    def test_m_tailcheck_killed(self) -> None:
        mut_ret = "return !(v && v[0] == '0' && v[1] == '\\0');"
        mut = self._mut(PARSE_RETURN, mut_ret)
        v = evaluate(mut)
        self.assertTrue(any("R1_PARSE_ANCHOR" in x for x in v), f"未杀: {v}")
        self.assertEqual(compile_and_run(mut_ret, "00"), 1,
                         "M_TAILCHECK 应使 \"00\" 翻 true")
        self.assertEqual(compile_and_run(mut_ret, "0"), 0)

    def test_m_strip_parse_negative(self) -> None:
        mut = self._mut(PARSE_ANCHOR, "nullptr")
        v = evaluate(mut)
        self.assertTrue(v, "删 getenv 后评估器空转未判红")
        self.assertTrue(any("R1_PARSE_ANCHOR" in x or "R4_CONSUME_GATE" in x for x in v), v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
