#!/usr/bin/env python3
"""Wave X43 静态合同：HERD_MUSA_BATCH_MTP 缺省形态锁定（batch-copy-draft 侧）。

只锁当前语义，不验真机、不主张收紧或翻默认：
  解析点 features/batch-copy-draft/src/seams.cpp:542
    const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
    return !(v && v[0] == '0');
  即松散首字符语义：仅当首字符为 '0' 时为 OFF，其余（含 unset、空串、
  '1'、'abc' 等任意非 '0' 开头）一律缺省 ON。不作 fail-closed abort，
  不含 v[1]=='\\0' 精确单字符校验（与相邻 DF2_DUAL 严格形态刻意不同）。

非法值处理：当前无具名检查——任何非 '0' 开头取值静默 ON（锁定现状）。
被测文件带引号精确名基线计数 = 1（410..950 解析切片内）。

合同分工（盘点来源：本文件编写时 grep 现场复核）：
- HERD_MUSA_DRAFT_GRAPH / HERD_MUSA_B2_WLEN3 / HERD_MUSA_B2_HYBRID_MAX_WLEN /
  HERD_MUSA_B2_MTP_STEPS 各自独立解析，本测试不混写、不冒充其覆盖。
- 既有提及（仅存在性/pop 断言，不锁语义）：
  features/grouped-moe/tests/musa_wave_k_mtp_test.py:1211-1212
  features/grouped-moe/tests/rocm_wave_r20_pp2_b2_mtp_bridge_test.py:448,1281-1327
  （后者内嵌一整份 batch-copy-draft 副本亦只做保全断言，不锁本 env 语义表。）
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features/batch-copy-draft/src/seams.cpp"
ENV = "HERD_MUSA_BATCH_MTP"
GETENV_ANCHOR = 'const char* v = std::getenv("HERD_MUSA_BATCH_MTP");'
RETURN_ANCHOR = "return !(v && v[0] == '0');"
FUNC_SIG = "bool musa_dual_batch_mtp_enabled(const Engine* e0) noexcept {"
GATE_ANCHOR = "if (!on || !e0 || !e0->opt_.batch_mtp"
CONSUMER_ANCHOR = "if (musa_dual_batch_mtp_enabled(e)) return true;"
EXPECTED_EXACT_COUNT = 1

# 轴：unset / 空串 / 首字符 '0' 组（OFF） / 非 '0' 开头组（ON）
# 松散语义：只有 v[0]=='0' 关；'00'/'0x' 亦 OFF（无 v[1] 检查）；' 1' 首字符空格→ON。
SEMANTIC_TABLE = [
    (None, True),
    ("", True),
    ("0", False),
    ("00", False),
    ("0x", False),
    ("1", True),
    ("10", True),
    ("1abc", True),
    ("abc", True),
    (" 1", True),
    ("true", True),
    ("2", True),
]


def read_src() -> str:
    return SRC.read_text(encoding="utf-8")


def func_body(src: str, sig: str):
    i = src.find(sig)
    if i < 0:
        return None
    j = src.find("\n}", i)
    if j < 0:
        return None
    return src[i:j + 2]


def compile_and_run(body: str | None) -> dict:
    if body is None:
        raise AssertionError("F:解析函数体缺失")
    m = re.search(r"static const bool on = \[\]\s*\{(.*?)\}\(\);", body, re.S)
    if not m:
        raise AssertionError("E:静态初始化切片未抽取")
    inner = m.group(1).strip()
    harness = (
        "#include <cstdlib>\n#include <cstdio>\n"
        "static bool parse_on() {\n" + inner + "\n}\n"
        "int main(){ std::printf(\"%d\\n\", parse_on() ? 1 : 0); return 0; }\n"
    )
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "h.cpp"
        ex = Path(td) / "h"
        cp.write_text(harness, encoding="utf-8")
        c = subprocess.run(
            ["c++", "-std=c++17", "-O0", "-o", str(ex), str(cp)],
            capture_output=True, text=True, timeout=60,
        )
        if c.returncode != 0:
            raise AssertionError(f"COMPILE_FAIL {c.stderr[:800]}")
        out = {}
        for val, _exp in SEMANTIC_TABLE:
            env = dict(os.environ)
            env.pop(ENV, None)
            if val is not None:
                env[ENV] = val
            r = subprocess.run([str(ex)], capture_output=True, text=True, env=env, timeout=10)
            out[val] = (r.returncode == 0 and r.stdout.strip() == "1", r.returncode, r.stdout.strip(), r.stderr.strip())
        return out


class X43BatchMtpDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = read_src()
        cls.body = func_body(cls.src, FUNC_SIG)

    def test_p1_parse_site_and_exact_count(self):
        self.assertIsNotNone(self.body, "P1:解析函数体缺失")
        self.assertIn(GETENV_ANCHOR, self.body, "P1:getenv 原文锚缺失")
        self.assertIn(RETURN_ANCHOR, self.body, "P1:返回形态原文缺失")
        self.assertEqual(self.body.count('"%s"' % ENV), EXPECTED_EXACT_COUNT, "P1:函数内精确名计数漂移")
        self.assertEqual(self.src.count('"%s"' % ENV), EXPECTED_EXACT_COUNT, "P1:全文精确名计数漂移")

    def test_p2_no_exact_single_char_or_abort(self):
        self.assertIsNotNone(self.body)
        self.assertNotIn("v[1]", self.body, "P2:出现 v[1] 精确单字符校验，形态已变")
        self.assertNotIn("abort()", self.body, "P2:出现 abort，形态已变（fail-closed）")

    def test_s1_semantic_table(self):
        res = compile_and_run(self.body)
        for val, exp in SEMANTIC_TABLE:
            got, rc, out, err = res[val]
            self.assertEqual(rc, 0, f"S1[{val!r}] 子进程 rc={rc} err={err!r}")
            self.assertEqual(got, exp, f"S1[{val!r}] 期望 {'ON' if exp else 'OFF'} 实测 out={out!r}")

    def test_g1_gate_and_consumption(self):
        self.assertIsNotNone(self.body)
        self.assertIn(GATE_ANCHOR, self.body, "G1:门控首行缺失（on=false 短路 OFF 路径）")
        self.assertIn(CONSUMER_ANCHOR, self.src, "G1:steps_guesses 消费点缺失（true→跳过原 guesses）")
        self.assertIn("musa_dual_batch_mtp_enabled(e)", self.src)

    def _expect_red(self, mutated_body, rule):
        self.assertIsNotNone(mutated_body)
        try:
            res = compile_and_run(mutated_body)
        except AssertionError:
            return  # 编译/抽取失败亦构成红
        mism = [v for v, exp in SEMANTIC_TABLE if res[v][0] != exp]
        self.assertTrue(mism, f"{rule}:变异体未被语义表检出（期望规则 {rule}）")

    def test_m1_flip_default_mutant_killed(self):
        mut = self.body.replace(RETURN_ANCHOR, "return (v && v[0] == '0');")
        self.assertNotEqual(mut, self.body)
        self._expect_red(mut, "M1_FLIP_DEFAULT")

    def test_m2_change_judge_char_mutant_killed(self):
        mut = self.body.replace("v[0] == '0'", "v[0] == '1'")
        self.assertNotEqual(mut, self.body)
        self._expect_red(mut, "M2_JUDGE_CHAR")

    def test_m3_tighten_exact_single_char_mutant_killed(self):
        mut = self.body.replace(RETURN_ANCHOR, "return !(v && v[0] == '0' && v[1] == '\\0');")
        self.assertNotEqual(mut, self.body)
        self._expect_red(mut, "M3_EXACT_SINGLE_CHAR")

    def test_m4_strip_parse_site_negative(self):
        stripped = self.body.replace(GETENV_ANCHOR, "" if False else "const char* v = nullptr;")
        self.assertNotIn('"%s"' % ENV, stripped, "N1:剥离后仍残留精确名")
        # 解析点缺失本身即 P1 失败锚；语义红仅作双重锚
        try:
            res = compile_and_run(stripped)
            mism = [v for v, exp in SEMANTIC_TABLE if res[v][0] != exp]
            self.assertTrue(mism, "N1:剥离解析点后语义表仍全绿（空转）")
        except AssertionError:
            pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
