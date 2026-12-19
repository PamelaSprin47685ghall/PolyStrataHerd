#!/usr/bin/env python3
"""Wave X43 静态合同：HERD_MUSA_B2_MTP_STEPS 缺省与钳制形态锁定（grouped 解析侧）。

只锁当前语义、非法处理与计数基线；不验真机、不主张收紧/翻默认/改上限：
  解析点 features/grouped-moe/src/seams.cpp:11793-11805（函数 musa_b2_mtp_steps()）
    const char* v = std::getenv("HERD_MUSA_B2_MTP_STEPS");
    if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return 1;
    if (v[0] == '2' && v[1] == '\\0') return 2;
    if (v[0] == '3' && v[1] == '\\0') return 3;
    std::fprintf(stderr, "FATAL: invalid HERD_MUSA_B2_MTP_STEPS='%s' (expected 1|2|3)\\n", v);
    std::abort();
  即精确单字符合法域 {1,2,3} + unset/空串回落 1；其余一律具名 fprintf + abort
  （fail-closed，无数值解析/钳制/静默回落）。判定形态为当前锁定语义。
被测文件带引号精确名基线计数 = 1（全文，限 grouped seams.cpp）。

合同分工（盘点来源：本文件编写时 grep 现场复核）：
- HERD_MUSA_B2_WLEN3 / HERD_MUSA_B2_HYBRID_MAX_WLEN /
  HERD_MUSA_BATCH_MTP / HERD_MUSA_DRAFT_GRAPH 各自独立解析，本测试不混写，
  不冒充其覆盖；变异只限本解析切片，禁止全文 replace 误伤兄弟开关。
- 既有提及/覆盖（去重结论）：features/grouped-moe/tests/
  musa_wave_x13a_b2_hybrid_wlen8_mtp3_test.py 已锁缺省（coords :178-190）、
  合法 1/2/3 与 0/4/-1/02/abc 的 abort 语义，且含改钳制界变异体 M02（:767-771）；
  但缺改缺省值变异体，且未覆盖本任务清单的 999999/-5/" 1"/12abc，
  故本文件补齐该增量独立锁定；x43_batch_mtp_default_test.py 仅分工提及本 env。
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features/grouped-moe/src/seams.cpp"
ENV = "HERD_MUSA_B2_MTP_STEPS"
FUNC_SIG = "int musa_b2_mtp_steps() noexcept {"
GETENV_ANCHOR = 'const char* v = std::getenv("HERD_MUSA_B2_MTP_STEPS");'
DEFAULT_ANCHOR = "if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return 1;"
STEP2_ANCHOR = "if (v[0] == '2' && v[1] == '\\0') return 2;"
STEP3_ANCHOR = "if (v[0] == '3' && v[1] == '\\0') return 3;"
FATAL_ANCHOR = "FATAL: invalid HERD_MUSA_B2_MTP_STEPS='%s' (expected 1|2|3)\\n"
EXPECTED_EXACT_COUNT = 1

# 消费点原文锚（只锁门控形态，不验执行路径）。
CONSUMER_ASSIGN = "const int b2_hybrid_mtp_steps = musa_b2_mtp_steps();"
CAPACITY_ANCHOR = "e1->wlogits_rows_ >= w + b2_hybrid_mtp_steps"
GATE3_ANCHOR = "b2_hybrid_mtp_steps >= 3"
GATE2_ANCHOR = "b2_hybrid_mtp_steps >= 2"

ABORT = None  # 非法值期望形态标记（与合法整数值区分）

# 数值域语义表（期望值；ABORT=具名 stderr + SIGABRT 退出信号）。
# 精确单字符语义：尾随字符、数值越界、负数、空白前缀一律 abort，无钳制回落。
SEMANTIC_TABLE = [
    (None, 1),        # unset 回落缺省 1
    ("", 1),          # 空串回落缺省 1
    ("0", ABORT),
    ("1", 1),
    ("2", 2),
    ("3", 3),
    ("4", ABORT),     # 上界外
    ("999999", ABORT),
    ("-5", ABORT),    # 负数
    ("12abc", ABORT),  # 尾随字符
    ("abc", ABORT),
    (" 1", ABORT),    # 空白前缀
    ("01", ABORT),    # 前导零
    ("1 ", ABORT),    # 尾随空白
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
    """编译截取的真解析函数体并逐项子进程实测（每值一新进程，因 static 初始化）。"""
    if body is None:
        raise AssertionError("F:解析函数体缺失")
    harness = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + body + "\n"
        "int main(){ std::printf(\"VAL=%d\\n\", musa_b2_mtp_steps()); return 0; }\n"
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
            out[val] = (r.returncode, r.stdout.strip(), r.stderr.strip())
        return out


def is_abort(rc: int) -> bool:
    return rc in (-signal.SIGABRT, 128 + signal.SIGABRT) or rc != 0


class X43B2MtpStepsDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = read_src()
        cls.body = func_body(cls.src, FUNC_SIG)

    def _assert_table(self, body, rule_prefix: str):
        """按 SEMANTIC_TABLE 逐项核对；返回不匹配值列表（空=语义吻合基线）。"""
        res = compile_and_run(body)
        mism = []
        for val, exp in SEMANTIC_TABLE:
            rc, out, err = res[val]
            if exp is ABORT:
                want_stderr = f"FATAL: invalid {ENV}='{val}' (expected 1|2|3)"
                if rc == 0 or f"VAL={exp}" in out or not is_abort(rc) or want_stderr not in err:
                    mism.append(val)
            else:
                if rc != 0 or out != f"VAL={exp}":
                    mism.append(val)
        return mism, res

    def test_p1_parse_site_anchors_and_exact_count(self):
        self.assertIsNotNone(self.body, "P1:解析函数体缺失")
        self.assertIn(GETENV_ANCHOR, self.body, "P1:getenv 原文锚缺失")
        self.assertIn(DEFAULT_ANCHOR, self.body, "P1:缺省分支原文缺失")
        self.assertIn(STEP2_ANCHOR, self.body, "P1:合法值 2 分支原文缺失")
        self.assertIn(STEP3_ANCHOR, self.body, "P1:合法值 3 分支原文缺失")
        self.assertIn(FATAL_ANCHOR, self.body, "P1:FATAL 具名诊断原文缺失")
        self.assertEqual(self.body.count('"%s"' % ENV), EXPECTED_EXACT_COUNT,
                         "P1:函数内精确名计数漂移")
        self.assertEqual(self.src.count('"%s"' % ENV), EXPECTED_EXACT_COUNT,
                         "P1:全文精确名计数漂移")

    def test_p2_fatal_before_abort_order(self):
        self.assertIsNotNone(self.body)
        fi = self.body.find(FATAL_ANCHOR)
        ai = self.body.find("std::abort();", fi + len(FATAL_ANCHOR)) if fi >= 0 else -1
        self.assertGreaterEqual(fi, 0, "P2:FATAL 锚缺失")
        self.assertGreater(ai, fi, "P2:abort() 须在具名 fprintf 之后（顺序已变）")

    def test_s1_semantic_table(self):
        mism, _res = self._assert_table(self.body, "S1")
        self.assertEqual(mism, [], "S1:语义表不匹配项（期望值见 SEMANTIC_TABLE）")

    def test_g1_consumption_gates(self):
        self.assertIn(CONSUMER_ASSIGN, self.src, "G1:解析结果赋值消费点缺失")
        self.assertIn(CAPACITY_ANCHOR, self.src, "G1:容量比较 w + b2_hybrid_mtp_steps 缺失")
        self.assertIn(GATE3_ANCHOR, self.src, "G1:steps>=3 门控比较缺失")
        self.assertIn(GATE2_ANCHOR, self.src, "G1:steps>=2 门控比较缺失")
        self.assertEqual(self.src.count("musa_b2_mtp_steps()"), 2,
                         "G1:函数定义+单消费点计数漂移")

    def _expect_semantic_red(self, mutated_body, rule):
        self.assertIsNotNone(mutated_body)
        self.assertNotEqual(mutated_body, self.body, f"{rule}:变异体与基线切片相同（空转）")
        try:
            mism, _res = self._assert_table(mutated_body, rule)
        except AssertionError:
            return  # 编译/抽取失败亦构成红
        self.assertTrue(mism, f"{rule}:变异体未被语义表检出（期望规则 {rule}）")

    def test_m1_change_default_mutant_killed(self):
        # 切片内 return 1; 唯一（缺省分支）；改缺省 1→3，unset 项区分。
        mut = self.body.replace("return 1;", "return 3;", 1)
        self.assertNotEqual(mut, self.body)
        self._expect_semantic_red(mut, "M1_DEFAULT_VALUE")

    def test_m2_change_upper_bound_mutant_killed(self):
        # 合法上界 3→4： "3" 转 abort、"4" 转合法，界外/界内双区分。
        mut = self.body.replace(
            "if (v[0] == '3' && v[1] == '\\0') return 3;",
            "if (v[0] == '4' && v[1] == '\\0') return 4;", 1)
        self.assertNotEqual(mut, self.body)
        self._expect_semantic_red(mut, "M2_UPPER_BOUND")

    def test_m3_strip_trailing_check_mutant_killed(self):
        # 删缺省分支尾随校验 v[1]=='\0'： "12abc"/"1 " 由 abort 转回落 1。
        mut = self.body.replace("(v[0] == '1' && v[1] == '\\0')", "v[0] == '1'", 1)
        self.assertNotEqual(mut, self.body)
        self._expect_semantic_red(mut, "M3_TRAILING_CHECK")

    def test_n1_strip_parse_site_negative(self):
        stripped = self.body.replace(GETENV_ANCHOR, "const char* v = nullptr;")
        self.assertNotIn('"%s"' % ENV, stripped, "N1:剥离后仍残留精确名")
        # 解析点缺失本身即 P1 失败锚；语义红作双重锚（非空转）。
        try:
            mism, _res = self._assert_table(stripped, "N1")
            self.assertTrue(mism, "N1:剥离解析点后语义表仍全绿（空转）")
        except AssertionError:
            pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
