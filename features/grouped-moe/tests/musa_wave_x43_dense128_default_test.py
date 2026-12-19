#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_DENSE_128CTA 双站点缺省语义静态合同（对抗性）。

被测对象（零修改被测源码，只读复核）:
    features/grouped-moe/src/imma_repack.hip      lambda :16212-16215, 消费 :16216
    features/grouped-moe/src/imma_u4_experts.hip  lambda :24339-24342, 消费 :24343

静态合同只锁两站点当前一致语义与计数基线：
    两处均为 `static const bool dense_128cta_on = []() noexcept -> bool {
    const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
    return !(v && v[0] == '0'); }();`
    即缺省（unset）为 true（默认 ON），且为松散首字符判定：仅首字符
    '0' 时为 false，其余（含 "00"/"0abc"/"true"/""）均为 true。
    本测试显式把松散首字符标为当前锁定语义；是否收紧为整串
    比较（仅 "0" 为 false）待产品裁决，本测试不替产品裁决。

本测试不声称已验真机：只做源码静态合同 + 截取真 lambda 编译求值，
不连远端、不跑 strata-poly、不测吞吐/精度。

与 HERD_MUSA_DENSE_256CTA、HERD_MUSA_DENSE_256CTA_R16 无关，不得混写：
本文件所有计数与变异只针对 DENSE_128CTA 两站点切片。

旧提及点（去重结论：均未锁定双站点缺省语义，不算已锁，故新建本文件）:
    - features/grouped-moe/tests/musa_wave_cdm10a_wo_mulsig_moe_test.py:1905
      仅在 _run_dispatch env.pop 清理列表中出现该 env 名。
    - features/grouped-moe/tests/musa_wave_x39_u8_r8_smemb_test.py:59
      仅常量 ENV_128CTA = "HERD_MUSA_DENSE_128CTA" 及派发 harness 传参，
      未断言两 lambda 缺省 true、无翻转变异体。
    - features/grouped-moe/tests/musa_wave_x40_u4_r8_souter_test.py:64
      同上，仅常量与 harness 传参。
"""

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_SRC = ROOT / "features/grouped-moe/src/imma_repack.hip"
EXPERTS_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
ENV_NAME = "HERD_MUSA_DENSE_128CTA"
VAR_NAME = "dense_128cta_on"

# 现场计数基线（2026-12-17 复核，两源文件范围）：
#   getenv("HERD_MUSA_DENSE_128CTA") : repack 1 处 + experts 1 处 = 总基线 2
#   dense_128cta_on                 : 每文件 2 处（1 定义 + 1 消费 if）
#   return !(v && v[0] == '0');      : lambda 切片内各恰 1 处（全文另有同形
#                                     别处 return，故同形锚限定 lambda 切片）
#   std::abort() 两 lambda 切片内   : 各 0 处（两站点均无 abort/具名拒绝）
GETENV_NEEDLE = 'std::getenv("HERD_MUSA_DENSE_128CTA")'
RETURN_NEEDLE = "return !(v && v[0] == '0');"
CONSUME_NEEDLE = "if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&"

# 期望规则 ID（变异体判红用）
RULE_REPACK_DEFAULT_FLIP = "R1_REPACK_DEFAULT_FLIP_ONLY1_TRUE"
RULE_EXPERTS_DEFAULT_FLIP = "R2_EXPERTS_DEFAULT_FLIP_ONLY1_TRUE"
RULE_REPACK_WHOLESTRING = "R3_REPACK_WHOLESTRING_00_0ABC"
RULE_EXPERTS_WHOLESTRING = "R4_EXPERTS_WHOLESTRING_00_0ABC"
RULE_DELETE_REPACK = "R5_DELETE_REPACK_LAMBDA"
RULE_DELETE_EXPERTS = "R6_DELETE_EXPERTS_LAMBDA"
RULE_BASELINE = "BASELINE_TWO_SITE_LOCKS"

# 双站点一致语义表：(env 值, None 表示 unset, 期望 bool)
# 松散首字符：仅首字符 '0' 为 false；"00"/"0abc" 同样 false；
# "" 的 v[0] 是 '\0' 非 '0'，故 true。
SEMANTIC_TABLE = [
    (None, True),
    ("", True),
    ("0", False),
    ("1", True),
    ("00", False),
    ("0abc", False),
    ("2", True),
    ("true", True),
]


def strip_comments(src: str) -> str:
    """comment-aware 去注释（保留字符串/字符字面量），同仓既有 harness 口径。"""
    out = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_lambda_slice(text: str) -> str | None:
    """截取 dense_128cta_on lambda 定义切片（到 `}();` 为止）。"""
    m = re.search(
        r"static\s+const\s+bool\s+" + VAR_NAME + r"\s*=\s*\[\]\(\)\s*noexcept\s*->\s*bool\s*\{",
        text,
    )
    if not m:
        return None
    end = text.find("}();", m.end())
    if end < 0:
        return None
    return text[m.start():end + len("}();")]


def eval_lambda_slice(slice_text: str | None, env_val: str | None, tmpdir: pathlib.Path) -> bool | None:
    """把真 lambda 切片（剥静态声明外壳）编成可执行求值器；切片缺失/编译失败返回 None。

    截取切片形如:
        static const bool dense_128cta_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_DENSE_128CTA");
            return !(v && v[0] == '0');
        }();
    求值器保留 lambda 本体逐字不变，仅把外壳换成函数返回 lambda 结果。
    """
    if slice_text is None:
        return None
    m = re.search(r"\[\]\(\)\s*noexcept\s*->\s*bool\s*\{.*?\}\(\)", slice_text, re.S)
    if not m:
        return None
    lam = m.group(0)
    code = (
        "#include <cstdlib>\n#include <cstdio>\n"
        "int main(){ bool r = (" + lam + "); std::printf(\"%d\\n\", r?1:0); return 0; }\n"
    )
    src_p = tmpdir / "lam_eval.cpp"
    exe_p = tmpdir / "lam_eval"
    src_p.write_text(code)
    cxx = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(exe_p)],
        text=True, capture_output=True, timeout=30,
    )
    if cxx.returncode != 0:
        return None
    import os
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if env_val is not None:
        env[ENV_NAME] = env_val
    p = subprocess.run([str(exe_p)], env=env, text=True, capture_output=True, timeout=10)
    if p.returncode != 0:
        return None
    out = p.stdout.strip()
    if out == "1":
        return True
    if out == "0":
        return False
    return None


def semantic_mismatch(slice_text: str | None, tmpdir: pathlib.Path) -> list[str]:
    """评估器：对切片逐项跑语义表，返回不一致项（空列表=通过，None 求值计不一致）。"""
    bad: list[str] = []
    for val, exp in SEMANTIC_TABLE:
        got = eval_lambda_slice(slice_text, val, tmpdir)
        if got is not exp:
            bad.append(f"{val!r}: got {got!r}, exp {exp!r}")
    return bad


class TestDense128DefaultTwoSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repack_raw = REPACK_SRC.read_text()
        cls.experts_raw = EXPERTS_SRC.read_text()
        cls.repack = strip_comments(cls.repack_raw)
        cls.experts = strip_comments(cls.experts_raw)
        cls.repack_slice = find_lambda_slice(cls.repack)
        cls.experts_slice = find_lambda_slice(cls.experts)

    # ---- 核查项 1：逐站点锚与计数基线 ------------------------------------
    def test_r01_getenv_total_baseline_two(self):
        self.assertEqual(self.repack.count(GETENV_NEEDLE), 1, "repack getenv 恰 1 处")
        self.assertEqual(self.experts.count(GETENV_NEEDLE), 1, "experts getenv 恰 1 处")
        self.assertEqual(
            self.repack.count(GETENV_NEEDLE) + self.experts.count(GETENV_NEEDLE), 2,
            "两源文件 getenv 总基线 = 2（现场点数写死，见模块头注）",
        )

    def test_r02_return_form_each_lambda_slice_once(self):
        self.assertIsNotNone(self.repack_slice, "repack lambda 切片须存在")
        self.assertIsNotNone(self.experts_slice, "experts lambda 切片须存在")
        self.assertEqual(self.repack_slice.count(RETURN_NEEDLE), 1,
                         "repack lambda 切片内 return 逐字形态恰 1 处")
        self.assertEqual(self.experts_slice.count(RETURN_NEEDLE), 1,
                         "experts lambda 切片内 return 逐字形态恰 1 处")
        for sl in (self.repack_slice, self.experts_slice):
            self.assertIn(GETENV_NEEDLE, sl)
            self.assertIn("static const bool dense_128cta_on", sl)

    def test_r03_var_total_each_two(self):
        self.assertEqual(self.repack.count(VAR_NAME), 2, "repack dense_128cta_on 总 2 处（定义+消费）")
        self.assertEqual(self.experts.count(VAR_NAME), 2, "experts dense_128cta_on 总 2 处（定义+消费）")

    # ---- 核查项 2：双站点语义一致表（真 lambda 编译求值）------------------
    def test_r04_both_sites_semantics_agree_table(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            exp_table = dict(SEMANTIC_TABLE)
            for val, exp in SEMANTIC_TABLE:
                with self.subTest(site="repack", val=val):
                    self.assertIs(eval_lambda_slice(self.repack_slice, val, td_p), exp,
                                  f"repack 站点语义须与松散首字符表一致 (exp={exp_table[val]})")
                with self.subTest(site="experts", val=val):
                    self.assertIs(eval_lambda_slice(self.experts_slice, val, td_p), exp,
                                  f"experts 站点语义须与松散首字符表一致 (exp={exp_table[val]})")
            # 两站点逐项相同（同表已逐项双断言；此处再直比防一站漂移）
            for val, _exp in SEMANTIC_TABLE:
                with self.subTest(agree=val):
                    self.assertIs(
                        eval_lambda_slice(self.repack_slice, val, td_p),
                        eval_lambda_slice(self.experts_slice, val, td_p),
                    )
        # 注：松散首字符为当前锁定语义，待产品裁决是否收紧为整串比较。

    # ---- 核查项 3：无 abort ---------------------------------------------
    def test_r05_no_abort_in_lambda_slices(self):
        for name, sl in (("repack", self.repack_slice), ("experts", self.experts_slice)):
            with self.subTest(site=name):
                self.assertIsNotNone(sl)
                self.assertEqual(sl.count("std::abort()"), 0, f"{name} lambda 切片内 abort 基线 0")
                self.assertEqual(sl.count("abort"), 0, f"{name} lambda 切片内不得含 abort 字样")
                self.assertNotIn("HERD_MUSA", sl.replace(ENV_NAME, ""),
                                 f"{name} lambda 切片不得含具名拒绝文案（除 env 名本身）")

    # ---- 核查项 4：消费点 -------------------------------------------------
    def test_r06_consume_points_select_128cta_path(self):
        self.assertEqual(self.repack.count(CONSUME_NEEDLE), 1,
                         "repack 消费点恰 1 处（:16216 现场行）")
        self.assertEqual(self.experts.count(CONSUME_NEEDLE), 1,
                         "experts 消费点恰 1 处（:24343 现场行）")
        # 消费后须落到 128cta prequant 核：切片窗口内含对应核名
        for src, kern in (
            (self.repack, "imma_u8_c64_prequant_128cta_rN_kernel"),
            (self.experts, "imma_u4_c64_prequant_128cta_rN_kernel"),
        ):
            i = src.find(CONSUME_NEEDLE)
            self.assertGreaterEqual(i, 0)
            window = src[i:i + 2000]
            self.assertIn(kern, window, "dense_128cta_on 为真须选 128CTA prequant 路径")
        # 不存在绕过两解析的裸 getenv 直读：总基线 2 已证明（test_r01），
        # 且两处 getenv 均在各自 lambda 切片内
        self.assertIn(GETENV_NEEDLE, self.repack_slice)
        self.assertIn(GETENV_NEEDLE, self.experts_slice)

    def test_r07_false_fallback_exists_after_consume(self):
        # false 时回退：消费 if 之外必有同函数后续 direct 路径；
        # 静态证据：两文件在消费点之后仍有 direct_decode 核调用（回退臂存在）。
        for src, direct in (
            (self.repack, "direct_decode"),
            (self.experts, "direct_decode"),
        ):
            i = src.find(CONSUME_NEEDLE)
            self.assertGreaterEqual(i, 0)
            self.assertIn(direct, src[i:i + 8000],
                          "消费点之后须存在 false 回退 direct 路径")

    # ---- 核查项 5：变异体（每站点切片作用域，逐个判红）--------------------
    def _mutate_only_slice(self, text: str, old: str, new: str) -> str | None:
        """仅在目标站点 lambda 切片内做单处替换（同形锚限定切片，禁全文 replace）。"""
        sl = find_lambda_slice(text)
        if sl is None or sl.count(old) != 1:
            return None
        mutated_slice = sl.replace(old, new, 1)
        return text.replace(sl, mutated_slice, 1)

    def test_r08_mutants_killed(self):
        whole_old = "return !(v && v[0] == '0');"
        cases = [
            # (规则 ID, 目标文本, old, new, 期望判红站点切片来源)
            (RULE_REPACK_DEFAULT_FLIP, self.repack, whole_old,
             "return (v && v[0] == '1');", "repack"),
            (RULE_EXPERTS_DEFAULT_FLIP, self.experts, whole_old,
             "return (v && v[0] == '1');", "experts"),
            (RULE_REPACK_WHOLESTRING, self.repack, whole_old,
             "return !(v && v[0] == '0' && v[1] == '\\0');", "repack"),
            (RULE_EXPERTS_WHOLESTRING, self.experts, whole_old,
             "return !(v && v[0] == '0' && v[1] == '\\0');", "experts"),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for rule_id, text, old, new, which in cases:
                with self.subTest(rule=rule_id):
                    mutated = self._mutate_only_slice(text, old, new)
                    self.assertIsNotNone(mutated, f"{rule_id}: 变异注入失败（切片锚须恰 1）")
                    m_slice = find_lambda_slice(strip_comments(mutated))
                    bad = semantic_mismatch(m_slice, td_p)
                    self.assertTrue(bad, f"{rule_id}: 变异体须被语义评估器判红，实际全过（逃逸）")
                    if "WHOLESTRING" in rule_id:
                        # 整串变异专杀点："00"/"0abc" 须由 False 变 True
                        self.assertTrue(
                            any(b.startswith("'00'") or b.startswith("'0abc'") for b in bad),
                            f"{rule_id}: 整串变异须在 00/0abc 处判红，bad={bad}",
                        )
                    if "DEFAULT_FLIP" in rule_id:
                        self.assertTrue(
                            any("None" in b for b in bad),
                            f"{rule_id}: 缺省翻转须在 unset 处判红，bad={bad}",
                        )

    def test_r09_delete_lambda_mutants_killed(self):
        for rule_id, text in ((RULE_DELETE_REPACK, self.repack), (RULE_DELETE_EXPERTS, self.experts)):
            with self.subTest(rule=rule_id):
                sl = find_lambda_slice(text)
                self.assertIsNotNone(sl)
                mutated = text.replace(sl, "", 1)
                m_slice = find_lambda_slice(strip_comments(mutated))
                # 删切片后求值器得 None = 判红（非空转：原切片语义表全过）
                with tempfile.TemporaryDirectory() as td:
                    bad = semantic_mismatch(m_slice, pathlib.Path(td))
                self.assertTrue(bad, f"{rule_id}: 删 lambda 须判红")
                self.assertEqual(mutated.count(VAR_NAME), 1,
                                 f"{rule_id}: 删定义后仅剩消费点 1 处")

    def test_r10_baseline_rules_sanity(self):
        # 基线自身评估器须全过（防评估器恒红空转），规则 ID 自证
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            self.assertEqual(semantic_mismatch(self.repack_slice, td_p), [],
                             f"{RULE_BASELINE}: repack 基线须全过")
            self.assertEqual(semantic_mismatch(self.experts_slice, td_p), [],
                             f"{RULE_BASELINE}: experts 基线须全过")


if __name__ == "__main__":
    unittest.main(verbosity=2)
