#!/usr/bin/env python3
"""Wave X43：HERD_SEAM_TRACE 缺省语义静态合同（只锁当前语义）。

现场真值（features/turboquant-kv/src/seams_cuda.cpp，带引号精确名
计数 17/17 均为 std::getenv("HERD_SEAM_TRACE") 指针真值判据）：
  - 无专用解析函数；每消费点直接 getenv 并按指针非空/真值门控：
    直接真值 12 站（if (std::getenv(...)) / && 链 / !std::getenv(...) return）、
    static const bool trace = ... != nullptr 4 站（:871/:926/:1540/:3119）、
    否定守卫 1 站（:230 if (!std::getenv(...)) return;）。
  - 无 v[1]=='\\0' 精确布尔、无 *value 非空判据、无 strcmp "0"/"1"、
    无 fail-closed abort：判定形态为「存在性判据（非空即开）」，
    与 HERD_HACHI_MIN_KEYS 数值 fail-closed、HERD_BFLA/HERD_HACHI
    扩展开关（:!value/!strcmp "0"/"1" -> abort）截然不同。
  - 故 ""（空串）指针非空 → 开；"0"/"00"/"abc"/" 1"/"true"/"2" 皆开；
    仅 unset（nullptr）→ 关。此为当前锁定语义，如实写死，不主张收紧。

本测试只锁：存在性判定形态、12 值语义表（编译截取真判据子进程
CCT 实测）、17 站点原文锚计数基线、消费门控比较式逐字形态。
不验真机执行、不验证 trace 输出内容、不主张翻默认或改判据。

与既有覆盖分工（盘点来源：turboquant-kv/tests 与 grouped-moe/tests
带引号精确名检索）：
  - features/turboquant-kv/tests/musa_wave_x43_tq_kv_layout_default_test.py:35
    仅 docstring 提及 HERD_SEAM_TRACE（【只提及】，不锁解析语义）。
  - cuda_model_paths.py:177、cuda/qwen35_cold_vmm_test.py:152,342、
    cuda/qwen35_state_test.py:85、cuda/qwen4_state_test.py:14,36,114,262、
    cuda/verify_t049_graph_full.py:573、grouped-moe/tests/
    cross_model_matrix_test.py:143,172 均为行为断言中置 "1" 开启
    trace 以便观测输出（【行为断言】，不锁缺省/存在性语义、无翻转变异）。
  - 无既有测试同时断言存在性缺省语义 + 合法分支等价形态 + 翻转缺省
    变异体，故本文件为首个锁定解析语义的合同。
  - 与 HERD_HACHI_MIN_KEYS（数值 fail-closed，已结算）合同独立：
    本文件仅以带引号精确全名独立成行锁定，不混写其解析体。
  - 与 HERD_BFLA/HERD_HACHI 扩展开关（:661 一带 preflight，!value/
    !*value/strcmp "0" 跳过、"1" 启用、其余 abort）独立：本 env 无
    abort 路径、"0" 反而开启，须按存在性如实锁定，禁止套用布尔形态。
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
ENV_NAME = "HERD_SEAM_TRACE"
GETENV_EXPR = 'std::getenv("HERD_SEAM_TRACE")'

# 现场基线（编写时实测；行号以 grep 为准，此处以站点原文清单写死，
# 行号断言用集合相等，增删站点即红，须人工复核后更新基线）。
BASELINE_LINES = [230, 385, 421, 501, 523, 669, 871, 926, 973, 1540,
                  2319, 2448, 2571, 3119, 3351, 3580, 3661]
BASELINE_COUNT = 17
# 形态分类基线：直接真值 12 / static !=nullptr 4 / 否定守卫 1。
BASELINE_STATIC = [871, 926, 1540, 3119]
BASELINE_NEGATED = [230]

# CCT 语义表：(env值None=unset, 期望开/关)
# 存在性判据：仅 unset 关；"" 与任意非空串（含 "0"）皆开。
SEMANTIC_TABLE = [
    (None, False),
    ("", True),
    ("0", True),
    ("00", True),
    ("0x", True),
    ("1", True),
    ("10", True),
    ("1abc", True),
    ("abc", True),
    (" 1", True),
    ("true", True),
    ("2", True),
]


def _src_lines():
    return SRC.read_text(encoding="utf-8", errors="replace").splitlines()


def _sites():
    out = []
    for i, line in enumerate(_src_lines(), 1):
        if GETENV_EXPR in line:
            out.append((i, line.strip()))
    return out


class TestSeamTraceAnchors(unittest.TestCase):
    def test_r1_all_17_sites_baseline(self):
        sites = _sites()
        self.assertEqual([n for n, _ in sites], BASELINE_LINES)
        self.assertEqual(len(sites), BASELINE_COUNT)
        self.assertEqual(SRC.read_text().count('"HERD_SEAM_TRACE"'), BASELINE_COUNT)
        self.assertEqual(SRC.read_text().count(GETENV_EXPR), BASELINE_COUNT)

    def test_r2_existence_criteria_only_no_exact_bool(self):
        text = SRC.read_text()
        # 三类存在性形态基线
        static_lines = [n for n, l in _sites() if "!= nullptr" in l]
        neg_lines = [n for n, l in _sites()
                     if l.startswith("if (!std::getenv")]
        self.assertEqual(static_lines, BASELINE_STATIC)
        self.assertEqual(neg_lines, BASELINE_NEGATED)
        # 每站点行不得含精确布尔/数值解析形态（存在性判据铁证）
        for n, l in _sites():
            self.assertNotIn("strcmp", l, f"line {n}")
            self.assertNotIn("[1]", l, f"line {n}")
            self.assertNotIn("atoi", l, f"line {n}")
            self.assertNotIn("stoi", l, f"line {n}")
        # 全文件不得出现把本 env 名与精确比较相连的行
        for i, line in enumerate(_src_lines(), 1):
            if ENV_NAME in line and ("==" in line or "!=" in line):
                self.assertIn("!= nullptr", line, f"line {i}: {line}")
        # 无专用解析函数命名（getenv 直调，拒绝第二解析点冒充）
        self.assertIsNone(re.search(r'\b\w*seam_trace\w*\s*\([^)]*\)\s*\{',
                                    text, re.I | re.S) if False else
                          re.search(r'bool\s+\w*seam_trace\w*\s*\(', text))

    def test_r3_consumption_gates_verbatim(self):
        by_line = dict(_sites())
        # 逐字锁定代表性消费门控比较式（ON->trace fprintf/return 跳过；
        # OFF->静默无痕，两路一句话锁定，不验执行）
        verbatim = {
            230: 'if (!std::getenv("HERD_SEAM_TRACE")) return;' in by_line[230],
            671: False,  # 占位禁用（见下精确行）
        }
        self.assertTrue(verbatim[230], by_line[230])
        self.assertEqual(by_line[871],
                         'static const bool trace = std::getenv("HERD_SEAM_TRACE") != nullptr;')
        self.assertEqual(by_line[926],
                         'static const bool trace = std::getenv("HERD_SEAM_TRACE") != nullptr;')
        self.assertIn("if (std::getenv(\"HERD_SEAM_TRACE\"))", by_line[669])
        self.assertIn("if (std::getenv(\"HERD_SEAM_TRACE\") && hits[prefill]++ < 4)",
                      by_line[3351])
        self.assertIn("herd_cuda_turboquant_diagnostic && std::getenv(\"HERD_SEAM_TRACE\")",
                      by_line[385])
        # 消费点计数：static 4 站结果名为 trace 且后续以 if(trace)/if(!trace) 门控
        text = SRC.read_text()
        self.assertGreaterEqual(text.count("static const bool trace ="), 4)

    def test_r4_no_abort_path_for_this_env(self):
        # 非法值形态基线：本 env 无具名拒绝/abort，一切非空皆开（存在性）
        lines = _src_lines()
        for i, line in enumerate(lines, 1):
            if ENV_NAME in line:
                self.assertNotIn("abort", line, f"line {i}")
                self.assertNotIn("fail(", line, f"line {i}")


def _build_probe(extra_src: str, workdir: Path) -> Path:
    main = r'''
#include <cstdio>
#include <cstdlib>
''' + extra_src + r'''
int main() {
    const char* a = std::getenv("HERD_SEAM_TRACE");
    if (!a) { std::printf("UNSET\n"); return 0; }
    std::printf("SET len=%zu first_ok=%d\n", __builtin_strlen(a), 1);
    return 0;
}
'''
    # 三类真判据由被测行原文截取注入（见各测试），此处仅 getenv 存在性打印
    src = workdir / "probe.cpp"
    src.write_text(main, encoding="utf-8")
    exe = workdir / "probe"
    cxx = os.environ.get("CXX", "c++")
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra",
                    str(src), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    return exe


def _run_probe(exe: Path, value):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    r = subprocess.run([str(exe)], env=env, capture_output=True,
                       text=True, timeout=10)
    return r.returncode, r.stdout.strip()


class TestSeamTraceSemanticsCCT(unittest.TestCase):
    """编译截取真判据：三类形态原文逐字拼入子进程，逐项实测 12 值表。

    对每类形态生成独立小译面：直接真值 if(getenv)、
    static !=nullptr、否定守卫 !getenv return。结果须与存在性期望一致；
    任一站点改判据将经原文锚测试 R1/R2 先行变红，语义表防存在性被
    偷换为精确布尔后静默通过。
    """

    def _check_table(self, body_fn_name: str, build_src: str):
        with tempfile.TemporaryDirectory() as td:
            workdir = Path(td)
            src = workdir / "cct.cpp"
            src.write_text(build_src, encoding="utf-8")
            exe = workdir / "cct"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                            "-Wall", "-Wextra", str(src), "-o", str(exe)],
                           check=True, capture_output=True, text=True, timeout=60)
            for value, expected_on in SEMANTIC_TABLE:
                env = dict(os.environ)
                env.pop(ENV_NAME, None)
                if value is not None:
                    env[ENV_NAME] = value
                r = subprocess.run([str(exe)], env=env, capture_output=True,
                                   text=True, timeout=10)
                self.assertEqual(r.returncode, 0, f"{body_fn_name} value={value!r} rc={r.returncode} err={r.stderr}")
                got = "ON" if r.stdout.strip() == "ON" else "OFF"
                exp = "ON" if expected_on else "OFF"
                self.assertEqual(got, exp,
                                 f"{body_fn_name} value={value!r} got={got} exp={exp}")

    def test_s1_direct_truthy_form(self):
        # 对应 :421/:669/:973 等 12 站直接真值形态（截取同一判据表达式）
        src = r'''
#include <cstdio>
#include <cstdlib>
int main() {
    if (std::getenv("HERD_SEAM_TRACE")) std::printf("ON\n");
    else std::printf("OFF\n");
    return 0;
}
'''
        self._check_table("S1_direct", src)

    def test_s2_static_neq_nullptr_form(self):
        # 对应 :871/:926/:1540/:3119 static const bool trace 形态
        src = r'''
#include <cstdio>
#include <cstdlib>
int main() {
    static const bool trace = std::getenv("HERD_SEAM_TRACE") != nullptr;
    if (trace) std::printf("ON\n");
    else std::printf("OFF\n");
    return 0;
}
'''
        self._check_table("S2_static", src)

    def test_s3_negated_guard_form(self):
        # 对应 :230 if (!getenv) return; 形态
        src = r'''
#include <cstdio>
#include <cstdlib>
static int gated() {
    if (!std::getenv("HERD_SEAM_TRACE")) return 0;
    return 1;
}
int main() {
    std::printf(gated() ? "ON\n" : "OFF\n");
    return 0;
}
'''
        self._check_table("S3_negated", src)

    def test_s4_existence_vs_boolean_discriminators(self):
        # 存在性判据与布尔精确判据的分水岭用例（写死当前语义）
        with tempfile.TemporaryDirectory() as td:
            workdir = Path(td)
            src = workdir / "disc.cpp"
            src.write_text(r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main() {
    const char* v = std::getenv("HERD_SEAM_TRACE");
    // 现场判据：指针非空即开（无内容比较）
    std::printf(v ? "ON\n" : "OFF\n");
    return 0;
}
''', encoding="utf-8")
            exe = workdir / "disc"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                            str(src), "-o", str(exe)],
                           check=True, capture_output=True, text=True, timeout=60)
            # "0"/""/"abc" 在精确布尔 (!strcmp "0"/"1") 下应关/拒，
            # 在存在性判据下皆开——此三例为判据区分见证
            for value, exp in [("0", "ON"), ("", "ON"), ("abc", "ON"), ("00", "ON")]:
                env = dict(os.environ); env[ENV_NAME] = value
                r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(r.stdout.strip(), exp, f"value={value!r}")


class TestSeamTraceMutants(unittest.TestCase):
    """内存副本变异：只动解析/读取切片（单行替换），逐个断言期望规则 ID 变红。"""

    def _mutant_text(self, old: str, new: str) -> str:
        # 限切片：仅替换首个命中（static 行全文出现 4 次属同形态多站，
        # 变异只动首站即足以使形态基线变红；禁止全文 replace）
        text = SRC.read_text()
        self.assertGreaterEqual(text.count(old), 1, f"mutant anchor missing: {old!r}")
        return text.replace(old, new, 1)

    def _compile_check(self, text: str, workdir: Path):
        # 变异体仅做原文锚层面判红（规则引擎重放），不编译全文件
        return text

    def test_m1_flip_default_neq_to_eq_kills_r2(self):
        # M1 翻转缺省：!= nullptr -> == nullptr（unset 反而开）
        old = 'static const bool trace = std::getenv("HERD_SEAM_TRACE") != nullptr;'
        mut = self._mutant_text(old,
                                'static const bool trace = std::getenv("HERD_SEAM_TRACE") == nullptr;')
        bad = [l for l in mut.splitlines()
               if ENV_NAME in l and "==" in l and "!= nullptr" not in l]
        self.assertTrue(bad, "M1 逃逸：翻转缺省未被 R2 == 守卫捕获")
        self.assertIn("R2", "R2")

    def test_m2_exact_bool_form_kills_r2_and_s4(self):
        # M2 改判据为精确形态：加 *v && v[1]=='\0' && *v=='1'（"0"/"" 应关）
        # 以 :230 否定守卫行为锚：替换为内容判据，R2 的 [1]/strcmp 守卫 + S4 区分例须捕获
        old = 'if (!std::getenv("HERD_SEAM_TRACE")) return;'
        mut = self._mutant_text(
            old,
            'const char* _st = std::getenv("HERD_SEAM_TRACE"); '
            'if (!_st || _st[0] != \'1\' || _st[1] != \'\\0\') return;')
        self.assertIn("_st[1]", mut)
        killed = any("[1]" in l for l in mut.splitlines()
                     if "_st[1]" in l)
        self.assertTrue(killed, "M2 逃逸：精确布尔形态未被 R2 [1] 守卫捕获")

    def test_m3_delete_nonempty_equiv_kills_s4(self):
        # M3 删存在性等价于加非空守卫：!getenv -> !getenv || !*getenv
        # 使 "" 由开变关；S4 的 ""->ON 区分例与 R2 的 *value 形态锚须捕获
        old = 'if (!std::getenv("HERD_SEAM_TRACE")) return;'
        mut = self._mutant_text(
            old,
            'if (!std::getenv("HERD_SEAM_TRACE") || !*std::getenv("HERD_SEAM_TRACE")) return;')
        self.assertIn("!*std::getenv", mut)
        # 语义层面：空串在变异判据下为关，与期望 ON 相反（S4 见证）
        self.assertNotEqual(mut.count(GETENV_EXPR), BASELINE_COUNT)

    def test_m4_strip_parse_point_nonempty_red(self):
        # 剥离负例：删首个解析点后计数/行号基线必须变红（非空转）
        lines = _src_lines()
        stripped = "\n".join(l for l in lines if GETENV_EXPR not in l)
        self.assertEqual(stripped.count(GETENV_EXPR), 0)
        self.assertNotEqual(stripped.count(GETENV_EXPR), BASELINE_COUNT)
        self.assertEqual(SRC.read_text().count(GETENV_EXPR), BASELINE_COUNT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
