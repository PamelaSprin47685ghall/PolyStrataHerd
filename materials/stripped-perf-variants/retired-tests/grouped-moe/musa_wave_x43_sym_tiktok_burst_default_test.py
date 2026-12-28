#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_SYM_TIKTOK_BURST 数值缺省语义静态合同（对抗性）。

被测对象（零修改被测源码，只读复核）:
    features/grouped-moe/src/musa_sym_pp.hip:1411-1416  解析函数 sym_tiktok_burst()
    features/grouped-moe/src/musa_sym_pp.hpp:74         仅声明（解析不在头文件）
    features/grouped-moe/src/seams.cpp                  三消费点（只读静态锚）:
        :16308 decl / :16315 burst<=0 拒 / :17739 max_beats=burst*n_groups-1
        :17959 decl / :17962 burst<=0 拒 / :18961 max_beats=burst*N-1
        :20603 decl / :20604 burst<=0 拒 / :20687 max_beats=burst*2-1

现场判定形态（2026-12-17 grep 逐字复核）为数值静默回落，非 fail-closed:
    int sym_tiktok_burst() noexcept {
        const char* v = std::getenv("HERD_MUSA_SYM_TIKTOK_BURST");
        if (!v || !*v) return 64;
        const int n = std::atoi(v);
        return (n < 0) ? 0 : n;
    }
即 unset/"" -> 64；其余经 std::atoi 前缀解析（"1abc"->1、" 1"->1、
"abc"/"true"->0），负数钳 0，无上界钳制，无 abort/具名拒绝。
本测试把该数值回落形态标为当前锁定语义：是否给非法值加具名拒绝、
是否给 burst 加上界、缺省 64 是否合理，均待产品裁决，本测试不主张
收紧或翻转缺省。

静态合同只锁三件事：
    1. 解析点原文形态与计数基线（见下方 BASELINE 注释）；
    2. 编译截取真函数体逐项求值的数值语义表；
    3. 三消费点对 burst 的门控形态（burst<=0 拒绝 TikTok 三路、
       max_beats 按 burst 缩放拍数）——只验源码形态，不验执行。

本测试不声称已验真机：不连远端、不跑 strata-poly、不测吞吐/精度。

与 HERD_MUSA_SYM_PP 主开关合同分工：
    主开关 sym_pp_enabled_by_env()（启停/ready）由既有 sym_pp 合同锁定；
    本文件只锁 burst 数值解析及三 TikTok 分发点对 burst 的引用，
    精确 env 名独立成行计数，不得与主开关混写。

变异纪律：变异只在截取的 sym_tiktok_burst() 函数切片内做单处替换
（限切片副本，禁全文 replace），避免误杀 seams.cpp 中同形的
std::atoi(v) 别处站点与兄弟开关。

去重结论（2026-12-17 检索 features/grouped-moe/tests/）：
    精确 env 名 HERD_MUSA_SYM_TIKTOK_BURST 无命中；
    sym_tiktok_burst 仅两处 harness stub（未锁真解析语义，不算已锁）:
        musa_wave_m3_o13b_packed_tiktok_test.py:2134  stub 定义
        musa_wave_x9b_drw2b_and_blk40_default_test.py:1519  stub 配置
    故新建本文件。
"""

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_SRC = ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
HPP_SRC = ROOT / "features/grouped-moe/src/musa_sym_pp.hpp"
SEAMS_SRC = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_SYM_TIKTOK_BURST"

# 现场计数基线（2026-12-17 复核，写死）：
#   std::getenv("HERD_MUSA_SYM_TIKTOK_BURST") : hip 1 / hpp 0 / seams 0
#   sym_tiktok_burst() 全文出现              : hip 3（定义1+日志调用2）
#                                              seams 3（const int burst = ...）
#                                              hpp 声明 1（int ... noexcept;）
#   const int burst = sym_tiktok_burst();    : seams 3
#   burst <= 0                               : seams 3
#   const int max_beats = std::max(1, burst *: seams 3
#   函数切片内 std::abort                    : 0（数值回落，无具名拒绝）
GETENV_NEEDLE = 'std::getenv("HERD_MUSA_SYM_TIKTOK_BURST")'
DECL_NEEDLE = "int sym_tiktok_burst() noexcept;"
DEFAULT_NEEDLE = "if (!v || !*v) return 64;"
ATOI_NEEDLE = "const int n = std::atoi(v);"
CLAMP_NEEDLE = "return (n < 0) ? 0 : n;"
BURST_DECL_NEEDLE = "const int burst = sym_tiktok_burst();"
BURST_GATE_NEEDLE = "burst <= 0"
MAXBEATS_PREFIX = "const int max_beats = std::max(1, burst *"
MUSA_LOG_NEEDLE = 'sym_tiktok_burst(), rt.ep2_ready.load() ? "ON" : "OFF"'
ROCM_LOG_NEEDLE = "sym_tiktok_burst());"

# 期望规则 ID（变异体判红用）
RULE_DEFAULT_FLIP = "R1_DEFAULT_FLIP_64_TO_0"
RULE_CLAMP_DELETE = "R2_CLAMP_DELETE_NEG_RETURNS_N"
RULE_PARSE_SHAPE = "R3_PARSE_SHAPE_ATOI_TO_FIRSTCHAR"
RULE_CLAMP_INVERT = "R4_CLAMP_INVERT_POS_RETURNS_64"
RULE_DELETE_FUNC = "R5_DELETE_FUNCTION_STRIP"

# 数值语义表：(env 值, None 表示 unset, 期望 burst 返回值)
# 判定形态 = 数值静默回落（当前锁定语义）：atoi 前缀解析，负数钳 0，
# 无上界。注意 "2147483648" 一项锁定本机 glibc atoi 口径
# （strtol 饱和至 LONG_MAX 后转 int 得 INT_MIN，再被负数钳制归 0）。
SEMANTIC_TABLE = [
    (None, 64),
    ("", 64),
    ("0", 0),
    ("00", 0),
    ("0x", 0),
    ("1", 1),
    ("10", 10),
    ("64", 64),
    ("2", 2),
    ("-1", 0),
    ("-64", 0),
    ("1abc", 1),
    ("64abc", 64),
    ("abc", 0),
    ("true", 0),
    (" 1", 1),
    ("  -3", 0),
    ("+7", 7),
    ("2147483648", 0),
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


def find_function_slice(text: str) -> str | None:
    """截取 sym_tiktok_burst() 定义切片（函数头到匹配右花括号）。"""
    m = re.search(r"int\s+sym_tiktok_burst\(\)\s*noexcept\s*\{", text)
    if not m:
        return None
    start = m.start()
    i = text.find("{", m.start())
    depth = 0
    in_str = in_chr = False
    while i < len(text):
        c = text[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 1
            elif c == "'":
                in_chr = False
        elif c == '"':
            in_str = True
        elif c == "'":
            in_chr = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
        i += 1
    return None


def compile_slice(slice_text: str | None, tmpdir: pathlib.Path) -> pathlib.Path | None:
    """把真函数体逐字编成独立求值器（切片缺失/编译失败返回 None）。"""
    if slice_text is None:
        return None
    i = slice_text.find("{")
    j = slice_text.rfind("}")
    if i < 0 or j <= i:
        return None
    body = slice_text[i:j + 1]
    code = (
        "#include <cstdlib>\n#include <cstdio>\n"
        "static " + 'int sym_tiktok_burst() noexcept ' + body + "\n"
        'int main(){ std::printf("%d\\n", sym_tiktok_burst()); return 0; }\n'
    )
    tag = hashlib.sha256(slice_text.encode()).hexdigest()[:12]
    src_p = tmpdir / f"burst_{tag}.cpp"
    exe_p = tmpdir / f"burst_{tag}"
    if exe_p.exists():
        return exe_p
    src_p.write_text(code)
    cxx = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(exe_p)],
        text=True, capture_output=True, timeout=30,
    )
    if cxx.returncode != 0:
        return None
    return exe_p


def run_burst(exe: pathlib.Path | None, env_val: str | None) -> int | None:
    """以给定 env 值运行求值器；unset 用 pop。编译/运行失败返回 None。"""
    if exe is None:
        return None
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if env_val is not None:
        env[ENV_NAME] = env_val
    p = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
    if p.returncode != 0:
        return None
    try:
        return int(p.stdout.strip())
    except ValueError:
        return None


def semantic_mismatch(slice_text: str | None, tmpdir: pathlib.Path) -> list[str]:
    """评估器：对切片逐项跑数值语义表，返回不一致项（空列表=通过）。"""
    exe = compile_slice(slice_text, tmpdir)
    bad: list[str] = []
    for val, exp in SEMANTIC_TABLE:
        got = run_burst(exe, val)
        if got != exp:
            bad.append(f"{val!r}: got {got!r}, exp {exp!r}")
    return bad


class TestSymTikTokBurstDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip_raw = HIP_SRC.read_text()
        cls.hpp_raw = HPP_SRC.read_text()
        cls.seams_raw = SEAMS_SRC.read_text()
        cls.hip = strip_comments(cls.hip_raw)
        cls.hpp = strip_comments(cls.hpp_raw)
        cls.seams = strip_comments(cls.seams_raw)
        cls.slice = find_function_slice(cls.hip)

    # ---- 核查项 1：解析点原文锚与计数基线 ---------------------------------
    def test_r01_slice_exists_and_verbatim_anchors(self):
        self.assertIsNotNone(self.slice, "sym_tiktok_burst() 定义切片须存在（musa_sym_pp.hip）")
        for needle in (GETENV_NEEDLE, DEFAULT_NEEDLE, ATOI_NEEDLE, CLAMP_NEEDLE):
            with self.subTest(needle=needle):
                self.assertEqual(self.slice.count(needle), 1,
                                 f"解析切片内逐字形态恰 1 处: {needle}")

    def test_r02_getenv_count_baseline_per_file(self):
        self.assertEqual(self.hip.count(GETENV_NEEDLE), 1, "hip getenv 恰 1 处")
        self.assertEqual(self.hpp.count(GETENV_NEEDLE), 0,
                         "头文件不得含 getenv（解析在 .hip 非头文件，本合同锚在 .hip）")
        self.assertEqual(self.seams.count(GETENV_NEEDLE), 0,
                         "seams.cpp 不得直读该 env（禁区文件只由三消费点引用）")

    def test_r03_decl_and_call_counts(self):
        self.assertEqual(self.hpp.count(DECL_NEEDLE), 1, "头文件声明恰 1 处（:74）")
        self.assertEqual(self.hip.count("sym_tiktok_burst()"), 3,
                         "hip 全文 3 处：定义 1 + 初始化日志调用 2")
        self.assertEqual(self.hip.count(MUSA_LOG_NEEDLE), 1, "MUSA ACTIVE 日志调用恰 1 处")
        self.assertEqual(self.hip.count(ROCM_LOG_NEEDLE), 1, "ROCm ACTIVE 日志调用恰 1 处")

    # ---- 核查项 2：数值语义表（真函数体编译求值）--------------------------
    def test_r04_numeric_semantics_table(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            exe = compile_slice(self.slice, td_p)
            self.assertIsNotNone(exe, "真函数体须能独立编译（缺失/语法漂移即红）")
            for val, exp in SEMANTIC_TABLE:
                with self.subTest(val=val):
                    self.assertEqual(run_burst(exe, val), exp,
                                     f"数值回落语义须逐项一致 (env={val!r}, exp={exp})")
        # 注：数值静默回落为当前锁定语义；"abc"/"true"->0、负数钳 0、
        # 无上界，均逐项写死，不主张改 fail-closed 或加钳制。

    # ---- 核查项 3：无 abort / 无具名拒绝基线 --------------------------------
    def test_r05_no_abort_no_named_rejection(self):
        self.assertIsNotNone(self.slice)
        self.assertEqual(self.slice.count("std::abort"), 0, "函数切片内 abort 基线 0")
        self.assertEqual(self.slice.count("abort"), 0, "函数切片内不得含 abort 字样")
        self.assertEqual(self.slice.count("FATAL"), 0, "函数切片内无具名拒绝文案")
        self.assertEqual(self.slice.count(ENV_NAME), 1,
                         "env 名在函数切片内仅 getenv 一处（无第二处拒绝文案引用）")

    # ---- 核查项 4：三消费点门控形态（seams.cpp 只读静态锚）------------------
    def test_r06_three_consume_sites_gate_and_scale(self):
        self.assertEqual(self.seams.count(BURST_DECL_NEEDLE), 3,
                         "consumers: packed / bgen_mtp / bgen 三处 const int burst 声明")
        self.assertEqual(self.seams.count(BURST_GATE_NEEDLE), 3,
                         "三处 burst<=0 门控（<=0 时拒绝 TikTok 分发走回退臂）")
        self.assertEqual(self.seams.count(MAXBEATS_PREFIX), 3,
                         "三处 max_beats 缩放（拍数上界随 burst 线性缩放）")
        for needle in ("burst * n_groups", "burst * N", "burst * 2"):
            with self.subTest(scale=needle):
                self.assertGreaterEqual(self.seams.count(needle), 1,
                                        f"缩放因子须在场: {needle}")
        # 每处声明后紧邻窗口内须有 burst<=0 门控（声明—门控配对锁定）
        starts = [m.start() for m in re.finditer(re.escape(BURST_DECL_NEEDLE), self.seams)]
        self.assertEqual(len(starts), 3)
        for s in starts:
            window = self.seams[s:s + 1200]
            with self.subTest(decl_at=s):
                self.assertIn(BURST_GATE_NEEDLE, window,
                              "burst 声明后 1200 字符内须有 burst<=0 门控")

    # ---- 核查项 5：变异体（切片作用域，逐个判红）---------------------------
    def _mutate_slice(self, old: str, new: str) -> str | None:
        """仅在截取的函数切片内做单处替换（同形锚限定切片，禁全文 replace）。"""
        if self.slice is None or self.slice.count(old) != 1:
            return None
        return self.slice.replace(old, new, 1)

    def test_r07_mutants_killed(self):
        cases = [
            # (规则 ID, old, new, 区分见证 env 值前缀)
            (RULE_DEFAULT_FLIP, DEFAULT_NEEDLE,
             "if (!v || !*v) return 0;", "None"),
            (RULE_CLAMP_DELETE, CLAMP_NEEDLE,
             "return n;", "'-1'"),
            (RULE_PARSE_SHAPE, ATOI_NEEDLE,
             "const int n = (v[0] == '1') ? 1 : 0;", "'64'"),
            (RULE_CLAMP_INVERT, CLAMP_NEEDLE,
             "return (n < 0) ? 0 : 64;", "'1'"),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            # 基线切片本身须全过（防变异体假阳：基线先绿）
            self.assertEqual(semantic_mismatch(self.slice, td_p), [],
                             "基线切片语义表须全过（变异判红的前置条件）")
            for rule, old, new, witness in cases:
                with self.subTest(rule=rule):
                    mutated = self._mutate_slice(old, new)
                    self.assertIsNotNone(mutated, f"{rule}: 切片内单处锚须存在")
                    bad = semantic_mismatch(mutated, td_p)
                    self.assertTrue(bad, f"{rule}: 变异体须判红（非空转）")
                    self.assertTrue(
                        any(b.startswith(witness) for b in bad),
                        f"{rule}: 区分见证 {witness} 须现身不一致列表，实得={bad!r}",
                    )

    def test_r08_delete_function_strip_negative(self):
        # 剥离负例：删解析函数后求值器为空，切片定位须判红非空转
        self.assertIsNotNone(self.slice)
        stripped = self.hip.replace(self.slice, "", 1)
        self.assertIsNone(find_function_slice(stripped),
                          "删解析函数后切片定位须为空（负例须判红）")
        with tempfile.TemporaryDirectory() as td:
            bad = semantic_mismatch(None, pathlib.Path(td))
            self.assertEqual(len(bad), len(SEMANTIC_TABLE),
                             "切片缺失时语义表全项计不一致（不得空转放行）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
