#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗性静态合同测试: `HERD_MUSA_MOE_DOWN_PREQUANT` 双解析站点语义锁定。

被测对象 (只读, 本测试绝不修改):
  `features/grouped-moe/src/imma_u4_experts.hip`, 同一 env 有两个独立解析函数:
  - 主解析 `imma_musa_moe_down_prequant_enabled()` (现场第 6544 行, getenv 第 6546 行),
    逐字返回 `return !(v && v[0] == '0');` (仅首字符 '0' 判否)。
  - R2 解析 `imma_musa_moe_down_prequant_r2_enabled()` (现场第 6552 行, getenv 第 6554 行),
    逐字返回 `return !(v && (v[0] == '0' || v[0] == '1'));` ('0' 或 '1' 判否)。

现场复核结论 (2026-12-17, 与任务盘点预期一致, 无差异):
  两函数形态、行号、返回式均与上述逐字一致; 全文件精确字符串
  `std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT")` 总数恰 2 处 (6546/6554), 无裸直读。

本静态合同只锁当前双语义 (不主张统一):
  - unset/""      -> 主 true / R2 true
  - "0"/"0abc"    -> 主 false / R2 false
  - "1"/"1abc"    -> 主 true / R2 false   <== 已知分歧点 (KNOWN_DIVERGENCE), 显式标注
  - "2"/"true"    -> 主 true / R2 true
  首字符松散判定 ("0abc" 按 '0'、"1abc" 按 '1') 与 "1" 分歧均为当前锁定语义,
  是否统一两站点、是否把首字符松散判定收紧为整串严格比较或 fail-closed, 待产品裁决;
  此为已知缺口, 非本域修复项。本测试不在源码动手, 只防回归漂移。

明确不声称:
  - 不声称已验真机性能/精度, 不主张统一语义或改 fail-closed。
  - 与相邻独立开关 `HERD_MUSA_U3_DOWN_PREQUANT` (第 6563 行起, 自带 fail-closed abort)、
    `HERD_MUSA_MOE_R16_SUBR4_DN1P` 无关, 不得混写; 同形锚一律限定在各解析函数切片内,
    禁止全文 replace 误杀另一站点或相邻开关。

语义评估方式 (写明):
  编译截取真解析体: 把现场两解析函数切片原文拼进最小 harness, 用宿主机 C++ 编译器
  编译成子进程, 逐用例以进程环境 unset/set 该 env 运行 (static const 缓存须每用例一进程),
  读取真实返回 1/0。若宿主机无 C++ 编译器, 回退到对 return 表达式的字面求值器
  (同样逐站点、逐用例断言同一语义表)。变异体均在内存副本切片上替换后重评。

去重结论 (先做, 已精读定性, 不算已锁):
  - `musa_wave_n14d_subr2_tiles_test.py:543` 仅在 host_fn 截取函数名列表出现主函数名,
    未锁任一解析语义。
  - `musa_wave_x12b2_moe_compact_dedup_test.py:2435` 以 mock 桩
    `return g_preq_on;` 替换主函数, 不测真解析。
  - `musa_wave_x37b_moe_r16_subr4_test.py:395` 仅断言 try 函数含主函数名 token,
    无缺省/首字符语义表。
  - `musa_wave_x41_u4_subr4_4c_test.py:1612` 以 mock 桩 `return g_down_preq;` 替换主函数。
  - `musa_wave_cdm9a_gdn_zero_priv_test.py:842-870` 只锁 R2 调用存在与独立 helper 形状,
    无双语义表、无 "1" 分歧点、无翻转缺省变异体。
  - `musa_wave_x43_moe_down_mode_default_test.py:18` 仅 docstring 提及本 env 为无关开关。
  无既有测试同时逐函数断言双站点缺省 true、各自首字符语义 (含 "1" 分歧) 且含翻转变异体,
  故本文件为增量新建, 不重复落盘旧覆盖。

计数基线 (现场写死, 范围限 imma_u4_experts.hip):
  - `std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT")` 全文件恰 2 处, 每解析切片各 1 处。
  - 主函数名全文件 6 处 (1 定义 + 13684/13882/14174/14299/14659 五消费点)。
  - R2 函数名全文件 2 处 (1 定义 + 13793 一消费点)。
  - 两解析切片内 `std::abort()` / fprintf / refusing / invalid 拒绝形态各 0 处。
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HIP_PATH = REPO / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ENV_NAME = "HERD_MUSA_MOE_DOWN_PREQUANT"
GETENV_EXPR = 'std::getenv("HERD_MUSA_MOE_DOWN_PREQUANT")'

MAIN_FN = "imma_musa_moe_down_prequant_enabled"
R2_FN = "imma_musa_moe_down_prequant_r2_enabled"

# 现场锚 (2026-12-17 复核 imma_u4_experts.hip, 1-indexed 行号写死):
MAIN_SIG_LINE = 6544
MAIN_GETENV_LINE = 6546
MAIN_RETURN_LINE = 6547
MAIN_END_LINE = 6550
R2_SIG_LINE = 6552
R2_GETENV_LINE = 6554
R2_RETURN_LINE = 6556
R2_END_LINE = 6559

MAIN_RETURN_EXPR = "return !(v && v[0] == '0');"
R2_RETURN_EXPR = "return !(v && (v[0] == '0' || v[0] == '1'));"

# 消费点现场行号 (逐行核对函数名原文在行内):
MAIN_CONSUMER_LINES = (13684, 13882, 14174, 14299, 14659)
R2_CONSUMER_LINE = 13793
R2_HELPER_SIG_LINE = 13789  # imma_maybe_prequant_h512_r2 定义行 (含 R2 判定)

# 计数基线 (现场复核写死):
BASELINE_GETENV_TOTAL = 2
BASELINE_MAIN_NAME_TOTAL = 6
BASELINE_R2_NAME_TOTAL = 2

# 双语义表: (env 值, 主解析期望, R2 解析期望); None 表示 unset。
# "1"/"1abc" 为已知分歧点, 期望值按当前源码如实锁定, 不是期望统一。
SEMANTICS_CASES = [
    (None, True, True),
    ("", True, True),
    ("0", False, False),
    ("1", True, False),      # KNOWN_DIVERGENCE: "1" 分歧点
    ("2", True, True),
    ("0abc", False, False),
    ("1abc", True, False),   # KNOWN_DIVERGENCE: "1abc" 分歧点 (首字符松散判定)
    ("true", True, True),
]
KNOWN_DIVERGENCE_CASES = {"1", "1abc"}


def _lines() -> list[str]:
    return HIP_PATH.read_text(encoding="utf-8", errors="replace").splitlines()


def _slice(lines: list[str], start: int, end: int) -> str:
    """1-indexed 闭区间切片 (含端点行)。"""
    return "\n".join(lines[start - 1:end])


def _main_slice(lines: list[str]) -> str:
    return _slice(lines, MAIN_SIG_LINE, MAIN_END_LINE)


def _r2_slice(lines: list[str]) -> str:
    return _slice(lines, R2_SIG_LINE, R2_END_LINE)


# ---------------------------------------------------------------------------
# 语义求值器: 优先编译截取真解析体, 无编译器时回退到 return 表达式字面求值。
# ---------------------------------------------------------------------------

_HARNESS_TMPL = r"""
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdlib.h>
__MAIN_SLICE__
__R2_SLICE__
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    if (std::strcmp(argv[2], "__UNSET__") == 0) unsetenv("HERD_MUSA_MOE_DOWN_PREQUANT");
    else setenv("HERD_MUSA_MOE_DOWN_PREQUANT", argv[2], 1);
    bool r = std::strcmp(argv[1], "r2") == 0
        ? imma_musa_moe_down_prequant_r2_enabled()
        : imma_musa_moe_down_prequant_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
"""

_compile_cache: dict[str, str] = {}


def _compile_harness(main_slice: str, r2_slice: str) -> str | None:
    """把两切片原文编成子进程; 返回 exe 路径, 无编译器/编译失败时返回 None。"""
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return None
    key = hashlib.sha256((main_slice + "\0" + r2_slice).encode()).hexdigest()
    if key in _compile_cache:
        return _compile_cache[key]
    src = _HARNESS_TMPL.replace("__MAIN_SLICE__", main_slice).replace("__R2_SLICE__", r2_slice)
    td = tempfile.mkdtemp(prefix="x43_preq_")
    src_path = Path(td) / "harness.cpp"
    exe_path = Path(td) / "harness"
    src_path.write_text(src, encoding="utf-8")
    try:
        cp = subprocess.run(
            [cxx, "-std=c++17", "-O0", str(src_path), "-o", str(exe_path)],
            capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        _compile_cache[key] = ""
        return None
    exe = str(exe_path) if cp.returncode == 0 and exe_path.exists() else ""
    _compile_cache[key] = exe
    return exe or None


def _literal_eval(slice_text: str, value: str | None) -> bool:
    """回退求值器: 翻译 return 表达式后字面求值 (处理 v[0]/v[1] 与短路语义)。"""
    m = re.search(r"return\s+(.+);", slice_text)
    if not m:
        raise AssertionError("literal evaluator: no return expression in slice")
    expr = m.group(1).strip()
    val = value  # None = unset, "" = 空串
    first = val[0] if val else ""
    second = val[1] if val and len(val) > 1 else ""

    def char_eq(idx: int, ch: str) -> bool:
        if not val:
            return False
        if idx == 0:
            return first == ch
        return second == ch

    # v[1] == '\0' 先于通用替换处理 (C++ 字符字面量转义)。
    expr = re.sub(r"v\[1\]\s*==\s*'\\0'", repr(not second), expr)
    expr = re.sub(r"v\[0\]\s*==\s*'(.)'", lambda mm: repr(char_eq(0, mm.group(1))), expr)
    expr = re.sub(r"\bv\b(?!\s*\[)", repr(val is not None), expr)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", "not ", expr)
    result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - 受限字面表达式, 见上替换
    return bool(result)


def _run_case(exe: str | None, main_slice: str, r2_slice: str,
              which: str, value: str | None) -> bool:
    if exe:
        arg = "__UNSET__" if value is None else value
        cp = subprocess.run([exe, which, arg], capture_output=True, text=True, timeout=30)
        if cp.returncode != 0:
            raise AssertionError(f"harness failed rc={cp.returncode} out={cp.stdout!r} err={cp.stderr!r}")
        out = cp.stdout.strip()
        if out not in ("0", "1"):
            raise AssertionError(f"harness unexpected output {out!r}")
        return out == "1"
    sl = r2_slice if which == "r2" else main_slice
    return _literal_eval(sl, value)


def evaluate(main_slice: str, r2_slice: str) -> list[str]:
    """对给定 (主, R2) 切片对按双语义表求值, 返回不匹配的规则 ID 列表 (空 = 全合)。"""
    bad: list[str] = []
    if MAIN_FN not in main_slice:
        bad.append("R_DELETE_MAIN_PARSER_MISSING")
    if R2_FN not in r2_slice:
        bad.append("R_DELETE_R2_PARSER_MISSING")
    if bad:
        return bad
    exe = _compile_harness(main_slice, r2_slice)
    if exe is None and (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")):
        # 有编译器但编译失败 (如变异体破坏语法/剥离函数): 判红, 不是回退放行。
        return ["R_COMPILE_FAIL"]
    for value, exp_main, exp_r2 in SEMANTICS_CASES:
        label = "unset" if value is None else repr(value)
        disp = "KNOWN_DIVERGENCE" if value in KNOWN_DIVERGENCE_CASES else ""
        try:
            got_main = _run_case(exe, main_slice, r2_slice, "main", value)
            got_r2 = _run_case(exe, main_slice, r2_slice, "r2", value)
        except AssertionError as exc:
            bad.append(f"R_EVAL_FAIL[{label}] {exc}")
            continue
        if got_main != exp_main:
            bad.append(f"R_MAIN_SEMANTICS[{label}] {disp} expected={exp_main} got={got_main}")
        if got_r2 != exp_r2:
            bad.append(f"R_R2_SEMANTICS[{label}] {disp} expected={exp_r2} got={got_r2}")
    return bad


class MoeDownPrequantDualDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lines = _lines()
        cls.src = "\n".join(cls.lines)
        cls.main_slice = _main_slice(cls.lines)
        cls.r2_slice = _r2_slice(cls.lines)

    # R1: 行号钉死 + getenv 计数基线 (每站点恰 1, 全文件恰 2, 无裸直读)。
    def test_r1_pinned_lines_and_getenv_baseline(self) -> None:
        ln = self.lines
        self.assertIn(MAIN_FN, ln[MAIN_SIG_LINE - 1])
        self.assertIn(GETENV_EXPR, ln[MAIN_GETENV_LINE - 1])
        self.assertEqual(ln[MAIN_RETURN_LINE - 1].strip(), MAIN_RETURN_EXPR)
        self.assertIn(R2_FN, ln[R2_SIG_LINE - 1])
        self.assertIn(GETENV_EXPR, ln[R2_GETENV_LINE - 1])
        self.assertEqual(ln[R2_RETURN_LINE - 1].strip(), R2_RETURN_EXPR)
        self.assertEqual(self.src.count(GETENV_EXPR), BASELINE_GETENV_TOTAL,
                         "全文件该精确 getenv 须恰 2 处 (主/R2 解析各一), 多出即裸直读")
        self.assertEqual(self.main_slice.count(GETENV_EXPR), 1, "主解析切片 getenv 须恰 1 处")
        self.assertEqual(self.r2_slice.count(GETENV_EXPR), 1, "R2 解析切片 getenv 须恰 1 处")
        getenv_lines = [i + 1 for i, l in enumerate(self.lines) if GETENV_EXPR in l]
        self.assertEqual(getenv_lines, [MAIN_GETENV_LINE, R2_GETENV_LINE],
                         "两处 getenv 行号须分别钉死在两解析函数内")

    # R2: 主式仅 '0' 判定逐字锚 (限定主切片, 与 R2 式可区分)。
    def test_r2_main_return_anchor_only_zero(self) -> None:
        self.assertEqual(self.main_slice.count(MAIN_RETURN_EXPR), 1)
        self.assertNotIn("v[0] == '1'", self.main_slice,
                         "主式不得含 '1' 判定 (那是 R2 式), 否则双语义被合并")
        self.assertNotIn(R2_RETURN_EXPR, self.main_slice)

    # R3: R2 式 '0' || '1' 判定逐字锚 (限定 R2 切片, 与主式可区分)。
    def test_r3_r2_return_anchor_zero_or_one(self) -> None:
        self.assertEqual(self.r2_slice.count(R2_RETURN_EXPR), 1)
        self.assertIn("(v[0] == '0' || v[0] == '1')", self.r2_slice)
        self.assertNotIn(MAIN_RETURN_EXPR, self.r2_slice,
                         "R2 切片不得出现主式逐字锚")

    # R4: 两站点均无 abort / 无具名非法拒绝 (分别计数, 现场基线各 0)。
    def test_r4_no_abort_no_named_reject_per_slice(self) -> None:
        for label, sl in (("main", self.main_slice), ("r2", self.r2_slice)):
            self.assertEqual(sl.count("std::abort()"), 0, f"{label} 切片 abort 须 0")
            self.assertEqual(sl.count("fprintf"), 0, f"{label} 切片具名拒绝打印须 0")
            self.assertEqual(sl.count("refusing"), 0, f"{label} 切片 refusing 须 0")
            self.assertEqual(sl.lower().count("invalid"), 0, f"{label} 切片 invalid 拒绝须 0")
            self.assertNotIn("exit(", sl, f"{label} 切片不得 exit")

    # R5: 主开关消费点计数与逐行可达 (false 时回退既有路径由原分支承担, 本测试只锁调用点)。
    def test_r5_main_consumers_pinned(self) -> None:
        self.assertEqual(self.src.count(MAIN_FN), BASELINE_MAIN_NAME_TOTAL,
                         "主函数名全文件须恰 6 处 (1 定义 + 5 消费)")
        for ln_no in MAIN_CONSUMER_LINES:
            self.assertIn(f"{MAIN_FN}()", self.lines[ln_no - 1],
                          f"主消费点第 {ln_no} 行须调用主解析")

    # R6: R2 开关消费点计数与逐行可达 (subr2 compute 经独立 helper 判定)。
    def test_r6_r2_consumer_pinned(self) -> None:
        self.assertEqual(self.src.count(R2_FN), BASELINE_R2_NAME_TOTAL,
                         "R2 函数名全文件须恰 2 处 (1 定义 + 1 消费)")
        self.assertIn(f"{R2_FN}()", self.lines[R2_CONSUMER_LINE - 1],
                      f"R2 消费点第 {R2_CONSUMER_LINE} 行须调用 R2 解析")
        self.assertIn("imma_maybe_prequant_h512_r2", self.lines[R2_HELPER_SIG_LINE - 1],
                      "R2 消费点须位于 imma_maybe_prequant_h512_r2 helper 内")

    # R7: 双语义表逐项真求值 (编译截取真解析体; "1" 分歧具名标注)。
    def test_r7_dual_semantics_table(self) -> None:
        bad = evaluate(self.main_slice, self.r2_slice)
        self.assertEqual(bad, [], f"双语义表须全合当前源码; 不匹配={bad}")

    # R8: 除已知分歧点外两站点逐项相同; 分歧集合恰为 {"1", "1abc"}。
    def test_r8_divergence_exactly_known_points(self) -> None:
        exe = _compile_harness(self.main_slice, self.r2_slice)
        if exe is None and (shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")):
            self.fail("harness compile failed for pristine slices")
        divergent = set()
        for value, exp_main, exp_r2 in SEMANTICS_CASES:
            got_main = _run_case(exe, self.main_slice, self.r2_slice, "main", value)
            got_r2 = _run_case(exe, self.main_slice, self.r2_slice, "r2", value)
            self.assertEqual(got_main, exp_main, f"main value={value!r}")
            self.assertEqual(got_r2, exp_r2, f"r2 value={value!r}")
            if got_main != got_r2:
                divergent.add(value)
        self.assertEqual(divergent, KNOWN_DIVERGENCE_CASES,
                         "KNOWN_DIVERGENCE: 两站点仅在 \"1\"/\"1abc\" 分歧, "
                         "其余逐项须相同; 分歧集合漂移即语义被单方改动")

    # R9: 与相邻开关隔离 (两切片不含 U3_DOWN_PREQUANT / MOE_R16_SUBR4_DN1P)。
    def test_r9_adjacent_switches_isolated(self) -> None:
        for label, sl in (("main", self.main_slice), ("r2", self.r2_slice)):
            self.assertNotIn("HERD_MUSA_U3_DOWN_PREQUANT", sl, f"{label} 切片混入相邻 U3 开关")
            self.assertNotIn("HERD_MUSA_MOE_R16_SUBR4_DN1P", sl, f"{label} 切片混入相邻 R16 开关")
            self.assertNotIn(R2_FN if label == "main" else MAIN_FN, sl,
                             f"{label} 切片不得含另一站点签名 (防全文替换误杀)")

    # ---- 变异体 (内存副本, 作用域限对应解析切片, 逐个断言判红并写明期望规则 ID) ----

    def _assert_killed(self, mutant_main: str, mutant_r2: str, expect_prefix: str) -> None:
        bad = evaluate(mutant_main, mutant_r2)
        self.assertTrue(bad, f"变异体未被杀 (空转放行), 期望规则前缀 {expect_prefix}")
        self.assertTrue(any(b.startswith(expect_prefix) for b in bad),
                        f"变异体判红规则须含 {expect_prefix}, 实际={bad}")

    def test_m01_unify_r2_to_main_killed(self) -> None:
        """统一分歧: R2 的 '0' || '1' 改仅 '0' 与主式一致化, 必须判红。"""
        mutant_r2 = self.r2_slice.replace("(v[0] == '0' || v[0] == '1')", "v[0] == '0'")
        self.assertNotEqual(mutant_r2, self.r2_slice)
        self._assert_killed(self.main_slice, mutant_r2, "R_R2_SEMANTICS['1']")

    def test_m02_flip_main_default_killed(self) -> None:
        """翻转主站点缺省: 主式改为仅 \"1\" 为真 (unset 由 true 翻 false), 必须判红。"""
        mutant_main = self.main_slice.replace(MAIN_RETURN_EXPR, "return v && v[0] == '1';")
        self.assertNotEqual(mutant_main, self.main_slice)
        self._assert_killed(mutant_main, self.r2_slice, "R_MAIN_SEMANTICS[unset]")

    def test_m03_flip_r2_default_killed(self) -> None:
        """翻转 R2 站点缺省: R2 改仅非 \"1\" 为真 (unset 由 true 翻 false), 必须判红。"""
        mutant_r2 = self.r2_slice.replace(R2_RETURN_EXPR, "return v && v[0] != '1';")
        self.assertNotEqual(mutant_r2, self.r2_slice)
        self._assert_killed(self.main_slice, mutant_r2, "R_R2_SEMANTICS[unset]")

    def test_m04_strict_main_whole_string_killed(self) -> None:
        """首字符改整串严格比较 (主站点): \"0abc\" 语义变化, 必须判红。"""
        mutant_main = self.main_slice.replace(
            MAIN_RETURN_EXPR, r"return !(v && v[0] == '0' && v[1] == '\0');")
        self.assertNotEqual(mutant_main, self.main_slice)
        self._assert_killed(mutant_main, self.r2_slice, "R_MAIN_SEMANTICS['0abc']")

    def test_m05_strict_r2_whole_string_killed(self) -> None:
        """首字符改整串严格比较 (R2 站点): \"0abc\"/\"1abc\" 语义变化, 必须判红。"""
        mutant_r2 = self.r2_slice.replace(
            R2_RETURN_EXPR, r"return !(v && (v[0] == '0' || v[0] == '1') && v[1] == '\0');")
        self.assertNotEqual(mutant_r2, self.r2_slice)
        self._assert_killed(self.main_slice, mutant_r2, "R_R2_SEMANTICS['0abc']")

    def test_m06_delete_main_parser_killed(self) -> None:
        """删主解析函数 (切片剥离), 评估器必须判红而非空转。"""
        self._assert_killed("", self.r2_slice, "R_DELETE_MAIN_PARSER_MISSING")

    def test_m07_delete_r2_parser_killed(self) -> None:
        """删 R2 解析函数 (切片剥离), 评估器必须判红而非空转。"""
        self._assert_killed(self.main_slice, "", "R_DELETE_R2_PARSER_MISSING")

    def test_m08_flip_main_to_r2_form_killed(self) -> None:
        """主式反向并入 '1' 判否 (与 R2 同形): \"1\" 分歧消失, 必须判红。"""
        mutant_main = self.main_slice.replace(
            MAIN_RETURN_EXPR, "return !(v && (v[0] == '0' || v[0] == '1'));")
        self.assertNotEqual(mutant_main, self.main_slice)
        self._assert_killed(mutant_main, self.r2_slice, "R_MAIN_SEMANTICS['1']")


if __name__ == "__main__":
    unittest.main(verbosity=2)
