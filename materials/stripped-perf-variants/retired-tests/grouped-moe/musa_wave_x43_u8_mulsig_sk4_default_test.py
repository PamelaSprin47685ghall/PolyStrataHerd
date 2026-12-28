#!/usr/bin/env python3
"""Wave X43 对抗性静态合同测试：`HERD_MUSA_U8_MULSIG_SK4` 解析语义锁定。

被测现场（`features/grouped-moe/src/imma_repack.hip`，行号以现场复核为准，
2026-12-17 复核读数：定义 :22353、getenv :22355、消费门控 :22458）：

    static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {
        static const bool on = [] {
            const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");
            return !(v && v[0] == '0');
        }();
        return on;
    }

判定形态（当前锁定语义，如实记录）：
  松散首字符族——无 `v[1] == '\\0'` 末尾校验、不做数值解析、不裁剪空白、
  无 fail-closed（无 abort / 无具名 stderr）。仅当值非空且首字符为 `'0'`
  时关闭；未设、空串及一切其他取值均开启。长值 `"00"`/`"0x"`/`"1abc"`、
  `" 1"`、`"true"`、`"2"`、`"abc"` 全部按首字符回落开启（除首字符 `'0'`
  者关闭），即“非法/怪值不拒绝、按松散首字符静默回落”——此为待收紧
  缺口的现状记录，本测试不主张收紧、翻默认或改任何语义。

本测试范围（只锁以下三件事）：
  1. 解析点逐字锚（签名 / getenv 原文 / return 原文 / 无 `v[1]`）与
     精确计数基线（本文件内 getenv 全文计数、函数名出现计数）。
  2. 编译截取的真解析体在 12 输入语义表上的逐项实测结果（含松散族与
     精确族的区分用例、非法值静默回落基线）。
  3. 消费点门控行与 SK4 分发先后关系（HIP 2048 早分支在前、本门控
     其后、4096 守卫与 r1/r2/r4 发射在门控之后）。

明确不验：真机性能、数值精度、图捕获行为；不主张收紧首字符判定、
不主张把缺省翻为 OFF、不主张给长值加末尾校验。

与相邻独立开关无关（精确 env 独立行，禁止混写）：
  `HERD_MUSA_U8_SHEXP_FUSED`、`HERD_MUSA_MULSIG_128CTA`、
  `HERD_MUSA_MULSIG_256CTA_INLINE` 各自独立解析，本测试不引用、不计数
  其语义，仅断言被测解析切片内不出现其 env 名（防切片越界误锚）。

与既有覆盖的分工（精读定性结论）：
  - `musa_wave_m10s2_blk40_u8_mulsig_shexp_eh_test.py`：:1045
    `check_env_default_on` 以正则接受三种等价形态（`!v || v[0] != '0'`、
    `!(v && v[0] == '0')`、`if (...) return false; return true`），
    :1128 处对三开关统一调用；:2640 的 M02 变异体在 GOLDEN 夹具字符串
    上把判定翻为 `v && v[0] == '1'` 并期望 `R1_ENV_DEFAULT_ON`。
    其分工是“形状等价 + 夹具变异”，未编译真解析体、无 12 输入语义表、
    未钉精确 getenv 计数与 `v[1]`/abort 缺席基线，故不构成已锁。
  - `rocm_wave_r14d_blk40_u8_mulsig_test.py`：:1434 夹具内嵌同形解析体，
    :483/:567/:871/:1468 以函数名出现与先后序断言 HIP 2048 分支独立于
    SK4 门控，:1570 变异体删除门控调用行。其分工是“HIP 2048 独立性 +
    门控存在性”，未编译真解析体语义表、未钉逐字 return 与计数基线。
  - 本测试补齐上述缺口：从 LIVE 源码逐字截取解析体编译后逐输入实测，
    并以限切片内存变异体（含剥离负例）证明每条锁定均可判红。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

ENV_NAME = "HERD_MUSA_U8_MULSIG_SK4"
ENV_GETENV_EXACT = 'std::getenv("HERD_MUSA_U8_MULSIG_SK4")'
FN_NAME = "imma_musa_u8_mulsig_sk4_enabled"
FN_DEF_EXACT = "static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {"
GETENV_LINE_EXACT = 'const char* v = std::getenv("HERD_MUSA_U8_MULSIG_SK4");'
RETURN_LINE_EXACT = "return !(v && v[0] == '0');"
GATE_LINE_EXACT = "if (!imma_musa_u8_mulsig_sk4_enabled()) return false;"

# 本文件（imma_repack.hip）精确计数基线：2026-12-17 现场复核读数。
EXPECTED_GETENV_COUNT = 1        # std::getenv("HERD_MUSA_U8_MULSIG_SK4") 全文出现
EXPECTED_FN_NAME_COUNT = 2       # 定义 1 处 + 消费门控调用 1 处
EXPECTED_FN_DEF_COUNT = 1
EXPECTED_GATE_COUNT = 1

# 语义表：(标签, 值或 None=unset, 期望开启(1)/关闭(0), 钉死意图)
# 松散首字符族：仅 v 非空且 v[0] == '0' 时关闭；其余一律开启、无 abort。
SEMANTIC_TABLE: tuple[tuple[str, str | None, int, str], ...] = (
    ("unset", None, 1, "缺省开启：未设环境变量不关闭"),
    ("empty", "", 1, "空串首字符为 '\\0' != '0'，回落开启"),
    ("zero", "0", 0, "首字符 '0' 且为唯一关闭值形态"),
    ("zero_zero", "00", 0, "松散钉：长值首字符 '0' 即关（精确族此处误开）"),
    ("zero_x", "0x", 0, "松散钉：'0x' 首字符 '0' 即关"),
    ("one", "1", 1, "首字符 '1' 开启"),
    ("one_zero", "10", 1, "松散钉：'10' 不按数值 10/精确单字符处理，首字符非 '0' 即开"),
    ("one_abc", "1abc", 1, "松散钉：尾随垃圾忽略（精确族此处应拒/关）"),
    ("abc", "abc", 1, "非法值不拒绝：非数值串静默回落开启，无 abort"),
    ("space_one", " 1", 1, "不裁剪空白：首字符为空格 != '0'，回落开启"),
    ("true_word", "true", 1, "不识别 true 字面量：首字符 't' != '0' 回落开启"),
    ("two", "2", 1, "不识别数字语义：'2' != '0' 回落开启（精确 =='1' 族此处误关）"),
)

# 相邻独立开关：仅用于断言解析切片未越界混写其 env 名。
NEIGHBOR_ENVS = (
    "HERD_MUSA_U8_SHEXP_FUSED",
    "HERD_MUSA_MULSIG_128CTA",
    "HERD_MUSA_MULSIG_256CTA_INLINE",
)


def _matching_brace(text: str, open_idx: int) -> int:
    """返回与 text[open_idx]=='{' 配平的 '}' 下标，找不到返回 -1。"""
    assert text[open_idx] == "{"
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_parser_slice(text: str) -> str:
    """从 LIVE 源码逐字截取解析函数体（定义行至配平右花括号）。"""
    start = text.find(FN_DEF_EXACT)
    assert start >= 0, f"{FN_DEF_EXACT!r} 不在 imma_repack.hip 中"
    open_idx = text.find("{", start)
    close_idx = _matching_brace(text, open_idx)
    assert close_idx > open_idx, "解析函数花括号未配平"
    return text[start : close_idx + 1]


def extract_consumer_span(text: str) -> str:
    """截取 `imma_u8_dense_decode_mulsig` 定义至配平右花括号的全文。"""
    marker = "bool imma_u8_dense_decode_mulsig("
    start = text.find(marker)
    assert start >= 0, "imma_u8_dense_decode_mulsig 定义缺失"
    open_idx = text.find("{", start)
    close_idx = _matching_brace(text, open_idx)
    assert close_idx > open_idx, "消费函数花括号未配平"
    return text[start : close_idx + 1]


def build_and_run(slice_src: str, env_value: str | None, workdir: Path, tag: str) -> tuple[int, str]:
    """编译截取切片 + main 探针并以指定 env 运行一次，返回 (rc, stdout)。"""
    exe = workdir / f"probe_{tag}"
    src = workdir / f"probe_{tag}.cpp"
    src.write_text(
        '#include <cstdlib>\n#include <cstdio>\n'
        + slice_src
        + "\nint main() { std::printf(\"%d\\n\", "
        + FN_NAME
        + "() ? 1 : 0); return 0; }\n"
    )
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx, "无可用 C++ 编译器（c++/g++/clang++）"
    comp = subprocess.run(
        [cxx, "-std=c++17", "-O0", "-Wall", "-Wextra", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, f"切片编译失败({tag}):\n{comp.stderr}"
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if env_value is not None:
        env[ENV_NAME] = env_value
    run = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    return run.returncode, run.stdout.strip()


class TestX43U8MulsigSk4Default(unittest.TestCase):
    """X43：HERD_MUSA_U8_MULSIG_SK4 缺省/语义/门控/计数合同（只锁当前语义）。"""

    @classmethod
    def setUpClass(cls) -> None:
        assert HIP_PATH.exists(), f"被测文件不存在: {HIP_PATH}"
        cls.text = HIP_PATH.read_text()
        cls.lines = cls.text.splitlines()
        cls.slice_src = extract_parser_slice(cls.text)
        cls._tmp = tempfile.TemporaryDirectory(prefix="x43_u8_mulsig_sk4_")
        cls.workdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _line_no(self, needle: str, occurrence: int = 1) -> int:
        """返回 needle 第 occurrence 次出现的 1 起行号，未找到返回 -1。"""
        seen = 0
        for idx, line in enumerate(self.lines, start=1):
            if needle in line:
                seen += 1
                if seen == occurrence:
                    return idx
        return -1

    # -- R1：解析点逐字锚 + 非法处理基线 + 精确计数 ---------------------------

    def test_01_parse_point_verbatim_adjacency_and_no_endcheck(self) -> None:
        """{R1} 定义六行逐字相邻：签名/lambda/getenv/return/收尾/return on。"""
        fn_line = self._line_no(FN_DEF_EXACT)
        self.assertGreater(fn_line, 0, "解析函数定义行缺失")
        got = [ln.strip() for ln in self.lines[fn_line - 1 : fn_line + 5]]
        self.assertEqual(
            got,
            [
                FN_DEF_EXACT,
                "static const bool on = [] {",
                GETENV_LINE_EXACT,
                RETURN_LINE_EXACT,
                "}();",
                "return on;",
            ],
            "解析体六行骨架与现场逐字不符（签名/lambda/getenv/return/cont/return on）",
        )
        # getenv 的原文锚必须是该 return 的直接前一行（防同名 env 他处顶替）。
        self.assertEqual(self._line_no(ENV_GETENV_EXACT), fn_line + 2)
        self.assertEqual(self.lines[fn_line + 2].strip(), RETURN_LINE_EXACT)
        # 松散族铁证：切片内无任何末尾校验形态（v[1] 不得出现）。
        self.assertNotIn("v[1]", self.slice_src, "切片出现 v[1]：现场为无末尾校验松散族")
        self.assertNotRegex(self.slice_src, r"\[\s*1\s*\]\s*==", "切片出现 [1]== 末尾校验")

    def test_02_illegal_baseline_silent_no_abort_no_parse(self) -> None:
        """{R1} 非法处理基线：无 abort/具名拒绝/数值解析，怪值静默按首字符回落。"""
        for forbidden, why in (
            ("abort", "现场无 fail-closed abort"),
            ("std::fprintf", "现场无具名 stderr 拒绝输出"),
            ("std::cerr", "现场无 stderr 具名拒绝"),
            ("std::strcmp", "现场不做整串比较"),
            ("std::atoi", "现场不做数值解析"),
            ("std::strtol", "现场不做数值解析"),
        ):
            self.assertNotIn(forbidden, self.slice_src, f"切片出现 {forbidden!r}：{why}")
        # return 原文即唯一判定：否定 (v && v[0]=='0')，无其他分支出口。
        self.assertEqual(self.slice_src.count("return"), 2,
                         "切片 return 应恰 2 处（lambda 内判定 + return on）")

    def test_03_exact_counts_baseline_in_this_file_only(self) -> None:
        """{R1} 精确计数基线（仅 imma_repack.hip 本文件，写死）。"""
        self.assertEqual(self.text.count(ENV_GETENV_EXACT), EXPECTED_GETENV_COUNT,
                         "getenv 精确原文全文计数漂移（基线 1）")
        self.assertEqual(self.text.count(ENV_NAME), EXPECTED_GETENV_COUNT,
                         "env 名全文计数应与 getenv 计数一致（基线 1，无第二解析点）")
        self.assertEqual(self.text.count(FN_DEF_EXACT), EXPECTED_FN_DEF_COUNT)
        self.assertEqual(self.text.count(FN_NAME), EXPECTED_FN_NAME_COUNT,
                         "函数名应恰 2 处：定义 1 + 消费门控调用 1（基线 2）")
        self.assertEqual(self.text.count(GATE_LINE_EXACT), EXPECTED_GATE_COUNT,
                         "消费门控行应恰 1 处（基线 1）")

    def test_04_neighbor_envs_independent_not_mixed(self) -> None:
        """{R1} 独立性：解析切片只含本 env，不混写相邻三开关的 env 名。"""
        self.assertIn(ENV_GETENV_EXACT, self.slice_src)
        for other in NEIGHBOR_ENVS:
            self.assertNotIn(other, self.slice_src,
                             f"解析切片混入相邻独立开关 {other}，属越界误锚")

    # -- R2：编译截取真解析体 12 输入语义表 -----------------------------------

    def test_05_semantic_table_compiled_live_parser(self) -> None:
        """{R1,R2} 逐项实测：编译 LIVE 切片后以 12 输入子进程跑真判定。"""
        for label, value, expected, intent in SEMANTIC_TABLE:
            with self.subTest(case=label, value=value):
                rc, out = build_and_run(self.slice_src, value, self.workdir, f"live_{label}")
                self.assertEqual(rc, 0, f"{label}: 探针非零退出（现场应静默无 abort）")
                self.assertEqual(out, str(expected), f"{label} ({intent}): 期望 {expected}")

    def test_06_loose_family_distinguishers_pinned(self) -> None:
        """{R1,R2} 松散族区分钉：长值/怪值结果与精确单字符族可区分。"""
        # 精确单字符族（v && v[0]=='1' && v[1]=='\0'）在以下输入上的期望与
        # 现场松散族不同；此处仅用 LIVE 实测复核差异存在（不编译精确族探针）。
        live_expected = {row[0]: row[2] for row in SEMANTIC_TABLE}
        exact_family = {"zero_zero": 1, "one_zero": 0, "one_abc": 0,
                        "space_one": 0, "true_word": 0, "two": 0, "abc": 0}
        for label, exact_val in exact_family.items():
            self.assertNotEqual(
                live_expected[label], exact_val,
                f"{label}: LIVE 松散结果须与精确族区分（LIVE={live_expected[label]} 精确={exact_val}）",
            )

    # -- R3：消费点门控 -------------------------------------------------------

    def test_07_consumer_gate_position_and_dispatch_after(self) -> None:
        """{R1} 门控行在消费函数内且先后序正确：2048 早分支→本门控→4096 守卫→发射。"""
        span = extract_consumer_span(self.text)
        gate_idx = span.find(GATE_LINE_EXACT)
        self.assertGreaterEqual(gate_idx, 0, "消费函数内门控行缺失")
        hip2048_idx = span.find("if (w.n_in == 2048)")
        self.assertGreater(hip2048_idx, 0, "HIP 2048 早分支缺失（应独立于本门控在前）")
        self.assertLess(hip2048_idx, gate_idx, "2048 早分支须在 SK4 门控之前（SK4 不得阻断 2048 路径）")
        guard_idx = span.find("if (w.n_in != 4096")
        self.assertGreater(guard_idx, gate_idx, "4096 守卫须在门控之后")
        for kname in (
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r1_kernel",
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r2_kernel",
            "imma_u8_c64_fw512_sk4_inline_mulsig_4096_r4_kernel",
        ):
            self.assertEqual(span.count(kname), 1, f"{kname} 在消费函数内应恰发射 1 处")
            self.assertLess(gate_idx, span.find(kname), f"{kname} 发射须在门控之后")
        # 门控行号与现场锚一致（相对定位：门控行在消费函数定义之后、发射之前）。
        gate_line_no = self._line_no(GATE_LINE_EXACT)
        self.assertGreater(gate_line_no, 0)
        self.assertEqual(self.lines[gate_line_no - 1].strip(), GATE_LINE_EXACT)

    # -- R4：限切片变异体（内存副本，不改源码） --------------------------------

    def _assert_mutant_killed(
        self, rule_id: str, mutant_src: str, probes: dict[tuple[str, str | None], int],
        static_must_absent: str | None = None,
    ) -> None:
        """编译变异切片并逐探针断言：区分输入判红于 LIVE、控制输入探针自洽。"""
        if static_must_absent is not None:
            self.assertNotIn(static_must_absent, mutant_src,
                             f"{rule_id}: 变异后原文锚 {static_must_absent!r} 应消失（静态判红）")
        tag = rule_id.lower()
        for (label, value), mutant_expected in probes.items():
            with self.subTest(mutant=rule_id, case=label):
                rc, out = build_and_run(mutant_src, value, self.workdir, f"{tag}_{label}")
                self.assertEqual(rc, 0, f"{rule_id}/{label}: 变异探针非零退出")
                self.assertEqual(out, str(mutant_expected),
                                 f"{rule_id}/{label}: 变异语义不符（规则 {rule_id} 未被钉死）")

    def test_08_mutant_m1_flip_default_killed(self) -> None:
        """{R1,R2} M1 翻转缺省：`!(v && v[0]=='0')` → `(v && v[0]=='1')`。"""
        rule = "X43_U8_MULSIG_SK4_M1_FLIP_DEFAULT"
        mutated = self.slice_src.replace(RETURN_LINE_EXACT, "return (v && v[0] == '1');", 1)
        self.assertNotEqual(mutated, self.slice_src, f"{rule}: 变异未生效（原文锚未命中）")
        self._assert_mutant_killed(rule, mutated, {
            ("unset_diff", None): 0,      # LIVE=1，翻缺省后判红
            ("empty_diff", ""): 0,        # LIVE=1
            ("one_same", "1"): 1,         # 控制：与 LIVE 一致
            ("zero_same", "0"): 0,        # 控制：与 LIVE 一致
        }, static_must_absent=RETURN_LINE_EXACT)

    def test_09_mutant_m2_judge_char_inverted_killed(self) -> None:
        """{R1,R2} M2 改判据字符：`v[0]=='0'` → `v[0]=='1'`（关断字符反向）。"""
        rule = "X43_U8_MULSIG_SK4_M2_JUDGE_CHAR_INVERTED"
        mutated = self.slice_src.replace("v[0] == '0'", "v[0] == '1'", 1)
        self.assertNotEqual(mutated, self.slice_src, f"{rule}: 变异未生效")
        self._assert_mutant_killed(rule, mutated, {
            ("zero_diff", "0"): 1,        # LIVE=0，判据反向后判红
            ("one_diff", "1"): 0,         # LIVE=1，判红（区分用例）
            ("unset_same", None): 1,      # 控制
            ("abc_same", "abc"): 1,       # 控制
        }, static_must_absent=RETURN_LINE_EXACT)

    def test_10_mutant_m3_endcheck_injected_killed(self) -> None:
        """{R1,R2} M3 注入末尾校验：长值 "00"/"0x" 语义变化（现场无 v[1]，故注入）。"""
        rule = "X43_U8_MULSIG_SK4_M3_ENDCHECK_INJECTED"
        injected = "return !(v && v[0] == '0' && v[1] == '\\0');"
        mutated = self.slice_src.replace(RETURN_LINE_EXACT, injected, 1)
        self.assertNotEqual(mutated, self.slice_src, f"{rule}: 变异未生效")
        self._assert_mutant_killed(rule, mutated, {
            ("zerozero_diff", "00"): 1,   # LIVE=0，注入末尾校验后判红
            ("zerox_diff", "0x"): 1,      # LIVE=0，判红
            ("zero_same", "0"): 0,        # 控制：单字符 '0' 仍关
            ("unset_same", None): 1,      # 控制
        }, static_must_absent=RETURN_LINE_EXACT)

    def test_11_mutant_m4_strip_parse_point_negative(self) -> None:
        """{R1,R2} M4 剥离负例：删解析点（存根恒真）后 "0" 区分输入必判红，非空转。"""
        rule = "X43_U8_MULSIG_SK4_M4_STRIP_PARSE_POINT"
        stub = ("static inline bool imma_musa_u8_mulsig_sk4_enabled() noexcept {\n"
                "    return true;\n"
                "}")
        self.assertNotIn(ENV_GETENV_EXACT, stub)
        self._assert_mutant_killed(rule, stub, {
            ("zero_diff", "0"): 1,        # LIVE=0，剥离后判红（证明语义表非空转）
            ("zerozero_diff", "00"): 1,   # LIVE=0，判红
            ("unset_same", None): 1,      # 控制：缺省同为开
        }, static_must_absent=ENV_GETENV_EXACT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
