#!/usr/bin/env python3
"""Wave X43 静态合同：锁死 HERD_MUSA_MOE_DEDUP_INLINE_ROUTE 的当前真实默认语义。

范围（现场口径，2026-12-17 以 features/grouped-moe/src/imma_u4_experts.hip 现场复核写死）：
  - 解析函数 imma_musa_moe_dedup_inline_route_enabled 定义于第 13744 行；
    getenv 精确行第 13746 行；逐字返回表达式（第 13747 行）为
    ``return v && v[0] == '1';`` —— 松散首字符判定（现场形态；测试注释与断言以现场为准）。
  - 当前锁定语义：未设 / "" / "0" / "2" / "true" / " 1" / "01" -> False（默认 OFF）；
    仅首字符为 '1'（如 "1"、"1abc"）-> True。此为松散形态，系当前锁定语义，
    待产品裁决是否收紧为 fail-closed 精确形态；本测试不在源码域内改判定。
  - 该杠杆已有反广播背景（Wave CDM-10A 同二进制 A/B 慢约 7%），必须保持默认 OFF；
    本测试只锁形状，不主张已验真机、不主张改默认、不主张改 fail-closed。
  - 与主体 HERD_MUSA_MOE_DEDUP、兄弟 HERD_MUSA_MOE_DEDUP_SUBR2、
    HERD_MUSA_MOE_DEDUP_DOWN_R64 相邻但独立，禁止混写：本文件只锁
    HERD_MUSA_MOE_DEDUP_INLINE_ROUTE 一条 env 的解析、计数基线与消费点。

先行去重结论（落盘前已逐行核对，不构成"已锁"而仍按本域新建）：
  - musa_wave_cdm10a_wo_mulsig_moe_test.py:8,51 仅提及 env 名；
    :1071 抽取真解析函数编入 dispatch harness；:1950-1955 仅断言
    unset/"0"->0、"1"->1 三值；:2017-2020 仅以 =1 测 inline 核形状。
    其 R4 变异体（:2117-2183）无一条翻转本 env 缺省（改恒 true / 默认开），
    语义表亦缺 ""/"2"/"true"/"1abc"/" 1"/"01"，无 abort/getenv 计数基线、
    无消费点回退行锚、无删函数剥离负例 -> 未锁缺省翻转与松散长值语义。
  - musa_wave_n18a1_moe_r2_layout_test.py:29,428 仅在 run_witness 参数表中
    以 str(int(inline)) 写 "0"/"1"，未断言 unset 缺省 -> 不算已锁。

执行方式：采用编译截取真解析体（CCT 子进程）——把现场解析函数切片原文嵌入
最小 harness 编译运行，每值一进程（static 只初始化一次），env 经真实进程环境传入。
"""

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

SRC_U4 = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hip"
ENV_NAME = "HERD_MUSA_MOE_DEDUP_INLINE_ROUTE"
FUNC_NAME = "imma_musa_moe_dedup_inline_route_enabled"

# 现场行号（1-indexed，2026-12-17 复核写死；文件再改行号即判红，属预期静态合同）
LINE_FUNC_DEF = 13744
LINE_GETENV = 13746
LINE_RETURN = 13747
LINE_CONSUMER = 14749

EXPECTED_FUNC_DEF = "static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {"
EXPECTED_GETENV = 'const char* v = std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE");'
# 松散首字符逐字返回表达式（现场形态；若现场改 fail-closed 精确形态须先修本测试口径）
EXPECTED_RETURN = "return v && v[0] == '1';"
EXPECTED_CONSUMER = "if (R == 2 && do_inline_route && imma_musa_moe_dedup_inline_route_enabled()) {"

# 有序需求（CCT）：R1 锚点 -> R2 语义表 -> R3 计数基线 -> R4 消费回退 -> R5 变异体
ORDERED_REQS = (
    "R1_PARSE_ANCHOR",
    "R2_LOOSE_SEMANTICS",
    "R3_NO_ABORT_BASELINE",
    "R4_CONSUMER_FALLBACK",
    "R5_MUTANTS_KILLED",
)

# 语义表（按现场松散首字符形态逐项锁定；轴：存在性 unset/empty/set × 首字符 × 长度）
SEMANTIC_TABLE = [
    (None,    False),  # unset -> 默认 OFF
    ("",      False),  # 空串：v[0]=='\0' != '1'
    ("0",     False),
    ("1",     True),   # 唯一正例形态
    ("2",     False),  # 非 '1' 不 abort
    ("true",  False),  # 首字符 't'
    ("1abc",  True),   # 松散首字符证伪点：整串严格比较会判 False
    (" 1",    False),  # 前导空格：首字符 ' '
    ("01",    False),  # 首字符 '0'：整串 atoi 语义会判 True
]

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_x43_inline_route_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def _strip_literals(line: str) -> str:
    """去除字符串/字符字面量，供括号深度扫描（切片内无字面量含大括号，仍稳健处理）"""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])'", "''", line)
    return line


def extract_parse_slice(lines: list[str]) -> str:
    """自定义行起按大括号深度截取解析函数切片（作用域限本函数）"""
    start = LINE_FUNC_DEF - 1
    assert lines[start].strip() == EXPECTED_FUNC_DEF, (
        f"[R1_PARSE_ANCHOR] line {LINE_FUNC_DEF} drifted: {lines[start]!r}"
    )
    depth = 0
    seen = False
    out: list[str] = []
    for i in range(start, len(lines)):
        code = _strip_literals(lines[i].split("//", 1)[0])
        depth += code.count("{") - code.count("}")
        if "{" in code:
            seen = True
        out.append(lines[i])
        if seen and depth == 0:
            return "\n".join(out)
    raise AssertionError("[R1_PARSE_ANCHOR] parse function slice never closed")


HARNESS_HEAD = "#include <cstdlib>\n#include <cstdio>\n#include <string>\n"


def compile_slice(slice_text: str, tag: str) -> tuple[int, pathlib.Path]:
    src = HARNESS_HEAD + slice_text + (
        f'\nint main() {{ std::printf("%d\\n", {FUNC_NAME}() ? 1 : 0); return 0; }}\n'
    )
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    exe = BUILD_CACHE / f"x43_{tag}_{digest}"
    cpp = BUILD_CACHE / f"x43_{tag}_{digest}.cpp"
    cpp.write_text(src)
    p = subprocess.run(
        ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
        text=True, capture_output=True, timeout=120,
    )
    return p.returncode, exe


def run_table(exe: pathlib.Path) -> list[tuple[object, bool, str]]:
    """跑全语义表，返回 (raw, expected, got) 三元组中的不符项"""
    mismatches = []
    for raw, expected in SEMANTIC_TABLE:
        env = os.environ.copy()
        if raw is None:
            env.pop(ENV_NAME, None)
        else:
            env[ENV_NAME] = raw
        p = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)
        got = p.stdout.strip()
        want = "1" if expected else "0"
        if p.returncode != 0 or got != want:
            mismatches.append((raw, expected, f"rc={p.returncode} out={got!r} err={p.stderr.strip()!r}"))
    return mismatches


class MoeDedupInlineRouteDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        text = SRC_U4.read_text()
        cls.src = text
        cls.lines = text.splitlines()
        cls.slice_text = extract_parse_slice(cls.lines)

    def test_r1_parse_anchor_lines(self) -> None:
        """R1：解析函数、getenv、逐字返回表达式在写死行号逐字命中（同形锚限解析切片）"""
        self.assertEqual(self.lines[LINE_FUNC_DEF - 1].strip(), EXPECTED_FUNC_DEF)
        self.assertEqual(self.lines[LINE_GETENV - 1].strip(), EXPECTED_GETENV)
        self.assertEqual(self.lines[LINE_RETURN - 1].strip(), EXPECTED_RETURN)
        # 切片内 getenv 逐字形态恰一次、返回表达式恰一次（全文 replace 式误杀在此被切片限定排除）
        self.assertEqual(
            self.slice_text.count('std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE")'), 1,
            "[R1_PARSE_ANCHOR] slice getenv count != 1",
        )
        self.assertEqual(self.slice_text.count(EXPECTED_RETURN), 1)
        # 兄弟开关不混入本切片（SUBR2 / DOWN_R64 子串零命中）
        self.assertNotIn("SUBR2", self.slice_text)
        self.assertNotIn("DOWN_R64", self.slice_text)

    def test_r2_loose_semantics_table(self) -> None:
        """R2：9 值语义表以编译截取的真解析体逐项锁定（松散首字符，现场形态）"""
        rc, exe = compile_slice(self.slice_text, "base")
        self.assertEqual(rc, 0, f"[R2_LOOSE_SEMANTICS] base slice failed to compile (rc={rc})")
        mismatches = run_table(exe)
        self.assertEqual(
            mismatches, [],
            f"[R2_LOOSE_SEMANTICS] real parser diverges from locked table: {mismatches}",
        )

    def test_r3_no_abort_and_getenv_baseline(self) -> None:
        """R3：解析切片内 abort 与具名非法拒绝计数写死为现场基线（松散形态预期 0）"""
        self.assertEqual(
            len(re.findall(r"std::abort\s*\(", self.slice_text)), 0,
            "[R3_NO_ABORT_BASELINE] loose parser must contain no std::abort()",
        )
        self.assertEqual(
            len(re.findall(r"std::fprintf\s*\(\s*stderr", self.slice_text)), 0,
            "[R3_NO_ABORT_BASELINE] loose parser must contain no named rejection branch",
        )
        # 全文（限 imma_u4_experts.hip）：精确 env 字符串的 getenv 次数基线 = 1（无裸 getenv 直读旁路）
        # 基线注释：2026-12-17 现场点数 'std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE")' 全文恰 1 处（第 13746 行）；
        # env 名总出现 2 处，另一处为第 14746 行注释，不构成直读。
        self.assertEqual(
            self.src.count('std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE")'), 1,
            "[R3_NO_ABORT_BASELINE] bare getenv bypass count drifted from baseline 1",
        )
        self.assertEqual(self.src.count(FUNC_NAME), 2,
                         "[R3_NO_ABORT_BASELINE] parser name occurrences != def+consumer (2)")

    def test_r4_consumer_fallback_anchor(self) -> None:
        """R4：消费点以解析结果选 inline 路径，false 时回退既有 route_top8 路径"""
        self.assertEqual(self.lines[LINE_CONSUMER - 1].strip(), EXPECTED_CONSUMER)
        window = "\n".join(self.lines[LINE_CONSUMER - 1: LINE_CONSUMER + 16])
        self.assertIn("imma_launch_moe_dedup_gu_inline_r2(", window,
                      "[R4_CONSUMER_FALLBACK] inline launch missing after consumer guard")
        self.assertIn("} else {", window,
                      "[R4_CONSUMER_FALLBACK] fallback else missing after consumer guard")
        self.assertIn("imma_u4_route_top8_batch_kernel<<<", window,
                      "[R4_CONSUMER_FALLBACK] fallback must pre-route via route_top8_batch")

    def _assert_mutant_killed(self, tag: str, mut_slice: str, rule: str,
                              distinguishing: list[object]) -> None:
        rc, exe = compile_slice(mut_slice, tag)
        self.assertEqual(rc, 0, f"[{rule}] mutant {tag} failed to compile (rc={rc}) — mutant inactive")
        mismatches = run_table(exe)
        self.assertNotEqual(
            mismatches, [],
            f"[{rule}] mutant {tag} SURVIVED full semantic table (evaluator empty-turn)",
        )
        killed_raws = {m[0] for m in mismatches}
        self.assertTrue(
            any(d in killed_raws for d in distinguishing),
            f"[{rule}] mutant {tag} killed by wrong rows {mismatches}; "
            f"expected distinguishing cases {distinguishing!r}",
        )

    def test_r5_mutants_killed(self) -> None:
        """R5：翻转缺省 / 首字符改整串 / 删解析改恒 false / 首字符改 '0' 四变异体必判红"""
        base = self.slice_text
        anchor = EXPECTED_RETURN
        self.assertEqual(base.count(anchor), 1, "[R5_MUTANTS_KILLED] return anchor not unique in slice")

        # M1 翻转缺省：改恒 true（默认 ON）—— 由 unset 区分用例杀（期望 False）
        m1 = base.replace(anchor, "(void)v; return true;", 1)
        self._assert_mutant_killed("m1_default_on", m1, "R5_MUTANTS_KILLED[M1_flip_default]", [None])

        # M2 松散首字符 -> 整串严格比较（现场形态之反向变异）—— 由 "1abc" 杀（期望 True，突变 False）
        m2 = base.replace(anchor, 'return v && std::string(v) == "1";', 1)
        self._assert_mutant_killed("m2_strict", m2, "R5_MUTANTS_KILLED[M2_strict_compare]", ["1abc"])

        # M3 删解析改恒 false（切片内整体替换）—— 由 "1" 杀（期望 True）
        m3 = (
            "static inline bool imma_musa_moe_dedup_inline_route_enabled() noexcept {\n"
            "    return false;\n}"
        )
        self._assert_mutant_killed("m3_const_false", m3, "R5_MUTANTS_KILLED[M3_const_false]", ["1"])

        # M4 首字符 '1' -> '0' —— 由 "1"/"0" 杀（期望 True/False 双反）
        m4 = base.replace("v[0] == '1'", "v[0] == '0'", 1)
        self.assertNotEqual(m4, base, "[R5_MUTANTS_KILLED[M4_char_flip]] replacement did not apply")
        self._assert_mutant_killed("m4_char0", m4, "R5_MUTANTS_KILLED[M4_char_flip]", ["1", "0"])

        # 剥离负例：删整个解析函数后评估器必须判红（编译失败即红，非空转绿）
        rc, _exe = compile_slice("", "strip_neg")
        self.assertNotEqual(
            rc, 0,
            "[R5_MUTANTS_KILLED[strip_negative]] empty slice compiled — evaluator would be vacuous",
        )


if __name__ == "__main__":
    unittest.main()
