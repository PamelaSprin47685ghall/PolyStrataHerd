#!/usr/bin/env python3
"""Wave X43 对抗性静态合同: HERD_MUSA_GDN_INLINE_R2 缺省语义与计数基线。

被测对象(只读): features/grouped-moe/src/imma_repack.hip 中解析函数
imma_musa_gdn_inline_r2_enabled()。现场核对(2026-12-17, 本域 grep/逐行读):
  - 定义约第 11741 行; getenv 约第 11743 行; false 分支约 11744 行;
    true 分支约 11745 行; 具名 fprintf 约 11746-11749 行; abort 约 11750 行;
  - 消费点约第 20317 行: 条件调用该解析结果且 x 满足 16B 对齐时走
    imma_mixed2_u4u8_inline_gdn_conv_r2 内联路径并 return true;
    否则落回既有 prequant/scratch 路径。

判定形态(现场锁定, 精确单字符, 非松散首字符):
  - v 为空指针(未设) 或 (v[0] 为 '0' 且 v[1] 为终止空字符) -> false;
  - v[0] 为 '1' 且 v[1] 为终止空字符 -> true;
  - 其余一切取值 -> 具名 fprintf 后 std::abort() (fail-closed)。

与盘点预期的差异(按现场写死, 禁止臆造):
  - 空串 "" 在现场不是 false: v[0] 为终止空字符, 不命中 '0'/'1' 任一
    合法分支, 落入 fprintf+abort。本合同锁定 "" -> ABORT。

语义表(编译截取真解析体子进程实测, 见 _compile_probe):
  unset -> false; "" -> ABORT; "0" -> false; "1" -> true;
  "2"/"10"/"1abc"/" 1"/"01"/"true" -> ABORT。

计数基线(范围限 imma_repack.hip 全文, 现场点数写死):
  - 精确 std::getenv("HERD_MUSA_GDN_INLINE_R2") 出现 1 次(仅解析函数内,
    无裸 getenv 直读绕过解析);
  - env 名字符串全文出现 2 次(1 次 getenv + 1 次 fprintf 消息);
  - 解析函数定义 1 处、调用点 1 处(函数名全文出现 2 次);
  - 解析切片内具名 fprintf 1 处、std::abort() 1 处。

分工(去重精读结论):
  - 既有 musa_wave_cdm10a_gdn_conv_inline_test.py 已在其 Part A(:1444 一带)
    锁定紧凑语义表(None/"1"/"0" 与 ""/"2"/"01"/"10" 等非法 ABORT), 并在
    :1585 一带以 abort->return 变异体充当 R1 杀手; 其 docstring(:7) 旧称
    default ON 与现源码 default-OFF 口径不一致, 以源码与本域实测为准;
  - 既有 musa_wave_x10b2_inline_gdn_and_mixed45_test.py 仅在 :55 定义 env
    常量、:2224 截取函数做派发矩阵(:2589 清 env、:2923 起各行 env 组合),
    未独立锁定本 env 缺省翻转语义;
  - 两文件均无"翻转缺省(return false 改 return true)"变异体(本域现场
    grep 核对), 故不满足"缺省 false + 1/0 语义 + 翻转缺省变异体"三齐
    停止条件。本域补: 翻转缺省变异体、删 abort/删末尾校验变异体、
    计数基线与消费点行锚; 不冒充派发形态首锁(派发首锁在 cdm10a/x10b2)。

本域独立性: 只锁 HERD_MUSA_GDN_INLINE_R2 本身。相邻开关
HERD_MUSA_GDN_INLINE_0SHFL(数值模式) 与 HERD_MUSA_GDN_PREQUANT_R2
不在本域合同内, 禁止混写; 切片内同形锚一律限本解析函数切片替换,
禁止全文 replace 误杀相邻开关。

静态合同边界: 只锁当前语义(默认 false + 精确单字符判定形态)、
非法值 fail-closed 处理与计数基线。不声称已验真机性能; 不主张改
fail-closed、放宽判定或翻转缺省。非法值处理为当前锁定语义, 本域不改源码。
方法: 语义表采用编译截取真解析体(harness 内嵌现场截取的解析函数原文,
逐 env 子进程运行, 按退出码/信号与 stdout 判定), 非字符串存在性检查。
"""

from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"

ENV = "HERD_MUSA_GDN_INLINE_R2"
FN = "imma_musa_gdn_inline_r2_enabled"
BS = chr(92)  # 反斜杠, 用于拼 C++ 终止空字符字面量锚, 源文件内不写裸转义

ORDERED_REQS = (
    "R1_ANCHORS",            # 解析函数原文锚与切片计数
    "R2_SEMANTIC_TABLE",     # 编译截取真解析体的 CCT 语义表
    "R3_ILLEGAL_FAILCLOSED", # 非法值具名 fprintf + abort
    "R4_TRAILING_EXACT",     # 末尾校验: 长值不得蒙混为 "1"/"0"
    "R5_CONSUMPTION_COUNT",  # 消费点选择 inline/回退 与 getenv 计数基线
    "R6_MUTANTS",            # 翻转缺省/删 abort/删末尾校验/剥离负例
)

SIG = "static inline bool imma_musa_gdn_inline_r2_enabled() noexcept {"
GETENV_EXACT = 'std::getenv("HERD_MUSA_GDN_INLINE_R2")'
FALSE_BRANCH = "if (!v || (v[0] == '0' && v[1] == '" + BS + "0')) return false;"
TRUE_BRANCH = "if (v[0] == '1' && v[1] == '" + BS + "0') return true;"
TRAIL_TAIL = " && v[1] == '" + BS + "0'"
FP_INT = "[herd-imma] invalid HERD_MUSA_GDN_INLINE_R2='%s' "
ABORT_CALL = "std::abort();"
RETURN_ENABLED = "return enabled;"

ANCHORS = {
    "R1_SIG": SIG,
    "R1_GETENV": GETENV_EXACT,
    "R1_FALSE_BRANCH": FALSE_BRANCH,
    "R1_TRUE_BRANCH": TRUE_BRANCH,
    "R1_NAMED_FPRINTF": FP_INT,
    "R1_ABORT": ABORT_CALL,
    "R1_RETURN": RETURN_ENABLED,
}

# CCT 语义表: (env 取值, 期望签名)。None 表示未设(unset)。
# 期望签名: "0"/"1" 为合法返回的 stdout; "ABORT" 为信号终止 + 具名 stderr。
SEMANTIC_TABLE = [
    (None, "0"),
    ("", "ABORT"),
    ("0", "0"),
    ("1", "1"),
    ("2", "ABORT"),
    ("10", "ABORT"),
    ("1abc", "ABORT"),
    (" 1", "ABORT"),
    ("01", "ABORT"),
    ("true", "ABORT"),
]


def extract_slice(text: str) -> str | None:
    """从全文截取解析函数原文(签名到配平闭合括号); 不在场时返回 None。"""
    i = text.find(SIG)
    if i < 0:
        return None
    brace = text.find("{", i)
    if brace < 0:
        return None
    depth = 1
    j = brace + 1
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    if depth != 0:
        return None
    return text[i:j]


def evaluate_slice(slice_text: str) -> list[str]:
    """静态评估器: 返回被违反的规则 ID 列表; 基线切片应为空列表。"""
    return [rid for rid, anchor in ANCHORS.items() if anchor not in slice_text]


class GdnInlineR2DefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(errors="replace")
        cls.lines = cls.text.splitlines()
        cls.slice = extract_slice(cls.text) or ""
        cls._tmp = tempfile.TemporaryDirectory(prefix="herd_qa_x43_gdn_inline_r2_")
        cls._tmpdir = pathlib.Path(cls._tmp.name)
        cls.base_exe = cls._compile_probe(cls.slice, "base")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def _compile_probe(cls, slice_text: str, tag: str) -> pathlib.Path:
        """编译截取真解析体: harness 内嵌现场截取(或内存变异副本)的解析函数原文。"""
        cpp = (
            "#include <cstdio>\n#include <cstdlib>\n\n"
            + slice_text
            + "\n\nint main() {\n"
            + "    std::puts(imma_musa_gdn_inline_r2_enabled() ? \"1\" : \"0\");\n"
            + "    return 0;\n}\n"
        )
        src_p = cls._tmpdir / f"probe_{tag}.cpp"
        exe_p = cls._tmpdir / f"probe_{tag}"
        src_p.write_text(cpp)
        subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src_p), "-o", str(exe_p)],
            check=True, capture_output=True, text=True, timeout=120,
        )
        return exe_p

    @staticmethod
    def _run_probe(exe: pathlib.Path, value: str | None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop(ENV, None)
        if value is not None:
            env[ENV] = value
        return subprocess.run(
            [str(exe)], env=env, capture_output=True, text=True, timeout=15
        )

    def _assert_signature(self, p: subprocess.CompletedProcess, exp: str, where: str) -> None:
        if exp == "ABORT":
            self.assertEqual(
                p.returncode, -signal.SIGABRT,
                f"{where}: 期望 SIGABRT, 实测 rc={p.returncode} stdout={p.stdout!r} stderr={p.stderr!r}",
            )
            self.assertIn(
                ENV, p.stderr,
                f"{where}: abort 时 stderr 须具名含 {ENV}: {p.stderr!r}",
            )
        else:
            self.assertEqual(
                p.returncode, 0,
                f"{where}: 合法值期望 rc=0, 实测 rc={p.returncode} stderr={p.stderr!r}",
            )
            self.assertEqual(
                p.stdout.strip(), exp,
                f"{where}: 期望 stdout {exp!r}, 实测 {p.stdout.strip()!r}",
            )

    # -- R1: 原文锚存在且同形锚限解析切片计数 -------------------------------
    def test_r1_anchors_exist_in_slice(self) -> None:
        self.assertTrue(self.slice, f"解析函数 {FN} 切片截取为空: 签名 {SIG!r} 不在 {SRC.name}")
        self.assertEqual(
            evaluate_slice(self.slice), [],
            f"基线切片评估器须判绿, 实测违反: {evaluate_slice(self.slice)}",
        )
        # 同形锚计数基线(限切片): 每锚恰 1 次, 禁止全文 replace 误杀相邻开关。
        for rid, anchor in ANCHORS.items():
            self.assertEqual(
                self.slice.count(anchor), 1,
                f"{rid}: 锚 {anchor!r} 在解析切片计数须为 1, 实测 {self.slice.count(anchor)}",
            )
        self.assertTrue(
            self.slice.rstrip().endswith("}"),
            "解析切片须以函数闭合括号收尾",
        )
        self.assertIn(RETURN_ENABLED, self.slice, "切片须含 return enabled;")

    # -- R2/R3/R4: 编译截取真解析体的语义表 --------------------------------
    def test_r2_semantic_table_compiled_probe(self) -> None:
        for value, exp in SEMANTIC_TABLE:
            with self.subTest(env_value=value, expected=exp):
                p = self._run_probe(self.base_exe, value)
                self._assert_signature(p, exp, f"{ENV}={value!r}")

    def test_r3_illegal_failclosed_namely_abort(self) -> None:
        # 非法值形态以现场为准: 具名 fprintf(含变量名) + std::abort()。
        self.assertIn(FP_INT, self.slice, "切片须含具名 fprintf 消息前缀")
        self.assertIn("(expected 1|0); refusing to guess", self.slice,
                      "切片须含拒绝猜测的具名说明")
        self.assertEqual(self.slice.count("std::fprintf("), 1,
                         "切片内 fprintf 计数基线须为 1")
        self.assertEqual(self.slice.count(ABORT_CALL), 1,
                         "切片内 std::abort() 计数基线须为 1")
        # 行为面: 非法值经真解析体子进程以 SIGABRT + 具名 stderr 终止。
        for bad in ("2", "true"):
            with self.subTest(env_value=bad):
                p = self._run_probe(self.base_exe, bad)
                self._assert_signature(p, "ABORT", f"fail-closed {ENV}={bad!r}")

    # -- R5: 消费点与计数基线 ---------------------------------------------
    def test_r5_consumption_point_and_getenv_baseline(self) -> None:
        # 定义/调用/计数基线(全文, 现场写死): 定义 1、调用 1、env 字符串 2。
        self.assertEqual(self.text.count(SIG), 1, "解析函数定义计数基线须为 1")
        self.assertEqual(self.text.count(FN), 2,
                         "函数名全文出现计数基线须为 2(定义 1 + 调用 1)")
        self.assertEqual(self.text.count(GETENV_EXACT), 1,
                         "精确 getenv 计数基线须为 1(无裸 getenv 直读)")
        self.assertEqual(self.text.count(ENV), 2,
                         "env 名字符串全文计数基线须为 2(getenv 1 + fprintf 消息 1)")
        # 切片独立性: 不得混入相邻开关。
        self.assertNotIn("HERD_MUSA_GDN_INLINE_0SHFL", self.slice,
                         "解析切片不得混入相邻 HERD_MUSA_GDN_INLINE_0SHFL")
        self.assertNotIn("HERD_MUSA_GDN_PREQUANT_R2", self.slice,
                         "解析切片不得混入相邻 HERD_MUSA_GDN_PREQUANT_R2")

        # 消费点: 以该布尔结果选择 inline R2 路径, 含 16B 对齐守卫与 return true。
        call_lines = [ln for ln in self.lines if "imma_musa_gdn_inline_r2_enabled() &&" in ln]
        self.assertEqual(len(call_lines), 1, "消费点调用行计数须为 1")
        call_idx = next(
            i for i, ln in enumerate(self.lines)
            if "imma_musa_gdn_inline_r2_enabled() &&" in ln
        )
        window = "\n".join(self.lines[call_idx:call_idx + 4])
        self.assertIn("if (imma_musa_gdn_inline_r2_enabled() &&", window,
                      "消费点须以 if 条件调用解析结果")
        self.assertIn("((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)", window,
                      "消费点须含 16B 对齐守卫")
        after = "\n".join(self.lines[call_idx:call_idx + 12])
        self.assertIn("imma_mixed2_u4u8_inline_gdn_conv_r2_kernel", after,
                      "true 分支须发射 inline R2 核")
        self.assertIn("return true;", after, "命中 inline 后须 return true")
        # false 回退既有路径: 调用点之后紧随 prequant scratch 既有路径(同文件内)。
        tail = "\n".join(self.lines[call_idx:call_idx + 40])
        self.assertIn("imma_quant_compact_u8_gdn_scratch", tail,
                      "false 时须落回既有 prequant/scratch 路径")

    # -- R6: 变异体(翻转缺省/删 abort/删末尾校验) ---------------------------
    def _mutant_slice(self, old: str, new: str) -> str:
        self.assertEqual(self.slice.count(old), 1,
                         f"变异锚 {old!r} 在切片计数须为 1, 实测 {self.slice.count(old)}")
        mutated = self.slice.replace(old, new, 1)
        self.assertNotEqual(mutated, self.slice, "变异副本须与基线切片不同")
        return mutated

    def test_r6_mutant_flip_default_killed(self) -> None:
        # M1 翻转缺省: 仅把 unset 由 false 翻为 true, "0" 语义保持不变。
        flip_branch = "if (!v) return true; if (v[0] == '0' && v[1] == '" + BS + "0') return false;"
        mutated = self._mutant_slice(FALSE_BRANCH, flip_branch)
        self.assertIn("R1_FALSE_BRANCH", evaluate_slice(mutated),
                      "M1 期望规则 R1_FALSE_BRANCH 判红(静态评估器)")
        exe = self._compile_probe(mutated, "m1_flip_default")
        # 区分用例: unset。基线 false("0"), 变异 true("1") -> R2 判红。
        p_base = self._run_probe(self.base_exe, None)
        self._assert_signature(p_base, "0", "M1 基线 unset")
        p_mut = self._run_probe(exe, None)
        self.assertEqual(p_mut.returncode, 0, f"M1 unset 须正常退出: {p_mut.stderr!r}")
        self.assertEqual(p_mut.stdout.strip(), "1",
                         "M1 翻转缺省须使 unset 输出 true, 由 R2_SEMANTIC_TABLE 判红")
        # 对照: "0" 仍为 false, 证明变异只翻缺省不翻显式 0。
        p_zero = self._run_probe(exe, "0")
        self.assertEqual(p_zero.stdout.strip(), "0", "M1 对照: 显式 \"0\" 仍须 false")

    def test_r6_mutant_delete_abort_killed(self) -> None:
        # M2 删非法值 abort 分支: abort 改静默 return false。
        mutated = self._mutant_slice(ABORT_CALL, "return false;")
        self.assertIn("R1_ABORT", evaluate_slice(mutated),
                      "M2 期望规则 R1_ABORT 判红(静态评估器)")
        exe = self._compile_probe(mutated, "m2_delete_abort")
        # 区分用例: 非法 "2"。基线 SIGABRT, 变异 rc=0 静默 false -> R3 判红。
        p_base = self._run_probe(self.base_exe, "2")
        self._assert_signature(p_base, "ABORT", "M2 基线非法 \"2\"")
        p_mut = self._run_probe(exe, "2")
        self.assertEqual(p_mut.returncode, 0,
                         "M2 删 abort 后非法值须(rc=0)以证被 R3_ILLEGAL_FAILCLOSED 判红")
        self.assertEqual(p_mut.stdout.strip(), "0",
                         "M2 静默回落形态须为 false, 与基线 ABORT 签名不同")

    def test_r6_mutant_delete_trailing_killed(self) -> None:
        # M3 删末尾校验: "1" 分支去掉 v[1] 终止检查, 长值蒙混为 true。
        loose_branch = TRUE_BRANCH.replace(TRAIL_TAIL, "")
        self.assertNotIn(TRAIL_TAIL, loose_branch, "M3 变异须确已删末尾校验尾巴")
        mutated = self._mutant_slice(TRUE_BRANCH, loose_branch)
        self.assertIn("R1_TRUE_BRANCH", evaluate_slice(mutated),
                      "M3 期望规则 R1_TRUE_BRANCH 判红(静态评估器)")
        exe = self._compile_probe(mutated, "m3_delete_trailing")
        # 区分用例: "10"/"1abc"。基线 ABORT, 变异 true -> R4 判红。
        for bad in ("10", "1abc"):
            with self.subTest(env_value=bad):
                p_base = self._run_probe(self.base_exe, bad)
                self._assert_signature(p_base, "ABORT", f"M3 基线长值 {bad!r}")
                p_mut = self._run_probe(exe, bad)
                self.assertEqual(p_mut.returncode, 0, f"M3 长值 {bad!r} 变异须正常退出")
                self.assertEqual(p_mut.stdout.strip(), "1",
                                 f"M3 删末尾校验须使长值 {bad!r} 蒙混为 true, 由 R4_TRAILING_EXACT 判红")
        # 对照: 合法 "1" 在变异下仍为 true。
        p_one = self._run_probe(exe, "1")
        self.assertEqual(p_one.stdout.strip(), "1", "M3 对照: 合法 \"1\" 仍须 true")

    # -- R6 剥离负例: 删解析函数后评估器判红(非空转) ------------------------
    def test_r6_strip_negative_evaluator_red(self) -> None:
        self.assertEqual(evaluate_slice(self.slice), [], "基线切片评估器须判绿")
        stripped = ""
        violations = evaluate_slice(stripped)
        self.assertTrue(violations, "剥离负例: 空切片评估器须判红非空转")
        for rid in ANCHORS:
            self.assertIn(rid, violations, f"剥离负例须命中规则 {rid}")
        # 全文层面: 删切片后签名不在场, 截取返回 None。
        without_fn = self.text.replace(self.slice, "", 1)
        self.assertIsNone(extract_slice(without_fn),
                          "删除解析函数后截取须返回 None(评估器判红非空转)")


if __name__ == "__main__":
    unittest.main()
