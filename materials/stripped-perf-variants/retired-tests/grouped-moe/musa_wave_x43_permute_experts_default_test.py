#!/usr/bin/env python3
"""Wave X43 合同: HERD_MUSA_PERMUTE_EXPERTS 解析语义（逗号？不——松散 `!(v&&v[0]=='0')`）。

只锁当前语义 / 非法处理 / 计数基线；不验真机、不主张收紧或翻默认。
本测试不改功能、不建议翻转默认：它把今天的松散解析逐字行为钉死（unset→ON、任意非 '0' 首字→ON），
为未来任何「收紧解析」改动提供可审查的门禁——改语义必须同 PR 改本表并写明理由。

被测解析体（features/grouped-moe/src/seams.cpp permute_experts lambda，现场逐字）：

    static const bool permute_experts = [] {
        const char* v = std::getenv("HERD_MUSA_PERMUTE_EXPERTS");
        return !(v && v[0] == '0');
    }();

语义（逐字推导：`v && v[0]=='0'` 为真 ⟺ 已设置且首字符为 '0'；取反即默认 ON）：
    unset → True   "" → True（空串 v[0]=='\\0'）   "0" → False   "00" → False（只看首字）
    "0x" → False   "1"/"10"/"1abc"/"abc"/" 1"/"true"/"2" → True（首字非 '0' 或空串）
无非法值形态：不存在 fprintf/abort/strcmp/v[1]——任意值都不报错，全部回落上述布尔。

与相邻合同分工（带引号精确全名独立盘点，2026-12-17 现场）：
- HERD_MUSA_U3_EXPERTS：已有四站点合同测试在锁（`return v && v[0] == '1'` 型，与本解析器极性相反）；
  本文件不重复其断言，只在「负锚」里保证本切片没有混入其形态。
- HERD_MUSA_U3_WQKV：另一 QA 域待锁中；本文件不触碰。
- 既有提及（非解析语义已锁）：features/grouped-moe/tests/musa_wave_k_u4_router_test.py:646-659
  （R2 静态正则断言 `!(v&&v[0]=='0')` 形态 + Fisher-Yates/槽位行为断言）与 :905/:984-985
  （静态变异体 perm_defaults_off + 合成 fixture）。该文件没有编译真解析体的语义表、
  没有精确 getenv/变量计数基线、没有切片限定的 '0'->'1' 变异体，故本文件补齐三件套，
  与 K 测试互补而不重复：K 锁排列行为（槽位映射），本文件锁 env 解析语义本身。

变异体（内存副本、切片限替换、首处命中）：
- M_FLIP_DEFAULT：删否定 `!(...)` → `return (v && v[0] == '0')`；unset 区分（期望 True，变异 False）。
- M_CHAR0_TO_1：`'0'` → `'1'`；"0" 区分（期望 False，变异 True）。
- M_TAIL_STRICT：加尾随校验并入 `&& v[1] == '\\0'`；"00" 区分（期望 False，变异 True）。
- 剥离负例：删切片内 getenv 行后编译必红（空转守卫）。
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
ENV_NAME = "HERD_MUSA_PERMUTE_EXPERTS"

# ---- 现场基线（2026-12-17 精读；行号只作报告期望，计数按当前源码写死）----
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_PERMUTE_EXPERTS");'
RETURN_LINE = "return !(v && v[0] == '0');"
EXPECTED_GETENV_COUNT = 1          # 带引号精确全名，限 grouped seams.cpp 全文
EXPECTED_VAR_COUNT = 4             # `permute_experts` 全文出现次数（定义 1 + 消费 3）
EXPECTED_V1_COUNT = 0              # 切片内 v[1]
EXPECTED_ABORT_COUNT = 0           # 切片内 abort
EXPECTED_FPRINTF_COUNT = 0         # 切片内 fprintf
EXPECTED_STRCMP_COUNT = 0          # 切片内 strcmp
CONSUME_LINES = [
    "if (permute_experts) build_expert_perm(n_exp, plan.il, perm, inv_perm);",
    "const size_t ei = size_t(permute_experts ? inv_perm[size_t(phys)] : phys);",
]


def _read_lines():
    return SEAMS.read_text(encoding="utf-8", errors="ignore").splitlines()


def _find_slice(lines):
    """定位 permute_experts lambda 切片，返回 (start, end) 行号闭区间（0 基）。"""
    start = None
    for i, ln in enumerate(lines):
        if re.search(r"static\s+const\s+bool\s+permute_experts\s*=\s*\[\]\s*\{", ln):
            start = i
            break
    assert start is not None, "R-X43-1 VIOLATION: permute_experts lambda 缺失"
    end = start
    for i in range(start, min(start + 10, len(lines))):
        if "}();" in lines[i]:
            end = i
            break
    return start, end


def _compile_and_run(body: str, env_value, tmpdir: Path):
    """把真解析体（含 static const bool 定义行）编译成可执行并以 env_value 运行。

    env_value=None 表示 unset。返回 (returncode, stdout)。
    """
    src = (
        "#include <cstdlib>\n#include <cstdio>\n"
        "int main() {\n"
        + body
        + "\n    std::printf(\"%d\\n\", permute_experts ? 1 : 0);\n"
        "    return 0;\n}\n"
    )
    exe = tmpdir / "probe"
    cpp = tmpdir / "probe.cpp"
    cpp.write_text(src, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++17", "-O0", "-o", str(exe), str(cpp)],
        capture_output=True, text=True, timeout=120,
    )
    assert comp.returncode == 0, f"R-X43-COMP VIOLATION: 解析体编译失败: {comp.stderr[:800]}"
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if env_value is not None:
        env[ENV_NAME] = env_value
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
    return run.returncode, run.stdout.strip(), run.stderr


# CCT 语义表: (env值, 期望 permute_experts)；None=unset。松散锁定当前语义逐项注释。
SEMANTIC_TABLE = [
    (None, True),     # unset → 默认 ON
    ("", True),       # 空串: v[0]=='\0' ≠ '0' → ON
    ("0", False),     # 唯一关闭形态（首字 '0'）
    ("00", False),    # 只看首字 → OFF（尾随字符不参与）
    ("0x", False),    # 只看首字 → OFF
    ("1", True),
    ("10", True),     # 首字 '1' → ON（与 "00" 对照：只判首字）
    ("1abc", True),
    ("abc", True),    # 非 '0' 首字 → ON（松散：无校验、无报错）
    (" 1", True),     # 前导空格首字 ' ' ≠ '0' → ON
    ("true", True),
    ("2", True),
]


class _SliceBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SEAMS.read_text(encoding="utf-8", errors="ignore")
        cls.lines = cls.text.splitlines()
        cls.start, cls.end = _find_slice(cls.lines)
        cls.slice_lines = cls.lines[cls.start:cls.end + 1]
        cls.slice_text = "\n".join(cls.slice_lines)


class TestStaticAnchors(_SliceBase):
    def test_r1_slice_verbatim(self):
        self.assertIn(GETENV_LINE, self.slice_text,
                      "R-X43-1 VIOLATION: getenv 原文锚漂移")
        self.assertIn(RETURN_LINE, self.slice_text,
                      "R-X43-1 VIOLATION: return 逐字形态漂移（松散 `!(v&&v[0]=='0')`）")

    def test_r1_slice_negative_anchors(self):
        s = self.slice_text
        self.assertEqual(s.count("v[1]"), EXPECTED_V1_COUNT,
                         "R-X43-1 VIOLATION: 切片内出现 v[1]（尾随校验）")
        self.assertEqual(s.count("abort"), EXPECTED_ABORT_COUNT,
                         "R-X43-1 VIOLATION: 切片内出现 abort（fail-closed）")
        self.assertEqual(s.count("fprintf"), EXPECTED_FPRINTF_COUNT,
                         "R-X43-1 VIOLATION: 切片内出现 fprintf（具名拒绝）")
        self.assertEqual(s.count("strcmp"), EXPECTED_STRCMP_COUNT,
                         "R-X43-1 VIOLATION: 切片内出现 strcmp（全串比较）")
        # 负锚：不得混入相邻 U3_EXPERTS 的 '1' 极性形态
        self.assertNotIn("return v && v[0] == '1'", s,
                         "R-X43-1 VIOLATION: 切片混入 U3 型正极性判据")

    def test_r1_counts_baseline(self):
        self.assertEqual(self.text.count(f'"{ENV_NAME}"'), EXPECTED_GETENV_COUNT,
                         "R-X43-1 VIOLATION: getenv 精确计数漂移（新增隐式消费点？）")
        self.assertEqual(self.text.count("permute_experts"), EXPECTED_VAR_COUNT,
                         "R-X43-1 VIOLATION: permute_experts 全文计数漂移")

    def test_r2_consume_points(self):
        for line in CONSUME_LINES:
            self.assertIn(line, self.text,
                          f"R-X43-2 VIOLATION: 消费点逐字锚缺失: {line[:60]}")
        # 排列构建门控 + 两处 inv_perm 索引：三处消费逐行锁定
        self.assertEqual(self.text.count("if (permute_experts) build_expert_perm"), 1,
                         "R-X43-2 VIOLATION: 排列构建门控计数漂移")
        self.assertEqual(self.text.count("permute_experts ? inv_perm[size_t(phys)] : phys"), 2,
                         "R-X43-2 VIOLATION: inv_perm 索引消费计数漂移（期望 2）")
        print(f"permute-experts slice {self.start + 1}-{self.end + 1} "
              f"consumers=3 getenv=1 var={EXPECTED_VAR_COUNT}")


class TestCompiledSemantics(_SliceBase):
    def test_r3_semantic_table(self):
        for value, expected in SEMANTIC_TABLE:
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as td:
                    rc, out, err = _compile_and_run(self.slice_text, value, Path(td))
                self.assertEqual(rc, 0,
                                 f"R-X43-3 VIOLATION: value={value!r} 非零退出 rc={rc} err={err[:200]}")
                self.assertEqual(out, "1" if expected else "0",
                                 f"R-X43-3 VIOLATION: value={value!r} 期望 {expected}")
                self.assertEqual(err, "",
                                 f"R-X43-3 VIOLATION: value={value!r} 出现 stderr 噪声")


class TestMutants(_SliceBase):
    def _mutated_slice(self, old, new):
        assert old in self.slice_text, f"变异锚缺失: {old!r}"
        return self.slice_text.replace(old, new, 1)  # 切片内首处命中

    def _assert_distinguishes(self, mutated, value, baseline_expected, mutated_expected, rule):
        """区分用例: 变异体在 value 上必须输出 mutated_expected 且与基线相反。"""
        self.assertNotEqual(baseline_expected, mutated_expected,
                            f"{rule} VIOLATION: 基线/变异预测未区分")
        with tempfile.TemporaryDirectory() as td:
            rc, out, err = _compile_and_run(mutated, value, Path(td))
        self.assertEqual(rc, 0, f"{rule} VIOLATION: 变异体编译/运行失败 err={err[:300]}")
        self.assertEqual(out, "1" if mutated_expected else "0",
                         f"{rule} VIOLATION: value={value!r} 变异预测 {mutated_expected}（区分失败=空转变异体）")

    def test_r4_flip_default(self):
        mut = self._mutated_slice("return !(v && v[0] == '0');",
                                  "return (v && v[0] == '0');")
        self._assert_distinguishes(mut, None, True, False, "R-X43-M1")

    def test_r4_char0_to_1(self):
        mut = self._mutated_slice("v[0] == '0'", "v[0] == '1'")
        self._assert_distinguishes(mut, "0", False, True, "R-X43-M2")

    def test_r4_tail_strict(self):
        mut = self._mutated_slice("return !(v && v[0] == '0');",
                                  "return !(v && v[0] == '0' && v[1] == '\\0');")
        self._assert_distinguishes(mut, "00", False, True, "R-X43-M3")

    def test_r4_stripped_getenv_must_fail_compile(self):
        mut = self._mutated_slice(GETENV_LINE, "const char* v = nullptr;")
        with tempfile.TemporaryDirectory() as td:
            src = ("#include <cstdlib>\n#include <cstdio>\nint main() {\n"
                   + mut + "\n    std::printf(\"%d\\n\", permute_experts ? 1 : 0);\n    return 0;\n}\n")
            cpp = Path(td) / "stripped.cpp"
            cpp.write_text(src, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++17", "-O0", "-o", str(Path(td) / "x"), str(cpp)],
                capture_output=True, text=True, timeout=120,
            )
        # getenv 行被剥离后 v 恒 nullptr → 编译虽过但语义恒 True；用 unset 区分即红。
        # 若编译本身失败也算红。此处显式断言「剥离后 unset 语义 ≠ 基线期望」。
        if comp.returncode == 0:
            with tempfile.TemporaryDirectory() as td:
                rc, out, err = _compile_and_run(mut, "0", Path(td))
            self.assertNotEqual(out, "0",
                                "R-X43-M4 VIOLATION: 剥离 getenv 后语义未变（空转变异体）")
        else:
            self.assertNotEqual(comp.returncode, 0,
                                "R-X43-M4 VIOLATION: 剥离后编译错误未如期出现")


if __name__ == "__main__":
    unittest.main(verbosity=2)
