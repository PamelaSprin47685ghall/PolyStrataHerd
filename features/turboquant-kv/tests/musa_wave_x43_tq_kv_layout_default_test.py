"""Wave X43：`HERD_TQ_KV` 布局解析合同（seams_cuda.cpp `preflight()`）。

分工与边界（只锁当前语义，不主张增删布局、不翻转默认）：
- 被测真体：`features/turboquant-kv/src/seams_cuda.cpp:634` 的 `preflight()` 中
  `HERD_TQ_KV` 解析切片（:635-646，2026-12-17 现场 grep 复核）。测试以编译截取
  的真解析切片（仅 `KvLayout`/`layout_name` 替身对齐
  `features/kv-runtime/include/herd_kv/kv_extension.hpp:68` 数值枚举）子进程
  逐项执行 CCT 语义表，禁止手写复刻冒充真体。
- 当前锁定语义：
  R1 缺省：未设或 "" -> `layout_name="none"` -> `KvLayout::native`；
  R2 合法枚举（`std::strcmp` 大小写敏感，分支源码序）：
     "none"->native(0) / "turbo3v"->turbo3v(1) / "turbo4k3v"->turbo4k3v(2) /
     "saw4k4v"->saw4k4v(3) / "q4kv"->q4kv(5) / "turbo4v"->turbo4v(4)；
     注意非法文案 `(expected ...)` 的书写序为
     `none|turbo3v|turbo4k3v|saw4k4v|turbo4v|q4kv`（turbo4v 与 q4kv 互换，
     仅文案序，不影响映射语义）；
  R3 非法值：具名 `fprintf(stderr, "turboquant-kv: invalid HERD_TQ_KV='%s' ...")`
     后紧跟 `std::abort()`（fail-closed）；
  R4 顺序：解析切片（含 abort）位于 `bh::add(registry)`(:658) 及任何 seam 安装
     之前，非法值在安装前 abort；
  R5 门控：`register_seams()`(:4462-4463) `layout==KvLayout::native` 返回 0，
     即 none 时 0 seam、上游 q8_0 路径不变；
  R6 计数基线：本文件全文 `std::getenv("HERD_TQ_KV")` 恰 1 处（解析切片内）。
- 与既有覆盖分工（2026-12-17 精读定性）：
  * `features/grouped-moe/tests/musa_wave_m2_hardening_test.py:1098` 仅以
    `tq_active=False` 模拟语义注释 HERD_TQ_KV unset 场景，不编译真解析体、
    不枚举合法值、不测非法 abort；
  * `features/turboquant-kv/tests/rocm_wave_r1a_qsa_fp16_test.py:1369-1377`
    为 ROCm fixture 手写复刻（`TqKv` 仅 4 值、文案无值回显、缺 q4kv/turbo4v），
    非被测 `seams_cuda.cpp` 真体；
  * `features/turboquant-kv/tests/musa_wave_x5b_qsa_fp16_seams_test.py:1073`
    仅 fixture 字符串含 getenv 行，无语义执行。
  本域补真解析体语义表（全枚举）、翻转变异体与计数基线。
- 独立性：本 env 名无 `MUSA_` 中缀。相邻开关 `HERD_MUSA_QSA_FP16_KV`
  （`q4_fp16_kv_env_enabled()`:620，交叉门要求 saw4k4v）、`HERD_SEAM_TRACE`、
  `HERD_HACHI_MIN_KEYS` 均独立，不在本域语义内（仅注明 QSA_FP16 交叉门依赖
  saw4k4v，交叉门语义不在本域）。只读 `seams_cuda.cpp`，不读
  `features/grouped-moe/src/seams.cpp`。
- 不验真机、不主张增删 `HERD_TQ_KV` 合法布局值或翻转默认布局。
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_FILE = Path(__file__).resolve()
REPO_ROOT = TEST_FILE.parents[3]
SRC = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"

GETENV_ANCHOR = 'layout_name = std::getenv("HERD_TQ_KV");'
DEFAULT_ANCHOR = 'if (!layout_name || !*layout_name) layout_name = "none";'
# 分支源码序（现场 :637-642 逐字形态）；数值为 kv_extension.hpp:68 枚举序。
ENUM_LINES = [
    ('if (!std::strcmp(layout_name, "none")) layout = KvLayout::native;', 0),
    ('else if (!std::strcmp(layout_name, "turbo3v")) layout = KvLayout::turbo3v;', 1),
    ('else if (!std::strcmp(layout_name, "turbo4k3v")) layout = KvLayout::turbo4k3v;', 2),
    ('else if (!std::strcmp(layout_name, "saw4k4v")) layout = KvLayout::saw4k4v;', 3),
    ('else if (!std::strcmp(layout_name, "q4kv")) layout = KvLayout::q4kv;', 5),
    ('else if (!std::strcmp(layout_name, "turbo4v")) layout = KvLayout::turbo4v;', 4),
]
fprintf_ANCHOR = (
    'std::fprintf(stderr, "turboquant-kv: invalid HERD_TQ_KV=\'%s\' '
    '(expected none|turbo3v|turbo4k3v|saw4k4v|turbo4v|q4kv)\\n", layout_name);'
)
ABORT_ANCHOR = "std::abort();"
REGISTER_GATE = "int register_seams() {\n    if (layout == KvLayout::native) return 0;"

# CCT 语义轴：env 值 x 期望 (layout_code, layout_name, 是否 abort)。
# 合法枚举清单为当前锁定语义（2026-12-17 现场六值），逐项实测。
LEGAL_CASES = [
    # (env 值 None=unset, 期望 layout 数值, 期望 layout_name)
    (None, 0, "none"),        # R1 未设 -> none/native
    ("", 0, "none"),          # R1 空串 -> none/native
    ("none", 0, "none"),      # R2 none -> native
    ("turbo3v", 1, "turbo3v"),
    ("turbo4k3v", 2, "turbo4k3v"),
    ("saw4k4v", 3, "saw4k4v"),
    ("q4kv", 5, "q4kv"),
    ("turbo4v", 4, "turbo4v"),
]
ILLEGAL_CASES = [
    "bogus",        # 未知串
    "TURBO3V",      # 大写（strcmp 大小写敏感）
    " turbo3v",     # 前导空格
    "turbo3v ",     # 尾随空格
    "saw4k4V",      # 大小写混写
    "turbo3",       # 前缀截断
]

HARNESS_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
enum class KvLayout : unsigned {
    native = 0, turbo3v = 1, turbo4k3v = 2, saw4k4v = 3, turbo4v = 4, q4kv = 5
};
static KvLayout layout = KvLayout::native;
static const char* layout_name = nullptr;
static void parse_tq_kv() {
@SLICE@
}
int main() {
    parse_tq_kv();
    std::printf("layout_name=%s layout=%u\n",
                layout_name ? layout_name : "(null)",
                static_cast<unsigned>(layout));
    return 0;
}
"""


def read_src() -> str:
    return SRC.read_text(encoding="utf-8")


def extract_slice(text: str) -> str:
    """截取 preflight 内 HERD_TQ_KV 解析切片（getenv 行至 else-abort 块闭合）。

    边界：起点 `    layout_name = std::getenv("HERD_TQ_KV");`；
    终点非法 fprintf 行之后第一个 else 块闭合 `\\n    }`（不依赖 abort 行，
    使删 abort 变异体仍可截取编译、由 R3 语义判红而非截取失败误报）。
    存根清单：`KvLayout`/`layout_name` 替身与其余代码无依赖（切片内仅
    getenv/strcmp/fprintf/abort 与两布尔量赋值）。
    """
    start = text.index("    " + GETENV_ANCHOR)
    fpos = text.index(fprintf_ANCHOR, start)
    close = text.index("\n    }", fpos) + len("\n    }")
    return text[start:close]


def compile_harness(slice_text: str, workdir: Path) -> Path:
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("缺少 g++/c++，无法编译真解析切片（合同测试拒绝静默跳过）")
    cpp = workdir / "tq_kv_harness.cpp"
    exe = workdir / "tq_kv_harness"
    cpp.write_text(HARNESS_TEMPLATE.replace("@SLICE@", slice_text), encoding="utf-8")
    proc = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
         str(cpp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"真解析切片编译失败:\n{proc.stderr[-2000:]}")
    return exe


def run_harness(exe: Path, value) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("HERD_TQ_KV", None)
    if value is not None:
        env["HERD_TQ_KV"] = value
    return subprocess.run(
        [str(exe)], capture_output=True, text=True, env=env, timeout=30,
    )


def evaluate(text: str, workdir: Path, full: bool = True) -> list:
    """评估器：静态锚 + 真切片编译执行，返回违规规则 ID 列表。"""
    violations: list = []
    # R6 计数基线 + R1 getenv 锚（精确 env 名；兄弟开关 env 名不同不计入）。
    if text.count('std::getenv("HERD_TQ_KV")') != 1:
        violations.append("R6_COUNT_BASELINE")
    if GETENV_ANCHOR not in text:
        violations.append("R1_ANCHOR_GETENV")
        return violations
    if DEFAULT_ANCHOR not in text:
        violations.append("R1_DEFAULT_NONE")
    for line, _code in ENUM_LINES:
        if line not in text:
            violations.append("R2_ENUM_MAP")
            break
    # R3 非法形态：具名 fprintf（含变量名）后 abort，顺序写死。
    fpos = text.find(fprintf_ANCHOR)
    apos = text.find(ABORT_ANCHOR, fpos) if fpos >= 0 else -1
    if fpos < 0 or apos < 0 or text[fpos + len(fprintf_ANCHOR):apos].strip() != "":
        violations.append("R3_ILLEGAL_ABORT")
    # 切片完整性（剥离负例在此判红）。
    try:
        slice_text = extract_slice(text)
    except ValueError:
        violations.append("R1_ANCHOR_GETENV")
        return violations
    if slice_text.count("std::strcmp(layout_name,") != 6:
        violations.append("R2_ENUM_MAP")
    # R4 fail-closed 顺序：切片终点须在 bh::add(registry) 之前（仅对真源码
    # 文本有意义，副本文本同样以锚序判定）。
    try:
        if text.index(GETENV_ANCHOR) > text.index("bh::add(registry)"):
            violations.append("R4_FAILCLOSED_ORDER")
    except ValueError:
        violations.append("R4_FAILCLOSED_ORDER")
    # 语义表实测。
    try:
        exe = compile_harness(slice_text, workdir)
    except RuntimeError:
        violations.append("R3_ILLEGAL_ABORT")
        return violations
    legal = LEGAL_CASES if full else [c for c in LEGAL_CASES if c[0] in (None, "", "saw4k4v")]
    illegal = ILLEGAL_CASES if full else ["bogus"]
    for value, code, name in legal:
        proc = run_harness(exe, value)
        m = re.search(r"layout_name=(\S+) layout=(\d+)", proc.stdout)
        if proc.returncode != 0 or not m or int(m.group(2)) != code or m.group(1) != name:
            violations.append("R1_DEFAULT_NONE" if value in (None, "") else "R2_ENUM_MAP")
            break
    for value in illegal:
        proc = run_harness(exe, value)
        expect = f"turboquant-kv: invalid HERD_TQ_KV='{value}'"
        if proc.returncode != -signal.SIGABRT or expect not in proc.stderr:
            violations.append("R3_ILLEGAL_ABORT")
            break
    return violations


def line_of(text: str, anchor: str) -> int:
    return text[: text.index(anchor)].count("\n") + 1


class TqKvLayoutDefaultStaticTest(unittest.TestCase):
    """静态锚：解析点、枚举逐字形态、非法形态、门控、顺序与计数基线。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read_src()

    def test_r1_parse_site_and_default(self) -> None:
        # preflight 签名 :634 之后、首行 getenv :635（2026-12-17 grep 锁定）。
        self.assertEqual(line_of(self.src, "void preflight() {"), 634)
        self.assertEqual(line_of(self.src, GETENV_ANCHOR), 635)
        self.assertIn(DEFAULT_ANCHOR, self.src)
        self.assertLess(line_of(self.src, GETENV_ANCHOR),
                        line_of(self.src, 'if (!std::strcmp(layout_name, "none"))'))

    def test_r2_enum_lines_verbatim(self) -> None:
        # 六合法分支逐字形态（物理源码序 none/turbo3v/turbo4k3v/saw4k4v/q4kv/turbo4v）。
        for line, _code in ENUM_LINES:
            self.assertIn(line, self.src)
        slice_text = extract_slice(self.src)
        self.assertEqual(slice_text.count("std::strcmp(layout_name,"), 6)

    def test_r3_illegal_fprintf_then_abort(self) -> None:
        self.assertIn(fprintf_ANCHOR, self.src)
        fpos = self.src.index(fprintf_ANCHOR)
        apos = self.src.index(ABORT_ANCHOR, fpos)
        # fprintf 与紧随其后的 abort 中间无别的语句（相邻两行）。
        between = self.src[fpos + len(fprintf_ANCHOR):apos]
        self.assertEqual(between.strip(), "")
        self.assertLess(apos, fpos + 400)

    def test_r4_failclosed_before_registration(self) -> None:
        # 切片（至 abort 块闭合）整体在 bh::add(registry) 与 seam 安装之前。
        slice_end = self.src.index(GETENV_ANCHOR) + len(extract_slice(self.src))
        self.assertLess(slice_end, self.src.index("bh::add(registry)"))
        self.assertLess(self.src.index(GETENV_ANCHOR),
                        self.src.index("bh::add(registry)"))

    def test_r5_register_seams_native_gate(self) -> None:
        # none -> register_seams 返回 0（0 seam、上游 q8_0 语义不变）。
        self.assertIn(REGISTER_GATE, self.src)

    def test_r6_getenv_count_baseline(self) -> None:
        # 精确字符串全文计数写死基线 1（限本文件直读）；切片外为 0，
        # 区别于 HERD_MUSA_QSA_FP16_KV 等兄弟开关（不同 env 名不混计）。
        self.assertEqual(self.src.count('std::getenv("HERD_TQ_KV")'), 1)
        rest = self.src.replace(extract_slice(self.src), "", 1)
        self.assertEqual(rest.count('std::getenv("HERD_TQ_KV")'), 0)
        # 独立性注脚：交叉门 env 在另一函数独立行读取（不混写）。
        self.assertIn('std::getenv("HERD_MUSA_QSA_FP16_KV")',
                      self.src)
        self.assertNotIn("HERD_MUSA_QSA_FP16_KV", extract_slice(self.src))


class TqKvLayoutDefaultCctTest(unittest.TestCase):
    """CCT 语义表：真切片子进程逐项实测（合法枚举清单为当前锁定语义）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read_src()
        cls.slice_text = extract_slice(cls.src)

    def test_semantic_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(self.slice_text, Path(td))
            for value, code, name in LEGAL_CASES:
                with self.subTest(case=f"legal env={value!r}"):
                    proc = run_harness(exe, value)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    m = re.search(r"layout_name=(\S+) layout=(\d+)", proc.stdout)
                    self.assertIsNotNone(m, proc.stdout)
                    self.assertEqual(m.group(1), name)
                    self.assertEqual(int(m.group(2)), code)
            for value in ILLEGAL_CASES:
                with self.subTest(case=f"illegal env={value!r}"):
                    proc = run_harness(exe, value)
                    # 非法值以退出信号断言 abort 且具名 stderr（含值回显）。
                    self.assertEqual(proc.returncode, -signal.SIGABRT)
                    self.assertIn(
                        f"turboquant-kv: invalid HERD_TQ_KV='{value}' "
                        "(expected none|turbo3v|turbo4k3v|saw4k4v|turbo4v|q4kv)",
                        proc.stderr,
                    )
                    self.assertEqual(proc.stdout.strip(), "")


class TqKvLayoutDefaultMutantTest(unittest.TestCase):
    """变异体（内存副本、限解析切片）：逐个须被评估器判红且规则 ID 正确。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read_src()
        cls.slice_text = extract_slice(cls.src)

    def _eval(self, text: str) -> list:
        with tempfile.TemporaryDirectory() as td:
            return evaluate(text, Path(td), full=False)

    def test_m1_flip_default_none_to_saw4k4v(self) -> None:
        # M1_R1 翻转缺省：none -> saw4k4v，unset/"" 用例判红。
        self.assertEqual(self.slice_text.count('layout_name = "none";'), 1)
        mutant = self.src.replace(
            self.slice_text,
            self.slice_text.replace('layout_name = "none";',
                                    'layout_name = "saw4k4v";'),
            1,
        )
        self.assertIn("R1_DEFAULT_NONE", self._eval(mutant))

    def test_m2_delete_abort_branch(self) -> None:
        # M2_R3 删 abort：非法值不再 abort（exit 0 继续往下），R3 判红。
        self.assertEqual(self.slice_text.count("        std::abort();\n"), 1)
        mutant = self.src.replace(
            self.slice_text,
            self.slice_text.replace("        std::abort();\n", ""),
            1,
        )
        self.assertIn("R3_ILLEGAL_ABORT", self._eval(mutant))

    def test_m3_delete_saw4k4v_enum_branch(self) -> None:
        # M3_R2 删一个合法枚举支（saw4k4v）：该值落入非法 abort，R2 判红。
        line = '    else if (!std::strcmp(layout_name, "saw4k4v")) layout = KvLayout::saw4k4v;\n'
        self.assertIn(line, self.src)
        mutant = self.src.replace(line, "", 1)
        self.assertIn("R2_ENUM_MAP", self._eval(mutant))

    def test_m4_strip_parse_site_negative_control(self) -> None:
        # M4_R1 剥离负例：删整个解析切片后评估器非空转（锚/计数判红）。
        mutant = self.src.replace(self.slice_text, "", 1)
        violations = self._eval(mutant)
        self.assertTrue(violations)
        self.assertIn("R1_ANCHOR_GETENV", violations)


if __name__ == "__main__":
    unittest.main(verbosity=2)
