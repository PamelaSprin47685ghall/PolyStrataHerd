#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_TP2_WIRE current-semantics static contract (QA only).

现场定位 (2026-12-17 复核，以 grep/read 为准):
  - 解析点不在任务预设的 musa_sym_tp2.hip，而在同目录 musa_tp2.hip
    的 tp2_init_runtime() 内 (std::getenv 带引号精确全名仅 1 处)。
  - 结构体缺省 Tp2Runtime::wire_mode = Tp2WireMode::kInt8。
  - 判定形态: 精确 strcmp 全串相等枚举
      "int4"/"wht4" -> kWhtInt4, "fp16" -> kFp16, 其余一切 -> kInt8。
    无 w[0]/w[1] 首字符或末尾校验，无 abort，无具名 stderr 拒绝:
    非法/近失格值静默回落 kInt8 (与 unset、与字面 "int8" 返回值同格，
    须靠静态分支锚区分，这正是本表要锁的碰撞)。
  - 本测试只锁当前语义、计数基线与数值表; 不验真机执行，不主张
    收紧校验、翻转缺省或新增合法值。

分工: HERD_MUSA_TP2 (使能开关)、HERD_MUSA_TP2_DENSE、
HERD_MUSA_SYM_TP2 (fail-closed, 见 musa_wave_cdm10b_sym_tp2_test.py)
各有独立 env 名与域; 本文件只管 HERD_MUSA_TP2_WIRE 一项。
盘点来源: env 缺口盘点 ZERO 组; 既有提及仅 musa_tp2.hip 解析行与
musa_tp2.hpp 注释行，tests/ 内此前无带引号精确名断言。

被测文件只读: features/grouped-moe/src/musa_tp2.hip (+ 头文件枚举)。
变异只限内存中的解析切片副本，禁止全文 replace 误伤兄弟开关。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src" / "musa_tp2.hip"
HPP = HERE.parent / "src" / "musa_tp2.hpp"

ENV_NAME = "HERD_MUSA_TP2_WIRE"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_TP2_WIRE")'

# kInt8=0 / kWhtInt4=1 / kFp16=2 (musa_tp2.hpp enum class Tp2WireMode)
K_INT8, K_WHT_INT4, K_FP16 = 0, 1, 2


def extract_parse_block(text: str) -> tuple[str, int]:
    """Extract the getenv block starting at the anchor line by brace depth."""
    lines = text.splitlines()
    idx = next(i for i, ln in enumerate(lines) if GETENV_ANCHOR in ln)
    depth, started, out = 0, False, []
    for ln in lines[idx:]:
        out.append(ln)
        stripped = re.sub(r'"(?:\\.|[^"\\])*"', "", ln)
        depth += stripped.count("{") - stripped.count("}")
        if "{" in stripped:
            started = True
        if started and depth == 0:
            break
    return "\n".join(out) + "\n", idx + 1


CASES: list[tuple[str, str | None, int]] = [
    # (label, env value or None=unset, expected int(Tp2WireMode))
    ("unset", None, K_INT8),
    ('""', "", K_INT8),
    ('"0"', "0", K_INT8),
    ('"00"', "00", K_INT8),
    ('"0x"', "0x", K_INT8),
    ('"1"', "1", K_INT8),
    ('"10"', "10", K_INT8),
    ('"1abc"', "1abc", K_INT8),
    ('"abc"', "abc", K_INT8),
    ('" 1"', " 1", K_INT8),
    ('"true"', "true", K_INT8),
    ('"2"', "2", K_INT8),
    # 合法精确枚举字面
    ('"int4"', "int4", K_WHT_INT4),
    ('"wht4"', "wht4", K_WHT_INT4),
    ('"fp16"', "fp16", K_FP16),
    # 无 int8 分支: 落入 else 回落，同 unset 格 (仅静态锚可区分)
    ('"int8"', "int8", K_INT8),
    # 近失格: 大小写/前后缀/截断一律不命中精确 strcmp
    ('"INT4"', "INT4", K_INT8),
    ('"int4x"', "int4x", K_INT8),
    ('" int4"', " int4", K_INT8),
    ('"fp16 "', "fp16 ", K_INT8),
    ('"wht"', "wht", K_INT8),
    ('"fp1"', "fp1", K_INT8),
    ('"in"', "in", K_INT8),
]


class Tp2WireDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8")
        cls.hpp = HPP.read_text(encoding="utf-8")
        cls.block, cls.block_line = extract_parse_block(cls.text)
        cls.block_norm = re.sub(r"\s+", " ", cls.block)
        m = re.search(r"Tp2WireMode wire_mode\s*=\s*Tp2WireMode::(k\w+);", cls.text)
        assert m, "struct default anchor missing"
        cls.struct_default = m.group(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        assert cxx, "no host C++ compiler for slice harness"
        cls.live_exe = cls._compile("live", cls.block, cls.struct_default, cxx)

    @classmethod
    def _compile(cls, name: str, block: str, init_mode: str, cxx: str) -> Path:
        src = Path(cls.tmp.name) / f"{name}.cpp"
        exe = Path(cls.tmp.name) / name
        src.write_text(
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
            "enum class Tp2WireMode : int { kInt8 = 0, kWhtInt4 = 1, kFp16 = 2 };\n"
            f"struct Rt {{ Tp2WireMode wire_mode = Tp2WireMode::{init_mode}; }};\n"
            "static Rt rt_storage;\n"
            "int parse_wire() {\n    auto& rt = rt_storage;\n"
            + block
            + "    return static_cast<int>(rt.wire_mode);\n}\n"
            "int main() { std::printf(\"%d\\n\", parse_wire()); return 0; }\n",
            encoding="utf-8",
        )
        r = subprocess.run(
            [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert r.returncode == 0, f"harness compile failed [{name}]:\n{r.stderr}"
        return exe

    @staticmethod
    def _run(exe: Path, value: str | None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop(ENV_NAME, None)
        if value is not None:
            env[ENV_NAME] = value
        return subprocess.run(
            [str(exe)], env=env, capture_output=True, text=True, timeout=30
        )

    # ---- R1: 解析点与逐字形态 -------------------------------------------
    def test_r1_parse_anchor_and_exact_strcmp_forms(self) -> None:
        rid = "R1_PARSE_ANCHOR"
        self.assertIn(GETENV_ANCHOR, self.text, rid)
        self.assertIn(
            'if (const char* w = std::getenv("HERD_MUSA_TP2_WIRE"))',
            self.block_norm, rid,
        )
        self.assertIn(
            'if (std::strcmp(w, "int4") == 0 || std::strcmp(w, "wht4") == 0) '
            "rt.wire_mode = Tp2WireMode::kWhtInt4;",
            self.block_norm, rid,
        )
        self.assertIn(
            'else if (std::strcmp(w, "fp16") == 0) '
            "rt.wire_mode = Tp2WireMode::kFp16;",
            self.block_norm, rid,
        )
        self.assertIn(
            "else rt.wire_mode = Tp2WireMode::kInt8;", self.block_norm, rid,
        )
        # 判定形态: 精确 strcmp 全串相等，无首字符/尾字符校验
        for bad in ("w[0]", "w[1]", "w[2]"):
            self.assertNotIn(bad, self.block, f"{rid}: unexpected {bad} in slice")

    # ---- R2: 结构体缺省与枚举值 -----------------------------------------
    def test_r2_struct_default_and_enum_values(self) -> None:
        rid = "R2_STRUCT_DEFAULT"
        self.assertIn(
            "Tp2WireMode wire_mode = Tp2WireMode::kInt8;", self.text, rid
        )
        self.assertEqual(self.struct_default, "kInt8", rid)
        for token in ("kInt8 = 0", "kWhtInt4 = 1", "kFp16 = 2"):
            self.assertIn(token, self.hpp, rid)

    # ---- R3: 计数基线与"无具名拒绝"形态 ----------------------------------
    def test_r3_counts_baseline_and_no_named_rejection(self) -> None:
        rid = "R3_COUNTS"
        t = self.text
        self.assertEqual(t.count('"HERD_MUSA_TP2_WIRE"'), 1, rid)
        self.assertEqual(t.count(GETENV_ANCHOR), 1, rid)
        self.assertEqual(t.count('std::strcmp(w, "int4") == 0'), 1, rid)
        self.assertEqual(t.count('std::strcmp(w, "wht4") == 0'), 1, rid)
        self.assertEqual(t.count('std::strcmp(w, "fp16") == 0'), 1, rid)
        self.assertEqual(t.count("else rt.wire_mode = Tp2WireMode::kInt8;"), 1, rid)
        # 解析切片内: 无 abort、无 fprintf 具名拒绝 -> 非法值静默回落
        self.assertNotIn("abort", self.block, rid)
        self.assertNotIn("fprintf", self.block, rid)
        self.assertEqual(self.block.count(ENV_NAME), 1, rid)

    # ---- R4: 编译截取真解析体，CCT 语义表子进程逐项实测 -------------------
    def test_r4_live_semantic_table(self) -> None:
        rid = "R4_SEMANTIC_TABLE"
        for label, value, expected in CASES:
            with self.subTest(rule=rid, case=label):
                r = self._run(self.live_exe, value)
                self.assertEqual(r.returncode, 0, f"{rid}[{label}] rc={r.returncode} stderr={r.stderr!r}")
                self.assertEqual(r.stderr, "", f"{rid}[{label}] unexpected stderr")
                self.assertEqual(
                    r.stdout.strip(), str(expected),
                    f"{rid}[{label}] expected {expected} got {r.stdout.strip()!r}",
                )

    # ---- R5: 消费点门控 (静态锁定，不验执行) ----------------------------
    def test_r5_consumer_gating_dispatch(self) -> None:
        rid = "R5_CONSUMER"
        t = self.text
        # 公共访问器单点返回 rt.wire_mode
        self.assertRegex(
            t, r"Tp2WireMode tp2_wire_mode\(\) noexcept \{\s*return tp2_rt\(\)\.wire_mode;",
            rid,
        )
        # 三处前向入口各快照一次 wm 后分发 (dense/moe 两路 + 一处)
        self.assertEqual(t.count("const Tp2WireMode wm = rt.wire_mode;"), 3, rid)
        self.assertGreaterEqual(t.count("launch_push_compressed(wm,"), 1, rid)
        self.assertGreaterEqual(t.count("launch_unpack_inbox<"), 1, rid)
        # 分发器逐模式落到对应模板核，else 恒为 kInt8
        push0 = t.index("void launch_push_compressed")
        unpack_mark = t.index("void launch_unpack_inbox")
        push_slice = t[push0:unpack_mark]
        end = t.index("\n} // namespace", unpack_mark)
        unpack_slice = t[unpack_mark:end]
        for sl, tag in ((push_slice, "push"), (unpack_slice, "unpack")):
            for mode in ("kFp16", "kWhtInt4", "kInt8"):
                self.assertIn(f"Tp2WireMode::{mode}", sl, f"{rid}[{tag}:{mode}]")
        # 头文件行宽分档与枚举同源 (kFp16=2B/值, kWhtInt4 更小)
        self.assertIn("tp2_wire_row_bytes", self.hpp, rid)

    # ---- R6: 变异体 (内存副本，限解析切片) ------------------------------
    def test_r6_mutants(self) -> None:
        rid = "R6_MUTANTS"
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        assert cxx
        live = {label: int(self._run(self.live_exe, v).stdout.strip())
                for label, v, _ in CASES}

        # M1 翻转缺省: 结构体初值 kInt8 -> kFp16，unset 区分
        exe = self._compile("m1_flip_default", self.block, "kFp16", cxx)
        got = int(self._run(exe, None).stdout.strip())
        self.assertEqual(got, K_FP16, f"{rid}/M1_FLIP_DEFAULT")
        self.assertNotEqual(got, live["unset"], f"{rid}/M1_FLIP_DEFAULT")

        # M2 改判定字面: "int4" -> "int8" (仅切片首处)
        m2_block = self.block.replace('"int4"', '"int8"', 1)
        self.assertNotEqual(m2_block, self.block, f"{rid}/M2 setup")
        exe = self._compile("m2_literal", m2_block, self.struct_default, cxx)
        self.assertEqual(int(self._run(exe, "int4").stdout.strip()), K_INT8,
                         f"{rid}/M2_LITERAL_FLIP")
        self.assertEqual(int(self._run(exe, "int8").stdout.strip()), K_WHT_INT4,
                         f"{rid}/M2_LITERAL_FLIP")
        self.assertNotEqual(int(self._run(exe, "int4").stdout.strip()), live['"int4"'],
                            f"{rid}/M2_LITERAL_FLIP")

        # M3 改回落值: else kInt8 -> kWhtInt4，非法值 "abc" 区分
        m3_block = self.block.replace(
            "else rt.wire_mode = Tp2WireMode::kInt8;",
            "else rt.wire_mode = Tp2WireMode::kWhtInt4;", 1,
        )
        self.assertNotEqual(m3_block, self.block, f"{rid}/M3 setup")
        exe = self._compile("m3_fallback", m3_block, self.struct_default, cxx)
        self.assertEqual(int(self._run(exe, "abc").stdout.strip()), K_WHT_INT4,
                         f"{rid}/M3_FALLBACK_FLIP")
        self.assertEqual(int(self._run(exe, "fp16").stdout.strip()), K_FP16,
                         f"{rid}/M3_FALLBACK_FLIP")

    # ---- R7: 剥离负例 (删解析点后必红，非空转) ---------------------------
    def test_r7_strip_parse_block_negative(self) -> None:
        rid = "R7_STRIP_NEGATIVE"
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        assert cxx
        exe = self._compile(
            "m4_stripped", "    /* parse block stripped by mutant */\n",
            self.struct_default, cxx,
        )
        for value, live_expected in (("int4", K_WHT_INT4), ("fp16", K_FP16)):
            got = int(self._run(exe, value).stdout.strip())
            self.assertEqual(got, K_INT8, f"{rid}[{value}] stripped stays default")
            self.assertNotEqual(got, live_expected, f"{rid}[{value}] must differ from live")


if __name__ == "__main__":
    unittest.main(verbosity=2)
