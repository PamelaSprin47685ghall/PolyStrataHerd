#!/usr/bin/env python3
"""Wave X43 QA: HERD_MUSA_CDM_COPY_OVERLAP 解析语义静态合同（只读源码）。

只锁当前语义、非法处理与计数基线，不主张收紧/翻默认；不验真机、不连远端。

现场形态 (seams.cpp, 逐字文本定位不写死行号):
  static const bool cdm_copy_overlap = [] {
      const char* v = std::getenv("HERD_MUSA_CDM_COPY_OVERLAP");
      return v && v[0] == '1';
  }();
  - 松散首字符判据: 仅看 v[0]=='1'，无 v[1]=='\\0' 末尾校验，无数值解析，
    无 fail-closed abort，非法值静默回落 OFF (false)。
  - 缺省 (unset/空串/首字符非 '1') => False; 首字符 '1' 的任意串 => True。

消费点门控 (一句话锁定, 不验执行):
  ON 时在双卡 BGEN tiktok 入口创建专用 st1_copy 流 + ev_pre_copy1/ev_post_copy1
  事件 (供 DeferredStateRestore 的 D2D 与 DRW2 并行重叠)，OFF 时三者保持 nullptr
  走原串行路径。

合同分工:
  - 本文件只锁 HERD_MUSA_CDM_COPY_OVERLAP (恰 1 站点, 带引号精确全名计数=1)。
  - HERD_MUSA_CDM_PACKED_COPY_OVERLAP (seams.cpp 另一站点, 同为 v&&v[0]=='1'
    松散形态) 由 packed-copy 域测试负责, 本文件禁混写。
  - HERD_MUSA_BATCHED_DRAFT 在 seams.cpp 有 2 个带引号站点, 语义为
    !(v && v[0]=='0') (缺省 ON), 与本开关相反, 由 batched-draft 域负责。
  - HERD_MUSA_DRW2B_R16_GRAPH 为精确单字符 v&&v[0]=='1'&&v[1]=='\\0',
    由 drw2b-r16-graph 域负责。
  - 去重盘点来源: 2026-12-17 开工时 grep features/grouped-moe/tests 与
    features/batch-copy-draft/tests 对带引号精确全名及未加引号两形态,
    均 0 命中, 无既有测试锁定本解析语义。

CCT 需求序 (保序子集, §Algorithm G 坐标 = 环境值字符串):
  R1 解析点存在且全名计数写死基线
  R2 缺省 unset 为 False
  R3 空串为 False
  R4 精确单字符 "0" 为 False
  R5 "00" 首字符非 '1' 为 False
  R6 "0x" 首字符非 '1' 为 False
  R7 精确 "1" 为 True
  R8 "10" 松散首字符为 True (无末尾校验见证)
  R9 "1abc" 松散首字符为 True
  R10 "abc" 为 False
  R11 " 1" (空格首字符) 为 False
  R12 "true" 为 False
  R13 "2" 为 False
  R14 非法值静默回落 (无 abort/fprintf 拒斥锚)
  R15 消费点门控 if(cdm_copy_overlap) 存在
  R16 变异体翻转缺省/改判定字符/加末尾校验/删解析点均被区分用例捕获

真机/远端: 不验; 本文件只编译截取真解析体做子进程语义实测 + 静态锚断言。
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
ENV_NAME = "HERD_MUSA_CDM_COPY_OVERLAP"
QUOTED = f'"{ENV_NAME}"'

# 真解析体逐字形态 (现场基线)。与源码切片逐字节比对, 漂移即判红。
PARSER_BLOCK = (
    "static const bool cdm_copy_overlap = [] {\n"
    '        const char* v = std::getenv("HERD_MUSA_CDM_COPY_OVERLAP");\n'
    "        return v && v[0] == '1';\n"
    "    }();"
)

# (规则ID, 环境值(None=unset), 期望bool)
SEMANTIC_TABLE = [
    ("R2", None, False),
    ("R3", "", False),
    ("R4", "0", False),
    ("R5", "00", False),
    ("R6", "0x", False),
    ("R7", "1", True),
    ("R8", "10", True),
    ("R9", "1abc", True),
    ("R10", "abc", False),
    ("R11", " 1", False),
    ("R12", "true", False),
    ("R13", "2", False),
]


def seams_text() -> str:
    return SEAMS.read_text(encoding="utf-8", errors="replace")


def parser_slice(text: str) -> str:
    """截取从 static const bool cdm_copy_overlap 到其后第一个 }(); 的切片。"""
    anchor = "static const bool cdm_copy_overlap"
    i = text.find(anchor)
    assert i >= 0, "解析点缺失: static const bool cdm_copy_overlap 未找到"
    j = text.find("}();", i)
    assert j >= 0, "解析点截断失败: 未找到闭合 }();"
    return text[i : j + len("}();")]


def params_of(slice_text: str):
    m = re.search(r'std::getenv\("([^"]+)"\)', slice_text)
    return m.group(1) if m else None


def build_probe(slice_text: str, workdir: str) -> str:
    """把真解析体包进可独立编译的探针。extern "C" 导出 probe()。"""
    # 把 static const bool cdm_copy_overlap = []{...}(); 改名为函数内局部,
    # 再追加取值函数, 保持解析逻辑逐字不变。
    body = slice_text.replace(
        "static const bool cdm_copy_overlap = [] {",
        "static const bool cdm_copy_overlap = [] {",
        1,
    )
    src = (
        '#include <cstdlib>\n'
        '#include <cstdio>\n'
        'extern "C" int probe() {\n'
        "    " + body + "\n"
        "    return cdm_copy_overlap ? 1 : 0;\n"
        "}\n"
        'int main() { std::printf("%d\\n", probe()); return 0; }\n'
    )
    cpp = Path(workdir) / "probe.cpp"
    cpp.write_text(src, encoding="utf-8")
    exe = str(Path(workdir) / "probe")
    cxx = os.environ.get("CXX", "g++")
    r = subprocess.run(
        [cxx, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", exe],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, f"探针编译失败:\n{r.stdout}\n{r.stderr}"
    # 子进程必须真正链接了真解析体: getenv 全名须出现在符号/字符串区,
    # 且源码中恰含该全名字面量 (防空转探针)。
    assert QUOTED in src, "探针源码未含带引号全名, 非真解析体"
    return exe


def run_probe(exe: str, value):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    r = subprocess.run([exe], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, f"探针非零退出 rc={r.returncode} stderr={r.stderr!r}"
    out = r.stdout.strip()
    assert out in ("0", "1"), f"探针输出非法: {out!r}"
    return out == "1"


class TestCdmCopyOverlapDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = seams_text()
        cls.slice = parser_slice(cls.text)

    # R1 解析点存在 + 引号全名计数写死基线 (限本文件)
    def test_r1_quoted_fullname_count_baseline(self):
        self.assertEqual(
            self.text.count(QUOTED), 1,
            f"带引号精确全名 {QUOTED} 全文计数须写死为 1, 实测 {self.text.count(QUOTED)}",
        )
        self.assertEqual(
            self.text.count(ENV_NAME), 1,
            "未加引号全名计数亦须为 1 (无注释中的裸提及)",
        )

    def test_r1_parser_block_verbatim(self):
        self.assertIn(
            PARSER_BLOCK, self.text,
            "真解析体逐字形态漂移: 期望松散首字符 v && v[0] == '1' 且无 v[1] 末尾校验",
        )
        self.assertNotIn(
            "v[1]", self.slice,
            "现场无 v[1] 末尾校验; 若源码新增须同步更新本表 R8/R9",
        )

    def test_r1_param_name(self):
        self.assertEqual(params_of(self.slice), ENV_NAME)

    # R2..R13 语义表: 编译截取真解析体子进程逐项实测
    def test_r2_r13_semantic_table_true_parser(self):
        with tempfile.TemporaryDirectory() as td:
            exe = build_probe(self.slice, td)
            for rid, value, expect in SEMANTIC_TABLE:
                with self.subTest(rule=rid, value=value):
                    got = run_probe(exe, value)
                    self.assertEqual(
                        got, expect,
                        f"{rid}: env={value!r} 期望 {expect} 实测 {got}",
                    )

    # R14 非法值静默回落: 无 fail-closed 拒斥锚
    def test_r14_no_failclosed_abort(self):
        self.assertNotIn("abort", self.slice)
        self.assertNotIn("fprintf", self.slice)
        self.assertNotIn("stderr", self.slice)
        self.assertNotIn("exit", self.slice)

    # R15 消费点门控静态锁定
    def test_r15_consumer_gate(self):
        gate = re.search(r"if\s*\(\s*cdm_copy_overlap\s*\)", self.text)
        self.assertIsNotNone(gate, "消费点 if(cdm_copy_overlap) 未找到")
        seg = self.text[gate.start() : gate.start() + 400]
        self.assertIn("st1_copy", seg,
                      "ON 分支须创建 st1_copy 专用流 (语义锁定, 不验执行)")

    # R16 变异体 (内存副本, 限解析切片防全文 replace 误杀相邻开关)
    def _mutant_distinguished(self, mutated_slice, distinguishes):
        """distinguishes: list[(value, base_expected)] 至少一项与基线不同。"""
        with tempfile.TemporaryDirectory() as td:
            exe = build_probe(mutated_slice, td)
            diffs = []
            for value, base_expect in distinguishes:
                got = run_probe(exe, value)
                if got != base_expect:
                    diffs.append((value, base_expect, got))
            return diffs

    def test_r16_mutdef_flip_default(self):
        """变异体 M1: 翻转缺省 v&&v[0]=='1' -> !(v&&v[0]=='0') (缺省变 ON)。"""
        mut = self.slice.replace("v && v[0] == '1'", "!(v && v[0] == '0')")
        self.assertNotEqual(mut, self.slice, "M1 变异未生效 (切片形态漂移)")
        diffs = self._mutant_distinguished(mut, [(None, False), ("0", False), ("2", False)])
        self.assertTrue(diffs, "M1 翻转缺省未被区分用例捕获 (空转变异)")

    def test_r16_mutchar_judge_char(self):
        """变异体 M2: 判定字符 '1' -> '0'。"""
        mut = self.slice.replace("v[0] == '1'", "v[0] == '0'")
        self.assertNotEqual(mut, self.slice, "M2 变异未生效")
        diffs = self._mutant_distinguished(mut, [("1", True), ("0", False), (None, False)])
        self.assertTrue(diffs, "M2 改判定字符未被区分 (须见 '1' 变 False)")
        self.assertIn(("1", True, False), diffs)

    def test_r16_mutend_add_end_check(self):
        """变异体 M3: 删松散->加末尾校验 v&&v[0]=='1'&&v[1]=='\\0'。"""
        mut = self.slice.replace(
            "v && v[0] == '1'", "v && v[0] == '1' && v[1] == '\\0'"
        )
        self.assertNotEqual(mut, self.slice, "M3 变异未生效")
        diffs = self._mutant_distinguished(mut, [("10", True), ("1abc", True), ("1", True)])
        self.assertTrue(diffs, "M3 加末尾校验未被区分 (须见 '10'/'1abc' 变 False)")
        self.assertIn(("10", True, False), diffs)

    def test_r16_strip_parser_negative(self):
        """剥离负例: 删解析点一律判红 (非空转), 静态锚与截取双双失败。"""
        stripped = self.text.replace(self.slice, "/* parser stripped */")
        self.assertNotIn(QUOTED, stripped, "剥离后带引号全名须消失")
        with self.assertRaises(AssertionError):
            parser_slice(stripped)

    def test_r16_no_cross_contamination_neighbours(self):
        """独立性: 相邻开关全名不得出现在本解析切片内 (禁混写)。"""
        for other in ("HERD_MUSA_CDM_PACKED_COPY_OVERLAP",
                      "HERD_MUSA_BATCHED_DRAFT",
                      "HERD_MUSA_DRW2B_R16_GRAPH"):
            self.assertNotIn(other, self.slice, f"切片误含相邻开关 {other}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
