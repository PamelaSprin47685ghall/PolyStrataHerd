#!/usr/bin/env python3
"""静态合同锁：`HERD_MUSA_QSA_SPLIT_COLDHOT` 解析语义（Wave X43，只锁当前现场）。

本文件只锁当前语义、非法值处理与计数基线，不验真机（不连远端、不加载模型、
不跑 GPU），也不主张收紧该开关或翻转缺省值。与相邻开关无关：
`HERD_MUSA_QSA_SELECTED_COLD16`、`HERD_MUSA_QSA_SPLIT_WAVECAP`、
`HERD_MUSA_QSA_SELECTED_BUCKET` 各有独立合同域，本文件不混写、不引用。

与既有覆盖分工：`musa_wave_o3split_coldhot_test.py` 验 Phase1/Phase2
4-warp 交接与空 split 行为，并兼带一条解析表（8 项，仅断言退出码非零，
无信号/原文顺序/计数基线/解析变异体）；本文件只补解析合同本身——
全 10 项语义表（含 "abc"、" 1"）以编译截取的真解析体逐项实测、abort
信号断言、fprintf/abort 原文顺序锚、全文计数基线与至少 3 个解析变异体。

现场锚（2026-12-17 复核，`features/turboquant-kv/src/attention_overhaul.hip`）：
解析函数 `ov_musa_qsa_split_coldhot_enabled()` 约 :6337，`std::getenv` 约 :6339，
全文精确 getenv 计数 = 1；缺省 OFF（unset -> false），`"0"` -> false，
`"1"` -> true（均要求 `v[1] == '\\0'` 尾随校验），其余值 fail-closed：
具名 stderr 后 `std::abort()`。判定形态为当前锁定语义。

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_split_coldhot_default_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

ENV_NAME = "HERD_MUSA_QSA_SPLIT_COLDHOT"
FN_NAME = "ov_musa_qsa_split_coldhot_enabled"

PROBE_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

@FN@

int main() {
    const bool enabled = ov_musa_qsa_split_coldhot_enabled();
    std::printf("%d\n", enabled ? 1 : 0);
    return 0;
}
"""


def extract_parser_slice(src: str) -> str:
    """截取解析函数切片：从声明到匹配大括号（跳过字符串/字符字面量）。

    变异只作用于此切片副本，禁止对全文 replace（防误杀兄弟开关）。
    """
    m = re.search(r"static\s+inline\s+bool\s+" + FN_NAME + r"\s*\(", src)
    assert m is not None, f"{FN_NAME} missing in {SRC}"
    brace = src.find("{", m.end())
    assert brace != -1
    depth = 0
    i = brace
    in_str = False
    in_char = False
    esc = False
    while i < len(src):
        ch = src[i]
        if esc:
            esc = False
        elif ch == "\\" and (in_str or in_char):
            esc = True
        elif in_str:
            if ch == '"':
                in_str = False
        elif in_char:
            if ch == "'":
                in_char = False
        elif ch == '"':
            in_str = True
        elif ch == "'":
            in_char = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start():i + 1]
        i += 1
    raise AssertionError(f"{FN_NAME} braced block unterminated")


def anchor_ok(slice_text: str) -> bool:
    """解析原文锚（顺序敏感）：getenv -> '0' 分支 -> '1' 分支 -> fprintf -> abort。"""
    checks = [
        f'std::getenv("{ENV_NAME}")',
        r"if (!v || (v[0] == '0' && v[1] == '\0')) return false;",
        r"if (v[0] == '1' && v[1] == '\0') return true;",
        "std::fprintf(stderr,",
        f"[herd-musa] invalid {ENV_NAME}='%s' ",
        "(expected 1|0); refusing to guess\\n\"",
        "std::abort();",
    ]
    pos = -1
    for needle in checks:
        idx = slice_text.find(needle)
        if idx == -1 or idx < pos:
            return False
        pos = idx
    return True


def build_probe(slice_text: str, work: pathlib.Path, exe_name: str) -> pathlib.Path:
    cpp = PROBE_TEMPLATE.replace("@FN@", slice_text)
    exe = work / exe_name
    build = subprocess.run(
        ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
        input=cpp, text=True, capture_output=True, timeout=30,
    )
    assert build.returncode == 0, f"probe compile failed:\n{build.stderr}"
    return exe


def run_env(exe: pathlib.Path, value: str | None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
    if value is not None:
        env[ENV_NAME] = value
    return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)


class QsaSplitColdhotDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC.read_text(encoding="utf-8")
        cls.slice_text = extract_parser_slice(cls.raw_src)

    # R1: 解析点原文锚 + 顺序 + 全文计数基线
    def test_r1_parser_anchor_order_and_counts(self) -> None:
        self.assertTrue(
            anchor_ok(self.slice_text),
            "RULE_R1_ANCHOR: getenv/双分支/fprintf/abort 原文锚或顺序与锁定形态不符",
        )
        self.assertEqual(
            self.raw_src.count(f'std::getenv("{ENV_NAME}")'), 1,
            "RULE_R1_COUNT_GETENV: 精确 getenv 全文计数基线应为 1（限本文件）",
        )
        # 函数名全文出现 2 次：声明 1 + 调用点 1。
        self.assertEqual(
            self.raw_src.count(FN_NAME), 2,
            "RULE_R1_COUNT_FN: 解析函数名全文计数基线应为 2（声明+消费点）",
        )

    # R2: 语义表（编译截取真解析体逐项实测）；判定形态为当前锁定语义。
    # fail-closed：非法值断言信号 SIGABRT + 具名 stderr（含变量名与值回显）。
    def test_r2_semantic_table_compiled(self) -> None:
        cases = [
            # (env 值, 期望 stdout 或 None 表示 abort, 期望 abort 时 stderr 子串)
            (None, "0", None),          # unset -> 缺省 OFF
            ("", None, "''"),           # 空串 -> abort
            ("0", "0", None),           # "0"（v[1]=='\\0'）-> false
            ("1", "1", None),           # "1"（v[1]=='\\0'）-> true
            ("2", None, "'2'"),         # 非法数字 -> abort
            ("10", None, "'10'"),       # 首字符对、尾随校验失败 -> abort
            ("01", None, "'01'"),       # -> abort
            ("abc", None, "'abc'"),     # -> abort
            (" 1", None, "' 1'"),       # 前导空白 -> abort（无 trim）
            ("true", None, "'true'"),   # 布尔字面量不接受 -> abort
        ]
        with tempfile.TemporaryDirectory() as work:
            exe = build_probe(self.slice_text, pathlib.Path(work), "live_probe")
            for value, expect_out, expect_err in cases:
                with self.subTest(env=value):
                    p = run_env(exe, value)
                    if expect_out is None:
                        self.assertEqual(
                            p.returncode, -signal.SIGABRT,
                            f"RULE_R2_ABORT_SIGNAL: env={value!r} 应以 SIGABRT 退出，"
                            f"实测 rc={p.returncode} stdout={p.stdout!r} stderr={p.stderr!r}",
                        )
                        self.assertIn(
                            f"[herd-musa] invalid {ENV_NAME}=", p.stderr,
                            f"RULE_R2_NAMED_STDERR: env={value!r} stderr 缺具名变量名前缀",
                        )
                        self.assertIn(
                            f"(expected 1|0); refusing to guess", p.stderr,
                            f"RULE_R2_EXPECTED_HINT: env={value!r} stderr 缺 expected 提示",
                        )
                        if expect_err:
                            self.assertIn(
                                expect_err, p.stderr,
                                f"RULE_R2_VALUE_ECHO: env={value!r} stderr 未回显原值",
                            )
                    else:
                        self.assertEqual(
                            p.returncode, 0,
                            f"RULE_R2_LEGAL_RC: env={value!r} 不应失败，stderr={p.stderr!r}",
                        )
                        self.assertEqual(
                            p.stdout.strip(), expect_out,
                            f"RULE_R2_LEGAL_VALUE: env={value!r} 期望 {expect_out}",
                        )

    # R3: 消费点门控（只读 attention_overhaul.hip）
    def test_r3_consumer_gating(self) -> None:
        m = re.search(
            r"const\s+bool\s+split_ch\s*=\s*" + FN_NAME + r"\s*\(\s*\)\s*;",
            self.raw_src,
        )
        self.assertIsNotNone(m, "RULE_R3_CALLSITE: split_ch 消费点赋值行缺失")
        self.assertIn(
            "if (split_ch)", self.raw_src,
            "RULE_R3_GATE: if (split_ch) 门控缺失",
        )
        self.assertEqual(
            self.raw_src.count("if (split_ch)"), 6,
            "RULE_R3_COUNT_GATE: if (split_ch) 计数基线应为 6",
        )
        # ON 走 cold+hot 两核、OFF 回退单核：每个门控块后紧跟 cold/hot 发射。
        after = self.raw_src[m.end():]
        gate_positions = [mm.start() for mm in re.finditer(r"if\s*\(split_ch\)", after)]
        self.assertEqual(len(gate_positions), 6, "RULE_R3_COUNT_GATE2: 门控位置数应为 6")
        for idx, gp in enumerate(gate_positions):
            window = after[gp:gp + 4000]
            self.assertIn(
                "ov_saw_skinny_window_hot_cold", window,
                f"RULE_R3_ON_COLD: 第 {idx+1} 个门控后缺 cold 核发射",
            )
            self.assertIn(
                "ov_saw_skinny_window_hot_hot", window,
                f"RULE_R3_ON_HOT: 第 {idx+1} 个门控后缺 hot 核发射",
            )
            self.assertIn(
                "ov_saw_skinny_window_hot<", window,
                f"RULE_R3_OFF_FALLBACK: 第 {idx+1} 个门控 else 缺单核回退发射",
            )

    # R4: 解析变异体（内存副本、限切片）至少 3 个，逐个断言期望规则 ID
    def _mutant(self, slice_text: str, old: str, new: str, rule_id: str) -> str:
        self.assertEqual(
            slice_text.count(old), 1,
            f"{rule_id}: 变异锚在切片内出现次数应为 1，实测 {slice_text.count(old)}",
        )
        return slice_text.replace(old, new)

    def test_r4_mutants_killed(self) -> None:
        live = self.slice_text
        # M1 翻转缺省：'0'/unset 分支 return false -> true；区分用例 unset 期望 0。
        m1_old = r"if (!v || (v[0] == '0' && v[1] == '\0')) return false;"
        m1 = self._mutant(live, m1_old,
                           r"if (!v || (v[0] == '0' && v[1] == '\0')) return true;",
                           "RULE_M1_FLIP_DEFAULT")
        # M2 删 abort：std::abort() -> return false；区分用例 "abc" 期望 SIGABRT。
        m2 = self._mutant(live, "std::abort();", "return false;",
                          "RULE_M2_DELETE_ABORT")
        # M3 删末尾校验：'1' 分支去掉 v[1]=='\\0'；区分用例 "10" 期望 SIGABRT。
        m3_old = r"if (v[0] == '1' && v[1] == '\0') return true;"
        m3 = self._mutant(live, m3_old, "if (v[0] == '1') return true;",
                          "RULE_M3_DROP_TAIL_CHECK")

        with tempfile.TemporaryDirectory() as work:
            w = pathlib.Path(work)
            # M1 区分用例
            exe1 = build_probe(m1, w, "m1_probe")
            p1 = run_env(exe1, None)
            self.assertFalse(
                p1.returncode == 0 and p1.stdout.strip() == "0",
                "RULE_M1_FLIP_DEFAULT: 变异体未被杀（unset 仍返回 0）",
            )
            self.assertEqual(p1.stdout.strip(), "1",
                             "RULE_M1_FLIP_DEFAULT: unset 应被翻为 1（变异生效证据）")
            # M2 区分用例
            exe2 = build_probe(m2, w, "m2_probe")
            p2 = run_env(exe2, "abc")
            self.assertNotEqual(
                p2.returncode, -signal.SIGABRT,
                "RULE_M2_DELETE_ABORT: 变异体仍 abort（删 abort 未生效或未被杀）",
            )
            self.assertEqual(p2.returncode, 0,
                             "RULE_M2_DELETE_ABORT: 'abc' 应回落 return false（变异生效证据）")
            # M3 区分用例
            exe3 = build_probe(m3, w, "m3_probe")
            p3 = run_env(exe3, "10")
            self.assertNotEqual(
                p3.returncode, -signal.SIGABRT,
                "RULE_M3_DROP_TAIL_CHECK: 变异体仍 abort（删尾随校验未生效或未被杀）",
            )
            self.assertEqual(p3.stdout.strip(), "1",
                             "RULE_M3_DROP_TAIL_CHECK: '10' 应被首字符放行（变异生效证据）")

    # R5: 剥离负例——删解析点后静态锚必须判红（非空转）
    def test_r5_strip_negative(self) -> None:
        stub = f"static inline bool {FN_NAME}() {{ return false; }}"
        self.assertFalse(
            anchor_ok(stub),
            "RULE_NEG_STRIP: 删解析点后的 stub 不应通过原文锚（检查空转）",
        )
        # 再剥一层：空文本同样判红。
        self.assertFalse(anchor_ok(""), "RULE_NEG_STRIP_EMPTY: 空切片不应通过原文锚")


if __name__ == "__main__":
    unittest.main(verbosity=2)
