#!/usr/bin/env python3
"""Wave X43 静态合同：`HERD_MUSA_GDN_MEGA` 数值模式当前缺省语义锁定（默认 1，静默回落）。

分工与去重结论（2026-12-17 现场精读后定性）：
- `musa_wave_k_gdn_mega_test.py:1305+` 只锁 `HERD_MUSA_GDN_MEGA_FUSED`
  （松散布尔 opt-in）的排除形态，不锁本 env 的数值语义表与翻转变异体。
- `musa_wave_x43_gdn_mixed2_group_default_test.py:26` 仅在 docstring
  提及本 env「无关」，不断言其语义。
- `musa_wave_x43_gdn_split_mega_default_test.py:22/:191` 仅 docstring
  提及与护栏自检（变异后兄弟 env 锚仍在），不锁本 env 语义表。
- 本域补：解析语义表（编译截取真解析体逐例实测）、翻转缺省变异体、
  getenv/消费点计数基线。不冒充首锁派发形态（mega 核发射形态由
  k_gdn_mega 等既有域锁）。

当前锁定语义（以 gdn_leap.hip 现场 `musa_gdn_mega_mode` 为准）：
  unset/"" -> 1；精确 "0" -> 0；精确 "2" -> 2；其余一切值
  （"1" 目命中尾回落、"3"/"abc"/"00" 等）静默回落 1。
  解析切片内 abort==0、具名拒绝==0：无 fail-closed，静默回落是当前
  锁定形态，是否收紧待产品裁决，本测试不主张收紧、不改默认。
只锁当前静默回落语义（默认 1）与计数基线；不验真机吞吐/正确性。
与 `HERD_MUSA_GDN_MEGA_FUSED`（布尔开关）、`HERD_MUSA_GDN_SPLIT_MEGA`
（布尔开关）无关、独立，禁止混写；所有同形替换只在解析切片内进行，
精确 env 字符串计数限本文件且锚限定解析切片，防兄弟后缀误判。

语义求值：从被测源码截取解析函数原文，包进最小 C++ harness 编译；
每例独立子进程并由父进程 setenv/unsetenv 后 exec（解析体 static
缓存每进程只初始化一次），逐项实测 8 例语义表。
注：seams_qwen4.cpp 接线读数不在本域（仅 gdn_leap.hip 本文件）。
"""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GDN = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

FUNC = "musa_gdn_mega_mode"
ENV = "HERD_MUSA_GDN_MEGA"
FN_DECL = f"inline int {FUNC}() noexcept {{"
GETENV_LITERAL = f'std::getenv("{ENV}")'
ANCHOR_UNSET = "if (!v || !*v) return 1;"
ANCHOR_0 = "if (v[0] == '0' && v[1] == '\\0') return 0;"
ANCHOR_2 = "if (v[0] == '2' && v[1] == '\\0') return 2;"
ANCHOR_TAIL = "        return 1;\n    }();"
CONSUME1_ANCHOR = "musa_gdn_mega_mode() == 2"
CONSUME2_ANCHOR = "const int mega_mode = musa_gdn_mega_mode();"
# 现场基线（2026-12-17 复核，gdn_leap.hip）：解析函数 6559 行，getenv 6563 行，
# 消费点 9031（rows==1 force 路）与 9223（seqs 分发，mode>=1/mode==2 派生）。
BASELINE = {
    "getenv_count": 1,
    "getenv_line": 6563,
    "decl_line": 6559,
    "call_count": 2,
    "consume_lines": (9031, 9223),
    "abort_in_slice": 0,
    "fprintf_in_slice": 0,
}
# None=unset。预期按盘点：unset/""/"1"/"3"/"abc"/"00"->1，"0"->0，"2"->2。
SEMANTICS = [
    (None, 1), ("", 1), ("0", 0), ("1", 1),
    ("2", 2), ("3", 1), ("abc", 1), ("00", 1),
]


def slice_of(src: str, start_marker: str):
    i = src.find(start_marker)
    if i < 0:
        return None, None, None
    j = src.find("\n}\n", i + len(start_marker))
    end = (j + 3) if j >= 0 else len(src)
    return src[i:end], i, end


def line_of(src: str, idx: int) -> int:
    return src.count("\n", 0, idx) + 1


def compile_semantics(fn_slice: str):
    """编译截取的真解析体（含 static 缓存 lambda）并逐例子进程实测。"""
    prog = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + fn_slice
        + "\nint main(){ std::printf(\"%d\\n\", musa_gdn_mega_mode()); return 0; }\n"
    )
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "ev"
        f = Path(d) / "ev.cpp"
        f.write_text(prog)
        r = subprocess.run(["c++", "-std=c++17", "-O0", "-o", str(exe), str(f)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"语义编译失败: {r.stderr[:400]}")
        out = []
        for val, _ in SEMANTICS:
            env = dict(os.environ)
            env.pop(ENV, None)
            if val is not None:
                env[ENV] = val
            o = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
            if o.returncode != 0:
                raise RuntimeError(f"harness rc={o.returncode} val={val!r}: {o.stderr[:200]}")
            out.append(int(o.stdout.strip()))
        return out


def evaluate(src: str):
    """通用评估器：返回(规则ID, 消息)错误列表；变异体在内存副本上替换后判红。"""
    errs = []
    sl, s0, _s1 = slice_of(src, FN_DECL)
    if sl is None:
        errs.append(("SR_MISSING_FUNC", f"解析函数{FUNC}缺失"))
        return errs
    if GETENV_LITERAL not in sl:
        errs.append(("SR_GETENV_ANCHOR", "解析切片内getenv锚缺失"))
    if ANCHOR_UNSET not in sl:
        errs.append(("SR_RETURN_UNSET_LITERAL", "解析切片内未设回落1锚缺失"))
    if ANCHOR_0 not in sl:
        errs.append(("SR_RETURN_0_LITERAL", "解析切片内精确\"0\"分支锚缺失"))
    if ANCHOR_2 not in sl:
        errs.append(("SR_RETURN_2_LITERAL", "解析切片内精确\"2\"分支锚缺失"))
    if ANCHOR_TAIL not in sl:
        errs.append(("SR_TAIL_LITERAL", "解析切片内尾回落1锚缺失"))
    if sl.count("std::abort()") != BASELINE["abort_in_slice"]:
        errs.append(("SR_ABORT_PRESENT", "解析切片内abort计数偏离基线0（静默回落形态）"))
    if sl.count("fprintf(") + sl.count("printf(") > BASELINE["fprintf_in_slice"]:
        errs.append(("SR_REJECT_PRESENT", "解析切片内具名拒绝输出偏离基线0"))
    if src.count(GETENV_LITERAL) != BASELINE["getenv_count"]:
        errs.append(("SR_GETENV_COUNT", f"gdn_leap内精确env getenv计数基线1≠{src.count(GETENV_LITERAL)}"))
    gidx = src.find(GETENV_LITERAL)
    if gidx >= 0 and line_of(src, gidx) != BASELINE["getenv_line"]:
        errs.append(("SR_GETENV_LINE", f"getenv行号偏离基线{BASELINE['getenv_line']}: {line_of(src, gidx)}"))
    # 语义表（编译截取真解析体，每例一子进程）
    try:
        got = compile_semantics(sl)
        exp = [e for _, e in SEMANTICS]
        if got != exp:
            bad = [(SEMANTICS[i][0], exp[i], got[i]) for i in range(len(exp)) if got[i] != exp[i]]
            errs.append(("SR_SEMANTICS", f"语义表不符: {bad}"))
    except Exception as ex:  # 编译/运行失败本身即判红，绝不静默放行
        errs.append(("SR_SEMANTICS_COMPILE", str(ex)[:300]))
    # 消费点：mode==2（rows==1 force）与 mega_mode 派生（seqs），0 时回退既有路径
    calls = [m.start() for m in re.finditer(re.escape(FUNC) + r"\s*\(\s*\)", src)]
    decl_line = line_of(src, s0)
    consume = [c for c in calls if line_of(src, c) != decl_line]
    if len(consume) != BASELINE["call_count"]:
        errs.append(("SR_CONSUME_COUNT", f"消费点计数基线2≠{len(consume)}"))
    lines = tuple(line_of(src, c) for c in consume)
    if lines != BASELINE["consume_lines"]:
        errs.append(("SR_CONSUME_LINES", f"消费行号偏离基线{BASELINE['consume_lines']}: {lines}"))
    if src.count(CONSUME1_ANCHOR) != 1 or src.count(CONSUME2_ANCHOR) != 1:
        errs.append(("SR_CONSUME_ANCHOR", "消费点锚(mode==2 / mega_mode派生)计数偏离基线1/1"))
    for c in consume:
        tail = src[c:c + 1600]
        if "leap_q4_gdn_mega" not in tail:
            errs.append(("SR_CONSUME_LAUNCH", "消费点之后未见mega核发射"))
    return errs


def replace_in_slice(src: str, old: str, new: str) -> str:
    """仅在解析切片内替换（防误杀 _FUSED/_SPLIT_MEGA 兄弟开关同形文本）。"""
    sl, s0, s1 = slice_of(src, FN_DECL)
    assert sl is not None and old in sl, old
    return src[:s0] + sl.replace(old, new, 1) + src[s1:]


class TestGdnMegaDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = GDN.read_text(errors="ignore")

    def test_contract_holds_on_live_source(self):
        self.assertEqual(evaluate(self.src), [])

    def test_mutants_killed(self):
        cases = [
            # M1 翻转缺省：未设/空回落 1 改 0 -> unset/"" 变 0，SR_SEMANTICS 判红
            ("M1_FLIP_DEFAULT", ANCHOR_UNSET, "if (!v || !*v) return 0;", "SR_SEMANTICS"),
            # M2 删 "2" 分支 -> "2" 回落 1：锚缺失 + 语义双判红
            ("M2_DEL_BRANCH2", f"        {ANCHOR_2}\n", "", "SR_RETURN_2_LITERAL"),
            # M3 改尾回落 1 -> 2：非法值/"1" 变 2，SR_SEMANTICS 判红
            ("M3_TAIL_TO_2", ANCHOR_TAIL, "        return 2;\n    }();", "SR_SEMANTICS"),
            # M4 删 "0" 分支末尾校验： "00" 由回落 1 变 0，SR_RETURN_0_LITERAL 判红
            ("M4_DROP_TAILCHK0", ANCHOR_0, "if (v[0] == '0') return 0;", "SR_RETURN_0_LITERAL"),
            # M5 剥离负例：删整个解析函数 -> SR_MISSING_FUNC 判红（非空转）
            ("M5_STRIP_FUNC", None, None, "SR_MISSING_FUNC"),
        ]
        for name, old, new, expect_rule in cases:
            with self.subTest(name=name):
                if name == "M5_STRIP_FUNC":
                    sl, s0, s1 = slice_of(self.src, FN_DECL)
                    self.assertIsNotNone(sl)
                    mutated = self.src[:s0] + self.src[s1:]
                else:
                    mutated = replace_in_slice(self.src, old, new)
                # 兄弟开关同形锚必须未被误杀：
                self.assertIn('std::getenv("HERD_MUSA_GDN_MEGA_FUSED")', mutated)
                self.assertIn('std::getenv("HERD_MUSA_GDN_SPLIT_MEGA")', mutated)
                errs = evaluate(mutated)
                rules = {r for r, _ in errs}
                self.assertTrue(errs, f"{name}变异体未被杀死（空转） exp={expect_rule}")
                self.assertIn(expect_rule, rules, f"{name}期望{expect_rule}∈{rules}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
