#!/usr/bin/env python3
"""Wave X43 静态合同：`HERD_MUSA_GDN_MEGA_FUSED` 松散首字符布尔当前语义锁定（默认 OFF）。

分工与去重结论（2026-12-17 现场精读后定性）：
- `musa_wave_k_gdn_mega_test.py:1305+`（R8）只锁形态排除（窗口内须见
  `return v && v[0] == '1'` 或精确 `strcmp(v,"1")==0`，且禁 `'0'` 形态）与
  mega 核发射/双核回落存在性；其 docstring:30「default ON under __MUSA_BUILD__」
  与 R8 断言「must default OFF」自相矛盾，以代码为准。不锁编译语义表、
  不锁 getenv/消费点计数基线。`musa_wave_k_gdn_mega_test.py:1537/1543` 的
  remove_env_gate/env_defaults_on 变异属整文件形态变异，非本解析切片语义表。
- `musa_wave_l4c_gdn_split_test.py:1356-1365`（R1_LEGACY_MEGA_DEFAULT_OFF）
  同上，仅形态排除（同窗口正则，且接受精确 strcmp 形态）。
- `musa_wave_m1_o07_gdn_conv_epilogue_test.py:683+` 只锁消费守卫
  `!musa_gdn_mega_fused_enabled()`（allowed() 路），不断言解析语义表。
- `musa_wave_x43_gdn_mega_default_test.py:5,21` 明示「只锁 GDN_MEGA，不锁
  FUSED」；`musa_wave_x43_gdn_split_mega_default_test.py:22,191` 仅提及与
  护栏自检（变异后兄弟 env 锚仍在）。故三件套（缺省断言+合法分支编译语义+
  翻转缺省变异体）对本 env 不齐全，本域补建，不冒充首锁派发形态。

当前锁定语义（以 gdn_leap.hip 现场 `musa_gdn_mega_fused_enabled` 为准，
开工快照行号 4966/4970，HEAD 同切片逐字相同、工作区因 3712 区段 +3 行漂移，
锚一律文本定位容忍漂移）：解析体 `return v && v[0] == '1';` 为松散首字符
判定，无尾随校验：首字符为 '1' 即真（"10"/"1abc" -> 1），其余一切值
（含 unset/空/"0"/"true"/" 1"）静默回落 0。解析切片内 abort==0、具名
拒绝输出==0：无 fail-closed，静默回落是当前锁定形态。是否收紧为精确
"1"、是否翻默认待产品裁决，本测试不主张收紧、不改默认。
只锁当前语义/非法处理/计数基线；不验真机吞吐/正确性。
与 `HERD_MUSA_GDN_MEGA`（数值模式，默认 1 静默回落，见
musa_wave_x43_gdn_mega_default_test.py）、`HERD_MUSA_GDN_SPLIT_MEGA`
（布尔开关，gdn_leap.hip:5089 现场另有 getenv）、`HERD_MUSA_GDN_SPLIT_V`
（fail-closed abort，已锁）独立，禁止混写；同文件兄弟解析
`musa_gdn_mega_mode`（数值）同形文本一律回避，所有同形替换只在解析
切片内首处命中，精确 env 计数用带引号全名防前缀子串误计。

语义求值：从被测源码截取解析函数原文，包进最小 C++ harness 编译；
每例独立子进程并由父进程 setenv/unsetenv 后 exec（解析体 static
缓存每进程只初始化一次），逐项实测 12 例语义表（松散首字符形态）。
注：计数基线限 gdn_leap.hip 本文件；seams_qwen4.cpp 经
`leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` 间接消费，不在本域计数内。
"""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GDN = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

FUNC = "musa_gdn_mega_fused_enabled"
ENV = "HERD_MUSA_GDN_MEGA_FUSED"
FN_DECL = f"inline bool {FUNC}() noexcept {{"
GETENV_LITERAL = f'std::getenv("{ENV}")'
ANCHOR_RETURN = "return v && v[0] == '1';"
ANCHOR_OPTIN = f"opt-in via {ENV}=1."
CONSUME_PAIR64_ANCHOR = "(void)musa_gdn_pair_barrier(64, stream);"
CONSUME_EPILOGUE_ANCHOR = "return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;"
SIBLING_ANCHORS = (
    'std::getenv("HERD_MUSA_GDN_MEGA")',
    'std::getenv("HERD_MUSA_GDN_SPLIT_MEGA")',
)
# 现场基线（2026-12-17 开工复核，gdn_leap.hip；行号为快照，断言用相对序容忍漂移）：
# 解析函数 4966 行，getenv 4970 行（decl+4）；函数名出现 6 次（声明 1 + 消费 5）：
# 9766 to_fp32 预热 pair_barrier(64)、9834 decode_fused mega 核分发、
# 9907 conv_epilogue_allowed 负守卫、10198 step_seqs mega 核、10717 norm 预热；
# 带引号精确 env getenv 计数 1（4968 行注释另有一次无引号提及，不入 getenv 计数）。
BASELINE = {
    "getenv_count": 1,
    "getenv_decl_gap": 4,
    "call_total": 6,
    "consume_count": 5,
    "abort_in_slice": 0,
    "fprintf_in_slice": 0,
}
# None=unset。松散首字符：仅首字符 '1' 为真，"10"/"1abc" 同真；余皆回落 0。
SEMANTICS = [
    (None, 0), ("", 0), ("0", 0), ("00", 0), ("0x", 0), ("1", 1),
    ("10", 1), ("1abc", 1), ("abc", 0), (" 1", 0), ("true", 0), ("2", 0),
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
        + "\nint main(){ std::printf(\"%d\\n\", musa_gdn_mega_fused_enabled() ? 1 : 0); return 0; }\n"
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
    if ANCHOR_OPTIN not in sl:
        errs.append(("SR_OPTIN_ANCHOR", "解析切片内opt-in注释锚缺失"))
    if ANCHOR_RETURN not in sl:
        errs.append(("SR_RETURN_LITERAL", "解析切片内松散首字符return锚缺失"))
    if sl.count("std::abort()") != BASELINE["abort_in_slice"]:
        errs.append(("SR_ABORT_PRESENT", "解析切片内abort计数偏离基线0（静默回落形态）"))
    if sl.count("fprintf(") + sl.count("printf(") > BASELINE["fprintf_in_slice"]:
        errs.append(("SR_REJECT_PRESENT", "解析切片内具名拒绝输出偏离基线0"))
    # 带引号全名计数：防 HERD_MUSA_GDN_MEGA 前缀子串误计
    if src.count(GETENV_LITERAL) != BASELINE["getenv_count"]:
        errs.append(("SR_GETENV_COUNT", f"gdn_leap内精确env getenv计数基线1≠{src.count(GETENV_LITERAL)}"))
    gidx = src.find(GETENV_LITERAL)
    if gidx >= 0 and line_of(src, gidx) - line_of(src, s0) != BASELINE["getenv_decl_gap"]:
        errs.append(("SR_GETENV_GAP", f"getenv与函数声明行距偏离基线{BASELINE['getenv_decl_gap']}: "
                                     f"{line_of(src, gidx) - line_of(src, s0)}"))
    # 语义表（编译截取真解析体，每例一子进程）
    try:
        got = compile_semantics(sl)
        exp = [e for _, e in SEMANTICS]
        if got != exp:
            bad = [(SEMANTICS[i][0], exp[i], got[i]) for i in range(len(exp)) if got[i] != exp[i]]
            errs.append(("SR_SEMANTICS", f"语义表不符: {bad}"))
    except Exception as ex:  # 编译/运行失败本身即判红，绝不静默放行
        errs.append(("SR_SEMANTICS_COMPILE", str(ex)[:300]))
    # 消费点：声明 1 次 + 调用 5 次；真时走 mega 核/预热/负守卫，假时回落既有路径
    calls = [m.start() for m in re.finditer(re.escape(FUNC) + r"\s*\(\s*\)", src)]
    decl_line = line_of(src, s0)
    consume = [c for c in calls if line_of(src, c) != decl_line]
    if len(calls) != BASELINE["call_total"]:
        errs.append(("SR_CALL_TOTAL", f"函数名出现总基线6≠{len(calls)}"))
    if len(consume) != BASELINE["consume_count"]:
        errs.append(("SR_CONSUME_COUNT", f"消费点计数基线5≠{len(consume)}"))
    clines = [line_of(src, c) for c in consume]
    if clines != sorted(clines) or (clines and clines[0] <= line_of(src, gidx)):
        errs.append(("SR_CONSUME_ORDER", f"消费点行序偏离基线（须在getenv后递增）: {clines}"))
    if src.count(CONSUME_PAIR64_ANCHOR) != 1 or src.count(CONSUME_EPILOGUE_ANCHOR) != 1:
        errs.append(("SR_CONSUME_ANCHOR", "消费点锚(pair_barrier预热/allowed负守卫)计数偏离基线1/1"))
    for c in consume:
        tail = src[c:c + 1600]
        if not any(k in tail for k in ("mega_head32_512", "pair_barrier", "split_v_mode")):
            errs.append(("SR_CONSUME_LAUNCH", "消费点之后未见mega核/预热/守卫"))
    return errs


def replace_in_slice(src: str, old: str, new: str) -> str:
    """仅在解析切片内首处替换（避同形态兄弟解析 musa_gdn_mega_mode 等）。"""
    sl, s0, s1 = slice_of(src, FN_DECL)
    assert sl is not None and old in sl, old
    return src[:s0] + sl.replace(old, new, 1) + src[s1:]


class TestGdnMegaFusedDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = GDN.read_text(errors="ignore")

    def test_contract_holds_on_live_source(self):
        self.assertEqual(evaluate(self.src), [])

    def test_mutants_killed(self):
        cases = [
            # M1 改判据字符 '1'->'0'："1"/"10" 变 0、"0"* 变 1，SR_SEMANTICS 判红
            ("M1_FLIP_CRITERION", ANCHOR_RETURN, "return v && v[0] == '0';", "SR_SEMANTICS"),
            # M2 收紧为精确 "1"（加尾随校验）："10"/"1abc" 变 0，SR_SEMANTICS 判红
            # （区分用例锁定当前松散形态：现场无尾随校验，变异即翻形态）
            ("M2_EXACTIFY_TAIL", ANCHOR_RETURN,
             "return v && v[0] == '1' && v[1] == '\\0';", "SR_SEMANTICS"),
            # M3 翻转缺省（unset 默认开）：unset/"" 变 1，SR_SEMANTICS 判红
            ("M3_FLIP_DEFAULT_ON", ANCHOR_RETURN, "return !v || v[0] == '1';", "SR_SEMANTICS"),
            # M4 删 return 守卫改恒假（删判据）：合法 "1" 变 0，SR_SEMANTICS 判红
            ("M4_DROP_CRITERION", ANCHOR_RETURN, "return false;", "SR_SEMANTICS"),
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
                for sib in SIBLING_ANCHORS:
                    self.assertIn(sib, mutated)
                errs = evaluate(mutated)
                rules = {r for r, _ in errs}
                self.assertTrue(errs, f"{name}变异体未被杀死（空转） exp={expect_rule}")
                self.assertIn(expect_rule, rules, f"{name}期望{expect_rule}∈{rules}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
