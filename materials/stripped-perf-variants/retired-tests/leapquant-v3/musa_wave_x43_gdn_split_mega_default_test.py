#!/usr/bin/env python3
"""Wave X43 静态合同：`HERD_MUSA_GDN_SPLIT_MEGA` 当前缺省语义锁定（松散首字符，默认 OFF）。

分工与去重结论（现场精读后定性，非照抄盘点）：
- `musa_wave_l4c_gdn_split_test.py:1385-1386` 仅断言env名字符串存在性，
  `:1423` 仅把名字放入MUSA隔离符号集，`:1845` 是其内嵌GOLDEN字符串副本
  （函数签名为无`noexcept`的`static bool`，与活体`inline bool ... noexcept`
  不是同一文本）；该文件不逐项锁缺省语义表、无“翻转缺省”变异体、不断言
  getenv计数基线、不逐处锁消费点选择关系。故不算已锁缺省语义，本文件新建补缺。
- `musa_wave_x43_gdn_split_v_default_test.py` 锁数值模式`HERD_MUSA_GDN_SPLIT_V`
  解析，`:212` 仅断言其切片不含本env名；与本文件互补，不重复。
- 本文件只锁：解析函数存在与逐字返回形态、当前语义表、无abort形态、
  getenv计数基线（gdn_leap.hip内精确字符串`getenv("HERD_MUSA_GDN_SPLIT_MEGA")`
  恰1处@5089，seams_qwen4.cpp内0处）、两处消费点选择关系、≥3个变异体被杀。

当前锁定语义（以gdn_leap.hip现场代码为准，*待产品裁决是否收紧*）：
解析为`return v && v[0] == '1';`——首字符松散判定：仅首字符`'1'`为真，
`"1abc"`为真；unset/空/`"0"`/`"2"`/`"true"`/`" 1"`/`"01"`/`"-1"`全静默
false，无abort、无具名非法拒绝。首字符松散与静默回落是否收紧为fail-closed
属产品裁决，本测试不修改实现、不主张收紧，仅把现状钉死供裁决时diff。
静态合同不声称已验真机吞吐/正确性；只锁源码字面语义与计数基线。
与`HERD_MUSA_GDN_MEGA`（数值模式）、`HERD_MUSA_GDN_MEGA_FUSED`（4970行同形
松散布尔，独立开关）、`HERD_MUSA_GDN_SPLIT_V`（5042行数值模式）均无关，
严禁混写；所有同形锚替换严格限定在本开关解析切片内。

语义求值方法：采用编译截取真解析体——从被测源码截取`return ...;`表达式，
去掉`return`后包进最小C++程序（argv注入v，哨兵__UNSET__为nullptr），
真机编译执行10行语义表，而非手写复刻判定逻辑。
"""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GDN = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

FUNC = "musa_gdn_split_mega_enabled"
ENV = "HERD_MUSA_GDN_SPLIT_MEGA"
# 现场基线（2026-12-17复核，行号以当前gdn_leap.hip为准）：
# 解析函数5085行，getenv 5089行，return 5090行；消费点9855/10209行。
BASELINE = {
    "getenv_count_gdn": 1,
    "getenv_count_seams": 0,
    "getenv_line": 5089,
    "call_count": 2,
    "consume_lines": (9855, 10209),
    "abort_in_slice": 0,
}
RETURN_LITERAL = "return v && v[0] == '1';"
GETENV_LITERAL = f'std::getenv("{ENV}")'
CONSUME_ANCHOR = "split_mode > 0 && musa_gdn_split_mega_enabled()"

# 接受标准语义表：None表示unset。仅首字符'1'为真；其余静默false。
SEMANTICS = [
    (None, False), ("", False), ("0", False), ("1", True),
    ("1abc", True), ("2", False), ("true", False), (" 1", False),
    ("01", False), ("-1", False),
]


def slice_of(src: str, start_marker: str):
    """从start_marker起取到本函数收尾的列0 `}`为止（隔离相邻同形开关）。"""
    i = src.find(start_marker)
    if i < 0:
        return None, None, None
    j = src.find("\n}\n", i + len(start_marker))
    end = (j + 3) if j >= 0 else len(src)
    return src[i:end], i, end


def line_of(src: str, idx: int) -> int:
    return src.count("\n", 0, idx) + 1


def compile_semantics(return_stmt: str):
    """把截取的return字面表达式编译成真求值器并执行语义表（见docstring方法说明）。"""
    expr = return_stmt.strip()
    assert expr.startswith("return"), expr
    expr = expr[len("return"):].strip()
    assert expr.endswith(";"), expr
    expr = expr[:-1].strip()
    prog = (
        "#include <cstdio>\n#include <cstring>\n#include <cstdlib>\n"
        "int main(int argc,char**argv){\n"
        " const char* v = (argc>1 && std::strcmp(argv[1],\"__UNSET__\")!=0)?argv[1]:nullptr;\n"
        f" bool r = ({expr});\n"
        " std::printf(\"%d\\n\",(int)r);\n"
        " return 0;}\n"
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
            arg = "__UNSET__" if val is None else val
            o = subprocess.run([str(exe), arg], capture_output=True, text=True)
            out.append(o.stdout.strip() == "1")
        return out


def evaluate(gdn_src: str, seams_src: str):
    """通用评估器：返回(规则ID, 消息)错误列表。变异体在内存副本上替换后判红。"""
    errs = []
    sl, s0, s1 = slice_of(gdn_src, f"bool {FUNC}() noexcept")
    if sl is None:
        errs.append(("SR_MISSING_FUNC", f"解析函数{FUNC}缺失"))
        return errs
    if GETENV_LITERAL not in sl:
        errs.append(("SR_GETENV_ANCHOR", "解析切片内getenv锚缺失"))
    if RETURN_LITERAL not in sl:
        errs.append(("SR_RETURN_LITERAL", "解析切片内逐字返回表达式缺失"))
    idx = gdn_src.find(GETENV_LITERAL)
    if idx >= 0 and line_of(gdn_src, idx) != BASELINE["getenv_line"]:
        errs.append(("SR_GETENV_LINE", f"getenv行号偏离基线{BASELINE['getenv_line']}: {line_of(gdn_src, idx)}"))
    if gdn_src.count(GETENV_LITERAL) != BASELINE["getenv_count_gdn"]:
        errs.append(("SR_GETENV_COUNT_GDN", f"gdn_leap内getenv计数基线1≠{gdn_src.count(GETENV_LITERAL)}"))
    if seams_src.count(GETENV_LITERAL) != BASELINE["getenv_count_seams"]:
        errs.append(("SR_GETENV_COUNT_SEAMS", f"seams_qwen4内同名getenv计数基线0≠{seams_src.count(GETENV_LITERAL)}"))
    if sl.count("std::abort()") != BASELINE["abort_in_slice"]:
        errs.append(("SR_ABORT_PRESENT", "解析切片内abort形态计数偏离基线0"))
    # 语义表（编译截取真解析体）
    m = re.search(r"return[^;]*;", sl, re.S)
    if m:
        try:
            got = compile_semantics(m.group(0))
            exp = [e for _, e in SEMANTICS]
            if got != exp:
                bad = [(SEMANTICS[i][0], exp[i], got[i]) for i in range(len(exp)) if got[i] != exp[i]]
                errs.append(("SR_SEMANTICS", f"语义表不符: {bad}"))
        except Exception as ex:  # 编译失败本身即判红，绝不静默放行
            errs.append(("SR_SEMANTICS_COMPILE", str(ex)[:200]))
    # 消费点：布尔选择Split-MEGA路径（锚后近处见launch），false回退既有路径
    calls = [mm.start() for mm in re.finditer(re.escape(FUNC) + r"\s*\(\s*\)", gdn_src)]
    decl_line = line_of(gdn_src, s0)
    consume = [c for c in calls if line_of(gdn_src, c) != decl_line]
    if len(consume) != BASELINE["call_count"]:
        errs.append(("SR_CONSUME_COUNT", f"消费点计数基线2≠{len(consume)}"))
    lines = tuple(line_of(gdn_src, c) for c in consume)
    if lines != BASELINE["consume_lines"]:
        errs.append(("SR_CONSUME_LINES", f"消费行号偏离基线{BASELINE['consume_lines']}: {lines}"))
    if gdn_src.count(CONSUME_ANCHOR) != BASELINE["call_count"]:
        errs.append(("SR_CONSUME_ANCHOR", "消费点锚split_mode>0&&enabled计数偏离基线2"))
    for c in consume:
        tail = gdn_src[c:c + 1200]
        if "launch_musa_gdn_splitv_mega(" not in tail:
            errs.append(("SR_CONSUME_LAUNCH", "消费点之后未见launch_musa_gdn_splitv_mega调用"))
    return errs


def replace_in_slice(src: str, old: str, new: str) -> str:
    """仅在解析切片内替换（防误杀MEGA_FUSED同形return v && v[0]=='1'）。"""
    sl, s0, s1 = slice_of(src, f"bool {FUNC}() noexcept")
    assert sl is not None and old in sl, old
    return src[:s0] + sl.replace(old, new, 1) + src[s1:]


class TestSplitMegaDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gdn = GDN.read_text(errors="ignore")
        cls.seams = SEAMS.read_text(errors="ignore")

    def test_contract_holds_on_live_source(self):
        self.assertEqual(evaluate(self.gdn, self.seams), [])

    def test_mutants_killed(self):
        cases = [
            # M1翻转缺省：改为默认开式 -> unset变true，SR_SEMANTICS判红
            ("M1_FLIP_DEFAULT", RETURN_LITERAL, "return !v || v[0] != '0';", "SR_SEMANTICS"),
            # M2首字符改整串严格： "1abc"由true变false -> SR_SEMANTICS判红
            ("M2_WHOLE_STRING", RETURN_LITERAL, 'return v && std::strcmp(v, "1") == 0;', "SR_SEMANTICS"),
            # M3删解析改恒false（切片内）-> SR_RETURN_LITERAL判红
            ("M3_CONST_FALSE", RETURN_LITERAL, "return false;", "SR_RETURN_LITERAL"),
            # M4改恒true -> SR_RETURN_LITERAL判红
            ("M4_CONST_TRUE", RETURN_LITERAL, "return true;", "SR_RETURN_LITERAL"),
            # M5剥离负例：删getenv行 -> SR_GETENV_ANCHOR判红（非空转）
            ("M5_STRIP_GETENV", f'        const char* v = std::getenv("{ENV}");\n', "", "SR_GETENV_ANCHOR"),
        ]
        for name, old, new, expect_rule in cases:
            with self.subTest(name=name):
                mutated = replace_in_slice(self.gdn, old, new)
                # 相邻开关同形锚（GDN_MEGA_FUSED@4970）必须未被误杀：
                self.assertIn('std::getenv("HERD_MUSA_GDN_MEGA_FUSED")', mutated)
                errs = evaluate(mutated, self.seams)
                rules = {r for r, _ in errs}
                self.assertTrue(errs, f"{name}变异体未被杀死（空转） exp={expect_rule}")
                self.assertIn(expect_rule, rules, f"{name}期望{expect_rule}∈{rules}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
