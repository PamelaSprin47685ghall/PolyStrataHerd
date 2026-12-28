#!/usr/bin/env python3
"""Wave X43 静态合同（对抗性）：HERD_MUSA_MOE_MICRO_MEGA 解析缺省语义锁定。

被测对象（只读，不改源码）：features/grouped-moe/src/imma_u4_experts.hip
解析点现场（2026-12-17 复核，lamdba 25885-25888，变量 micro_mega_on）：

    static const bool micro_mega_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_MICRO_MEGA");
        return v && v[0] == '1';
    }();

本测试只锁三件事：
1. 解析切片原文锚（变量名/行号/逐字返回式）与切片内 abort/拒绝分支基线；
2. 当前松散首字符语义表（见 SEMANTIC_TABLE），由编译截取真解析表达式的
   子进程逐例实测（非手抄期望值的 Python 字面求值）；
3. 消费点：micro_mega_on 选择 mega 路径（32-CTA 单发）与现场前置门，
   且全文不存在绕过解析的裸 getenv 直读（精确 env 字符串 getenv 基线 = 1）。

显式声明（防扩大解释）：
- 松散首字符（"1abc" -> true）是当前锁定语义、是现场实现而非期望语义；
  是否收紧为整串比较（fail-closed / 具名拒绝非法值）待产品裁决，列为已知
  缺口，不在本域修源码，也不在本测试主张改 fail-closed。
- 本测试不声称已验真机（1 CTA/MP 星形饿死 GDDR6 的取舍是既有 A/B 结论，
  本域只锁解析形状与计数基线）。
- 与 HERD_MUSA_MOE_ZERO_BAR_FUSED、HERD_MUSA_MOE_DEDUP* 兄弟开关无关，
  三者相邻但独立；本测试所有原文锚均限定在 micro_mega_on 解析切片或
  micro-mega 消费切片内，禁止全文 replace。
- 旧提及点（不算已锁，仍新建本域）：musa_wave_k_roads_and_smooth_test.py
  :21 注释误记 "default ON (=0 off)"，:1063-1068 仅以二选一正则断言
  getenv 存在与 (v && v[0]=='1' 或 !(v && v[0]=='0')) 形态，未锁缺省
  语义、无翻转缺省变异体；其 :1388 合成金样用 !(v && v[0]=='0') 默认 ON
  假形态，与现场 return v && v[0] == '1'（默认 OFF）矛盾。故本域新建。

子集驱动（CCT）：语义表 9 例覆盖 {unset, 空串} x 缺省缓 {"" "0" "2" "true"
" 1" "01" -> false} 与首字符命中 {"1" "1abc" -> true} 两类交互；变异体
M1/M2/M3 分别攻击缺省翻转、首字符松散性、删除解析点三条独立规则。
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HIP = REPO / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

ENV_NAME = "HERD_MUSA_MOE_MICRO_MEGA"
PARSE_VAR = "micro_mega_on"
# 现场行号（1-based，2026-12-17 复核；漂移即红，属合同测试设计意图）
PARSE_LINE = 25885        # static const bool micro_mega_on = [] {
GETENV_LINE = 25886       # const char* v = std::getenv("HERD_MUSA_MOE_MICRO_MEGA");
RETURN_LINE = 25887       # return v && v[0] == '1';
CONSUME_IF_LINE = 25903   # if (micro_mega_on && ...

# 精确 getenv 基线（范围限 imma_u4_experts.hip 全文）：仅解析点 1 处，
# 无绕过 micro_mega_on 的裸直读。现场复核计数 = 1，写死到此。
GETENV_BASELINE = 1
# 解析切片内拒绝基线：松散二值形态，std::abort( 与具名非法拒绝分支均为 0。
ABORT_BASELINE = 0

# 语义表：(env 值, 期望)；None 表示 unset。"1abc"->True 锁定松散首字符现状。
SEMANTIC_TABLE = [
    (None, False),
    ("", False),
    ("0", False),
    ("1", True),
    ("1abc", True),
    ("2", False),
    ("true", False),
    (" 1", False),
    ("01", False),
]

GETENV_ANCHOR = 'std::getenv("HERD_MUSA_MOE_MICRO_MEGA")'
RETURN_ANCHOR = "return v && v[0] == '1';"


def _read_lines():
    return HIP.read_text(encoding="utf-8", errors="replace").splitlines()


def _parse_slice(lines):
    """解析 lambda 切片：自 PARSE_LINE 变量名行至其后首个 }();（含头尾）。

    限域目的：同形兄弟开关（zero_bar_fused_on，紧随其后）不在切片内，
    切片内计数/变异绝不波及相邻开关。
    """
    start = None
    for i, ln in enumerate(lines):
        if PARSE_VAR in ln and "static const bool" in ln and "= []" in ln:
            start = i
            break
    assert start is not None, "切片定位失败：未找到 micro_mega_on 解析 lambda 起行"
    end = None
    for i in range(start, len(lines)):
        if lines[i].strip() == "}();":
            end = i
            break
    assert end is not None, "切片定位失败：未找到解析 lambda 收尾 }();"
    return start, end, "\n".join(lines[start:end + 1])


def _compile_and_run_table(expr, cases):
    """把表达式 expr 注入 main，编译后按 env 表逐例子进程实测。

    main 体即解析体骨架：const char* v = getenv(...); return (expr)?0:1;
    退出码 0 -> True，1 -> False（expr 对 nullptr 短路，无解引用风险）。
    """
    gxx = shutil.which("g++")
    assert gxx, "缺 g++：无法编译截取真解析表达式（本测试拒绝降级为字面求值假绿）"
    src = (
        "#include <cstdlib>\n#include <string>\n"
        "int main() {\n"
        f'    const char* v = std::getenv("{ENV_NAME}");\n'
        "    (void)v;\n"
        f"    return ({expr}) ? 0 : 1;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "probe.cpp"
        exe = Path(td) / "probe"
        cpp.write_text(src, encoding="utf-8")
        comp = subprocess.run(
            [gxx, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror",
             str(cpp), "-o", str(exe)],
            capture_output=True, text=True, timeout=120)
        assert comp.returncode == 0, f"表达式编译失败 expr={expr!r}:\n{comp.stderr}"
        results = []
        for value, _expected in cases:
            env = dict(os.environ)
            env.pop(ENV_NAME, None)
            if value is not None:
                env[ENV_NAME] = value
            run = subprocess.run([str(exe)], env=env, capture_output=True,
                                 text=True, timeout=30)
            assert run.returncode in (0, 1), (
                f"探针退出码异常 env={value!r} rc={run.returncode} err={run.stderr!r}")
            results.append(run.returncode == 0)
        return results


def _mismatch_ids(expr, rule_prefix):
    """评估器：编译 expr 跑语义表，返回与期望不符的规则 ID 列表（空=全配）。"""
    got = _compile_and_run_table(expr, SEMANTIC_TABLE)
    ids = []
    for (value, expected), actual in zip(SEMANTIC_TABLE, got):
        if actual != expected:
            ids.append(f"{rule_prefix}:env={value!r} 期望{expected} 实测{actual}")
    return ids


class MoeMicroMegaDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = _read_lines()
        cls.full = "\n".join(cls.lines)
        cls.p_start, cls.p_end, cls.slice_text = _parse_slice(cls.lines)
        m = re.search(r"return\s+(.+?)\s*;", cls.slice_text)
        assert m, "解析切片内未找到 return 表达式"
        cls.expr = m.group(1).strip()

    # ---------- R-ANCHOR：解析点存在与逐字锚（切片限域） ----------

    def test_r1_parse_point_line_anchors(self):
        # 行号写死断言：漂移即红（合同基线变更须显式更新本测试并复核语义）
        self.assertIn("static const bool micro_mega_on = [] {",
                      self.lines[PARSE_LINE - 1],
                      f"R1: 解析 lambda 行漂移，{PARSE_LINE} 行现为: {self.lines[PARSE_LINE - 1]!r}")
        self.assertIn('std::getenv("HERD_MUSA_MOE_MICRO_MEGA")',
                      self.lines[GETENV_LINE - 1])
        self.assertIn(RETURN_ANCHOR, self.lines[RETURN_LINE - 1])
        self.assertEqual(self.p_start + 1, PARSE_LINE)
        self.assertEqual(self.p_end + 1, RETURN_LINE + 1)

    def test_r1_slice_anchors_verbatim(self):
        self.assertIn(GETENV_ANCHOR, self.slice_text)
        self.assertIn(RETURN_ANCHOR, self.slice_text)
        self.assertEqual(self.expr, "v && v[0] == '1'",
                         "R1: 现场返回式已变（整串/abort 形态），须按现场改写语义表并注明差异")

    def test_r1_getenv_total_baseline_no_bypass(self):
        # 全文精确 env 字符串 getenv 次数基线 = 1（仅解析点），防绕过直读
        count = self.full.count(GETENV_ANCHOR)
        self.assertEqual(count, GETENV_BASELINE,
                         f"R1: getenv 精确计数漂移 现场基线={GETENV_BASELINE} 实测={count}；"
                         "新增直读须先收编到 micro_mega_on 并更新基线")
        # 切片内恰含全部 1 处（消费点裸读即被此条与消费点测试双杀）
        self.assertEqual(self.slice_text.count(GETENV_ANCHOR), GETENV_BASELINE)

    # ---------- R-REJECT：切片内拒绝基线（松散形态预期 0） ----------

    def test_r3_slice_reject_baseline_zero(self):
        self.assertEqual(self.slice_text.count("std::abort("), ABORT_BASELINE,
                         "R3: 解析切片出现 std::abort，现场已非松散二值，"
                         "须按现场逐字改写并在记录注明与任务描述差异")
        # 具名非法拒绝分支形态基线同为 0
        for pat in (r"std::fprintf\s*\(\s*stderr", r"invalid[a-z_]*\s*[\"']",
                    r"HerdAbort|HERD_ABORT|fail[-_ ]?closed"):
            self.assertIsNone(re.search(pat, self.slice_text, re.IGNORECASE),
                              f"R3: 解析切片出现具名拒绝形态 {pat!r}，基线应为 0")

    # ---------- R-TABLE：语义表（编译截取真表达式实测） ----------

    def test_r2_semantic_table_compiled_probe(self):
        ids = _mismatch_ids(self.expr, "R2-TABLE")
        self.assertEqual(ids, [],
                         "R2: 真表达式编译实测与锁定语义表不符（松散首字符现状）：\n"
                         + "\n".join(ids))

    # ---------- R-CONSUME：消费点选择与前置门 ----------

    def test_r4_consume_point_and_gates(self):
        # 消费 if 在解析点之后，且选择 mega 路径
        consume_idx = None
        for i, ln in enumerate(self.lines):
            if "if (micro_mega_on" in ln:
                consume_idx = i
                break
        self.assertIsNotNone(consume_idx, "R4: 未找到 micro_mega_on 消费 if")
        self.assertEqual(consume_idx + 1, CONSUME_IF_LINE,
                         f"R4: 消费 if 行漂移，期望 {CONSUME_IF_LINE} 实测 {consume_idx + 1}")
        self.assertGreater(consume_idx, self.p_end, "R4: 消费点须在解析之后")
        window = "\n".join(self.lines[consume_idx:consume_idx + 24])
        self.assertIn("imma_u4_moe_micro_mega_32cta_512_kernel<<<32u, 512u",
                      window, "R4: micro_mega_on 为真时未选择 32-CTA mega 单发路径")
        # 现场前置门逐项列明（任一缺失即红；false 时不进此块、回退后续既有路径）
        gates = [
            "!inline_has_parity", "!sh_is_tp2_256", "n == 1", "n_used == 8",
            "!info.is_u3", "info.n_embd == 2048", "info.n_ff == 512",
            "append_sh", "shared_append->gu_already_done",
            "shared_append->moe_slot_bar != nullptr", "do_inline_route",
            "device_has_32_mps()",
        ]
        if_head = "\n".join(self.lines[consume_idx:consume_idx + 6])
        for g in gates:
            self.assertIn(g, if_head, f"R4: 消费门缺前置条件 {g!r}（头块: {if_head!r}）")
        # mp 计数下界在 device_has_32_mps lambda 内（解析与消费之间，缓存 >= 32）
        helper = "\n".join(self.lines[self.p_end:consume_idx])
        self.assertIn("cudaDevAttrMultiProcessorCount", helper)
        self.assertRegex(helper, r">=\s*32")
        # 命中后立即 return true（单发短路），未命中自然落出 if 走既有路径
        self.assertIn("return true;", window)

    # ---------- R-MUT：变异体须被杀（编译评估器判红） ----------

    def test_mut_m1_default_flip_killed(self):
        # M1 翻转缺省：改恒 true（unset 期望 false 必红）规则 R-M1-DEFAULT-FLIP
        ids = _mismatch_ids("true", "R-M1-DEFAULT-FLIP")
        self.assertTrue(ids, "M1 逃逸：恒 true 未被评估器判红")
        self.assertTrue(any("env=None" in i for i in ids),
                        f"M1 须以 unset 案例判红，实际: {ids}")

    def test_mut_m2_strict_string_killed(self):
        # M2 收紧整串：松散首字符语义被改（"1abc" true->false 必红）规则 R-M2-LOOSE-FIRST-CHAR
        ids = _mismatch_ids('v && std::string(v) == "1"', "R-M2-LOOSE-FIRST-CHAR")
        self.assertTrue(ids, "M2 逃逸：整串严格比较未被评估器判红")
        self.assertTrue(any("'1abc'" in i for i in ids),
                        f"M2 须以 1abc 区分用例判红，实际: {ids}")

    def test_mut_m3_const_false_killed(self):
        # M3 删解析改恒 false（剥离负例：删解析点后判红非空转）规则 R-M3-PARSE-DELETED
        ids = _mismatch_ids("false", "R-M3-PARSE-DELETED")
        self.assertTrue(ids, "M3 逃逸（剥离负例失效）：恒 false 与语义表全配，评估器空转")
        self.assertTrue(any("'1'" in i for i in ids),
                        f"M3 须以 '1' 命中案例判红，实际: {ids}")

    def test_mut_m4_anchor_stripped_red(self):
        # M4 锚剥离负例：切片删 getenv 行后锚断言必失败（规则 R-M4-ANCHOR-STRIP）
        stripped = "\n".join(ln for ln in self.slice_text.splitlines()
                             if "std::getenv" not in ln)
        self.assertNotIn(GETENV_ANCHOR, stripped,
                         "R-M4: 剥离后锚仍在，负例无效（测试自身失效）")
        self.assertFalse(GETENV_ANCHOR in stripped and RETURN_ANCHOR in stripped,
                         "R-M4 逃逸：删解析点后锚组合仍判绿，评估器空转")


if __name__ == "__main__":
    unittest.main(verbosity=2)
