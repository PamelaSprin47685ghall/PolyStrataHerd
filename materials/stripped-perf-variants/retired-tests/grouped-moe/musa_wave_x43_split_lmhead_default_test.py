"""Wave X43: HERD_MUSA_SPLIT_LMHEAD 解析缺省语义对抗性静态合同测试。

被测对象（只读，禁止改源码）:
  features/grouped-moe/src/musa_sym_pp.hip
  - MUSA 分支解析体 `sym_split_lmhead_enabled_by_env`（定义 :1390，getenv :1392）
  - HIP 分支 stub `sym_split_lmhead_enabled_by_env() { return false; }`（:1377）
  - 唯一消费点 `sym_lmhead_split_ensure` 守卫（:2384）

现场形态（2026-12-17 以 grep/精读逐字核对，与盘点记述的差异在此注明）:
  盘点记「缺省 OFF；"1" 开；余者 fail-closed abort」——现场不成立。
  MUSA 分支现场为松散首字符形态，无 v[1]=='\\0' 末尾校验、无 fprintf、无 abort:
      const char* v = std::getenv("HERD_MUSA_SPLIT_LMHEAD");
      return !(v && v[0] == '0');
  即当前锁定语义为「缺省 ON，仅首字符 '0' 关闭」:
      unset->True  ""->True   "0"->False  "1"->True   "2"->True
      "10"->True   "01"->False "abc"->True " 1"->True "true"->True
  HIP 分支（STRATA_USE_HIP/__HIP_PLATFORM_AMD__）则恒 `return false;`，
  与 MUSA 分支缺省值刻意不同轴，本测试逐站点分别锁定，不混写。

分工与边界（与既有覆盖的关系，精读定性）:
  - 既有 `musa_wave_m1b_o22_split_lmhead_test.py` 已覆盖:
      `_eval_env_default_on_semantics`（:536-554，静态 regex 断缺省 ON +
      v[0]=='0' 关闭形态）与 golden 快照变异体 M06_env_default_off
      （:1882，对内联 golden 文本而非 live 解析体）。
    它没有: 编译截取真解析体的语义表实测、"" / "01" / " 1" 区分用例、
    精确 env getenv 全文计数基线、HIP stub 轴、live body 变异体。
  - 本文件补上述四项 + live body 内存变异体（含剥离负例），
    不冒充首锁派发形态（wkey 位、stage1 门控、多流禁 split 仍是 m1b 领地）。
  - 只锁当前语义（MUSA 缺省 ON + 松散首字符形态、HIP 恒 OFF)、
    当前无 abort 基线与计数基线；不验真机、不主张收紧 fail-closed、
    不主张翻默认（改默认须先改本合同期望并具名说明）。
  - 与 HERD_MUSA_SYM_PP / HERD_MUSA_SYM_EP2 / HERD_MUSA_SYM_TP2 独立:
    三兄弟仅核对精确 env 名独立行与计数，禁止全文 replace 混写。

规则编号:
  R1 解析点行号与 getenv 原文锚
  R2 缺省语义表（编译截取真解析体 CCT 子进程逐项实测 + 评估器预测交叉）
  R3 当前无-abort 基线（松散形态专属；现场若加 abort 本规则将判红提示改判）
  R4 精确 env/getenv/函数名计数基线（限 musa_sym_pp.hip 全文）
  R5 消费点门控行（2384 守卫 + GPU0 镜像分半路径位置）
  R6 HIP stub 轴（恒 OFF，与 MUSA 缺省 ON 分轴锁定）
  R7 变异体（内存副本、限解析切片，逐个断言评估器判红含规则 ID）
  R8 与兄弟开关独立性（SYM_PP/SYM_EP2 独立行计数；TP2 本文零解析）
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEST_DIR.parents[2]
SYM_HIP = REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
ENV_NAME = "HERD_MUSA_SPLIT_LMHEAD"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_SPLIT_LMHEAD")'
FUNC_NAME = "sym_split_lmhead_enabled_by_env"

# 现场锚（2026-12-17 grep 实测，行号写死；漂移即判红提示复核）
LINE_HIP_STUB = 1377
LINE_MUSA_DEF = 1390
LINE_GETENV = 1392
LINE_CONSUMER_GUARD = 2384

# 当前锁定语义表（松散首字符形态: None->True; 首字符 '0'->False; 其余->True）
EXPECTED_TABLE = [
    (None, True),
    ("", True),
    ("0", False),
    ("1", True),
    ("2", True),
    ("10", True),
    ("01", False),
    ("abc", True),
    (" 1", True),
    ("true", True),
]

LOOSE_RE = re.compile(r"!\s*\(\s*v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'\s*\)")
DEF_RE = re.compile(r"bool\s+sym_split_lmhead_enabled_by_env\s*\(\)\s*noexcept\s*\{")


def read_text():
    return SYM_HIP.read_text(encoding="utf-8")


def line_no_of(text, offset):
    return text.count("\n", 0, offset) + 1


def extract_musa_body(text):
    """定位含精确 getenv 的 MUSA 定义并按 brace 平衡截取函数体（含签名）。"""
    for m in DEF_RE.finditer(text):
        start = m.start()
        depth = 0
        i = m.end() - 1  # '{' 位置
        in_str = False
        in_chr = False
        esc = False
        while i < len(text):
            c = text[i]
            if esc:
                esc = False
            elif c == "\\" and (in_str or in_chr):
                esc = True
            elif in_str:
                if c == '"':
                    in_str = False
            elif in_chr:
                if c == "'":
                    in_chr = False
            elif c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    cand = text[start : i + 1]
                    # 多定义时只取含精确 getenv 的 MUSA 解析体（跳过 HIP stub）。
                    if GETENV_ANCHOR in cand:
                        return cand, start, i + 1
                    break
            i += 1
    return None, -1, -1


def predict_loose(val):
    if val is None:
        return True
    return not (len(val) >= 1 and val[0] == "0")


def evaluate(body):
    """静态合同评估器: 返回规则 ID 列表（空=通过）。供 live 与变异体共用。"""
    errs = []
    if body is None or GETENV_ANCHOR not in body:
        return ["R1_PARSE_ANCHOR"]
    if FUNC_NAME not in body:
        errs.append("R1_PARSE_ANCHOR")
    if not LOOSE_RE.search(body):
        errs.append("R2_DEFAULT_SEMANTICS")
        return errs
    # 当前形态逐字基线: 无末尾校验 v[1]=='\0'（现场松散形态专属锁定）
    if re.search(r"v\s*\[\s*1\s*\]\s*==\s*'\\0'", body):
        errs.append("R2_DEFAULT_SEMANTICS")
    # R3: 当前松散基线专属——无 abort / 无具名 FATAL fprintf。
    if "std::abort" in body:
        errs.append("R3_ABORT_BASELINE")
    if "FATAL" in body and "fprintf" in body:
        errs.append("R3_ABORT_BASELINE")
    # 语义表预测交叉（映射被改时 predict 与期望表错位即判红）
    for val, exp in EXPECTED_TABLE:
        if predict_loose(val) != exp:
            errs.append("R2_DEFAULT_SEMANTICS")
            break
    return errs


def compile_harness(body, td):
    src = Path(td) / "harness.cpp"
    exe = Path(td) / "harness"
    src.write_text(
        '#include <cstdio>\n#include <cstdlib>\n'
        + body
        + '\nint main() { std::printf("%d\\n", '
        + FUNC_NAME
        + "() ? 1 : 0); return 0; }\n",
        encoding="utf-8",
    )
    cxx = shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise AssertionError("R2_CCT_SETUP: 无 g++/c++，无法编译截取解析体")
    r = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-w", str(src), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError("R2_CCT_SETUP: harness 编译失败:\n" + r.stderr[:4000])
    return exe


def run_env(exe, val):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if val is not None:
        env[ENV_NAME] = val
    r = subprocess.run([str(exe)], capture_output=True, text=True,
                       env=env, timeout=30)
    if r.returncode != 0:
        return ("abort", r.returncode, r.stderr)
    out = r.stdout.strip()
    if out == "1":
        return (True, 0, r.stderr)
    if out == "0":
        return (False, 0, r.stderr)
    return ("bad_out", r.returncode, r.stderr + "|" + r.stdout)


class SplitLmheadDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read_text()
        cls.body, cls.start, cls.end = extract_musa_body(cls.text)
        cls.body_first_line = (
            line_no_of(cls.text, cls.start) if cls.start >= 0 else -1
        )

    # R1: 解析点存在、行号、getenv 原文锚（直接读取，无 helper 间接转发）
    def test_r1_parse_anchor_lines(self):
        self.assertIsNotNone(self.body, "R1_PARSE_ANCHOR: 未定位含 getenv 的解析定义")
        self.assertEqual(self.body_first_line, LINE_MUSA_DEF,
                         f"R1_PARSE_ANCHOR: MUSA 定义行={self.body_first_line} 期望 {LINE_MUSA_DEF}")
        idx = self.text.index(GETENV_ANCHOR)
        self.assertEqual(line_no_of(self.text, idx), LINE_GETENV,
                         f"R1_PARSE_ANCHOR: getenv 行={line_no_of(self.text, idx)} 期望 {LINE_GETENV}")
        self.assertIn(GETENV_ANCHOR, self.body)
        # 现场直读形态: getenv 在解析体内直接出现（非 helper 间接），
        # 且 return 表达式紧随其后（下一逻辑行含 !(v && v[0] == '0')）
        self.assertRegex(self.body, LOOSE_RE)
        get_line = LINE_GETENV
        lines = self.text.splitlines()
        self.assertIn("return !(v && v[0] == '0');", lines[get_line])  # :1393

    # R2: 编译截取真解析体，CCT 子进程逐项实测语义表（松散首字符、缺省 ON）
    def test_r2_semantic_table_cct(self):
        self.assertEqual(evaluate(self.body), [],
                         f"评估器对 live 解析体判红: {evaluate(self.body)}")
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(self.body, td)
            for val, exp in EXPECTED_TABLE:
                got, rc, err = run_env(exe, val)
                self.assertEqual(rc, 0,
                                 f"R2_CCT: env={val!r} 非零退出 rc={rc} err={err[:500]}")
                self.assertEqual(got, exp,
                                 f"R2_CCT: env={val!r} 实测={got} 期望={exp}（松散首字符形态）")
                self.assertEqual(predict_loose(val), exp,
                                 f"R2_CCT: 预测器自洽 env={val!r}")

    # R3: 当前无-abort 基线（与松散形态绑定；加 abort 须改本合同）
    def test_r3_no_abort_baseline(self):
        self.assertNotIn("std::abort", self.body,
                         "R3_ABORT_BASELINE: live 解析体出现 std::abort，与当前松散基线不符")
        self.assertNotIn("FATAL", self.body)
        self.assertEqual(evaluate(self.body), [])

    # R4: 精确计数基线（限本文件全文；禁止子串混写兄弟开关）
    def test_r4_count_baselines(self):
        self.assertEqual(self.text.count(ENV_NAME), 1,
                         f"R4_COUNT: HERD_MUSA_SPLIT_LMHEAD 全文={self.text.count(ENV_NAME)} 期望 1")
        self.assertEqual(self.text.count(GETENV_ANCHOR), 1,
                         f"R4_COUNT: getenv 精确={self.text.count(GETENV_ANCHOR)} 期望 1")
        # 函数名: HIP stub 定义 + MUSA 定义 + 1 消费调用 = 3 处行内出现
        name_lines = [n for n, ln in enumerate(self.text.splitlines(), 1)
                      if FUNC_NAME in ln]
        self.assertEqual(name_lines, [LINE_HIP_STUB, LINE_MUSA_DEF, LINE_CONSUMER_GUARD],
                         f"R4_COUNT: 函数名行={name_lines} 期望 [{LINE_HIP_STUB},{LINE_MUSA_DEF},{LINE_CONSUMER_GUARD}]")
        defs = DEF_RE.findall(self.text)
        self.assertEqual(len(defs), 2, f"R4_COUNT: 定义数={len(defs)} 期望 2（HIP stub + MUSA）")

    # R5: 消费点门控（解析结果 false 回退、true 走双卡分半前置守卫）
    def test_r5_consumer_gate(self):
        lines = self.text.splitlines()
        self.assertEqual(
            lines[LINE_CONSUMER_GUARD - 1].strip(),
            "if (!sym_split_lmhead_enabled_by_env() || !sym_pp_is_ready() || sym_ep2_is_ready()) return false;",
            f"R5_CONSUMER: 消费点行漂移: {lines[LINE_CONSUMER_GUARD - 1]!r}")
        # true 路径: 守卫通过后进入 GPU0 半镜像分配（cudaSetDevice(0) 于其后不久）
        tail = "\n".join(lines[LINE_CONSUMER_GUARD - 1: LINE_CONSUMER_GUARD + 60])
        self.assertIn("cudaSetDevice(0)", tail,
                      "R5_CONSUMER: 守卫后未见 GPU0 分半镜像路径锚 cudaSetDevice(0)")
        # false 路径: 守卫行本身即 return false（回退单卡全量 lm_head 的入口条件）
        self.assertIn("return false;", lines[LINE_CONSUMER_GUARD - 1])

    # R6: HIP 分支 stub 恒 OFF 轴（与 MUSA 缺省 ON 分轴，逐字锁定）
    def test_r6_hip_stub_axis(self):
        lines = self.text.splitlines()
        self.assertEqual(
            lines[LINE_HIP_STUB - 1].strip(),
            "bool sym_split_lmhead_enabled_by_env() noexcept { return false; }",
            f"R6_HIP_STUB: HIP stub 行漂移: {lines[LINE_HIP_STUB - 1]!r}")
        # HIP 段（1377 之前区域）不得出现精确 getenv（恒 OFF 不读 env）
        hip_region = "\n".join(lines[: LINE_HIP_STUB - 1])
        self.assertNotIn(GETENV_ANCHOR, hip_region)

    # R8: 与兄弟开关独立性（精确 env 名独立行；TP2 本文零解析）
    def test_r8_sibling_independence(self):
        for env, _line in [('std::getenv("HERD_MUSA_SYM_PP")', None),
                           ('std::getenv("HERD_MUSA_SYM_EP2")', None)]:
            self.assertEqual(self.text.count(env), 1,
                             f"R8_SIBLING: {env} 计数={self.text.count(env)} 期望 1")
        self.assertEqual(self.text.count("HERD_MUSA_SYM_TP2"), 0,
                         "R8_SIBLING: 本文不应解析 HERD_MUSA_SYM_TP2（其域在 seams/TP2 文件）")
        rows = {}
        for key in [GETENV_ANCHOR, 'std::getenv("HERD_MUSA_SYM_PP")',
                    'std::getenv("HERD_MUSA_SYM_EP2")']:
            rows[key] = line_no_of(self.text, self.text.index(key))
        self.assertEqual(len(set(rows.values())), 3,
                         f"R8_SIBLING: 兄弟 getenv 行不互异: {rows}")
        self.assertEqual(rows[GETENV_ANCHOR], LINE_GETENV)

    # R7: 变异体（内存副本、限解析切片；逐个断言评估器判红且规则 ID 匹配）
    def test_r7_mutants_killed(self):
        mutants = [
            # 翻转缺省（ON->OFF 形态）: unset 语义翻转，松散形态正则失配
            ("M1_flip_default_on_to_off",
             "return !(v && v[0] == '0');",
             "return v && v[0] == '1';",
             "R2_DEFAULT_SEMANTICS"),
            # 首字符映射改写: 关闭字符 '0'->'1'，长值/缺省语义变化
            ("M2_first_char_map_0_to_1",
             "v[0] == '0'",
             "v[0] == '1'",
             "R2_DEFAULT_SEMANTICS"),
            # 删禁用校验（末尾 return 恒 True）: "0"/"01" 不再关闭
            ("M3_delete_disable_check",
             "return !(v && v[0] == '0');",
             "return true;",
             "R2_DEFAULT_SEMANTICS"),
            # 首字符映射为 '\0': "" 与 "0" 语义互换
            ("M4_first_char_map_to_nul",
             "v[0] == '0'",
             "v[0] == '\\0'",
             "R2_DEFAULT_SEMANTICS"),
            # 严格化加末尾校验（v[1]=='\0'）: 与当前松散基线不符
            ("M5_add_tail_check_strict",
             "return !(v && v[0] == '0');",
             "return !(v && v[0] == '0' && v[1] == '\\0');",
             "R2_DEFAULT_SEMANTICS"),
            # 剥离负例: 删 getenv 解析行后判红非空转
            ("M6_strip_parse_point",
             'const char* v = std::getenv("HERD_MUSA_SPLIT_LMHEAD");',
             "const char* v = nullptr;",
             "R1_PARSE_ANCHOR"),
        ]
        for mid, old, new, expect_rule in mutants:
            self.assertIn(old, self.body, f"{mid}: 锚不在 live 解析体（设置错误）")
            mut = self.body.replace(old, new, 1)
            errs = evaluate(mut)
            self.assertTrue(errs, f"{mid}: 评估器未判红（假阴性）")
            self.assertIn(expect_rule, errs,
                          f"{mid}: 期望 {expect_rule}，实得 {errs}")
        # 剥离负例二: 整函数体置空文本必红
        self.assertTrue(evaluate(""),
                        "M7_strip_all: 空 body 评估器未判红")
        self.assertTrue(evaluate(None),
                        "M7_strip_all: None body 评估器未判红")

    # R7b: M1 变异的真编译区分（unset 实测与期望表冲突，证明区分用例有效）
    def test_r7b_mutant_m1_compiled_distinction(self):
        old = "return !(v && v[0] == '0');"
        mut = self.body.replace(old, "return v && v[0] == '1';", 1)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(mut, td)
            got_unset, rc, _ = run_env(exe, None)
            self.assertEqual(rc, 0)
            self.assertEqual(got_unset, False,
                             "M1: 变异体 unset 应为 False（与期望 True 冲突即区分）")
            got_0, rc, _ = run_env(exe, "0")
            self.assertEqual(rc, 0)
            self.assertEqual(got_0, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
