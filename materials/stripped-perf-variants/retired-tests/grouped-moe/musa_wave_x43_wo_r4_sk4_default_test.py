"""Wave X43 — `HERD_MUSA_WO_R4_SK4` 解析语义静态合同（本域）。

分工与边界（只锁当前现场语义，不主张收紧）：
- 只锁 `imma_musa_wo_r4_sk4_enabled()` 的当前诊断/路由开关语义：缺省 false +
  现场判定形态（松散首字符，无末尾校验）、非法值处理（无 abort/具名拒绝，
  计数基线 0）、精确 env getenv 全文计数基线（限 `imma_u4_experts.hip` 本文件）。
- 不验真机吞吐、不主张把松散判定收紧为 fail-closed、不主张翻转缺省值。
- 与兄弟开关 `HERD_MUSA_WO_256CTA_INLINE`、`HERD_MUSA_WO_PREQ_MIN_ROWS`、
  `HERD_MUSA_WO_PERHEAD128_IMMA` 无关：本测试只断言它们在本文件仍存在
  （独立性锚），不复述其语义；所有替换/计数锚均限定 env 精确字符串或
  解析切片，禁止全文 replace 误杀。
- 与既有覆盖分工：`musa_wave_m10s4_..._wor4_test.py` 以文本 helper 锁
  `v[0]=='1'` 形态并在合成 GOLDEN 副本上杀翻转变异，但其 GOLDEN 即松散
  形态且无语义表执行；`musa_wave_m10u12_..._test.py` 以符号执行锁 7 项
  语义（None/""/"0"/"1"/"2"/"true"/" 1"）却缺 "00"/"10"/"1abc" 三区分
  用例，且其变异体 M06 改的是 GOLDEN 精确形态 `v[0]=='1' && v[1]=='\0'`
  （非现场形态）；`musa_wave_m10t3_..._test.py` 只锁 return 文本。
  本域补：以编译截取真解析体子进程实测 11 项语义表、用 "10"/"1abc"
  把松散首字符形态与精确单字符形态区分开、getenv 计数基线与
  abort 基线、现场三变异体（翻转缺省/改首字符/硬加末尾校验）+剥离负例。

现场锚（2026-12-17 grep 复核，行号写死）：
- `features/grouped-moe/src/imma_u4_experts.hip:2574` 函数定义；
  :2576 `std::getenv("HERD_MUSA_WO_R4_SK4")` 原文；
  :2577 `return v && v[0] == '1';`（当前锁定语义：松散首字符，
  无 `v[1]=='\0'` 末尾校验——"10"/"1abc" 期望 true）。
- 消费点：:2586（f32 launcher）与 :3500（mulsig launcher）各一次门控；
  回退调用点 :25106 与 :25490。
- 非法值处理基线：解析切片内 abort/具名拒绝计数 == 0（松散形态）。
"""

import os
import re
import subprocess
import tempfile
import unittest

ENV = "HERD_MUSA_WO_R4_SK4"
FN = "imma_musa_wo_r4_sk4_enabled"
SRC = os.path.join(os.path.dirname(__file__), "..", "src", "imma_u4_experts.hip")

# 行号锚（grep 复核写死；漂移时具名失败，由维护者更新而非放宽）
LINE_FN = 2574
LINE_GETENV = 2576
LINE_RETURN = 2577
LINE_GATE_F32 = 2586
LINE_GATE_MULSIG = 3500

GATE_LINE = (
    "if (!imma_musa_wo_r4_sk4_enabled() || (n_pad & 63) != 0 "
    "|| n_pad < 1024) return false;"
)
RETURN_LINE = "return v && v[0] == '1';"
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");'

# 11 项语义表（含 "00"/"10"/"1abc" 三区分用例）。
# 当前锁定语义 = 松散首字符：仅 v[0]=='1' 为 true，其余（含 unset）false。
SEMANTIC_TABLE = [
    (None, False),    # unset
    ("", False),      # 空串
    ("0", False),
    ("00", False),
    ("1", True),
    ("10", True),     # 区分用例：松散首字符 true；精确单字符形态将为 false
    ("1abc", True),   # 区分用例：同上
    ("abc", False),
    (" 1", False),    # 前导空格：首字符非 '1'
    ("true", False),
    ("2", False),
]

# 兄弟开关（仅独立性存在锚，语义不在本域）
SIBLING_ENVS = [
    "HERD_MUSA_WO_256CTA_INLINE",
    "HERD_MUSA_WO_PREQ_MIN_ROWS",
    "HERD_MUSA_WO_PERHEAD128_IMMA",
]

# 既有覆盖分工锚（只读存在性；语义分工见 docstring）
PRIOR_TESTS = [
    "musa_wave_m10s4_gdn_o07_serp_seqs4_wor4_test.py",
    "musa_wave_m10u12_packed_r3a_u3r8_test.py",
    "musa_wave_m10t3_use_m4_and_wo_mulsig_r4_test.py",
]


def extract_function(text, name):
    """从 `name` 定义行起大括号平衡取函数全文；缺失返回 None。"""
    m = re.search(r"^\s*static\s+inline\s+bool\s+" + re.escape(name) + r"\s*\(", text, re.M)
    if not m:
        return None
    brace = text.find("{", m.end())
    if brace < 0:
        return None
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():i + 1]
    return None


def compile_and_run_table(fn_text):
    """编译截取真解析体子进程，逐 env 值独立进程实测语义表。

    返回 (results, error)。static const bool 懒初始化只跑一次，
    故每值必须独立 exec 进程。
    """
    code = (
        "#include <cstdio>\n#include <cstdlib>\n\n"
        + fn_text
        + "\nint main() { std::printf(\"%d\\n\", "
        + FN
        + "() ? 1 : 0); return 0; }\n"
    )
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "probe.cpp")
        exe = os.path.join(td, "probe")
        with open(src, "w") as fh:
            fh.write(code)
        cpl = subprocess.run(
            ["g++", "-O0", "-std=c++17", "-o", exe, src],
            capture_output=True, text=True, timeout=60,
        )
        if cpl.returncode != 0:
            return None, "compile failed: " + cpl.stderr.strip()[:400]
        results = {}
        for env_v, _exp in SEMANTIC_TABLE:
            env = dict(os.environ)
            env.pop(ENV, None)
            if env_v is not None:
                env[ENV] = env_v
            run = subprocess.run(
                [exe], env=env, capture_output=True, text=True, timeout=10,
            )
            key = "unset" if env_v is None else env_v
            results[key] = (run.returncode, run.stdout.strip())
        return results, None


def evaluate(fn_text, full_text):
    """评估器：对给定解析切片+全文返回违规规则集（空=绿）。"""
    bad = {}
    if fn_text is None:
        bad.setdefault("R1_PARSE_POINT", []).append("函数缺失或大括号不平衡")
        return bad

    # R1 解析点存在 + 原文锚 + 现场形态（松散首字符，无末尾校验）
    if f'std::getenv("{ENV}")' not in fn_text:
        bad.setdefault("R1_PARSE_POINT", []).append("切片内无精确 getenv 原文锚")
    if RETURN_LINE not in fn_text:
        bad.setdefault("R1_RETURN_FORM", []).append(
            "返回行非现场锁定形态 `%s`" % RETURN_LINE)
    for forbidden, why in [
        ("v[1]", "出现 v[1] 下标（硬加末尾校验）"),
        ("strcmp", "出现 strcmp（精确形态）"),
        ("== '\\0'", "出现 == '\\0' 末尾校验"),
        ('== "\\0"', '出现 == "\\0" 末尾校验'),
    ]:
        if forbidden in fn_text:
            bad.setdefault("R1_RETURN_FORM", []).append(why)

    # R2 语义表真编译实测
    results, err = compile_and_run_table(fn_text)
    if err is not None:
        bad.setdefault("R2_SEMANTIC_TABLE", []).append(err)
    else:
        for env_v, exp in SEMANTIC_TABLE:
            key = "unset" if env_v is None else env_v
            rc, out = results[key]
            if rc != 0 or out != ("1" if exp else "0"):
                bad.setdefault("R2_SEMANTIC_TABLE", []).append(
                    "%s=%r 实测 rc=%d out=%r，期望 %s（松散首字符锁定语义）"
                    % (ENV, env_v, rc, out, exp))

    # R3 非法值处理基线：切片内 abort/具名拒绝计数 == 0
    n_abort = len(re.findall(r"\babort\s*\(", fn_text))
    n_named = len(re.findall(r"fprintf\s*\([^)]*" + re.escape(ENV), fn_text, re.S))
    if n_abort != 0:
        bad.setdefault("R3_ABORT_BASELINE", []).append(
            "切片内 abort 计数=%d，基线 0" % n_abort)
    if n_named != 0:
        bad.setdefault("R3_ABORT_BASELINE", []).append(
            "切片内具名拒绝 fprintf 计数=%d，基线 0" % n_named)

    # R4 消费点门控 + getenv 全文计数基线（限本文件，精确串）
    n_getenv = full_text.count('std::getenv("%s")' % ENV)
    if n_getenv != 1:
        bad.setdefault("R4_GETENV_COUNT", []).append(
            "全文精确 getenv 计数=%d，基线 1" % n_getenv)
    if full_text.count(GATE_LINE) != 2:
        bad.setdefault("R4_CONSUME_GATE", []).append(
            "门控行出现 %d 次，基线 2（f32 :%d + mulsig :%d）"
            % (full_text.count(GATE_LINE), LINE_GATE_F32, LINE_GATE_MULSIG))
    for launcher in ("imma_launch_u4_f32_4096_r4_sk4",
                     "imma_launch_u4_mulsig_4096_r4_sk4"):
        if full_text.count("if (!%s(" % launcher) != 1:
            bad.setdefault("R4_CONSUME_GATE", []).append(
                "%s 回退调用点计数非 1" % launcher)
    # 兄弟开关独立性存在锚（只锁存在，不锁语义）
    for sib in SIBLING_ENVS:
        if full_text.count('getenv("%s")' % sib) < 1:
            bad.setdefault("R4_SIBLING_ANCHOR", []).append(
                "兄弟开关 %s 在本文件缺失（独立性锚漂移）" % sib)
    return bad


class TestWoR4Sk4Default(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SRC) as fh:
            cls.text = fh.read()
        cls.lines = cls.text.splitlines()
        cls.fn = extract_function(cls.text, FN)

    # ---- 行号锚（现场形态逐字） ----
    def test_line_anchors(self):
        self.assertIn(FN, self.lines[LINE_FN - 1])
        self.assertIn(GETENV_LINE, self.lines[LINE_GETENV - 1])
        self.assertEqual(self.lines[LINE_RETURN - 1].strip(), RETURN_LINE)
        self.assertIn(GATE_LINE, self.lines[LINE_GATE_F32 - 1])
        self.assertIn(GATE_LINE, self.lines[LINE_GATE_MULSIG - 1])

    # ---- 活体全绿 ----
    def test_live_contract_green(self):
        self.assertIsNotNone(self.fn, "解析函数切片未截取到")
        bad = evaluate(self.fn, self.text)
        self.assertEqual({}, bad, "现场合同未满足: %s" % bad)

    # ---- 变异体（内存副本、限解析切片，逐个须被期望规则判红） ----
    def _mutant(self, old, new):
        assert old in self.fn, "变异锚缺失: %r" % old
        return self.fn.replace(old, new, 1)

    def test_m1_flip_default_killed(self):
        # 翻转缺省 false→true：unset 用语义表杀，精确改法为 `!v || ...`
        mut = self._mutant(RETURN_LINE, "return !v || v[0] == '1';")
        bad = evaluate(mut, self.text)
        self.assertIn("R2_SEMANTIC_TABLE", bad, "M1 未杀: %s" % bad)

    def test_m2_first_char_9_killed(self):
        # 首字符判定 '1'→'9'：合法用例 "1" 用语义表杀
        mut = self._mutant("v[0] == '1'", "v[0] == '9'")
        bad = evaluate(mut, self.text)
        self.assertIn("R2_SEMANTIC_TABLE", bad, "M2 未杀: %s" % bad)

    def test_m3_hardened_exact_killed(self):
        # 现场无末尾校验 → 硬加 `&& v[1]=='\0'` 精确化，用 "10"/"1abc" 区分用例杀
        mut = self._mutant(RETURN_LINE, "return v && v[0] == '1' && v[1] == '\\0';")
        bad = evaluate(mut, self.text)
        self.assertIn("R2_SEMANTIC_TABLE", bad, "M3 未杀: %s" % bad)
        self.assertIn("R1_RETURN_FORM", bad, "M3 未触形态负断言: %s" % bad)

    def test_m4_stripped_negative_killed(self):
        # 剥离负例：删解析点后判红非空转
        bad = evaluate(None, self.text)
        self.assertIn("R1_PARSE_POINT", bad, "M4 未杀: %s" % bad)

    # ---- 与既有覆盖分工锚（只读存在性） ----
    def test_prior_coverage_anchors_present(self):
        here = os.path.dirname(__file__)
        for name in PRIOR_TESTS:
            p = os.path.join(here, name)
            self.assertTrue(os.path.exists(p), "分工锚文件缺失: %s" % name)
            with open(p) as fh:
                self.assertIn(ENV, fh.read(), "分工锚 %s 不再提及 %s" % (name, ENV))


if __name__ == "__main__":
    unittest.main(verbosity=2)
