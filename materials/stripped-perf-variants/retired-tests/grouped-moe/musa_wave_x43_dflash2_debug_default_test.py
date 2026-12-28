#!/usr/bin/env python3
"""Wave X43 对抗性静态合同测试：HERD_MUSA_DFLASH2_DEBUG 存在性缺省基线（现场实测）。

被测候选（只读，禁止改源码）：env 缺口清点项 `HERD_MUSA_DFLASH2_DEBUG`。
现场锚复核结论（2026-12-17 本地实测，行号以 grep 为准、当场以函数名/逐字文本定位）：

  * grouped `features/grouped-moe/src/seams.cpp` 内带引号精确全名
    `"HERD_MUSA_DFLASH2_DEBUG"` 命中恰 1 处（开工时约 :13234，md5 见收尾对账）：
        const bool dbg_df2 = (i == 0 && std::getenv("HERD_MUSA_DFLASH2_DEBUG") != nullptr);
    裸名计数同样为 1；`std::getenv("HERD_MUSA_DFLASH2_DEBUG")` 精确计数为 1。
  * 判定形态为**纯存在性**（`!= nullptr`），不是布尔精确开关、不是松散首字符、
    不是数值回落：除 unset 外任意已设置值（含 ""、"0"、"abc"）在 `i==0` 时均为真；
    唯一关断条件是 unset 或 `i != 0`。与严格 `="1"` 开关的根本差异：
    `"0"`/`""` 在本开关下是 ON，而精确开关下是 OFF（区分用例 ZERO/EMPTY）。
  * 无非法值处理：解析行内无 abort、无具名 FATAL、无 fprintf 拒绝；
    任意非法/怪异值不报错、不回落，仅按存在性判真。消费点两处：
    `t_dr0 = dbg_df2 ? now() : {}` 计时臂与 `if (dbg_df2) { fprintf(... "[herd-df2] pos=...") }`
    日志臂，其后 `return tok0;` 不受 dbg 影响（调试旁路不改草稿返回值）。

语义表以编译截取真解析行子进程逐项实测（轴：存在性 unset/set × 值形态 × `i` 门）：
  i=0 时 UNSET->0，""、"0"、"00"、"0x"、"1"、"10"、"1abc"、"abc"、" 1"、"true"、"2"->1；
  i=1（及 i=-1）时全部取值（含已设置）->0。

本测试只锁定当前语义：存在性判据逐字形态、缺省（unset 为关）语义、非法值不拒绝基线、
grouped seams.cpp 精确 getenv/引号名计数基线（各 1）、两消费点门控锚；
不验真机执行，不主张收紧为 fail-closed/精确开关，不主张翻默认或改判据。
与相邻 env 合同分工（盘点来源：tests 目录带引号精确检索 + 既有文件精读）：
  * `HERD_MUSA_FAST_DF2` 已由 musa_wave_x15a_fast_dflash2_test.py、
    musa_wave_x39_fast_df2_fuse_shared_test.py、rocm_wave_r21a_fast_df2_gguf_test.py 锁定，
    本文件不读其解析切片、不重复断言；
  * `HERD_MUSA_DFLASH2_SLOTS` 仅在 musa_wave_x14_clean_harvest_and_df2_test.py:323
    作 init fail-closed 存在性引用（另一待锁工作），本文件不锁其语义；
  * `HERD_MUSA_DF2_DUAL` 已由 musa_wave_df2_beatloop_contract_test.py 锁定
    （默认 OFF + 非法值具名 abort），与本文件存在性形态独立，本文件不读其切片。
去重结论：grouped/turboquant/batch-copy tests 内带引号精确名与裸名
`HERD_MUSA_DFLASH2_DEBUG`、`dbg_df2` 检索零命中，无既有测试断言其缺省语义
并含翻转缺省变异体（仅存在性引用不算已锁，精读定性后新建本文件）；
docstring 与既有提及文件分工如上四文件，不混写其解析合同。

变异体（内存副本、限解析切片，逐个断言规则 ID；含剥离负例）：
  M1 存在性翻转 `!= nullptr` -> `== nullptr` -> R2_SEMANTIC_MISMATCH
     （区分用例 UNSET：基线 0、变异 1；"" 基线 1、变异 0）
  M2 判据改精确首字符 `v && v[0]=='1' && v[1]=='\\0'` -> R2_SEMANTIC_MISMATCH
     （区分用例 ZERO/EMPTY：基线 1、变异 0；TRAILING10 同理）
  M3 `i == 0` 门翻为 `i != 0` -> R2_SEMANTIC_MISMATCH
     （区分用例 i=1 且值 "1"：基线 0、变异 1）
  M4 解析行整行删除 -> R1_PARSE_VERBATIM + R1_GETENV_COUNT + R1_QUOTED_NAME_COUNT
  M5 剥离负例：仅追加裸名注释提及 -> R1_BARE_NAME_COUNT 红，
     而 R1_GETENV_COUNT/R1_PARSE_VERBATIM/R2 语义不红（注释非解析点）
  M6 消费门 `if (dbg_df2)` 改 `if (true)` -> R4_CONSUMPTION_LOG 红

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x43_dflash2_debug_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

ENV_VAR = "HERD_MUSA_DFLASH2_DEBUG"
QUOTED_NAME = '"HERD_MUSA_DFLASH2_DEBUG"'
GETENV_EXACT = 'std::getenv("HERD_MUSA_DFLASH2_DEBUG")'

# 现场逐字解析行（存在性形态；以文本锚定位，禁止写死行号）。
PARSE_LINE = (
    'const bool dbg_df2 = (i == 0 && '
    'std::getenv("HERD_MUSA_DFLASH2_DEBUG") != nullptr);'
)
PARSE_RE = re.compile(
    r"const\s+bool\s+dbg_df2\s*=\s*\(i\s*==\s*0\s*&&\s*"
    r"std::getenv\(\"HERD_MUSA_DFLASH2_DEBUG\"\)\s*!=\s*nullptr\s*\);"
)

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x43_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 语义表 12 项取值（None=unset）；存在性形态期望：仅 UNSET 为假。
SEMANTIC_VALUES: List[Tuple[str, Optional[str]]] = [
    ("UNSET", None),
    ("EMPTY", ""),
    ("ZERO", "0"),
    ("ZEROZERO", "00"),
    ("ZEROX", "0x"),
    ("ONE", "1"),
    ("TRAILING10", "10"),
    ("TRAILING1ABC", "1abc"),
    ("ABC", "abc"),
    ("SPACE1", " 1"),
    ("TRUEWORD", "true"),
    ("TWO", "2"),
]


def expected_at(case_id: str, i: int) -> bool:
    """存在性 × i 门期望：i==0 且已设置任意值(含空串)为真，否则为假。"""
    return i == 0 and case_id != "UNSET"


# ---------------------------------------------------------------------------
# 静态评估器（内存文本；计数基线限 grouped seams.cpp 带引号全名）
# ---------------------------------------------------------------------------

def evaluate(text: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    lines = text.splitlines()

    # R1: 解析点存在且逐字形态写死（存在性 != nullptr + i==0 门）
    if PARSE_LINE not in text:
        errs.append(("R1_PARSE_VERBATIM",
                     "parse line verbatim absent (presence predicate "
                     "'!= nullptr' with i==0 gate is the locked form)"))
    n_quoted = text.count(QUOTED_NAME)
    if n_quoted != 1:
        errs.append(("R1_QUOTED_NAME_COUNT",
                     f"quoted env name count={n_quoted} want 1 "
                     f"(grouped seams.cpp baseline)"))
    n_getenv = text.count(GETENV_EXACT)
    if n_getenv != 1:
        errs.append(("R1_GETENV_COUNT",
                     f"exact getenv count={n_getenv} want 1 "
                     f"(grouped seams.cpp baseline)"))
    n_bare = text.count(ENV_VAR)
    if n_bare != 1:
        errs.append(("R1_BARE_NAME_COUNT",
                     f"bare env name count={n_bare} want 1 "
                     f"(any extra mention incl. comments turns red)"))

    # R1b: 解析行位置锚（函数名/文本定位，不写死行号漂移）
    parse_idx = [k for k, ln in enumerate(lines) if PARSE_RE.search(ln)]
    if len(parse_idx) != 1:
        errs.append(("R1_PARSE_SITE_COUNT",
                     f"parse site regex hits={len(parse_idx)} want 1"))

    # R3: 非法值基线 —— 解析切片无拒绝（无 abort/FATAL/invalid 具名拒绝）
    for k in parse_idx:
        window = "\n".join(lines[max(0, k - 1):k + 2])
        if "abort" in window or "FATAL" in window or "invalid" in window:
            errs.append(("R3_NO_REJECTION_IN_SLICE",
                         "parse slice gained a named rejection/abort; "
                         "locked baseline treats every set value as true"))
    if re.search(r"invalid\s+HERD_MUSA_DFLASH2_DEBUG", text):
        errs.append(("R3_NO_INVALID_NAMED_REJECTION",
                     "named invalid-value rejection for this env appeared"))

    # R4: 消费点门控（ON 计时+日志、OFF 直通；不验执行）
    if "dbg_df2 ? std::chrono::steady_clock::now()" not in text:
        errs.append(("R4_CONSUMPTION_TIMING",
                     "timing arm 'dbg_df2 ? steady_clock::now()' absent"))
    log_ok = False
    for k, ln in enumerate(lines):
        if re.search(r"if\s*\(\s*dbg_df2\s*\)\s*\{", ln):
            tail = "\n".join(lines[k:k + 10])
            if "[herd-df2] pos=" in tail:
                log_ok = True
            break
    if not log_ok:
        errs.append(("R4_CONSUMPTION_LOG",
                     "'if (dbg_df2) { ... [herd-df2] pos= ... }' absent"))
    if "return tok0;" not in text:
        errs.append(("R4_RETURN_UNCHANGED",
                     "'return tok0;' anchor absent (debug must not alter "
                     "the draft return value on either path)"))
    return errs


def rule_ids(errs: List[Tuple[str, str]]) -> List[str]:
    return [r for r, _ in errs]


# ---------------------------------------------------------------------------
# 编译截取真解析行子进程（CCT 语义表实测，非字符串存在性冒充）
# ---------------------------------------------------------------------------

def extract_parse_line(text: str) -> Optional[str]:
    for ln in text.splitlines():
        m = PARSE_RE.search(ln)
        if m:
            return m.group(0)
    return None


def compile_probe(body_line: str) -> Tuple[Optional[pathlib.Path], str]:
    key = hashlib.sha256(body_line.encode()).hexdigest()[:16]
    exe = CACHE_DIR / f"x43_df2debug_probe_{key}"
    if exe.exists():
        return exe, ""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None, "no host C++ compiler"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        "static bool probe(int i) {\n"
        f"    {body_line}\n"
        "    return dbg_df2;\n}\n"
        "int main(int argc, char** argv) {\n"
        "    int i = argc > 1 ? std::atoi(argv[1]) : 0;\n"
        "    std::printf(\"%d\\n\", probe(i) ? 1 : 0);\n"
        "    return 0;\n}\n"
    )
    src = CACHE_DIR / f"x43_df2debug_probe_{key}.cpp"
    src.write_text(code)
    r = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe), str(src)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None, r.stderr[-2000:]
    return exe, ""


def semantic_errors(body_line: str) -> List[Tuple[str, str]]:
    """对给定解析行体跑 12 值 × i∈{0,1,-1} 子进程表，逐项对期望比。"""
    exe, err = compile_probe(body_line)
    if exe is None:
        return [("R2_COMPILE", f"compile failed: {err}")]
    errs: List[Tuple[str, str]] = []
    for i in (0, 1, -1):
        for case_id, value in SEMANTIC_VALUES:
            env = dict(os.environ)
            env.pop(ENV_VAR, None)
            if value is not None:
                env[ENV_VAR] = value
            r = subprocess.run([str(exe), str(i)], capture_output=True,
                               text=True, env=env, timeout=10)
            want = "1" if expected_at(case_id, i) else "0"
            if r.returncode != 0 or r.stdout.strip() != want:
                errs.append((
                    "R2_SEMANTIC_MISMATCH",
                    f"i={i} case {case_id}={value!r} rc={r.returncode} "
                    f"out={r.stdout.strip()!r} want {want}",
                ))
    return errs


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

class TestDflash2DebugPresence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SEAMS.read_text(errors="ignore")

    # ---- R1: 解析点存在 + 逐字形态 + 计数基线 ----

    def test_r1_live_evaluate_clean(self) -> None:
        errs = evaluate(self.text)
        self.assertEqual(errs, [], f"live baseline must pass: {errs}")

    def test_r1_counts_written_dead(self) -> None:
        self.assertEqual(self.text.count(QUOTED_NAME), 1)
        self.assertEqual(self.text.count(GETENV_EXACT), 1)
        self.assertEqual(self.text.count(ENV_VAR), 1)
        self.assertIn(PARSE_LINE, self.text)
        # 恰一解析站点（正则定位，不写死行号）
        hits = [ln for ln in self.text.splitlines() if PARSE_RE.search(ln)]
        self.assertEqual(len(hits), 1, f"parse sites={hits}")

    def test_r1_presence_form_not_exact_switch(self) -> None:
        # 存在性形态与布尔精确开关严格区分：行内不得出现首字符/整串比较
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        self.assertIn("!= nullptr", line)
        self.assertNotIn("[0]", line)
        self.assertNotIn("== '1'", line)
        self.assertNotIn("strcmp", line)
        self.assertIn("i == 0 &&", line)

    # ---- R2: 编译真解析体语义表逐项实测 ----

    def test_r2_semantic_table_compiled_true_body(self) -> None:
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line, "no parse line to compile")
        assert line is not None
        errs = semantic_errors(line)
        self.assertEqual(errs, [], f"presence semantic table: {errs}")

    def test_r2_distinguishing_cases_locked(self) -> None:
        # 区分用例单独锁定（与精确开关分道）：EMPTY/ZERO 在 i=0 为 ON，
        # UNSET 为 OFF；i=1 时 "1" 亦为 OFF（i 门）。
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        exe, err = compile_probe(line)
        self.assertIsNotNone(exe, f"compile: {err}")
        assert exe is not None

        def run(value: Optional[str], i: int) -> str:
            env = dict(os.environ)
            env.pop(ENV_VAR, None)
            if value is not None:
                env[ENV_VAR] = value
            r = subprocess.run([str(exe), str(i)], capture_output=True,
                               text=True, env=env, timeout=10)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.strip()

        self.assertEqual(run("", 0), "1")     # EMPTY: 存在性 ON（精确开关 OFF）
        self.assertEqual(run("0", 0), "1")    # ZERO: 存在性 ON（精确开关 OFF）
        self.assertEqual(run("abc", 0), "1")  # 怪异值不拒绝、判真
        self.assertEqual(run(None, 0), "0")   # UNSET 唯一关断（i=0 时）
        self.assertEqual(run("1", 1), "0")    # i 门关断
        self.assertEqual(run("1", -1), "0")   # 负 i 同关断

    # ---- R3: 非法值基线（无拒绝、顺序：解析行内零 abort/FATAL） ----

    def test_r3_no_rejection_path_in_live(self) -> None:
        errs = evaluate(self.text)
        ids = rule_ids(errs)
        self.assertNotIn("R3_NO_REJECTION_IN_SLICE", ids, f"{errs}")
        self.assertNotIn("R3_NO_INVALID_NAMED_REJECTION", ids, f"{errs}")
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        for bad in ("abort", "FATAL", "exit(", "throw"):
            self.assertNotIn(bad, line)

    # ---- R4: 消费点门控锚（不验执行） ----

    def test_r4_consumption_anchors(self) -> None:
        ids = rule_ids(evaluate(self.text))
        self.assertNotIn("R4_CONSUMPTION_TIMING", ids)
        self.assertNotIn("R4_CONSUMPTION_LOG", ids)
        self.assertNotIn("R4_RETURN_UNCHANGED", ids)

    # ---- 变异体：逐个须被期望规则 ID 杀死（内存副本、限解析切片） ----

    def test_m1_invert_presence_killed(self) -> None:
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        mutant = line.replace("!= nullptr", "== nullptr")
        self.assertNotEqual(mutant, line)
        errs = semantic_errors(mutant)
        ids = rule_ids(errs)
        self.assertIn("R2_SEMANTIC_MISMATCH", ids, f"got {errs}")
        # 区分用例 UNSET 必在失配明细中（翻转缺省）
        self.assertTrue(any("UNSET" in m for _, m in errs), f"{errs}")
        self.assertTrue(any("EMPTY" in m for _, m in errs), f"{errs}")

    def test_m2_exact_first_char_killed(self) -> None:
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        mutant = line.replace(
            'std::getenv("HERD_MUSA_DFLASH2_DEBUG") != nullptr',
            "[]() { const char* v = std::getenv(\"HERD_MUSA_DFLASH2_DEBUG\");"
            " return v && v[0] == '1' && v[1] == '\\0'; }()",
        )
        self.assertNotEqual(mutant, line)
        errs = semantic_errors(mutant)
        ids = rule_ids(errs)
        self.assertIn("R2_SEMANTIC_MISMATCH", ids, f"got {errs}")
        # ZERO/EMPTY 区分用例必失配（精确开关下为 OFF，存在性下 ON）
        self.assertTrue(any("ZERO" in m and "i=0" in m for _, m in errs),
                        f"{errs}")
        self.assertTrue(any("EMPTY" in m for _, m in errs), f"{errs}")

    def test_m3_flip_i_gate_killed(self) -> None:
        line = extract_parse_line(self.text)
        self.assertIsNotNone(line)
        assert line is not None
        mutant = line.replace("i == 0", "i != 0")
        self.assertNotEqual(mutant, line)
        errs = semantic_errors(mutant)
        ids = rule_ids(errs)
        self.assertIn("R2_SEMANTIC_MISMATCH", ids, f"got {errs}")
        # i=1 且值 "1" 必失配（基线门关断 0、变异放行 1）
        self.assertTrue(
            any("i=1" in m and "ONE" in m for _, m in errs), f"{errs}")

    def test_m4_delete_parse_line_killed(self) -> None:
        mutant_text = "\n".join(
            ln for ln in self.text.splitlines() if not PARSE_RE.search(ln))
        ids = rule_ids(evaluate(mutant_text))
        self.assertIn("R1_PARSE_VERBATIM", ids, f"got {ids}")
        self.assertIn("R1_GETENV_COUNT", ids, f"got {ids}")
        self.assertIn("R1_QUOTED_NAME_COUNT", ids, f"got {ids}")

    def test_m5_comment_only_negative_control(self) -> None:
        # 剥离负例：仅裸名注释提及须红在 BARE 名规则，
        # 不得误红 getenv/逐字规则（注释不是解析点）
        mutant_text = self.text + "\n// HERD_MUSA_DFLASH2_DEBUG reserved\n"
        ids = rule_ids(evaluate(mutant_text))
        self.assertIn("R1_BARE_NAME_COUNT", ids, f"got {ids}")
        self.assertNotIn("R1_GETENV_COUNT", ids, f"got {ids}")
        self.assertNotIn("R1_PARSE_VERBATIM", ids, f"got {ids}")
        self.assertNotIn("R1_QUOTED_NAME_COUNT", ids, f"got {ids}")

    def test_m6_consume_gate_replaced_killed(self) -> None:
        mutant_text, n = re.subn(r"if\s*\(\s*dbg_df2\s*\)\s*\{",
                                 "if (true) {", self.text, count=1)
        self.assertEqual(n, 1)
        ids = rule_ids(evaluate(mutant_text))
        self.assertIn("R4_CONSUMPTION_LOG", ids, f"got {ids}")

    def test_live_text_not_mutated_by_mutants(self) -> None:
        # 变异体只作用于内存副本：live 评估与语义表恒绿
        _ = evaluate(self.text + "\n// HERD_MUSA_DFLASH2_DEBUG x\n")
        self.assertEqual(evaluate(self.text), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
