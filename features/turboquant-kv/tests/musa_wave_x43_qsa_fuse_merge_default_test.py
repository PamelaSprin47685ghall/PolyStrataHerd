#!/usr/bin/env python3
"""对抗性静态合同测试（Algorithm G + CCT）：锁住
`HERD_MUSA_QSA_FUSE_MERGE` 的默认 OFF 解析语义（松散首字符形态）。

被测文件（只读，不改；禁读/写 grouped-moe seams/imma_repack）：
  - features/turboquant-kv/src/attention_overhaul.hip
    解析函数 `ov_musa_qsa_fuse_merge_enabled()` 现场约 :6323-:6330，
    `std::getenv("HERD_MUSA_QSA_FUSE_MERGE")` 在 :6325；
    消费点在 `attend_saw4_hot_tail_musa` 内约 :6593 取 `fuse_on`。

有序需求（N=5，保持优先级）：
  R1 默认 OFF + 松散首字符锚：函数体内逐字只有
     `return v && v[0] == '1';`，且无 `v[1]` 末尾校验（现场形态就是
     首字符松散判定，不是我臆造的严格单字符校验）、无 static 之外的
     第二解析站点。坐标轴：env 值 {未设,"","0","1","2","10","01",
     "abc"," 1","true"} × 消费 {window(tokens 2..8), single(tokens==1)}；
     同一 env 值在两处消费只经同一个 `fuse_on`，不得裸读。
  R2 语义表（编译截取真解析体逐项实测，子进程隔离 static 缓存）：
     unset->0, ""->0, "0"->0, "1"->1, "2"->0, "10"->1(松散铁证),
     "01"->0, "abc"->0, " 1"->0, "true"->0。注释：此表判定形态为
     当前锁定语义——翻默认、加 v[1]=='\\0'、改首字符映射都必须变红，
     不得为求绿改源码或放宽表。
  R3 无 fail-closed（与现场一致的事实）：非法值不 abort、不 fprintf，
     只静默 OFF；解析体内无 `std::abort()`、无 `std::fprintf`，
     编译体对非法值 rc==0 且 stderr 为空。相邻
     `ov_musa_qsa_split_coldhot_enabled()` 的 abort 模式不适用本开关，
     禁止混写。
  R4 消费门控 + 计数基线：ON 走两段式（`QsaFuseMode::kFusedMulti`
     scan 只写 rec + 独立 `ov_saw_skinny_fuse_merge_window<<<`），
     OFF 回退 `QsaFuseMode::kSplit` scan + `ov_saw_skinny_merge(_window)`；
     两条消费臂（window :6635 门 / :6678 发射；single :6776 门 /
     :6793 发射）都必须存在。去注释源码基线写死：
     `std::getenv("HERD_MUSA_QSA_FUSE_MERGE")` 恰 1 处、
     环境名恰 1 处（raw 含 :5215 注释共 2 处）、
     `ov_musa_qsa_fuse_merge_enabled()` 恰 2 处（定义 + :6593 调用）。
  R5 变异体（内存副本、限解析切片防全文 replace 误杀兄弟开关）：
     翻转缺省、给松散判定加严 v[1] 校验改长值语义、'1'->'0' 映射翻转、
     首字符改次字符、return 改恒 false、删整个解析函数（剥离负例），
     逐个断言期望规则 ID 且编译见证区分用例与 live 相反。

与既有覆盖分工（现场精读定性）：
  - `musa_wave_qsa_fuse_merge_twostage_test.py`：锁两段式内核形状
    （kFusedMulti 分支零原子、两合并核定义/launch_bounds/SMEM、预热
    no-op），其 R4 只锚门控一行原文。不锁语义表、不锁翻转/长值变异、
    不锁计数与两处消费臂。本文件不重复锁内核形状/零原子。
  - `musa_wave_l4d_qsa_fuse_test.py` R5、`musa_wave_m3_o04_qsa_smem3k_test.py`
    R8、`musa_wave_m4a_qsa_split1_zero_atomic_test.py` R3、
    `musa_wave_qsa_sargs_park_query_test.py` GATE_FUSE_MERGE_NOT_OFF、
    grouped-moe `musa_wave_l5_teardown_qsa_test.py` R1：仅正则断言
    opt-in 默认 OFF（`v[0]=='1'`），无编译语义表、无变异编译见证、
    无计数基线。故不算已锁，本文件补齐且不与之重复断言内核形状。

范围声明（不得混写）：
  - 只锁当前语义：默认 OFF + 松散首字符（无 v[1] 校验、无 abort）。
  - 历史注记（不在本域裁决）：两段式 fuse merge 已落盘，但整机可选
    路径曾与 OFF tokens 不一致，默认保持 OFF。本测试不验真机、
    不验数值/性能、不主张翻默认开启 fuse merge。
  - 与 `HERD_MUSA_QSA_SELECTED_BUCKET`、`HERD_MUSA_QSA_SPLIT_WAVECAP`、
    `HERD_MUSA_QSA_SELECTED_COLD16` 无关：独立 env/函数/消费，互不混写。

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_x43_qsa_fuse_merge_default_test.py
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

ENV_NAME = "HERD_MUSA_QSA_FUSE_MERGE"
FN_NAME = "ov_musa_qsa_fuse_merge_enabled"

# 现场复核锚点（attention_overhaul.hip 解析函数体内逐字形态，:6323-:6330）。
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_QSA_FUSE_MERGE")'
ANCHOR_LOOSE_RETURN = "return v && v[0] == '1';"

# 现场点数基线（去注释源码；raw 视图 env 名为 2 处，含 :5215 注释）。
BASELINE_GETENV_COUNT = 1
BASELINE_ENV_NAME_COUNT_CLEAN = 1
BASELINE_ENABLED_CALL_COUNT = 2  # 定义 1 + :6593 消费调用 1

# 消费门控锚（attend_saw4_hot_tail_musa 内）。
ANCHOR_FUSE_ON = "const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();"
ANCHOR_WINDOW_GATE = (
    "if (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits) {"
)
ANCHOR_SINGLE_GATE_TAIL = "!(tokens == 1 && qg_gate != nullptr && ph128_out != nullptr)"
ANCHOR_WINDOW_MERGE_LAUNCH = (
    "ov_saw_skinny_fuse_merge_window<<<dim3(kv_heads, tokens), 128, 0, s>>>("
)
ANCHOR_SINGLE_MERGE_LAUNCH = (
    "ov_saw_skinny_fuse_merge_window<<<dim3(kv_heads, 1), 128, 0, s>>>("
)
ANCHOR_OFF_SPLIT_WINDOW = "ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>("
ANCHOR_OFF_MERGE_WINDOW = "ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>("

# R2 语义表：(argv 值；"__UNSET__" 表示 unsetenv, 期望返回值)。判定形态为当前锁定语义。
SEMANTIC_TABLE: List[Tuple[str, int]] = [
    ("__UNSET__", 0),
    ("", 0),
    ("0", 0),
    ("1", 1),
    ("2", 0),
    ("10", 1),   # 松散首字符铁证：加 v[1]=='\0' 校验即变 0，必须红
    ("01", 0),
    ("abc", 0),
    (" 1", 0),
    ("true", 0),
]


def strip_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释，保留字符串/字符字面量原文。"""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _match_delim(code: str, open_pos: int, op: str, cl: str) -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_pos
    n = len(code)
    while i < n:
        c = code[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
        elif c == op:
            depth += 1
        elif c == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_parser_span(clean_src: str) -> Optional[Tuple[int, int, int]]:
    """返回 (start, open_brace, end_exclusive) of ov_musa_qsa_fuse_merge_enabled 定义。"""
    import re

    m = re.search(r"static\s+inline\s+bool\s+ov_musa_qsa_fuse_merge_enabled\s*\(", clean_src)
    if not m:
        return None
    lb = clean_src.find("{", m.end())
    if lb < 0:
        return None
    rb = _match_delim(clean_src, lb, "{", "}")
    if rb < 0:
        return None
    return (m.start(), lb, rb + 1)


def extract_parser_fn(clean_src: str) -> Optional[str]:
    sp = extract_parser_span(clean_src)
    return clean_src[sp[0] : sp[2]] if sp else None


def audit_static(clean_src: str) -> List[str]:
    """静态合同评估器：返回 Rule-ID 错误列表（空 = 全绿）。"""
    errs: List[str] = []
    fn = extract_parser_fn(clean_src)

    # R1+R3：解析函数形状（全部作用域限定在函数体内，防同文件其他开关串扰）。
    if fn is None:
        errs.append("R1_PARSER_MISSING: ov_musa_qsa_fuse_merge_enabled() definition missing")
    else:
        if ANCHOR_GETENV not in fn:
            errs.append("R1_DEFAULT_OFF_LOOSE: function must getenv HERD_MUSA_QSA_FUSE_MERGE")
        if ANCHOR_LOOSE_RETURN not in fn:
            errs.append(
                "R1_DEFAULT_OFF_LOOSE: must be verbatim `return v && v[0] == '1';` "
                "(default OFF, loose first-char, no tail check)"
            )
        if "v[1]" in fn:
            errs.append(
                "R1_DEFAULT_OFF_LOOSE: tail check v[1] must NOT exist on site "
                "(strict single-char form changes \"10\" semantics)"
            )
        if "std::abort" in fn or "std::fprintf" in fn:
            errs.append(
                "R3_NO_FAIL_CLOSED: parser must have no abort/fprintf on site "
                "(illegal values silently OFF, unlike SPLIT_COLDHOT)"
            )

    # R4：消费门控 + 无裸 getenv（全文件基线计数）。
    for anchor, label in (
        (ANCHOR_FUSE_ON, "fuse_on must be taken from ov_musa_qsa_fuse_merge_enabled()"),
        (ANCHOR_WINDOW_GATE, "window arm must gate on fuse_on (tokens 2..8)"),
        (ANCHOR_SINGLE_GATE_TAIL, "single arm must gate on fuse_on with ph128 exclusion"),
        (ANCHOR_WINDOW_MERGE_LAUNCH, "window ON arm must launch ov_saw_skinny_fuse_merge_window"),
        (ANCHOR_SINGLE_MERGE_LAUNCH, "single ON arm must launch ov_saw_skinny_fuse_merge_window"),
        (ANCHOR_OFF_SPLIT_WINDOW, "OFF fallback kSplit window scan must remain"),
        (ANCHOR_OFF_MERGE_WINDOW, "OFF fallback ov_saw_skinny_merge_window must remain"),
    ):
        if anchor not in clean_src:
            errs.append(f"R4_CONSUMPTION_GATE: {label}: missing anchor {anchor!r}")
    if "if (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits &&" not in clean_src:
        errs.append("R4_CONSUMPTION_GATE: single arm fuse_on gate (multi-line form) missing")
    if clean_src.count(ANCHOR_GETENV) != BASELINE_GETENV_COUNT:
        errs.append(
            f"R4_NO_BARE_GETENV: expected exactly {BASELINE_GETENV_COUNT} getenv of {ENV_NAME} "
            f"(parser only), found {clean_src.count(ANCHOR_GETENV)}"
        )
    if clean_src.count(ENV_NAME) != BASELINE_ENV_NAME_COUNT_CLEAN:
        errs.append(
            f"R4_NO_BARE_GETENV: expected exactly {BASELINE_ENV_NAME_COUNT_CLEAN} clean occurrences "
            f"of {ENV_NAME} (getenv only; raw also has :5215 comment), found {clean_src.count(ENV_NAME)}"
        )
    if clean_src.count("ov_musa_qsa_fuse_merge_enabled()") != BASELINE_ENABLED_CALL_COUNT:
        errs.append(
            f"R4_CONSUMPTION_GATE: expected exactly {BASELINE_ENABLED_CALL_COUNT} "
            f"ov_musa_qsa_fuse_merge_enabled() (definition + 1 call), "
            f"found {clean_src.count('ov_musa_qsa_fuse_merge_enabled()')}"
        )
    return errs


def mutate_fn(clean_src: str, old: str, new: str) -> str:
    """只在解析函数 span 内做单点替换（同形代码不串扰其他开关）。"""
    sp = extract_parser_span(clean_src)
    assert sp is not None, "mutant setup failed: parser function missing in clean source"
    start, _lb, end = sp
    fn = clean_src[start:end]
    assert old in fn, f"mutant anchor not found in parser function: {old!r}"
    return clean_src[:start] + fn.replace(old, new, 1) + clean_src[end:]


def build_harness(fn_text: str, workdir: pathlib.Path) -> pathlib.Path:
    """编译截取真解析体的小程序；每例以独立子进程运行以隔离 static 缓存。"""
    cxx = shutil.which("g++") or shutil.which("c++")
    assert cxx, "R2_SEMANTIC_TABLE: no C++ compiler (g++/c++) available for compiled witness"
    src = workdir / "harness.cpp"
    exe = workdir / "harness"
    src.write_text(
        '#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n'
        + fn_text
        + '\nint main(int argc, char** argv) {\n'
        '    if (argc < 2) return 99;\n'
        '    if (std::strcmp(argv[1], "__UNSET__") == 0) ::unsetenv("HERD_MUSA_QSA_FUSE_MERGE");\n'
        '    else ::setenv("HERD_MUSA_QSA_FUSE_MERGE", argv[1], 1);\n'
        '    bool r = ov_musa_qsa_fuse_merge_enabled();\n'
        '    std::printf("%d\\n", r ? 1 : 0);\n'
        '    return 0;\n}\n',
        encoding="utf-8",
    )
    cp = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    assert cp.returncode == 0, f"harness compile failed:\n{cp.stdout}\n{cp.stderr}"
    return exe


def run_harness(exe: pathlib.Path, value: str) -> Tuple[int, str, str]:
    cp = subprocess.run(
        [str(exe), value], capture_output=True, text=True, timeout=30,
    )
    return cp.returncode, cp.stdout.strip(), cp.stderr


class TestQsaFuseMergeDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP_PATH.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.raw)

    # ---- R1 ----
    def test_r1_parser_loose_first_char_anchor_and_no_tail_check(self) -> None:
        fn = extract_parser_fn(self.clean)
        self.assertIsNotNone(fn, "R1_DEFAULT_OFF_LOOSE: ov_musa_qsa_fuse_merge_enabled() must be defined")
        self.assertIn(ANCHOR_GETENV, fn)
        self.assertIn(
            ANCHOR_LOOSE_RETURN, fn,
            "R1_DEFAULT_OFF_LOOSE: verbatim loose return (default OFF, no v[1] tail check)",
        )
        self.assertNotIn("v[1]", fn, "R1_DEFAULT_OFF_LOOSE: site has no v[1] tail check")
        # 解析行号现场锚（只读复核）：getenv 在 :6325、return 在 :6326。
        lines = self.raw.splitlines()
        self.assertIn("ov_musa_qsa_fuse_merge_enabled()", lines[6322], "parser def must stay at :6323")
        self.assertIn(ANCHOR_GETENV, lines[6324], "getenv must stay at :6325")
        self.assertIn(ANCHOR_LOOSE_RETURN, lines[6325], "loose return must stay at :6326")

    # ---- R3（静态部分；编译部分在 R2 表以 rc/stderr 断言）----
    def test_r3_no_abort_no_fprintf_in_parser(self) -> None:
        fn = extract_parser_fn(self.clean)
        self.assertIsNotNone(fn)
        self.assertNotIn("std::abort", fn, "R3_NO_FAIL_CLOSED: site parser must not abort")
        self.assertNotIn("std::fprintf", fn, "R3_NO_FAIL_CLOSED: site parser must not fprintf")

    # ---- R2：编译真解析体逐项实测语义表（判定形态 = 当前锁定语义）----
    def test_r2_compiled_semantic_table(self) -> None:
        fn = extract_parser_fn(self.clean)
        self.assertIsNotNone(fn)
        with tempfile.TemporaryDirectory() as td:
            exe = build_harness(fn, pathlib.Path(td))
            for value, expected in SEMANTIC_TABLE:
                with self.subTest(value=value):
                    rc, out, err = run_harness(exe, value)
                    self.assertEqual(rc, 0, f"R3_NO_FAIL_CLOSED: value {value!r} must not abort")
                    self.assertEqual(err, "", f"R3_NO_FAIL_CLOSED: value {value!r} must not fprintf")
                    self.assertEqual(
                        out, str(expected),
                        f"R2_SEMANTIC_TABLE: HERD_MUSA_QSA_FUSE_MERGE={value!r} expected {expected}",
                    )

    # ---- R4 ----
    def test_r4_consumption_gate_and_baseline_counts(self) -> None:
        self.assertEqual(
            self.raw.count(ENV_NAME), 2,
            "raw env-name baseline: :5215 comment + :6325 getenv",
        )
        self.assertEqual(self.clean.count(ANCHOR_GETENV), BASELINE_GETENV_COUNT,
                         "no bare getenv bypass of the parser")
        self.assertEqual(self.clean.count(ENV_NAME), BASELINE_ENV_NAME_COUNT_CLEAN)
        self.assertEqual(self.clean.count("ov_musa_qsa_fuse_merge_enabled()"),
                         BASELINE_ENABLED_CALL_COUNT)
        for anchor in (ANCHOR_FUSE_ON, ANCHOR_WINDOW_GATE, ANCHOR_SINGLE_GATE_TAIL,
                       ANCHOR_WINDOW_MERGE_LAUNCH, ANCHOR_SINGLE_MERGE_LAUNCH,
                       ANCHOR_OFF_SPLIT_WINDOW, ANCHOR_OFF_MERGE_WINDOW):
            self.assertIn(anchor, self.clean, f"R4_CONSUMPTION_GATE: missing {anchor!r}")
        self.assertIn(
            "if (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits &&",
            self.clean, "R4_CONSUMPTION_GATE: single-arm gate missing",
        )

    def test_audit_clean_source_is_green(self) -> None:
        self.assertEqual(audit_static(self.clean), [])

    # ---- R5：变异体（内存副本 + 编译见证，被测源码只读）----
    def test_r5_mutants_killed_static_and_compiled(self) -> None:
        # (名称, 旧锚, 新文本, 期望规则前缀, 编译见证 [(值, 变异体期望)])
        cases = [
            # 翻转缺省：unset 变 ON
            ("M1_DEFAULT_ON", ANCHOR_LOOSE_RETURN,
             "return !v || v[0] != '0';", "R1_DEFAULT_OFF_LOOSE",
             [("__UNSET__", 1), ("2", 1)]),
            # 加严末尾校验（现场不存在）：长值 "10" 语义由 1 变 0
            ("M2_ADD_STRICT_TAIL", ANCHOR_LOOSE_RETURN,
             "return v && v[0] == '1' && v[1] == '\\0';", "R1_DEFAULT_OFF_LOOSE",
             [("10", 0), ("1", 1)]),
            # 合法映射翻转：'1'->'0'
            ("M3_FLIP_ONE_TO_ZERO", "v[0] == '1'", "v[0] == '0'", "R1_DEFAULT_OFF_LOOSE",
             [("1", 0), ("0", 1)]),
            # 首字符改次字符：长值语义整体反转
            ("M4_SECOND_CHAR", "v[0] == '1'", "v[1] == '1'", "R1_DEFAULT_OFF_LOOSE",
             [("10", 0), ("01", 1)]),
            # 恒 false：ON 分支被删
            ("M5_ALWAYS_OFF", ANCHOR_LOOSE_RETURN,
             "return false;", "R1_DEFAULT_OFF_LOOSE",
             [("1", 0)]),
        ]
        for name, old, new, expect_rule, witness in cases:
            with self.subTest(mutant=name):
                mutant = mutate_fn(self.clean, old, new)
                self.assertNotEqual(mutant, self.clean, f"{name}: replacement must change source")
                errs = audit_static(mutant)
                self.assertTrue(errs, f"{name}: auditor must go red (non-vacuous)")
                self.assertTrue(
                    any(e.startswith(expect_rule) for e in errs),
                    f"{name}: expected rule {expect_rule}, got {errs}",
                )
                # 编译见证：变异体在区分用例上与 live 语义相反（防静态空转）。
                mfn = extract_parser_fn(mutant)
                self.assertIsNotNone(mfn)
                with tempfile.TemporaryDirectory() as td:
                    exe = build_harness(mfn, pathlib.Path(td))
                    for value, expected in witness:
                        rc, out, err = run_harness(exe, value)
                        self.assertEqual(rc, 0, f"{name}: witness {value!r} rc")
                        self.assertEqual(
                            out, str(expected),
                            f"{name}: compiled witness {value!r} expected mutant {expected}, got {out!r}",
                        )

    def test_r5_stripping_parser_negative(self) -> None:
        """剥离负例：删整个解析函数后评估器必须判红（非空转）。"""
        sp = extract_parser_span(self.clean)
        self.assertIsNotNone(sp)
        start, _lb, end = sp
        stripped = self.clean[:start] + self.clean[end:]
        self.assertNotIn("ov_musa_qsa_fuse_merge_enabled() noexcept", stripped)
        self.assertNotIn(ANCHOR_GETENV, stripped)
        errs = audit_static(stripped)
        self.assertTrue(errs, "stripped parser must be red, not vacuous-green")
        self.assertTrue(any(e.startswith("R1_PARSER_MISSING") for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
