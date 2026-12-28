#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_MUSA_QSA_HOT_TAIL 解析语义（当前锁定语义）。

分工与边界（只锁当前语义，不主张收紧）：
  - 只锁 `features/turboquant-kv/src/seams_cuda.cpp` 中
    `q4_hot_tail_enabled()`（约 :1008-1015）的当前解析语义、缺省值、
    非法值处理基线（无 abort，见下）与精确 env 读取计数基线；不验真机
    吞吐/质量，不主张改 fail-closed、不主张翻默认。
  - 现场判定形态（逐字锁定，2026-12-17 复核）：
        const char* v = std::getenv("HERD_MUSA_QSA_HOT_TAIL");
        return !(v && v[0] == '0' && v[1] == '\\0');
    即「默认 ON，仅精确单字符 "0" 关闭」：
      * 无 v[1]=='\\0' 之外的长度校验以外的任何 abort/拒绝分支；
      * 非法/长值（"2"/"10"/"1abc"/"abc"/" 1"/"true"/"01"）一律回落为
        ON(true)，不 abort、不具名拒绝 —— 本表按现场形态写死，计数基线 0。
      * 关键尾随区分点："01"/"00"/"0 " 因 v[1]!='\\0' 亦为 ON(true)；
        删掉尾随校验的变异体（M2）必须在此判红。
  - 与兄弟开关无关、禁止混写：HERD_MUSA_QSA_FP16_KV（fail-closed 精确
    0|1）、HERD_MUSA_QSA_FAST_TOPK、HERD_MUSA_QSA_5IN1、selected
    bucket/wavecap 均不在本域；本测试对兄弟开关只做计数未被误杀的
    健全性锚（限本文件），语义表只覆盖 HOT_TAIL 本身。
  - 与既有覆盖分工：`musa_wave_k_hottail_kv_test.py` R5 只有松散正则锚
    （`v[0]=='0'` 或 atoi!=0 均可通过）与 M8 翻默认变异体，`m2_saw4`
    C20 只以 =0 喂离线状态机；本域补：编译截取真解析体的完整语义表
    （unset/空/0/1/长值/尾随）、翻转缺省+删尾随校验+删解析三变异体、
    精确计数基线与消费点门控锚。

有序需求（CCT，保持先后）：
  R1 解析点唯一：`std::getenv("HERD_MUSA_QSA_HOT_TAIL")` 在
     seams_cuda.cpp 全文恰 1 处（定义 q4_hot_tail_enabled 内），且被
     `#if defined(__MUSA_BUILD__)` 包裹。
  R2 缺省与合法分支逐字形态：`return !(v && v[0] == '0' && v[1] == '\\0');`
     逐字在场（精确单字符 "0" 关闭语义，含尾随校验 v[1]=='\\0'）。
  R3 非法值基线：解析切片内 abort/具名拒绝站点计数 == 0（松散回落 ON）。
  R4 消费点门控：`q4_hot_tail_init` 首门 `if (!q4_hot_tail_enabled() ||`
     —— true 才继续建 hot-tail arena，false 直接 return 回既有路径。
  R5 编译语义表（Algorithm G 轴：env 形态 {unset,empty,exact0,exact1,
     other-single,multi-char,tail-padded-0} × 门控 {init-proceed,
     init-return}）：截取真函数体编译子进程逐项实测，见 SEMANTIC_TABLE。
  R6 变异体（内存副本、限解析切片，至少 3 个须判红）：
     M1 翻转缺省、M2 删尾随校验、M3 删解析恒真、M4 关值 '0'->'1'；
     另含剥离负例：删解析点后评估器判红非空转，逐个断言规则 ID。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_hot_tail_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
ENV_NAME = "HERD_MUSA_QSA_HOT_TAIL"
FUNC_SIG = "bool q4_hot_tail_enabled()"
# 现场逐字返回行（单引号内 \\0 为源码中的 '\0' 两字符序列）。
RETURN_LINE = "return !(v && v[0] == '0' && v[1] == '\\0');"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_HOT_TAIL")'

# R5 语义表：(用例 ID, env 值[None=unset], 期望返回值, 期望规则 ID)
# 判定形态 = 当前锁定语义「默认 ON，仅精确 "0" OFF，无 abort」。
SEMANTIC_TABLE = [
    ("unset", None, True, "R_HOTTAIL_DEFAULT_ON"),
    ("empty", "", True, "R_HOTTAIL_DEFAULT_ON"),
    ("exact_0", "0", False, "R_HOTTAIL_EXACT0_OFF"),
    ("exact_1", "1", True, "R_HOTTAIL_DEFAULT_ON"),
    ("single_2", "2", True, "R_HOTTAIL_OTHER_ON"),
    ("long_10", "10", True, "R_HOTTAIL_OTHER_ON"),
    ("long_1abc", "1abc", True, "R_HOTTAIL_OTHER_ON"),
    ("word_abc", "abc", True, "R_HOTTAIL_OTHER_ON"),
    ("space_1", " 1", True, "R_HOTTAIL_OTHER_ON"),
    ("word_true", "true", True, "R_HOTTAIL_OTHER_ON"),
    # 尾随区分点：v[0]=='0' 但 v[1]!='\0' -> ON；删尾随校验变异体靠此判红。
    ("tail_01", "01", True, "R_HOTTAIL_TAIL_ON"),
    ("tail_00", "00", True, "R_HOTTAIL_TAIL_ON"),
    ("tail_0space", "0 ", True, "R_HOTTAIL_TAIL_ON"),
]

# R6 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于解析切片副本。
MUTANTS = [
    ("M1_flip_default", "R_HOTTAIL_DEFAULT_ON", "unset"),
    ("M2_drop_tail_check", "R_HOTTAIL_TAIL_ON", "tail_01"),
    ("M3_const_true", "R_HOTTAIL_EXACT0_OFF", "exact_0"),
    ("M4_off_char_1", "R_HOTTAIL_EXACT0_OFF", "exact_0"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read() -> str:
    return SEAMS_CUDA.read_text(encoding="utf-8", errors="replace")


def _function_body(src: str, sig: str) -> str:
    """花括号平衡截取函数体（含签名）；缺失即判红（剥离负例依赖于此）。"""
    idx = src.find(sig)
    if idx < 0:
        raise AssertionError(f"HOT_TAIL PARSE POINT MISSING: signature {sig!r} not found")
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(f"HOT_TAIL PARSE POINT MISSING: no body brace after {sig!r}")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[idx:i + 1]
    raise AssertionError(f"HOT_TAIL PARSE POINT UNTERMINATED: {sig!r}")


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("HOT_TAIL HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _build(body: str) -> pathlib.Path:
    """把截取的真函数体拼进最小 harness 编译（缓存于临时目录）。"""
    global _tmpdir_obj
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="hot_tail_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    src = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    src.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + body
        + "\nint main(){ std::printf(\"%d\\n\", q4_hot_tail_enabled()?1:0); return 0; }\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(src), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"HOT_TAIL HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}"
        )
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None) -> bool:
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    # 松散形态基线：任何取值都不 abort、不写 stderr 拒绝语，rc 必须为 0。
    if proc.returncode != 0 or proc.stderr.strip():
        raise AssertionError(
            f"HOT_TAIL ABORT BASELINE VIOLATED (value={value!r}): "
            f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
        )
    out = proc.stdout.strip()
    if out not in ("0", "1"):
        raise AssertionError(f"HOT_TAIL HARNESS BAD OUTPUT value={value!r}: {out!r}")
    return out == "1"


def _evaluate(body: str) -> dict[str, bool]:
    exe = _build(body)
    return {cid: _run_case(exe, val) for cid, val, _exp, _rule in SEMANTIC_TABLE}


class TestHotTailParseAnchors(unittest.TestCase):
    """R1-R4：解析点唯一、逐字形态、abort 基线、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.body = _function_body(cls.src, FUNC_SIG)

    def test_r1_parse_point_unique_and_guarded(self) -> None:
        self.assertEqual(self.src.count(GETENV_ANCHOR), 1,
                         "R_HOTTAIL_COUNT: HERD_MUSA_QSA_HOT_TAIL getenv 全文须恰 1 处")
        self.assertEqual(self.src.count(ENV_NAME), 1,
                         "R_HOTTAIL_COUNT: env 名全文须恰 1 处（限本文件基线）")
        def_idx = self.src.find(FUNC_SIG)
        guard_idx = self.src.rfind("#if defined(__MUSA_BUILD__)", 0, def_idx)
        self.assertGreaterEqual(guard_idx, 0,
                                "R_HOTTAIL_GUARD: 解析点须在 __MUSA_BUILD__ 块内")
        # 解析点确实落在该函数体内（切片约束，禁止全文 replace 误杀兄弟开关）。
        self.assertIn(GETENV_ANCHOR, self.body)

    def test_r2_return_forms_verbatim(self) -> None:
        # 精确单字符语义：含尾随校验 v[1]=='\0'，逐字锁定（现场形态为准）。
        self.assertIn(RETURN_LINE, self.body,
                      "R_HOTTAIL_EXACT0_OFF: 须逐字 `return !(v && v[0] == '0' && v[1] == '\\0');`")
        self.assertIn("v[1] == '\\0'", self.body,
                      "R_HOTTAIL_TAIL_ON: 尾随校验 v[1]=='\\0' 须在场")
        # 旧松散形态（'1' 首字符）不得出现于解析切片。
        self.assertNotIn("return v && v[0] == '1'", self.body)

    def test_r3_no_abort_failclosed_in_slice(self) -> None:
        # 非法值形态基线：现场无 abort/具名拒绝，计数写死 0（松散回落 ON）。
        self.assertNotRegex(self.body, r"\babort\s*\(")
        self.assertNotRegex(self.body, r"\bexit\s*\(")
        self.assertNotIn("invalid", self.body.lower())
        self.assertNotIn("fail(", self.body)

    def test_r4_consumer_gate(self) -> None:
        init_body = _function_body(self.src, "void q4_hot_tail_init(Qwen4* e)")
        self.assertIn("if (!q4_hot_tail_enabled() ||", init_body,
                      "R_HOTTAIL_CONSUMER: q4_hot_tail_init 首门须含 `!q4_hot_tail_enabled()`")
        # 门为真（enabled）才继续建 arena，门假直接 return 回既有路径：
        # 紧随其后应有 return，且全文仅此一个解析函数定义点。
        tail = init_body.split("if (!q4_hot_tail_enabled() ||", 1)[1][:300]
        self.assertIn("return;", tail)

    def test_r8_sibling_counts_not_collateral(self) -> None:
        # 健全性锚：兄弟开关计数基线未被本域（及全文 replace 型误杀）波及。
        # 限本文件写死；FP16_KV getenv=1、FAST_TOPK getenv=2、5IN1 getenv=4。
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_FP16_KV")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_FAST_TOPK")'), 2)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_5IN1")'), 4)


class TestHotTailCompiledSemantics(unittest.TestCase):
    """R5-R6：编译真解析体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.body = _function_body(cls.src, FUNC_SIG)

    def test_r5_semantic_table_compiled(self) -> None:
        got = _evaluate(self.body)
        for cid, _val, expected, rule in SEMANTIC_TABLE:
            self.assertEqual(
                got[cid], expected,
                f"{rule} VIOLATED case={cid}: expected {expected}, got {got[cid]}",
            )

    def test_r6_mutants_killed(self) -> None:
        expected_by_case = {cid: exp for cid, _v, exp, _r in SEMANTIC_TABLE}
        mutations = {
            # M1 翻转缺省：unset/空由 ON 变 OFF（期望规则 R_HOTTAIL_DEFAULT_ON）。
            "M1_flip_default": self.body.replace(
                RETURN_LINE, "return (v && v[0] == '0' && v[1] == '\\0');", 1),
            # M2 删尾随校验：'01' 由 ON 变 OFF（期望规则 R_HOTTAIL_TAIL_ON）。
            "M2_drop_tail_check": self.body.replace(
                "v[0] == '0' && v[1] == '\\0'", "v[0] == '0'", 1),
            # M3 删解析恒真：精确 '0' 由 OFF 变 ON（期望规则 R_HOTTAIL_EXACT0_OFF）。
            "M3_const_true": self.body.replace(RETURN_LINE, "return true;", 1),
            # M4 关值字符 '0'->'1'：精确 '0' 由 OFF 变 ON（期望 R_HOTTAIL_EXACT0_OFF）。
            "M4_off_char_1": self.body.replace(
                RETURN_LINE, "return !(v && v[0] == '1' && v[1] == '\\0');", 1),
        }
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}
        for mid, mutated in mutations.items():
            with self.subTest(mutant=mid):
                self.assertNotEqual(mutated, self.body,
                                    f"{mid}: 变异体为空转（副本未改变）")
                got = _evaluate(mutated)
                distinguish = case_by_id[mid]
                self.assertNotEqual(
                    got[distinguish], expected_by_case[distinguish],
                    f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} 未在区分用例 "
                    f"{distinguish} 判红（got={got[distinguish]}）",
                )

    def test_r6_strip_parse_point_red(self) -> None:
        # 剥离负例：删解析点后评估器必须判红（非空转）。
        stripped = self.src.replace(self.body, "", 1)
        self.assertNotIn(FUNC_SIG, stripped)
        with self.assertRaises(AssertionError):
            _function_body(stripped, FUNC_SIG)


if __name__ == "__main__":
    unittest.main(verbosity=2)
