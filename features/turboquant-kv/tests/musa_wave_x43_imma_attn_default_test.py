#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_MUSA_IMMA_ATTN 解析语义（当前锁定语义）。

只锁当前语义，不主张收紧、不主张翻默认：
  - 只锁 `features/turboquant-kv/src/gemm_saw4.cuh:622-625` 中
    `static const bool imma_attn_on = [] { ... }();` 的当前解析语义、
    缺省值、非法值处理基线（无 abort，见下）与精确 env 读取计数基线；
    不验真机吞吐/质量，不主张改 fail-closed、不主张翻默认。
  - 现场判定形态（逐字锁定，2026-12-17 复核）：
        const char* v = std::getenv("HERD_MUSA_IMMA_ATTN");
        return !(v && v[0] == '0');
    即「默认 ON，仅首字符为 '0' 时 OFF」（松散首字符判定，无尾随校验）：
      * 无 `v[1] == '\\0'` 长度校验，无任何 abort/拒绝分支；
      * 首字符为 '0' 的长值（"00"/"0x"/"0abc"）一律 OFF(false)；
        其余一切取值（unset/""/"1"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）
        一律 ON(true)，不 abort、不具名拒绝 —— 本表按现场形态写死，
        拒绝计数基线 0。
      * 收紧待裁决缺口（仅注明，不在本测试主张）：若未来收紧为精确
        单字符 "0" 或 fail-closed 精确 0|1，long_00/long_0x 预期将变红，
        属另行裁决事项；当前只锁松散首字符现状。
  - 禁区站点未读透：`features/grouped-moe/src/seams.cpp`（DF2 beatloop
    独占在写）与 `features/grouped-moe/src/imma_u4_experts.hip`
    （lm_head rows=3 独占在写）两文件对带引号精确全名
    `"HERD_MUSA_IMMA_ATTN"` 的 grep 复核为零命中；本测试未读透这两文件，
    解析主体只在 `gemm_saw4.cuh`（只读，先前侦察已结算，当前无写域）。
  - 与相邻开关独立、禁止混写：HERD_MUSA_IMMA_ALL_U4、
    HERD_MUSA_IMMA_U4_DENSE 与本开关相邻但独立，本测试不锁其语义，
    只断言本解析切片内不出现这两名（防混写）。
  - 与既有覆盖分工（盘点来源：2026-12-17 对
    `features/turboquant-kv/tests/` 与 `features/grouped-moe/tests/`
    检索带引号精确名 `"HERD_MUSA_IMMA_ATTN"`、`"HERD_MUSA_IMMA_ALL_U4"`、
    `"HERD_MUSA_IMMA_U4_DENSE"` 及 `imma_attn_on`，均零命中；仅发射点
    提及不算已锁解析语义，故新建本文件）：`gemm_saw4.cuh` 现有测试
    只可能覆盖预填充发射形状，本域补编译截取真解析体的完整语义表、
    四变异体、精确计数基线与消费点门控锚。

有序需求（CCT，保持先后）：
  R1 解析点唯一：`std::getenv("HERD_MUSA_IMMA_ATTN")` 在 gemm_saw4.cuh
     全文恰 1 处（lambda `imma_attn_on` 内，:623），且被
     `#if defined(__MUSA_BUILD__)` 包裹。
  R2 缺省与合法分支逐字形态：`return !(v && v[0] == '0');` 逐字在场
     （松散首字符语义，无 v[1] 尾随校验）。
  R3 非法值基线：解析切片内 abort/具名拒绝站点计数 == 0（松散回落，
     首字符 '0' 之外一律 ON）。
  R4 消费点门控：`launch_gemm_saw4_keys` 内 IMMA 发射门
     `if (imma_attn_on && dim == 256 && !fallback_only && !count &&
     (ldb % 4 == 0) && ((reinterpret_cast<std::uintptr_t>(qg32) & 15u)
     == 0))` 逐字锁定，门后发射
     `gemm_saw4_keys_imma_musa_kernel<<<igrid, 512, 0, stream>>>(a);`
     并 `return;`（只锁形状，不验执行）。
  R5 编译语义表（Algorithm G 轴：env 形态 {unset,empty,first0-exact,
     first0-long,other-single,multi-char,space-prefixed,word}）：
     截取真 lambda 体编译子进程逐项实测，见 SEMANTIC_TABLE。
  R6 变异体（内存副本、限解析切片，至少 3 个须判红）：
     M1 翻转缺省、M2 注入尾随校验、M3 删解析恒真、M4 关值字符 '0'->'1'；
     另含剥离负例：删解析点后评估器判红非空转，逐个断言规则 ID。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_imma_attn_default_test.py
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
GEMM_SAW4 = ROOT / "features/turboquant-kv/src/gemm_saw4.cuh"
ENV_NAME = "HERD_MUSA_IMMA_ATTN"
LAMBDA_SIG = "static const bool imma_attn_on"
# 现场逐字返回行（松散首字符，无 v[1] 尾随校验）。
RETURN_LINE = "return !(v && v[0] == '0');"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_IMMA_ATTN")'
GATE_LINE = (
    "if (imma_attn_on && dim == 256 && !fallback_only && !count "
    "&& (ldb % 4 == 0) &&"
)
GATE_ALIGN = "((reinterpret_cast<std::uintptr_t>(qg32) & 15u) == 0))"
LAUNCH_LINE = "gemm_saw4_keys_imma_musa_kernel<<<igrid, 512, 0, stream>>>(a);"

# R5 语义表：(用例 ID, env 值[None=unset], 期望返回值, 期望规则 ID)
# 判定形态 = 当前锁定语义「默认 ON，仅首字符 '0' OFF，无 abort」。
SEMANTIC_TABLE = [
    ("unset", None, True, "R_IMMA_ATTN_DEFAULT_ON"),
    ("empty", "", True, "R_IMMA_ATTN_DEFAULT_ON"),
    ("exact_0", "0", False, "R_IMMA_ATTN_FIRST0_OFF"),
    ("long_00", "00", False, "R_IMMA_ATTN_FIRST0_OFF"),
    ("long_0x", "0x", False, "R_IMMA_ATTN_FIRST0_OFF"),
    ("exact_1", "1", True, "R_IMMA_ATTN_OTHER_ON"),
    ("long_10", "10", True, "R_IMMA_ATTN_OTHER_ON"),
    ("long_1abc", "1abc", True, "R_IMMA_ATTN_OTHER_ON"),
    ("word_abc", "abc", True, "R_IMMA_ATTN_OTHER_ON"),
    ("space_1", " 1", True, "R_IMMA_ATTN_OTHER_ON"),
    ("word_true", "true", True, "R_IMMA_ATTN_OTHER_ON"),
    ("single_2", "2", True, "R_IMMA_ATTN_OTHER_ON"),
]

# R6 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于解析切片副本。
MUTANTS = [
    ("M1_flip_default", "R_IMMA_ATTN_DEFAULT_ON", "unset"),
    ("M2_inject_tail_check", "R_IMMA_ATTN_FIRST0_OFF", "long_00"),
    ("M3_const_true", "R_IMMA_ATTN_FIRST0_OFF", "exact_0"),
    ("M4_off_char_1", "R_IMMA_ATTN_FIRST0_OFF", "exact_0"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read() -> str:
    return GEMM_SAW4.read_text(encoding="utf-8", errors="replace")


def _lambda_body(src: str) -> str:
    """花括号平衡截取 lambda 内层语句体；缺失即判红（剥离负例依赖于此）。"""
    idx = src.find(LAMBDA_SIG)
    if idx < 0:
        raise AssertionError(
            f"IMMA_ATTN PARSE POINT MISSING: signature {LAMBDA_SIG!r} not found"
        )
    brace = src.find("{", idx)
    if brace < 0:
        raise AssertionError(
            f"IMMA_ATTN PARSE POINT MISSING: no body brace after {LAMBDA_SIG!r}"
        )
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace + 1:i]
    raise AssertionError(f"IMMA_ATTN PARSE POINT UNTERMINATED: {LAMBDA_SIG!r}")


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("IMMA_ATTN HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _build(body: str) -> pathlib.Path:
    """把截取的真 lambda 体拼进最小 harness 编译（缓存于临时目录）。"""
    global _tmpdir_obj
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="imma_attn_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    src = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    src.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + "static bool imma_attn_on_harness() {"
        + body
        + "}\nint main(){ std::printf(\"%d\\n\", imma_attn_on_harness()?1:0); return 0; }\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(src), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"IMMA_ATTN HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}"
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
            f"IMMA_ATTN ABORT BASELINE VIOLATED (value={value!r}): "
            f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
        )
    out = proc.stdout.strip()
    if out not in ("0", "1"):
        raise AssertionError(f"IMMA_ATTN HARNESS BAD OUTPUT value={value!r}: {out!r}")
    return out == "1"


def _evaluate(body: str) -> dict[str, bool]:
    exe = _build(body)
    return {cid: _run_case(exe, val) for cid, val, _exp, _rule in SEMANTIC_TABLE}


class TestImmaAttnParseAnchors(unittest.TestCase):
    """R1-R4：解析点唯一、逐字形态、abort 基线、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.body = _lambda_body(cls.src)

    def test_r1_parse_point_unique_and_guarded(self) -> None:
        self.assertEqual(self.src.count(GETENV_ANCHOR), 1,
                         "R_IMMA_ATTN_COUNT: HERD_MUSA_IMMA_ATTN getenv 全文须恰 1 处")
        self.assertEqual(self.src.count(f'"{ENV_NAME}"'), 1,
                         "R_IMMA_ATTN_COUNT: 带引号精确全名全文须恰 1 处（限 gemm_saw4.cuh）")
        def_idx = self.src.find(LAMBDA_SIG)
        guard_idx = self.src.rfind("#if defined(__MUSA_BUILD__)", 0, def_idx)
        self.assertGreaterEqual(guard_idx, 0,
                                "R_IMMA_ATTN_GUARD: 解析点须在 __MUSA_BUILD__ 块内")
        # 解析点确实落在 lambda 切片内（切片约束，禁止全文 replace 误杀兄弟开关）。
        self.assertIn(GETENV_ANCHOR, self.body)

    def test_r2_return_form_verbatim_loose(self) -> None:
        # 松散首字符语义：逐字锁定 return 行，且切片内不得出现尾随校验 v[1]。
        self.assertIn(RETURN_LINE, self.body,
                      "R_IMMA_ATTN_FIRST0_OFF: 须逐字 `return !(v && v[0] == '0');`")
        self.assertNotIn("v[1]", self.body,
                         "R_IMMA_ATTN_FIRST0_OFF: 松散形态切片内不得有 v[1] 尾随校验")
        # 相邻开关独立、禁止混写：切片内不得出现 IMMA_ALL_U4 / IMMA_U4_DENSE。
        self.assertNotIn("HERD_MUSA_IMMA_ALL_U4", self.body)
        self.assertNotIn("HERD_MUSA_IMMA_U4_DENSE", self.body)

    def test_r3_no_abort_failclosed_in_slice(self) -> None:
        # 非法值形态基线：现场无 abort/具名拒绝，计数写死 0（松散回落）。
        self.assertNotRegex(self.body, r"\babort\s*\(")
        self.assertNotRegex(self.body, r"\bexit\s*\(")
        self.assertNotIn("invalid", self.body.lower())
        self.assertNotIn("fail(", self.body)

    def test_r4_consumer_gate(self) -> None:
        self.assertIn(GATE_LINE, self.src,
                      "R_IMMA_ATTN_GATE: 发射门首段须逐字在场")
        self.assertIn(GATE_ALIGN, self.src,
                      "R_IMMA_ATTN_GATE: qg32 16B 对齐条件须逐字在场")
        gate_idx = self.src.find(GATE_LINE)
        parse_idx = self.src.find(LAMBDA_SIG)
        self.assertLess(parse_idx, gate_idx,
                        "R_IMMA_ATTN_GATE: 解析点须在发射门之前")
        tail = self.src[gate_idx:gate_idx + 600]
        launch_idx = tail.find(LAUNCH_LINE)
        self.assertGreaterEqual(launch_idx, 0,
                                "R_IMMA_ATTN_GATE: 门后须发射 IMMA keys 核")
        after = tail[launch_idx + len(LAUNCH_LINE):launch_idx + len(LAUNCH_LINE) + 120]
        self.assertIn("return;", after,
                      "R_IMMA_ATTN_GATE: IMMA 发射后须 return（回既有路径的反面）")


class TestImmaAttnCompiledSemantics(unittest.TestCase):
    """R5-R6：编译真解析体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.body = _lambda_body(cls.src)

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
            # M1 翻转缺省：unset 由 ON 变 OFF（期望规则 R_IMMA_ATTN_DEFAULT_ON）。
            "M1_flip_default": self.body.replace(
                RETURN_LINE, "return (v && v[0] == '0');", 1),
            # M2 注入尾随校验：'00' 由 OFF 变 ON（期望规则 R_IMMA_ATTN_FIRST0_OFF）。
            "M2_inject_tail_check": self.body.replace(
                "v[0] == '0'", "v[0] == '0' && v[1] == '\\0'", 1),
            # M3 删解析恒真：'0' 由 OFF 变 ON（期望规则 R_IMMA_ATTN_FIRST0_OFF）。
            "M3_const_true": self.body.replace(RETURN_LINE, "return true;", 1),
            # M4 关值字符 '0'->'1'：'0' 由 OFF 变 ON（期望 R_IMMA_ATTN_FIRST0_OFF）。
            "M4_off_char_1": self.body.replace(
                RETURN_LINE, "return !(v && v[0] == '1');", 1),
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
        stripped = self.src.replace(LAMBDA_SIG, "static const bool imma_attn_removed_xyz", 1)
        self.assertNotIn(LAMBDA_SIG, stripped)
        with self.assertRaises(AssertionError):
            _lambda_body(stripped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
