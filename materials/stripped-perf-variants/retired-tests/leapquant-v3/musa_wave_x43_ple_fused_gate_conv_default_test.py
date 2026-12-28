#!/usr/bin/env python3
"""Wave X43 独立对抗 QA：HERD_MUSA_PLE_FUSED_GATE_CONV 解析缺省与松散首字符语义。

被测对象（只读，禁止改源码）：
  features/leapquant-v3/src/seams_qwen4.cpp 中 ple_q4() 内的 lambda 解析切片
  （现场 :886-:889，以本测试 grep 锚为准）：
      static const bool ple_fused_on = [] {
          const char* v = std::getenv("HERD_MUSA_PLE_FUSED_GATE_CONV");
          return v && v[0] == '1';
      }();

分工与边界（先写清，防止越界主张）：
  - 本测试只锁「当前语义」：缺省（unset）为 false/OFF；
    判定形态为现场松散首字符：仅 `v && v[0] == '1'`，无 `v[1] == '\\0'`
    尾校验、无 strcmp/strlen 精确匹配。故 "1"、"10"、"1abc" 同判 true，
    "0"/"00"/"2"/"abc"/" 1"/"true"/"" 同判 false。松散形态是否应收紧为
    精确单字符或 fail-closed，属产品裁决缺口，如实标注，不在本域修复、
    不主张收紧或翻转缺省。
  - 只锁非法值处置基线：解析切片内 abort/exit/具名拒绝计数为 0
    （松散静默 OFF 路线）；不验真机性能/精度，不跑远端。
  - 与相邻兄弟开关 HERD_MUSA_GDN_FUSE_CONV_EPILOGUE、
    HERD_MUSA_GDN_FUSE_CONV_R8、HERD_MUSA_GDN_FUSE_CONV_SEQS4 无关：
    它们各有独立 getenv 站点（本文件 EPILOGUE :238、R8 :250 附近），
    本测试的 env 计数与变异体替换严格限于 ple_fused_on 解析切片，
    禁止全文 replace 误杀兄弟开关。
  - 与既有覆盖分工：前置去重已在 leapquant-v3/tests、grouped-moe/tests、
    turboquant-kv/tests 检索精确 env 名与 ple_fused_on 变量名，三目录零命中
    （2026-12-17 复核；grep 默认排除 __pycache__ 等忽略物），无既有测试
    同时断言缺省 false + 合法分支语义 + 翻转变异体。本域补：解析缺省语义表
    （编译截取真解析体 CCT 子进程实测）、翻转/改首字符/注入尾校验/剥离
    变异体、getenv 全文计数基线与双消费点门控。

Algorithm G 轴与 CCT 子集（N=4 需求，保序）：
  R1_PARSE_SITE      解析点存在、lambda 定义与 `}();` 调用两处锚齐全、
                     getenv 原文锚、松散 return 逐字形态（无尾校验）。
  R2_SEMANTICS       语义表：env 轴 {unset, "1", "10", "1abc", "0", "00",
                     "2", "abc", " 1", "true", ""} x 兄弟 env 轴
                     {clean, EPILOGUE/R8/SEQS4=1}，逐项对真解析体子进程实测；
                     切片内 abort/拒绝计数基线为 0。
  R3_ENV_COUNT       精确 env 字符串在 seams_qwen4.cpp 全文（去注释）计数==1，
                     且 std::getenv(...) 形态计数==1，锚限解析切片。
  R4_CONSUMPTION     ple_fused_on 在 ple_q4 体内共 3 处（定义 1 + 消费 2）：
                     graph_slots>=2 设备融合分支与 plan.n>=2 普通融合分支，
                     false 时均回退既有 q4_ple_gate_norm + conv_res 路径。
  R5_MUTANTS         内存副本单故障变异体至少 3 个（本文 4 个）须判红，
                     每项写定期望规则 ID 与动态杀手用例；含剥离负例。
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_QWEN4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

ENV = "HERD_MUSA_PLE_FUSED_GATE_CONV"
VAR = "ple_fused_on"
CXX = os.environ.get("CXX", "c++")

SIBLING_ENVS = (
    "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE",
    "HERD_MUSA_GDN_FUSE_CONV_R8",
    "HERD_MUSA_GDN_FUSE_CONV_SEQS4",
)


# ============================================================================
# 注释剥离与括号配对（自足，不依赖兄弟测试模块）
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
        out.append(ch)
        i += 1
    return "".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth, i, n = 0, open_idx, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_slice(stripped: str) -> Optional[str]:
    """截取 `static const bool ple_fused_on = [] { ... }();` 解析切片。"""
    m = re.search(
        r"static\s+const\s+bool\s+ple_fused_on\s*=\s*\[\s*\]\s*\{", stripped
    )
    if not m:
        return None
    brace = m.end() - 1
    close = match_pair(stripped, brace, "{", "}")
    if close < 0:
        return None
    tail = re.match(r"\s*\(\s*\)\s*;", stripped[close + 1 : close + 32])
    end = close + 1 + tail.end() if tail else close + 1
    return stripped[m.start() : end]


def extract_ple_q4_body(stripped: str) -> Optional[str]:
    m = re.search(r"\bvoid\s+ple_q4\s*\(", stripped)
    if not m:
        return None
    paren_close = match_pair(stripped, m.end() - 1, "(", ")")
    if paren_close < 0:
        return None
    brace = stripped.find("{", paren_close)
    if brace < 0:
        return None
    close = match_pair(stripped, brace, "{", "}")
    if close < 0:
        return None
    return stripped[brace : close + 1]


# ============================================================================
# 静态合同评估器（入参为去注释源码；变异体只在内存副本上求值）
# ============================================================================

def audit_static(stripped: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    slc = extract_slice(stripped)
    body = extract_ple_q4_body(stripped)

    if slc is None:
        errs.append((
            "R1_PARSE_SITE_MISSING",
            "ple_q4 内 `static const bool ple_fused_on = [] {...}();` 解析切片缺失",
        ))
    else:
        if body is None or slc not in body:
            errs.append((
                "R1_SLICE_OUTSIDE_PLE_Q4",
                "解析切片不在 ple_q4() 函数体内",
            ))
        if not re.search(
            r"std::getenv\s*\(\s*\"HERD_MUSA_PLE_FUSED_GATE_CONV\"\s*\)", slc
        ):
            errs.append((
                "R1_GETENV_ANCHOR_MISSING",
                f'切片内缺 std::getenv("{ENV}") 原文锚',
            ))
        if not re.search(r"\}\s*\(\s*\)\s*;", slc):
            errs.append((
                "R1_LAMBDA_CALL_MISSING",
                "切片缺 lambda 调用 `}();`（定义与调用须两处锚齐全）",
            ))
        if not re.search(r"return\s+v\s*&&", slc):
            errs.append((
                "R1_NULL_GUARD_MISSING",
                "缺 `return v && ...` 空指针守卫（unset->false 缺省形态已变）",
            ))
        if not re.search(r"\[\s*0\s*\]\s*==\s*'1'", slc):
            errs.append((
                "R1_FIRST_CHAR_1_MISSING",
                "缺首字符判定 `v[0] == '1'`",
            ))
        if not re.search(
            r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;", slc
        ):
            errs.append((
                "R1_LOOSE_RETURN_MISSING",
                "缺逐字松散 return `return v && v[0] == '1';`",
            ))
        # 现场锁定无尾校验：任何 v[1]/strcmp/strlen 精确化均偏离当前语义。
        if re.search(r"\[\s*1\s*\]", slc) or re.search(
            r"\b(?:strcmp|strlen|strncmp)\s*\(", slc
        ):
            errs.append((
                "R1_TAIL_CHECK_PRESENT",
                "切片出现尾校验（v[1]/strcmp/strlen），偏离松散首字符锁定语义",
            ))
        # R2：非法值处置基线——切片内 abort/exit/拒绝诊断计数须为 0。
        abort_hits = len(re.findall(
            r"\b(?:std::)?abort\s*\(|\b(?:std::)?exit\s*\(|\bassert\s*\(", slc
        ))
        reject_hits = len(re.findall(r"fprintf\s*\(|std::cerr", slc))
        if abort_hits != 0 or reject_hits != 0:
            errs.append((
                "R2_SLICE_ABORT_OR_REJECT_PRESENT",
                f"切片内 abort/exit={abort_hits}、具名拒绝诊断={reject_hits}，"
                "现场基线为 0（松散静默 OFF）",
            ))
        # 兄弟开关隔离：切片内不得混入 GDN_FUSE_CONV_*。
        if "HERD_MUSA_GDN_FUSE_CONV" in slc:
            errs.append((
                "R4_SIBLING_IN_SLICE",
                "解析切片混入 GDN_FUSE_CONV_* 兄弟开关，独立性破坏",
            ))

    env_hits = len(re.findall(
        r'"HERD_MUSA_PLE_FUSED_GATE_CONV"', stripped
    ))
    if env_hits != 1:
        errs.append((
            "R3_ENV_COUNT_MISMATCH",
            f'seams_qwen4.cpp 全文 "{ENV}" 计数期望 1，实得 {env_hits}',
        ))
    getenv_hits = len(re.findall(
        r'std::getenv\s*\(\s*"HERD_MUSA_PLE_FUSED_GATE_CONV"\s*\)', stripped
    ))
    if getenv_hits != 1:
        errs.append((
            "R3_GETENV_COUNT_MISMATCH",
            f'std::getenv("{ENV}") 全文计数期望 1，实得 {getenv_hits}',
        ))

    if body is not None:
        var_hits = len(re.findall(r"\bple_fused_on\b", body))
        if var_hits != 3:
            errs.append((
                "R4_PLE_FUSED_ON_COUNT",
                f"ple_q4 体内 ple_fused_on 期望 3 处（定义1+消费2），实得 {var_hits}",
            ))
        if not re.search(
            r"if\s*\(\s*ple_fused_on\s*&&\s*!v2\s*&&\s*graph_slots\s*>=\s*2\s*\)",
            body,
        ):
            errs.append((
                "R4_CONSUME_DEVICE_MISSING",
                "消费点1缺失：`if (ple_fused_on && !v2 && graph_slots >= 2)`",
            ))
        if not re.search(
            r"if\s*\(\s*ple_fused_on\s*&&\s*plan\.n\s*>=\s*2\s*\)", body
        ):
            errs.append((
                "R4_CONSUME_PLAN_MISSING",
                "消费点2缺失：`if (ple_fused_on && plan.n >= 2)`",
            ))
        if "leap_q4_ple_gate_norm_conv_verify_device" not in body:
            errs.append((
                "R4_FUSED_DEVICE_CALL_MISSING",
                "true 分支缺 leap_q4_ple_gate_norm_conv_verify_device 融合调用",
            ))
        if not re.search(r"leap_q4_ple_gate_norm_conv_verify\s*\(", body):
            errs.append((
                "R4_FUSED_VERIFY_CALL_MISSING",
                "true 分支缺 leap_q4_ple_gate_norm_conv_verify 融合调用",
            ))
        if len(re.findall(r"q4_ple_gate_norm\s*\(", body)) < 2:
            errs.append((
                "R4_FALLBACK_MISSING",
                "false 回退既有 q4_ple_gate_norm 路径不足（期望 >=2 处）",
            ))
    else:
        errs.append(("R4_PLE_Q4_BODY_MISSING", "ple_q4() 函数体无法定位"))

    return errs


# ============================================================================
# 动态 CCT：编译截取真解析体子进程，逐项实测语义表
# ============================================================================

HARNESS_TMPL = r"""
#include <cstdio>
#include <cstdlib>
static bool resolve_ple_fused_on() {
@SLICE@
    return ple_fused_on;
}
int main() {
    std::printf("%d\n", resolve_ple_fused_on() ? 1 : 0);
    return 0;
}
"""


def compile_harness(slice_text: str, workdir: pathlib.Path, tag: str) -> pathlib.Path:
    cpp = workdir / f"{tag}.cpp"
    exe = workdir / f"{tag}.bin"
    cpp.write_text(
        HARNESS_TMPL.replace("@SLICE@", slice_text), encoding="utf-8"
    )
    res = subprocess.run(
        [CXX, "-std=c++20", "-O1", "-Wall", "-Wextra",
         "-fsanitize=undefined", "-fno-sanitize-recover=all",
         str(cpp), "-o", str(exe)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"C++20 UBSan 编译失败 ({tag}):\n{res.stdout}\n{res.stderr}"
        )
    return exe


@dataclass(frozen=True)
class CctRow:
    case_id: str
    subset: Tuple[str, ...]
    env_val: Optional[str]
    siblings: Tuple[Tuple[str, str], ...]
    expect: str


SIB_CLEAN: Tuple[Tuple[str, str], ...] = ()
SIB_ON: Tuple[Tuple[str, str], ...] = (
    ("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE", "1"),
    ("HERD_MUSA_GDN_FUSE_CONV_R8", "1"),
    ("HERD_MUSA_GDN_FUSE_CONV_SEQS4", "1"),
)

CCT_ROWS: Tuple[CctRow, ...] = (
    CctRow("unset_clean",    ("R2",),       None,    SIB_CLEAN, "0"),
    CctRow("empty",          ("R2",),       "",      SIB_CLEAN, "0"),
    CctRow("zero",           ("R2",),       "0",     SIB_CLEAN, "0"),
    CctRow("zero_zero",      ("R2",),       "00",    SIB_CLEAN, "0"),
    CctRow("on_1",           ("R2",),       "1",     SIB_CLEAN, "1"),
    CctRow("on_10",          ("R2", "R5"),  "10",    SIB_CLEAN, "1"),
    CctRow("on_1abc",        ("R2", "R5"),  "1abc",  SIB_CLEAN, "1"),
    CctRow("abc",            ("R2",),       "abc",   SIB_CLEAN, "0"),
    CctRow("space_1",        ("R2",),       " 1",    SIB_CLEAN, "0"),
    CctRow("true_word",      ("R2",),       "true",  SIB_CLEAN, "0"),
    CctRow("two",            ("R2",),       "2",     SIB_CLEAN, "0"),
    CctRow("sib_on_unset",   ("R2", "R4"),  None,    SIB_ON,    "0"),
    CctRow("sib_on_zero",    ("R2", "R4"),  "0",     SIB_ON,    "0"),
    CctRow("sib_on_on1",     ("R2", "R4"),  "1",     SIB_ON,    "1"),
)


def run_cct(exe: pathlib.Path) -> List[Tuple[str, str]]:
    failures: List[Tuple[str, str]] = []
    drop = {ENV, *SIBLING_ENVS}
    base = {k: v for k, v in os.environ.items() if k not in drop}
    for row in CCT_ROWS:
        env = dict(base)
        for sk, sv in row.siblings:
            env[sk] = sv
        if row.env_val is not None:
            env[ENV] = row.env_val
        res = subprocess.run(
            [str(exe)], env=env, capture_output=True, text=True,
            timeout=15, check=False,
        )
        out = res.stdout.strip()
        if res.returncode != 0:
            failures.append((
                row.case_id,
                f"期望 rc=0，实得 rc={res.returncode}，"
                f"stdout={out!r}，stderr={res.stderr!r}",
            ))
        elif out != row.expect:
            failures.append((
                row.case_id,
                f"期望 stdout={row.expect!r}，实得 {out!r}"
                f"（env_val={row.env_val!r}）",
            ))
        elif res.stderr != "":
            failures.append((
                row.case_id,
                f"期望空 stderr，实得 {res.stderr!r}",
            ))
    return failures


def mutate_slice(slice_text: str, kind: str) -> str:
    if kind == "flip_default":
        out = re.sub(
            r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;",
            "return !v || v[0] == '1';",
            slice_text, count=1,
        )
    elif kind == "first_char_9":
        out = re.sub(
            r"v\s*\[\s*0\s*\]\s*==\s*'1'",
            "v[0] == '9'",
            slice_text, count=1,
        )
    elif kind == "inject_tail":
        out = re.sub(
            r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;",
            r"return v && v[0] == '1' && v[1] == '\0';",
            slice_text, count=1,
        )
    elif kind == "strip_parse":
        out = "static const bool ple_fused_on = false;"
    else:  # pragma: no cover
        raise ValueError(kind)
    assert out != slice_text, f"变异体 {kind} 未产生变化（空转）"
    return out


# ============================================================================
# 测试套件
# ============================================================================

class TestWaveX43PleFusedGateConvDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SEAMS_QWEN4.read_text(encoding="utf-8")
        cls.stripped = strip_comments(cls.raw_src)
        cls.live_slice = extract_slice(cls.stripped)
        cls.tmp_obj = tempfile.TemporaryDirectory(prefix="wave_x43_ple_")
        cls.tmpdir = pathlib.Path(cls.tmp_obj.name)
        cls.live_exe: Optional[pathlib.Path] = None
        if cls.live_slice is not None:
            cls.live_exe = compile_harness(
                cls.live_slice, cls.tmpdir, "live_ple"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_obj.cleanup()

    def test_r1_parse_site_loose_form(self) -> None:
        """{R1}: 解析点、getenv 锚、lambda 定义+调用、松散无尾校验逐字形态。"""
        self.assertIsNotNone(
            self.live_slice, "ple_fused_on 解析切片无法截取"
        )
        assert self.live_slice is not None
        body_match = re.search(
            r"static\s+const\s+bool\s+ple_fused_on\s*=\s*\[\s*\]\s*\{",
            self.live_slice,
        )
        self.assertIsNotNone(body_match, "缺 lambda 定义锚")
        self.assertIn("}();", self.live_slice, "缺 lambda 调用 `}();`")
        self.assertRegex(
            self.live_slice,
            r'std::getenv\s*\(\s*"HERD_MUSA_PLE_FUSED_GATE_CONV"\s*\)',
        )
        self.assertRegex(
            self.live_slice, r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'\s*;"
        )
        self.assertNotIn("v[1]", self.live_slice, "现场不应有尾校验 v[1]")
        errs = audit_static(self.stripped)
        self.assertEqual(
            errs, [],
            "静态合同违例：\n" + "\n".join(f"  - {r}: {m}" for r, m in errs),
        )

    def test_r2_r3_count_and_no_abort_baseline(self) -> None:
        """{R2,R3}: 全文 getenv 计数==1；切片内 abort/拒绝计数基线为 0。"""
        assert self.live_slice is not None
        env_hits = len(re.findall(
            r'"HERD_MUSA_PLE_FUSED_GATE_CONV"', self.stripped
        ))
        self.assertEqual(env_hits, 1, f"全文 env 字符串计数期望 1，实得 {env_hits}")
        abort_hits = len(re.findall(
            r"\b(?:std::)?abort\s*\(|\b(?:std::)?exit\s*\(|\bassert\s*\(",
            self.live_slice,
        ))
        reject_hits = len(re.findall(
            r"fprintf\s*\(|std::cerr", self.live_slice
        ))
        self.assertEqual(abort_hits, 0, "切片内 abort/exit 基线须为 0")
        self.assertEqual(reject_hits, 0, "切片内具名拒绝诊断基线须为 0")
        self.assertNotIn(
            "HERD_MUSA_GDN_FUSE_CONV", self.live_slice,
            "切片不得混入兄弟开关",
        )

    def test_r4_consumption_gates(self) -> None:
        """{R4}: 双消费点门控行与融合/回退调用齐全，变量计数==3。"""
        body = extract_ple_q4_body(self.stripped)
        self.assertIsNotNone(body)
        assert body is not None
        self.assertEqual(len(re.findall(r"\bple_fused_on\b", body)), 3)
        self.assertRegex(
            body,
            r"if\s*\(\s*ple_fused_on\s*&&\s*!v2\s*&&\s*graph_slots\s*>=\s*2\s*\)",
        )
        self.assertRegex(
            body, r"if\s*\(\s*ple_fused_on\s*&&\s*plan\.n\s*>=\s*2\s*\)"
        )
        self.assertIn("leap_q4_ple_gate_norm_conv_verify_device", body)
        self.assertRegex(body, r"leap_q4_ple_gate_norm_conv_verify\s*\(")
        self.assertGreaterEqual(
            len(re.findall(r"q4_ple_gate_norm\s*\(", body)), 2,
            "false 回退路径缺失",
        )

    def test_r2_live_cct_semantics_table(self) -> None:
        """{R2}: 编译真解析体子进程逐项实测 14 行语义表（含松散长值）。"""
        self.assertIsNotNone(self.live_exe, "真解析体编译失败，切片缺失")
        assert self.live_exe is not None
        failures = run_cct(self.live_exe)
        self.assertEqual(
            failures, [],
            "动态语义表失败：\n" + "\n".join(f"  - {c}: {m}" for c, m in failures),
        )

    def test_r5_mutants_killed(self) -> None:
        """{R5}: 4 变异体（翻缺省/改首字符/注尾校验/剥离）静态+动态双判红。"""
        assert self.live_slice is not None and self.live_exe is not None
        self.assertEqual(audit_static(self.stripped), [])
        self.assertEqual(run_cct(self.live_exe), [])

        specs = [
            ("flip_default",
             "R1_NULL_GUARD_MISSING", ("unset_clean",)),
            ("first_char_9",
             "R1_FIRST_CHAR_1_MISSING", ("on_1", "on_10")),
            ("inject_tail",
             "R1_TAIL_CHECK_PRESENT", ("on_10", "on_1abc")),
            ("strip_parse",
             "R1_PARSE_SITE_MISSING", ("on_1",)),
        ]
        for kind, expected_rule, killers in specs:
            with self.subTest(mutant=kind):
                m_slice = mutate_slice(self.live_slice, kind)
                m_src = self.stripped.replace(self.live_slice, m_slice, 1)
                self.assertNotEqual(m_src, self.stripped)
                rule_ids = {r for r, _ in audit_static(m_src)}
                self.assertIn(
                    expected_rule, rule_ids,
                    f"变异体 {kind} 未被静态规则 {expected_rule} 杀死；"
                    f"实得 {sorted(rule_ids)}",
                )
                exe = compile_harness(m_slice, self.tmpdir, f"mut_{kind}")
                failed_ids = {c for c, _ in run_cct(exe)}
                for kid in killers:
                    self.assertIn(
                        kid, failed_ids,
                        f"变异体 {kind} 未被杀手用例 {kid} 判红；"
                        f"失败集={sorted(failed_ids)}",
                    )

    def test_r5_strip_negative_control_nonvacuous(self) -> None:
        """{R5}: 剥离负例——删解析点后评估器非空转判红（基线绿、剥离红）。"""
        assert self.live_slice is not None
        self.assertEqual(audit_static(self.stripped), [])
        m_slice = mutate_slice(self.live_slice, "strip_parse")
        m_src = self.stripped.replace(self.live_slice, m_slice, 1)
        errs = audit_static(m_src)
        self.assertTrue(errs, "剥离解析点后静态评估竟为空（空转）")
        self.assertIn("R1_PARSE_SITE_MISSING", {r for r, _ in errs})
        exe = compile_harness(m_slice, self.tmpdir, "strip_ctrl")
        failures = run_cct(exe)
        self.assertTrue(failures, "剥离解析点后动态评估竟为空（空转）")


if __name__ == "__main__":
    unittest.main()
