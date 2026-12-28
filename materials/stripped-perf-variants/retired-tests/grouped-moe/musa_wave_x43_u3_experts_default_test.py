#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：`HERD_MUSA_U3_EXPERTS` 四站点解析三态映射与计数基线。

被测对象（只读）：``features/grouped-moe/src/seams.cpp`` 中带引号精确全名
``std::getenv("HERD_MUSA_U3_EXPERTS")`` 的恰 4 处解析点（现场基线 4，见
``test_01``；``HERD_ROCM_U3_EXPERTS`` 是 HIP 前置别名，不计入本名计数）：

- 站点 S1（``musa_u3_experts_auto_enabled()`` 内，``u3_experts_auto`` 真值源）：
  ``!v || !v[0]`` -> false；恰 ``"0"``/``"1"`` -> false；恰
  ``"main"``/``"MAIN"`` -> false；恰 ``"auto"``/``"AUTO"`` -> true；
  其余一切值先 ``fprintf(stderr, "[herd-musa] FATAL: invalid
  HERD_MUSA_U3_EXPERTS='%s' (expected unset, '', '0', '1', 'main', 'MAIN',
  'auto', or 'AUTO')\\n", v)`` 再 ``std::abort()``（fail-closed）。
- 站点 S2（``musa_fill_expert_cache`` 内 ``u3_experts_on`` IIFE lambda）：
  先取 ``HERD_ROCM_U3_EXPERTS``（HIP），为空再取本名；语义
  ``v && v[0] == '1'``（首字符松散，``"10"``/``"1abc"`` 也判真——但同一
  进程随后调用 S1 时会 abort，故整机不可达，见语义表注记）。
- 站点 S3（同区 ``u3_experts_main_only`` IIFE lambda）：与 S2 同样的
  ROCM 前置回落；语义恰 ``"main"``/``"MAIN"`` -> true。
- 站点 S4（``musa_engine_load`` 单卡 Whole-Pass 尾部，``u3_env``/``u3_req``）：
  恰 ``"1"``（``u3_env[0]=='1' && u3_env[1]=='\\0'``）或恰
  ``"main"``/``"MAIN"``/``"auto"``/``"AUTO"`` -> true；其余 -> false，
  无 abort（非法拦截由 S1 在更早的专家加载路径承担；本测试逐字锁定
  S4 自身谓词，不主张它独立 fail-closed）。

消费点门控（一句话/档）：``want_u3 = u3_eligible &&
(u3_experts_on || ((u3_experts_main_only ||
(u3_experts_auto && layer_low_bpw)) && il < e->n_layer_))``，其中
``layer_low_bpw`` 是 GU/U/D 三类型 ``musa_gguf_type_bpw_le_3p5``
（整数 ``16*b <= 7*v``）的保守 AND；即 unset/``""``/``"0"`` 全层 U4，
``"1"`` 全层 U3（含 blk.40），``main``/``MAIN`` 仅主层 U3，
``auto``/``AUTO`` 仅主层且 bpw<=3.5 的层 U3。本测试只锁谓词形态与
上述解析映射，不验执行、不验精度。

前置去重结论（开工现场检索 ``features/grouped-moe/tests/`` 带引号精确
env 名，逐行精读定性）：既有引用**未**同时锁定「四站点缺省+合法分支
语义逐值映射 + 精确 getenv 计数基线 + 翻转缺省/映射变异体」，不构成
去重命中，故新建；分工如下：

- ``musa_wave_x41_u3_auto_and_b2_wlen3_test.py:452``（test_r0 静态锁）、
  ``:661``（test_r1 仅对 S1 ``auto_fn`` 编译 CCT）、``:864``（test_r2
  41 层计划行为）、``:2060/:2072/:2082``（test_r6a SM01/SM02 静态变异）、
  ``:2161/:2173/:2179``（test_r6b DM01 删 abort / DM02 前缀放宽）：
  只锁 S1 真值与 S2/S3 的静态形态，不断言 S2 首字符语义、S4
  ``u3_req`` 谓词与四站点精确计数——本文件补此四点，S1 表与之交叉一致；
- ``musa_wave_cdm15d_u3_vgpr_red_test.py:14,1238``：只锁缺省 OFF
  注记与静态守卫，不断言逐值映射；
- ``musa_wave_k_u4_router_test.py:626``、``musa_wave_m10b1_*``：锁
  ``=1``/``=main`` 行为与选层，不断言非法值 abort 与计数基线。

与相邻独立开关分工：``HERD_MUSA_U3_MOE_R16_SUBR4``（默认 ON，
``imma_u4_experts.hip:21401``）与 ``HERD_MUSA_U3_SPLIT_SH``（默认 0，
``imma_u4_experts.hip:21234``）各有专属合同，本文件带引号全名单独
计数、不混写（本名是 ``U3_*`` 前缀兄弟，防子串误计）；
``HERD_MUSA_U3_WQKV``/``HERD_MUSA_U3_DENSE`` 是独立 env，同样不计入。

本测试只锁当前语义、非法 fail-closed 处理与计数基线；不验真机、
不主张收紧解析或翻转默认（``U3_EXPERTS`` 缺省 OFF 仅作注记，不得据
本测试主张默认开启）。变异体只在内存副本的解析切片内注入。
"""

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe" / "src" / "seams.cpp"
ENV_NAME = "HERD_MUSA_U3_EXPERTS"
GETENV_EXACT = 'std::getenv("HERD_MUSA_U3_EXPERTS")'
ROCM_GETENV_EXACT = 'std::getenv("HERD_ROCM_U3_EXPERTS")'
EXPECTED_GETENV_COUNT = 4

RAW = SEAMS.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(GETENV_EXACT), RAW)]


def strip_cpp_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释，保留字符串/字符字面量原文。"""
    out = []
    i, n = 0, len(src)
    state = "code"  # code | str | chr | line | block
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                i += 2
                continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            out.append(c)
            i += 1
        elif state == "str":
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                state = "code"
            i += 1
        elif state == "chr":
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                state = "code"
            i += 1
        elif state == "line":
            if c == "\n":
                state = "code"
                out.append(c)
            i += 1
        else:  # block
            if c == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
            if c == "\n":
                out.append(c)
            i += 1
    return "".join(out)


CLEAN = strip_cpp_comments(RAW)


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def match_brace(text: str, open_idx: int) -> int:
    """返回与 open_idx 处 '{' 配平的 '}' 索引（跳过字符串/字符字面量）。"""
    assert text[open_idx] == "{"
    depth = 0
    i, n = open_idx, len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
        elif state in ("str", "chr"):
            if c == "\\":
                i += 2
                continue
            if (state == "str" and c == '"') or (state == "chr" and c == "'"):
                state = "code"
        i += 1
    raise AssertionError("unbalanced braces while extracting slice")


def extract_auto_fn(clean: str):
    m = re.search(
        r"static\s+inline\s+bool\s+musa_u3_experts_auto_enabled\(\)[^{]*\{", clean)
    if not m:
        return None
    end = match_brace(clean, m.end() - 1)
    return clean[m.start():end + 1]


def extract_lambda(clean: str, varname: str):
    m = re.search(
        r"static\s+const\s+bool\s+" + re.escape(varname) + r"\s*=\s*\[\]\s*\{",
        clean)
    if not m:
        return None
    end = match_brace(clean, m.end() - 1)
    semi = clean.find(";", end)
    assert semi > 0
    return clean[m.start():semi + 1]


def extract_load_req_slice(clean: str):
    idx = clean.find('const char* u3_env = std::getenv("HERD_MUSA_U3_EXPERTS");')
    if idx < 0:
        return None
    req = clean.find("const bool u3_req", idx)
    assert req > idx
    semi = clean.find(";", req)
    assert semi > req
    return clean[idx:semi + 1]


def audit_static(src: str):
    """对（剥注释后）源码做静态合同审计，返回规则 ID 列表。"""
    errs = []
    clean = strip_cpp_comments(src)
    offs = [m.start() for m in re.finditer(re.escape(GETENV_EXACT), clean)]
    if len(offs) != EXPECTED_GETENV_COUNT:
        errs.append(
            f"R1_GETENV_COUNT: expected {EXPECTED_GETENV_COUNT} x "
            f"`{GETENV_EXACT}`, got {len(offs)} "
            f"(lines {[line_of(clean, o) for o in offs]})")
    rocm = clean.count(ROCM_GETENV_EXACT)
    if rocm != 2:
        errs.append(f"R1_ROCM_ALIAS_COUNT: expected 2, got {rocm}")
    if len(offs) == EXPECTED_GETENV_COUNT:
        lines = [line_of(clean, o) for o in offs]
        if lines != sorted(lines):
            errs.append(f"R1_SITE_ORDER: getenv lines not ascending: {lines}")
        load_line = line_of(clean, clean.find("void musa_engine_load"))
        if load_line <= 0 or lines[-1] <= load_line:
            errs.append(
                f"R1_SITE4_LOCATION: 4th getenv line {lines[-1]} must be "
                f"inside musa_engine_load (starts line {load_line})")

    auto_fn = extract_auto_fn(clean)
    if auto_fn is None:
        errs.append("R1_AUTO_FN_MISSING: musa_u3_experts_auto_enabled() not found")
    else:
        if GETENV_EXACT not in auto_fn:
            errs.append("R1_AUTO_FN_GETENV: S1 must getenv the exact env name")
        for pat, rid in [
            (r"if\s*\(\s*!v\s*\|\|\s*!v\[0\]\s*\)\s*return\s+false\s*;",
             "R1_AUTO_UNSET_FALSE"),
            (r"\(v\[0\]\s*==\s*'0'\s*\|\|\s*v\[0\]\s*==\s*'1'\)\s*&&\s*v\[1\]\s*==\s*'\\0'",
             "R1_AUTO_STRICT_01"),
            (r'std::strcmp\s*\(\s*v\s*,\s*"main"\s*\)\s*==\s*0',
             "R1_AUTO_MAIN_FALSE"),
            (r'std::strcmp\s*\(\s*v\s*,\s*"auto"\s*\)\s*==\s*0',
             "R1_AUTO_WORD_TRUE"),
        ]:
            if not re.search(pat, auto_fn):
                errs.append(f"{rid}: missing pattern `{pat}` in S1")
        if "return true;" not in auto_fn:
            errs.append("R1_AUTO_TRUE: S1 must `return true;` for auto/AUTO")
        fp = auto_fn.find("std::fprintf(stderr,")
        ab = auto_fn.find("std::abort();")
        if fp < 0 or ab < 0 or fp > ab:
            errs.append("R1_AUTO_FAILCLOSED_ORDER: fprintf(stderr) must precede abort()")
        if "FATAL: invalid HERD_MUSA_U3_EXPERTS='%s'" not in auto_fn:
            errs.append("R1_AUTO_STDERR_NAME: stderr must name HERD_MUSA_U3_EXPERTS")
        if "'auto', or 'AUTO'" not in auto_fn:
            errs.append("R1_AUTO_STDERR_ENUM: stderr must enumerate legal values")

    on_piece = extract_lambda(clean, "u3_experts_on")
    if on_piece is None:
        errs.append("R2_ON_LAMBDA_MISSING: u3_experts_on IIFE not found")
    else:
        if not re.search(r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;", on_piece):
            errs.append("R2_ON_SEMANTICS: S2 must be `return v && v[0] == '1';`")
        ri = on_piece.find("HERD_ROCM_U3_EXPERTS")
        mi = on_piece.find(ENV_NAME)
        if ri < 0 or mi < 0 or ri > mi:
            errs.append("R2_ON_ROCM_FIRST: S2 must try ROCM alias before MUSA name")

    main_piece = extract_lambda(clean, "u3_experts_main_only")
    if main_piece is None:
        errs.append("R2_MAIN_LAMBDA_MISSING: u3_experts_main_only IIFE not found")
    else:
        for pat, rid in [
            (r'std::strcmp\s*\(\s*v\s*,\s*"main"\s*\)\s*==\s*0', "R2_MAIN_STRCMP"),
            (r'std::strcmp\s*\(\s*v\s*,\s*"MAIN"\s*\)\s*==\s*0', "R2_MAIN_STRCMP_UPPER"),
        ]:
            if not re.search(pat, main_piece):
                errs.append(f"{rid}: missing pattern `{pat}` in S3")
        ri = main_piece.find("HERD_ROCM_U3_EXPERTS")
        mi = main_piece.find(ENV_NAME)
        if ri < 0 or mi < 0 or ri > mi:
            errs.append("R2_MAIN_ROCM_FIRST: S3 must try ROCM alias before MUSA name")

    load_slice = extract_load_req_slice(clean)
    if load_slice is None:
        errs.append("R3_LOAD_SLICE_MISSING: u3_env/u3_req slice not found")
    else:
        for needle, rid in [
            ("(u3_env[0] == '1' && u3_env[1] == '\\0')", "R3_LOAD_STRICT_1"),
            ('std::strcmp(u3_env, "main") == 0', "R3_LOAD_MAIN"),
            ('std::strcmp(u3_env, "MAIN") == 0', "R3_LOAD_MAIN_UPPER"),
            ('std::strcmp(u3_env, "auto") == 0', "R3_LOAD_AUTO"),
            ('std::strcmp(u3_env, "AUTO") == 0', "R3_LOAD_AUTO_UPPER"),
        ]:
            if needle not in load_slice:
                errs.append(f"{rid}: missing `{needle}` in S4 u3_req predicate")

    if clean.count("musa_u3_experts_auto_enabled()") != 2:
        errs.append(
            "R2_AUTO_CALL_COUNT: expected 2 (definition + 1 call), got "
            f"{clean.count('musa_u3_experts_auto_enabled()')}")
    if "const bool u3_experts_auto = musa_u3_experts_auto_enabled();" not in clean:
        errs.append("R2_AUTO_DECL: `const bool u3_experts_auto = ...` missing")

    m = re.search(r"const\s+bool\s+want_u3\s*=\s*(.*?);", clean, flags=re.S)
    if not m:
        errs.append("R2_WANT_U3_MISSING: want_u3 gate not found")
    else:
        wexpr = re.sub(r"\s+", " ", m.group(1))
        for needle, rid in [
            ("u3_eligible", "R2_WANT_ELIGIBLE"),
            ("u3_experts_on", "R2_WANT_ON"),
            ("u3_experts_main_only", "R2_WANT_MAIN"),
            ("u3_experts_auto && layer_low_bpw", "R2_WANT_AUTO_AND_BPW"),
            ("il < e->n_layer_", "R2_WANT_BLK40_LOCK"),
        ]:
            if needle not in wexpr:
                errs.append(f"{rid}: want_u3 missing `{needle}`")

    bpw_fn = extract_auto_fn(clean)  # placeholder replaced below
    bm = re.search(
        r"static\s+inline\s+bool\s+musa_gguf_type_bpw_le_3p5\(uint32_t tp\)[^{]*\{",
        clean)
    if bm is None:
        errs.append("R2_BPW_FN_MISSING: musa_gguf_type_bpw_le_3p5 not found")
    else:
        bpw_fn = clean[bm.start():match_brace(clean, bm.end() - 1) + 1]
        if "(b * 16u) <= (size_t(v) * 7u)" not in bpw_fn:
            errs.append("R2_BPW_EXACT: bpw predicate must be `(b * 16u) <= (size_t(v) * 7u)`")
    if not re.search(r"const\s+uint8_t\s+fmt\s*=\s*want_u3\s*\?\s*kFmtU3\s*:\s*kFmtU4\s*;",
                     clean):
        errs.append("R2_FMT_GATE: `fmt = want_u3 ? kFmtU3 : kFmtU4` missing")
    return errs


HARNESS_HEAD = """\
#include <cstdio>
#include <cstdlib>
#include <cstring>

"""

HARNESS_MAIN = """
static bool eval_load_request() {
__LOAD_SLICE__
    return u3_req;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    bool v = false;
    if (std::strcmp(argv[1], "auto") == 0) v = musa_u3_experts_auto_enabled();
    else if (std::strcmp(argv[1], "on") == 0) v = u3_experts_on;
    else if (std::strcmp(argv[1], "main") == 0) v = u3_experts_main_only;
    else if (std::strcmp(argv[1], "loadreq") == 0) v = eval_load_request();
    else return 2;
    std::printf("%d\\n", v ? 1 : 0);
    return 0;
}
"""


def build_harness(clean: str) -> str:
    auto_fn = extract_auto_fn(clean)
    on_piece = extract_lambda(clean, "u3_experts_on")
    main_piece = extract_lambda(clean, "u3_experts_main_only")
    load_slice = extract_load_req_slice(clean)
    assert auto_fn is not None, "S1 auto_fn missing"
    assert on_piece is not None, "S2 u3_experts_on missing"
    assert main_piece is not None, "S3 u3_experts_main_only missing"
    assert load_slice is not None, "S4 u3_req slice missing"
    return (
        HARNESS_HEAD + auto_fn + "\n\n" + on_piece + "\n\n" + main_piece + "\n"
        + HARNESS_MAIN.replace("__LOAD_SLICE__", load_slice)
    )


def compile_harness(tmpdir: Path, tag: str, code: str) -> Path:
    src = tmpdir / f"{tag}.cpp"
    exe = tmpdir / tag
    src.write_text(code, encoding="utf-8")
    cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
           str(src), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(
            f"harness compile failed tag={tag} rc={r.returncode}\n{r.stderr}")
    return exe


def run_mode(exe: Path, mode: str, val):
    env = os.environ.copy()
    env.pop(ENV_NAME, None)
    env.pop("HERD_ROCM_U3_EXPERTS", None)
    if val is not None:
        env[ENV_NAME] = val
    return subprocess.run([str(exe), mode], env=env,
                          capture_output=True, text=True)


# (env, on, main, auto, loadreq, abort_auto_only)
# abort 仅 S1(auto 模式) 具名 fail-closed；S2/S3/S4 在非法值下静默回落
# 各自谓词真值（on/main/loadreq 列）。S2 首字符松散：以 '1' 开头的
# "10"/"1abc" 在隔离 on 进程中为 1（整机被 S1 abort 拦截，不可达）。
SEMANTIC_TABLE = [
    (None,    0, 0, 0, 0, False),
    ("",      0, 0, 0, 0, False),
    ("0",     0, 0, 0, 0, False),
    ("00",    0, 0, 0, 0, True),
    ("0x",    0, 0, 0, 0, True),
    ("1",     1, 0, 0, 1, False),
    ("2",     0, 0, 0, 0, True),
    ("main",  0, 1, 0, 1, False),
    ("MAIN",  0, 1, 0, 1, False),
    ("auto",  0, 0, 1, 1, False),
    ("AUTO",  0, 0, 1, 1, False),
    ("off",   0, 0, 0, 0, True),
    ("10",    1, 0, 0, 0, True),
    ("1abc",  1, 0, 0, 0, True),
    ("abc",   0, 0, 0, 0, True),
    (" 1",    0, 0, 0, 0, True),
    ("true",  0, 0, 0, 0, True),
    ("Main",  0, 0, 0, 0, True),
    ("Auto",  0, 0, 0, 0, True),
]


class U3ExpertsDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="x43_u3ex_")
        cls.tmpdir = Path(cls.tmp.name)
        cls.exe = compile_harness(cls.tmpdir, "baseline",
                                  build_harness(CLEAN))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    # 1. 正面锚：精确计数与四站点相对序（不写死行号，行号动态报告）。
    def test_01_getenv_count_and_site_order(self) -> None:
        self.assertEqual(len(OFFS), EXPECTED_GETENV_COUNT,
                         f"expected {EXPECTED_GETENV_COUNT} sites, got lines "
                         f"{[line_of(RAW, o) for o in OFFS]}")
        lines = [line_of(RAW, o) for o in OFFS]
        self.assertEqual(lines, sorted(lines), f"site lines out of order: {lines}")
        auto_start = line_of(RAW, RAW.find("musa_u3_experts_auto_enabled"))
        load_start = line_of(RAW, RAW.find("void musa_engine_load"))
        self.assertLess(lines[0], lines[1])
        self.assertLess(lines[1], lines[2])
        self.assertLess(lines[2], lines[3])
        self.assertLess(load_start, lines[3],
                        f"S4 line {lines[3]} must be inside musa_engine_load "
                        f"(starts {load_start}); S1 near {auto_start}")

    # 静态合同：S1 fail-closed 顺序、S2/S3 ROCM 前置、S4 谓词、want_u3 门控。
    def test_02_static_parser_and_gating_contract(self) -> None:
        self.assertEqual(audit_static(RAW), [])

    # 2. 语义表：四站点逐值编译求值（含 S2 首字符松散在隔离进程中的真值）。
    def test_03_semantic_table_all_sites(self) -> None:
        for val, exp_on, exp_main, exp_auto, exp_load, exp_abort in SEMANTIC_TABLE:
            expected = {"on": exp_on, "main": exp_main,
                        "auto": exp_auto, "loadreq": exp_load}
            for mode, exp in expected.items():
                with self.subTest(env=val, mode=mode):
                    r = run_mode(self.exe, mode, val)
                    if exp_abort and mode == "auto":
                        self.assertEqual(
                            r.returncode, -signal.SIGABRT,
                            f"env={val!r} mode={mode} rc={r.returncode} "
                            f"out={r.stdout!r} err={r.stderr!r}")
                        self.assertIn(ENV_NAME, r.stderr)
                    else:
                        self.assertEqual(
                            r.returncode, 0,
                            f"env={val!r} mode={mode} rc={r.returncode} "
                            f"err={r.stderr!r}")
                        self.assertEqual(r.stdout.strip(), str(exp),
                                         f"env={val!r} mode={mode}")

    def _mutant_exe(self, tag: str, new_src: str, old: str, new: str) -> Path:
        # 锚限解析切片内唯一（全文件同字面可多处，故先定位切片再计数）。
        clean_new = strip_cpp_comments(new_src)
        slice_text = None
        for probe in (extract_lambda(clean_new, "u3_experts_on"),
                      extract_auto_fn(clean_new),
                      extract_load_req_slice(clean_new)):
            if probe is not None and old in probe:
                slice_text = probe
                break
        self.assertIsNotNone(
            slice_text, f"{tag}: anchor `{old}` not in any parser slice")
        assert slice_text is not None
        self.assertEqual(slice_text.count(old), 1,
                         f"{tag}: slice anchor count={slice_text.count(old)}")
        mutated_slice = slice_text.replace(old, new, 1)
        mutated = clean_new.replace(slice_text, mutated_slice, 1)
        self.assertNotEqual(mutated, clean_new)
        errs = audit_static(mutated)
        self.assertTrue(errs, f"{tag}: static audit survived (no rule fired)")
        return compile_harness(self.tmpdir, tag,
                               build_harness(strip_cpp_comments(mutated)))

    # 5-M1：改缺省——S2 由 `v && v[0]=='1'` 翻为 opt-out 默认开，unset 变 1。
    def test_04_mutant_on_default_flip_killed(self) -> None:
        exe = self._mutant_exe(
            "m1_on_flip", RAW,
            "return v && v[0] == '1';",
            "return !(v && v[0] == '0');")
        r = run_mode(exe, "on", None)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "1"),
                         "M1 mutant must flip unset default to 1")
        base = run_mode(self.exe, "on", None)
        self.assertEqual(base.stdout.strip(), "0", "baseline unset must stay 0")

    # 5-M2：改枚举映射——S1 的 auto/AUTO 真值翻为 false（auto 档塌陷）。
    def test_05_mutant_auto_mapping_flip_killed(self) -> None:
        exe = self._mutant_exe(
            "m2_auto_flip", RAW,
            'if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return true;',
            'if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return false;')
        r = run_mode(exe, "auto", "auto")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "0"),
                         "M2 mutant must collapse auto=true to false")
        base = run_mode(self.exe, "auto", "auto")
        self.assertEqual(base.stdout.strip(), "1")

    # 5-M3：S4 独立谓词变异——u3_req 删去 auto/AUTO 支，loadreq(auto) 变 0
    # （与 S1 无关，证明 S4 被独立锁定）。
    def test_06_mutant_loadreq_drop_auto_killed(self) -> None:
        exe = self._mutant_exe(
            "m3_load_drop_auto", RAW,
            'std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0',
            "false")
        r = run_mode(exe, "loadreq", "auto")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "0"),
                         "M3 mutant must drop S4 auto branch")
        base = run_mode(self.exe, "loadreq", "auto")
        self.assertEqual(base.stdout.strip(), "1")
        r1 = run_mode(exe, "loadreq", "main")
        self.assertEqual(r1.stdout.strip(), "1", "M3 must keep main branch")

    # 5-M4：删 abort——非法值静默回落 false 不再 fail-closed。
    def test_07_mutant_delete_abort_killed(self) -> None:
        exe = self._mutant_exe(
            "m4_no_abort", RAW,
            "    std::abort();\n}",
            "    return false;\n}")
        r = run_mode(exe, "auto", "2")
        self.assertEqual(r.returncode, 0, "M4 mutant must not abort")
        self.assertEqual(r.stdout.strip(), "0")
        base = run_mode(self.exe, "auto", "2")
        self.assertEqual(base.returncode, -signal.SIGABRT)
        self.assertIn(ENV_NAME, base.stderr)

    # 5-负例：仅剥离/改写注释不改变语义（剥离负例存活符合预期）。
    def test_08_comment_strip_negative_control(self) -> None:
        mutated = RAW.replace(
            "Fail-closed parser for HERD_MUSA_U3_EXPERTS=auto|AUTO",
            "Mutated comment text (must not change semantics)", 1)
        self.assertNotEqual(mutated, RAW)
        self.assertEqual(audit_static(mutated), [],
                         "comment-only change must survive static audit")
        exe = compile_harness(self.tmpdir, "neg_comment",
                              build_harness(strip_cpp_comments(mutated)))
        for val, exp in [(None, "0"), ("auto", "1")]:
            r = run_mode(exe, "auto", val)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, exp))


if __name__ == "__main__":
    unittest.main()
