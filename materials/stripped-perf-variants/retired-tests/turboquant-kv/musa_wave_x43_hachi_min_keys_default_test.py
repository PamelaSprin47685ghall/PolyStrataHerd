#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_HACHI_MIN_KEYS 数值解析语义（当前锁定语义）。

分工与边界（只锁当前语义，不主张改缺省/改钳制/翻默认）：
  - 只锁当前现场判定形态：真数值解析在
    `features/turboquant-kv/src/hachi_attention.hip` 的
    `herd::hachi::parse_config_from_env()` 一行调用 +
    `parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24)`
    助手（fail-closed abort），以及 `seams_cuda.cpp` 的 `q4_hachi_cfg()`
    对 Qwen4 非 VMM 且 env 未设/为空时的 `max(16384, ...)` 覆盖；
    不验真机吞吐/质量，不主张改缺省 512/16384、不主张改 [128, 1<<24]
    界、不主张把 abort 改回落或钳制。注释须标明：判定形态为当前锁定
    语义，变更须先改本表与真机 A/B。
  - 现场逐字形态（2026-12-17 复核，以现场 grep 为准；盘点约 :81/:324/:661
    中仅 :324 与本 env 直接相关，:81 是 extension_names 数组、:661 是
    HERD_BFLA/HERD_HACHI 扩展开关，与 MIN_KEYS 数值解析无关）：
      * 缺省来自头文件默认值：`features/turboquant-kv/include/hachi_gpu.hpp`
        的 `int min_seal_keys = 512;`（`Config` 结构体成员默认值）。
      * 解析助手（hachi_attention.hip `parse_int_env`，逐字）：
            const char* raw = std::getenv(name);
            if (!raw || raw[0] == '\\0') return def_val;
            char* end = nullptr;
            const long v = std::strtol(raw, &end, 10);
            if (!end || *end != '\\0' || v < min_val || v > max_val) {
                std::fprintf(stderr, "HachiWare: invalid %s='%s' (expected integer in [%d, %d])\\n",
                             name, raw, min_val, max_val);
                std::abort();
            }
            return int(v);
        调用行逐字：
            cfg.min_seal_keys = parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24);
        即 env 名在 hip 里以函数实参传入，全文无
        `std::getenv("HERD_HACHI_MIN_KEYS")` 字面（该字面只在被测
        seams_cuda.cpp 的覆盖判定处出现 1 次）。判定形态为当前锁定语义：
          - unset / "" -> def_val（512）；`strtol` 前导空白标准库接受，
            故 " 512" -> 512（合法值），而 " 64" 是数值 64 < 下界 128
            -> abort（不是空白校验失败）。
          - 任一非法（无数字/尾随字符/越界/strtol 溢出饱和后越界）
            -> fprintf 具名 stderr 后 `std::abort()`，无回落、无钳制。
      * Qwen4 覆盖（seams_cuda.cpp `q4_hachi_cfg()`，逐字）：
            auto cfg = qh::parse_config_from_env();
            const char* p = std::getenv("HERD_HACHI_MIN_KEYS");
            if (!q4_vmm && (!p || !*p)) cfg.min_seal_keys = std::max(16384, cfg.min_seal_keys);
        即仅在 Q4 非 VMM 且 env 未设或为空串时，effective 缺省被抬到
        `max(16384, 512) = 16384`；env 一旦设为合法数值（哪怕 < 16384）
        覆盖不触发、原值直通；Q4 VMM 时未设 env 保持 512。非法值在
        `parse_config_from_env()` 阶段先行 abort，覆盖行永不触达。
        本表以 `q4_vmm` 二值轴 (false/true) 把该覆盖单独枚举。
  - 消费点门控（只读锚，本域只锁其一处比较式原文，不声称全文件唯一
    消费——seams_cuda.cpp 内另有 seal_end/pos >= min_seal_keys 等多处
    比较，均属其他域）：`qwen_attention` 在
    `auto cfg = q4 ? q4_hachi_cfg() : base_cfg;` 之后逐字为
        if (first < cfg.min_seal_keys) return Status::unsupported;
    合法/缺省值经此比较决定 Hachi 是否在该行提前 unsupported。
    精确 `std::getenv("HERD_HACHI_MIN_KEYS")`（双引号字面）在
    seams_cuda.cpp 全文恰 1 处（覆盖判定 :324 一带，动态定位）。
  - 与既有覆盖分工（盘点来源：turboquant-kv/tests + grouped-moe/tests
    精确 env 名检索）：既有 `hachi_attention_test.cpp:272-291` 只断言
    unset 缺省 512 与合法 "256" 直通，无非法/越界/尾随形态、无 16384
    覆盖、无 abort 断言、无翻转缺省变异体；`cuda_model_paths.py`、
    `qwen4_state_test.py`、`cross_model_matrix_test.py` 仅以
    128/512/8192 作行为矩阵入参设置，不锁解析语义。本域补：截取真
    `parse_int_env` + 真 `q4_hachi_cfg` 覆盖行编译的完整语义表、
    abort 信号 + 具名 stderr 断言、计数基线与限切片变异闭环。
  - 红线：只读 seams_cuda.cpp / hachi_attention.hip / hachi_gpu.hpp，
    不改任何被测源码；变异只作用于内存副本的解析切片。

有序需求（CCT，保持先后；Algorithm G 轴 = env 形态 × {q4_vmm 覆盖轴,
数值区[下界/合法/上界/溢出]} 两轴）：
  R1 解析点与计数：seams_cuda.cpp 内双引号 getenv 字面恰 1 处且属
     `q4_hachi_cfg` 切片、env 名全文恰 1 处；hip 内调用行恰 1 处、
     `parse_int_env` 定义恰 1 处、双引号 getenv 字面恰 0 处；头文件
     缺省 512 行恰 1 处。
  R2 逐字形态：seams 覆盖三行、hip 助手关键行、调用行、上界/下界
     字面须逐字在场且顺序固定；seams 切片 abort/fprintf 基线 0，
     hip 助手切片 abort 恰 1、fprintf 恰 1（fail-closed 形态基线）。
  R3 消费点门控：`auto cfg = q4 ? q4_hachi_cfg() : base_cfg;` 与
     `if (first < cfg.min_seal_keys) return Status::unsupported;`
     各恰 1 处且门控在 cfg 选取之后、`q4_hachi_cfg` 定义在门控之前。
  R4 编译语义表（env × q4_vmm）：截取真解析体编译逐项实测，合法值
     断言返回值，非法值断言 SIGABRT 退出信号 + 具名 stderr 片段。
  R5 变异体（内存副本、限解析切片，至少 3 个须判红）：
     M1 翻转头缺省 512->1、M2 翻转 Q4 覆盖 16384->1024、
     M3 改下界 128->256、M4 改上界 (1<<24)->(1<<25)、
     M5 删尾随校验、M6 删范围校验；另含剥离负例：删覆盖行/调用行后
     提取器判红非空转，逐个断言期望规则 ID 与区分用例。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_hachi_min_keys_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_SRC = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
HIP_SRC = ROOT / "features/turboquant-kv/src/hachi_attention.hip"
HDR_SRC = ROOT / "features/turboquant-kv/include/hachi_gpu.hpp"

ENV_NAME = "HERD_HACHI_MIN_KEYS"
GETENV_ANCHOR = 'std::getenv("HERD_HACHI_MIN_KEYS")'
SEAMS_FN_ANCHOR = "const qh::Config& q4_hachi_cfg() {"
SEAMS_PARSE_LINE = "auto cfg = qh::parse_config_from_env();"
SEAMS_GETENV_LINE = 'const char* p = std::getenv("HERD_HACHI_MIN_KEYS");'
SEAMS_OVERRIDE_LINE = "if (!q4_vmm && (!p || !*p)) cfg.min_seal_keys = std::max(16384, cfg.min_seal_keys);"
SEAMS_CFG_SELECT_LINE = "auto cfg = q4 ? q4_hachi_cfg() : base_cfg;"
SEAMS_GATE_LINE = "if (first < cfg.min_seal_keys) return Status::unsupported;"

HIP_FN_ANCHOR = "int parse_int_env(const char* name, int def_val, int min_val, int max_val) {"
HIP_RAW_LINE = "const char* raw = std::getenv(name);"
HIP_UNSET_LINE = r"if (!raw || raw[0] == '\0') return def_val;"
HIP_STRTOL_LINE = "const long v = std::strtol(raw, &end, 10);"
HIP_INVALID_LINE = r"if (!end || *end != '\0' || v < min_val || v > max_val) {"
HIP_FPRINTF_LINE = 'std::fprintf(stderr, "HachiWare: invalid %s=\'%s\' (expected integer in [%d, %d])\\n",'
HIP_ABORT_LINE = "std::abort();"
HIP_RETURN_LINE = "return int(v);"
HIP_CALL_LINE = 'cfg.min_seal_keys = parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24);'
HDR_DEFAULT_LINE = "int min_seal_keys = 512;"

RULE_RAW_DEFAULT = "R_HACHIMIN_RAW_DEFAULT_512"
RULE_Q4_UNSET = "R_HACHIMIN_Q4_UNSET_MAX16384"
RULE_PASS = "R_HACHIMIN_PASS_THROUGH"
RULE_ABORT_TAIL = "R_HACHIMIN_ABORT_TAIL_OR_NODATA"
RULE_ABORT_RANGE = "R_HACHIMIN_ABORT_RANGE"

# R4 语义表：(用例 ID, env 值[None=unset], q4_vmm, 期望kind, 期望值, 期望规则 ID)
# 判定形态 = 当前锁定语义「缺省 512（Q4 非 VMM 未设时覆盖抬到 16384），
# 合法区间 [128, 1<<24] 直通，其余一律 abort 具名拒绝，无回落/钳制」。
# " 64" 经 strtol 得 64 < 128 -> abort-range（空白本身被 strtol 接受，
# 由 " 512" -> 512 区分用例证明）；"999999" 在区间内 -> 直通 999999；
# "16777217"/超长溢出数字 -> 越界 abort。
SEMANTIC_TABLE = [
    ("q4off_unset", None, False, "value", 16384, RULE_Q4_UNSET),
    ("q4off_empty", "", False, "value", 16384, RULE_Q4_UNSET),
    ("q4off_zero", "0", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_one", "1", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_64", "64", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_128", "128", False, "value", 128, RULE_PASS),
    ("q4off_256", "256", False, "value", 256, RULE_PASS),
    ("q4off_512", "512", False, "value", 512, RULE_PASS),
    ("q4off_4096", "4096", False, "value", 4096, RULE_PASS),
    ("q4off_999999", "999999", False, "value", 999999, RULE_PASS),
    ("q4off_max", "16777216", False, "value", 16777216, RULE_PASS),
    ("q4off_over_max", "16777217", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_neg5", "-5", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_12abc", "12abc", False, "abort", None, RULE_ABORT_TAIL),
    ("q4off_512abc", "512abc", False, "abort", None, RULE_ABORT_TAIL),
    ("q4off_abc", "abc", False, "abort", None, RULE_ABORT_TAIL),
    ("q4off_space64", " 64", False, "abort", None, RULE_ABORT_RANGE),
    ("q4off_space512", " 512", False, "value", 512, RULE_PASS),
    ("q4off_overflow", "999999999999999999999999", False, "abort", None, RULE_ABORT_RANGE),
    ("q4on_unset", None, True, "value", 512, RULE_RAW_DEFAULT),
    ("q4on_empty", "", True, "value", 512, RULE_RAW_DEFAULT),
    ("q4on_256", "256", True, "value", 256, RULE_PASS),
]

# R5 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于内存副本切片。
MUTANTS = [
    ("M1_flip_hdr_default_1", RULE_RAW_DEFAULT, "q4on_unset"),
    ("M2_flip_q4_override_1024", RULE_Q4_UNSET, "q4off_unset"),
    ("M3_lower_bound_256", RULE_ABORT_RANGE, "q4off_128"),
    ("M4_upper_bound_1p25", RULE_ABORT_RANGE, "q4off_over_max"),
    ("M5_drop_tail_check", RULE_ABORT_TAIL, "q4off_512abc"),
    ("M6_drop_range_check", RULE_ABORT_RANGE, "q4off_zero"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _brace_end(src: str, start: int) -> int:
    """花括号平衡求块尾（start 为块起始下标，其后首个 '{' 起算）。"""
    brace = src.find("{", start)
    if brace < 0:
        raise AssertionError("HACHIMIN SLICE UNTERMINATED: no body brace")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError("HACHIMIN SLICE UNTERMINATED: unbalanced braces")


def _extract_slice(src: str, anchor: str, label: str) -> tuple[int, int, str]:
    """截取唯一锚点的函数切片；缺失/多余即判红（剥离负例依赖）。"""
    idxs = []
    pos = 0
    while True:
        i = src.find(anchor, pos)
        if i < 0:
            break
        idxs.append(i)
        pos = i + len(anchor)
    if len(idxs) != 1:
        raise AssertionError(
            f"{label} VIOLATED: anchors={len(idxs)}, expected 1 for {anchor!r}"
        )
    start = idxs[0]
    end = _brace_end(src, start)
    return start, end, src[start:end]


def _line_of(src: str, char_idx: int) -> int:
    return src.count("\n", 0, char_idx) + 1


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("HACHIMIN HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _extract_parts(seams_src: str, hip_src: str, hdr_src: str) -> dict:
    """从三处真源码抽取被测零件（拷贝后可变异）：助手体、调用行、覆盖行、缺省行。"""
    _s, _e, helper = _extract_slice(hip_src, HIP_FN_ANCHOR, "R_HACHIMIN_SLICE")
    if hip_src.count(HIP_CALL_LINE) != 1:
        raise AssertionError("R_HACHIMIN_SLICE VIOLATED: hip 调用行须恰 1 处")
    call_line = HIP_CALL_LINE
    _s2, _e2, seams_slice = _extract_slice(seams_src, SEAMS_FN_ANCHOR, "R_HACHIMIN_SLICE")
    if seams_slice.count(SEAMS_OVERRIDE_LINE) != 1:
        raise AssertionError("R_HACHIMIN_SLICE VIOLATED: seams 覆盖行须在 q4_hachi_cfg 切片内恰 1 处")
    if hdr_src.count(HDR_DEFAULT_LINE) != 1:
        raise AssertionError("R_HACHIMIN_SLICE VIOLATED: 头文件缺省行须恰 1 处")
    return {
        "helper": helper,
        "call_line": call_line,
        "override_line": SEAMS_OVERRIDE_LINE,
        "hdr_line": HDR_DEFAULT_LINE,
    }


def _build(parts: dict) -> pathlib.Path:
    """把真助手 + 真调用行（改写 cfg 载体）+ 真覆盖行拼进最小 harness。"""
    global _tmpdir_obj
    body = (
        "#include <cstdio>\n#include <cstdlib>\n#include <algorithm>\n\n"
        "struct HarnessCfg { int min_seal_keys; };\n"
        "bool q4_vmm = false;\n\n"
        + parts["helper"]
        + "\nstatic int resolve_min_seal_keys() {\n"
        + "    HarnessCfg cfg{" + parts["hdr_line"].split("=")[1].strip().rstrip(";") + "};\n"
        + "    " + parts["call_line"] + "\n"
        + "    const char* p = std::getenv(\"HERD_HACHI_MIN_KEYS\");\n"
        + "    " + parts["override_line"] + "\n"
        + "    return cfg.min_seal_keys;\n"
        + "}\n"
        + "int main() {\n"
        + "    const char* v = std::getenv(\"HARNESS_Q4VMM\");\n"
        + "    q4_vmm = v && v[0] == '1';\n"
        + "    std::printf(\"%d\\n\", resolve_min_seal_keys());\n"
        + "    return 0;\n}\n"
    )
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="hachimin_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(body, encoding="utf-8")
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"HACHIMIN HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None, q4_vmm: bool) -> tuple:
    """合法 -> ("value", n)；非法 -> ("abort", stderr)（只认 SIGABRT）。"""
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    env.pop("HARNESS_Q4VMM", None)
    if value is not None:
        env[ENV_NAME] = value
    if q4_vmm:
        env["HARNESS_Q4VMM"] = "1"
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        try:
            return ("value", int(proc.stdout.strip()))
        except ValueError as exc:
            raise AssertionError(
                f"HACHIMIN HARNESS BAD OUTPUT value={value!r}: {proc.stdout!r}"
            ) from exc
    if proc.returncode == -signal.SIGABRT:
        return ("abort", proc.stderr)
    raise AssertionError(
        f"HACHIMIN UNEXPECTED EXIT (value={value!r}): "
        f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
    )


def _evaluate(parts: dict) -> dict:
    exe = _build(parts)
    return {
        cid: _run_case(exe, val, q4vmm)
        for cid, val, q4vmm, _k, _exp, _r in SEMANTIC_TABLE
    }


def _outcome_matches(got: tuple, kind: str, expected, value) -> bool:
    if kind == "value":
        return got == ("value", expected)
    # abort：须有信号 abort 且 stderr 具名含 env 名与原始值、区间字面。
    if got[0] != "abort":
        return False
    err = got[1]
    return (
        f"invalid {ENV_NAME}='{value}'" in err
        and "(expected integer in [128, 16777216])" in err
    )


class TestHachiminParseAnchors(unittest.TestCase):
    """R1-R3：唯一站点、逐字形态、fail-closed 基线、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        cls.hip = _read(HIP_SRC)
        cls.hdr = _read(HDR_SRC)
        cls.s_start, cls.s_end, cls.s_slice = _extract_slice(
            cls.seams, SEAMS_FN_ANCHOR, "R_HACHIMIN_SLICE")
        cls.h_start, cls.h_end, cls.h_slice = _extract_slice(
            cls.hip, HIP_FN_ANCHOR, "R_HACHIMIN_SLICE")
        cls.seams_lines = cls.seams.splitlines()

    def test_r1_unique_parse_sites_and_counts(self) -> None:
        # seams_cuda.cpp：双引号 getenv 字面与 env 名全文各恰 1 处（限本文件基线）。
        self.assertEqual(self.seams.count(GETENV_ANCHOR), 1,
                         "R_HACHIMIN_COUNT: std::getenv(HERD_HACHI_MIN_KEYS) 全文须恰 1 处")
        self.assertEqual(self.seams.count(ENV_NAME), 1,
                         "R_HACHIMIN_COUNT: env 名全文须恰 1 处（限本文件基线）")
        self.assertEqual(self.seams.count(SEAMS_FN_ANCHOR), 1,
                         "R_HACHIMIN_SITES: q4_hachi_cfg 定义锚须恰 1 处")
        # 唯一双引号站点须落在 q4_hachi_cfg 切片内（覆盖判定行）。
        gpos = self.seams.find(GETENV_ANCHOR)
        self.assertGreaterEqual(gpos, self.s_start)
        self.assertLess(gpos, self.s_end)
        # hip：env 名以实参传入——调用行恰 1 处、双引号 getenv 字面恰 0 处。
        self.assertEqual(self.hip.count(HIP_CALL_LINE), 1,
                         "R_HACHIMIN_SITES: hip parse_int_env 调用行须恰 1 处")
        self.assertEqual(self.hip.count(GETENV_ANCHOR), 0,
                         "R_HACHIMIN_COUNT: hip 内双引号 getenv 字面基线须为 0（实参传入）")
        self.assertEqual(self.hip.count(HIP_FN_ANCHOR), 1,
                         "R_HACHIMIN_SITES: parse_int_env 定义锚须恰 1 处")
        # 头文件缺省行恰 1 处。
        self.assertEqual(self.hdr.count(HDR_DEFAULT_LINE), 1,
                         "R_HACHIMIN_COUNT: 头文件 min_seal_keys=512 行须恰 1 处")

    def test_r2_verbatim_seams_override_and_no_abort(self) -> None:
        body = self.s_slice
        for anchor, rule in [
            (SEAMS_PARSE_LINE, "R_HACHIMIN_SLICE"),
            (SEAMS_GETENV_LINE, "R_HACHIMIN_SLICE"),
            (SEAMS_OVERRIDE_LINE, RULE_Q4_UNSET),
        ]:
            self.assertIn(anchor, body, f"{rule} VIOLATED: seams 切片须逐字含 {anchor!r}")
        order = [body.index(a) for a in
                 (SEAMS_PARSE_LINE, SEAMS_GETENV_LINE, SEAMS_OVERRIDE_LINE)]
        self.assertEqual(order, sorted(order),
                         "R_HACHIMIN_SLICE VIOLATED: 覆盖三行顺序须固定")
        self.assertEqual(body.count("16384"), 1,
                         "R_HACHIMIN_Q4_UNSET_MAX16384: 切片内 16384 须恰 1 处")
        # seams 覆盖切片本身非 fail-closed：abort/fprintf 基线为 0
        # （拒绝发生在被调 parse_config_from_env 的助手内，见 hip 基线）。
        self.assertEqual(body.count("std::abort()"), 0,
                         "R_HACHIMIN_SLICE: seams 切片内 abort 基线须为 0")
        self.assertEqual(body.count("std::fprintf"), 0,
                         "R_HACHIMIN_SLICE: seams 切片内 fprintf 基线须为 0")
        self.assertNotIn("atoi", body)
        self.assertIn(HDR_DEFAULT_LINE, self.hdr,
                      "R_HACHIMIN_RAW_DEFAULT_512: 头文件缺省行须逐字在场")

    def test_r2_verbatim_helper_failclosed_baseline(self) -> None:
        body = self.h_slice
        for anchor, rule in [
            (HIP_FN_ANCHOR, "R_HACHIMIN_SLICE"),
            (HIP_RAW_LINE, "R_HACHIMIN_SLICE"),
            (HIP_UNSET_LINE, RULE_RAW_DEFAULT),
            (HIP_STRTOL_LINE, "R_HACHIMIN_SLICE"),
            (HIP_INVALID_LINE, RULE_ABORT_RANGE),
            (HIP_FPRINTF_LINE, RULE_ABORT_RANGE),
            (HIP_ABORT_LINE, RULE_ABORT_RANGE),
            (HIP_RETURN_LINE, RULE_PASS),
        ]:
            self.assertIn(anchor, body, f"{rule} VIOLATED: 助手切片须逐字含 {anchor!r}")
        order = [body.index(a) for a in (
            HIP_RAW_LINE, HIP_UNSET_LINE, HIP_STRTOL_LINE, HIP_INVALID_LINE,
            HIP_FPRINTF_LINE, HIP_ABORT_LINE, HIP_RETURN_LINE)]
        self.assertEqual(order, sorted(order),
                         "R_HACHIMIN_SLICE VIOLATED: 助手关键行顺序须固定")
        # fail-closed 基线写死：助手内 abort 恰 1、fprintf 恰 1（具名拒绝计数）。
        self.assertEqual(body.count("std::abort()"), 1,
                         "R_HACHIMIN_ABORT_RANGE: 助手内 abort 基线须为 1")
        self.assertEqual(body.count("std::fprintf"), 1,
                         "R_HACHIMIN_ABORT_RANGE: 助手内 fprintf 基线须为 1")
        self.assertIn("char* end = nullptr;", body)
        self.assertNotIn("atoi", body)
        # 调用行下界/上界字面写死（拒收界基线，非钳制）。
        self.assertIn('parse_int_env("HERD_HACHI_MIN_KEYS", cfg.min_seal_keys, 128, 1 << 24)',
                      self.hip,
                      "R_HACHIMIN_ABORT_RANGE: 调用行 [128, 1<<24] 界须逐字在场")

    def test_r3_consumer_gate(self) -> None:
        self.assertEqual(self.seams.count(SEAMS_CFG_SELECT_LINE), 1,
                         "R_HACHIMIN_CONSUMER: cfg 选取行须逐字恰 1 处")
        self.assertEqual(self.seams.count(SEAMS_GATE_LINE), 1,
                         "R_HACHIMIN_CONSUMER: min_seal_keys 门控比较行须逐字恰 1 处")
        sel_pos = self.seams.find(SEAMS_CFG_SELECT_LINE)
        gate_pos = self.seams.find(SEAMS_GATE_LINE)
        self.assertLess(sel_pos, gate_pos,
                        "R_HACHIMIN_CONSUMER: cfg 选取须在门控行之前")
        self.assertLess(self.s_start, gate_pos,
                        "R_HACHIMIN_CONSUMER: q4_hachi_cfg 定义须在门控行之前")
        # 门控比较式原文锁定：first < cfg.min_seal_keys -> unsupported。
        self.assertEqual(self.seams_lines[_line_of(self.seams, gate_pos) - 1].strip(),
                         SEAMS_GATE_LINE)
        self.assertEqual(self.seams_lines[_line_of(self.seams, sel_pos) - 1].strip(),
                         SEAMS_CFG_SELECT_LINE)


class TestHachiminCompiledSemantics(unittest.TestCase):
    """R4-R5：编译真解析体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        cls.hip = _read(HIP_SRC)
        cls.hdr = _read(HDR_SRC)
        cls.parts = _extract_parts(cls.seams, cls.hip, cls.hdr)

    def test_r4_semantic_table(self) -> None:
        got = _evaluate(self.parts)
        for cid, val, _q4, kind, expected, rule in SEMANTIC_TABLE:
            with self.subTest(case=cid):
                self.assertTrue(
                    _outcome_matches(got[cid], kind, expected, val),
                    f"{rule} VIOLATED case={cid} value={val!r}: "
                    f"expected kind={kind} value={expected!r}, got {got[cid]!r}",
                )

    def test_r5_mutants_killed(self) -> None:
        expected_by_case = {
            cid: (kind, exp, val) for cid, val, _q, kind, exp, _r in SEMANTIC_TABLE
        }
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}

        def mutations(parts: dict) -> dict[str, dict]:
            def clone(**kw) -> dict:
                out = dict(parts)
                out.update(kw)
                return out
            return {
                # M1 翻转头缺省：512 -> 1（q4on_unset 由 512 变 1，判红）。
                "M1_flip_hdr_default_1": clone(
                    hdr_line="int min_seal_keys = 1;"),
                # M2 翻转 Q4 覆盖：16384 -> 1024（q4off_unset 由 16384 变 1024）。
                "M2_flip_q4_override_1024": clone(
                    override_line=SEAMS_OVERRIDE_LINE.replace("16384", "1024", 1)),
                # M3 改下界：128 -> 256（q4off_128 由直通变 abort，判红）。
                "M3_lower_bound_256": clone(
                    call_line=HIP_CALL_LINE.replace("128, 1 << 24", "256, 1 << 24", 1)),
                # M4 改上界：1<<24 -> 1<<25（q4off_over_max 由 abort 变直通 16777217）。
                "M4_upper_bound_1p25": clone(
                    call_line=HIP_CALL_LINE.replace("1 << 24", "1 << 25", 1)),
                # M5 删尾随校验：512abc 由 abort 变直通 512（判红）。
                "M5_drop_tail_check": clone(
                    helper=parts["helper"].replace(r"*end != '\0' || ", "", 1)),
                # M6 删范围校验：0 由 abort 变直通 0（判红）。
                "M6_drop_range_check": clone(
                    helper=parts["helper"].replace(" || v < min_val || v > max_val", "", 1)),
            }

        for mid, mutated_parts in mutations(self.parts).items():
            with self.subTest(mutant=mid):
                for key in self.parts:
                    if key in mutated_parts and mutated_parts[key] != self.parts[key]:
                        break
                else:
                    self.fail(f"{mid}: 变异体为空转（副本未改变）")
                # 变异限解析切片：seams/hip 兄弟 env 名不得被误杀混入副本。
                joined = "".join(mutated_parts.values())
                self.assertNotIn("HERD_BFLA_MIN_KEYS", joined)
                got = _evaluate(mutated_parts)
                distinguish = case_by_id[mid]
                kind, exp, val = expected_by_case[distinguish]
                self.assertFalse(
                    _outcome_matches(got[distinguish], kind, exp, val),
                    f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} "
                    f"未在区分用例 {distinguish} 判红（got={got[distinguish]!r}）",
                )

    def test_r5_strip_parse_point_red(self) -> None:
        # 剥离负例 1：删 seams 覆盖行后提取器判红（非空转）。
        stripped_seams = self.seams.replace(SEAMS_OVERRIDE_LINE + "\n", "", 1)
        self.assertNotIn(SEAMS_OVERRIDE_LINE, stripped_seams)
        self.assertEqual(self.seams.count(SEAMS_OVERRIDE_LINE), 1,
                         "剥离前覆盖行基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_parts(stripped_seams, self.hip, self.hdr)
        # 剥离负例 2：删 hip 数值调用行后提取器判红（非空转）。
        stripped_hip = self.hip.replace(HIP_CALL_LINE + "\n", "", 1)
        self.assertNotIn(HIP_CALL_LINE, stripped_hip)
        self.assertEqual(self.hip.count(HIP_CALL_LINE), 1,
                         "剥离前调用行基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_parts(self.seams, stripped_hip, self.hdr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
