#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同：BFLA 数值族 env_int 解析语义（只锁当前形态，不主张改）。

分工（先说清互不重叠）：
  - 只锁当前数值解析语义及其非法处理、计数基线；不验真机吞吐/质量，
    不主张收紧界、翻缺省或统一形态。当前锁定语义、变更路径：
    先改本表与真机 A/B，再改解析体。
  - HERD_BFLA 总开关（存在性：unset/""/"0"/"off"/"none" -> disabled；
    "1"/"on" -> enabled；其余 -> bad_env abort，:523-:527）与
    HERD_BFLA_RATIO 浮点解析（:528-:533）只作相邻基线计数锚，不在本表
    展开数值语义（浮点族归另一域），除却非法尾随拒绝形式共用 bad_env
    （:35-:38）一节。
  - 既有 qa-bfla-zero-ballot-contract 锁的是 ballot 清零形态（select_rows
    前缀紧缩重写），与本数值解析语义无关，不混计、不复用其 PASS。
  - 既有提及盘点（精确名检索，turboquant-kv/tests + grouped-moe/tests）：
    cuda/qwen4_state_test.py:46-47,139-140、cuda_model_paths.py:268-269、
    grouped-moe/tests/cross_model_matrix_test.py:560,681,727,838,1128 仅以
    合法值 "256"/"0"/"1" 作行为矩阵入参（setenv 后跑模型），不锁 unset/
    空/负数/越界/尾随解析语义；musa_wave_x43_hachi_default_test.py:405 与
    musa_wave_x43_hachi_min_keys_default_test.py:507 仅 assertNotIn
    HERD_BFLA_MIN_KEYS（防 Hachi 解析误吞 BFLA 数值语义一条）；x43_herd_
    detail_default_test.py:13 仅 docstring-mention。本域三件套（缺省断言+
    合法分支语义表+翻转缺省变异体）在两目录均未发现齐全锁。

现场锚（以 grep 逐字复核为准，开工 md5 见本文件交付报告）：
  - 解析体唯一在 features/turboquant-kv/src/bfla_prefill.hip（并发 dev
    本轮在该文件只改 select_rows ballot 区（git diff 362-392 区段），
    env_int/bad_env/parse_config_from_env 切片零 diff；bfla_prefill.cu
    仅一行 #include，bfla_ink.cu 零 HERD_BFLA/env_int，故照建并注明）。
    包装器（:39-:47，逐字）：
        int env_int(const char* name, int current, int min_value) {
            const char* s = std::getenv(name);
            if (!s || !*s) return current;
            errno = 0;
            char* end = nullptr;
            long value = std::strtol(s, &end, 10);
            if (errno || end == s || *end || value < min_value || value > std::numeric_limits<int>::max()) bad_env(name);
            return static_cast<int>(value);
        }
    拒绝体（:35-:38，逐字）：
        [[noreturn]] void bad_env(const char* name) {
            std::fprintf(stderr, "BFLA: invalid %s\\n", name);
            std::abort();
        }
    判定形态为当前锁定语义：
      - unset / "" -> current（头文件缺省，见下）；strtol 跳前导空白，
        故 " 512" 合法直通、" -5" 数值 -5 < min -> abort（由 " 512"
        用例区分证明空白被接受）；非数字/尾随字符/下界下/超 int 上界/
        strtol 溢出置 errno -> bad_env 具名 fprintf 后 abort；无回落、
        无 clamp、合法值原样返回。
  - 四站点（:534-:537，逐字，缺省源为 include/bfla_prefill.hpp:50-:53）：
        c.min_keys = env_int("HERD_BFLA_MIN_KEYS", c.min_keys, 256);       # current=kMinKeys=2048
        c.sink_blocks = env_int("HERD_BFLA_SINK", c.sink_blocks, 0);        # current=4
        c.recent_blocks = env_int("HERD_BFLA_RECENT", c.recent_blocks, 0);  # current=8
        c.protected_tail = env_int("HERD_BFLA_TAIL", c.protected_tail, 0);  # current=128
    即四形态不一致：仅 MIN_KEYS 有非零下界 256 且缺省 2048；其余三者
    下界 0（负数 abort、0 合法直通）。逐站点语义表独立，不冒充全量共形。
  - 消费点（只锁原文锚与一句话路径，不验执行；全文件动态定位）：
    sparse_tile(:495)：anchor < min_keys -> 拒 tile（:499）；
    budget=max(min_keys, min(kMaxKeys, ceil(ratio*anchor)))（:501-:502）；
    tile.sink=min(sink_blocks, blocks)（:503）；
    tile.recent=max(sink, prefix-recent_blocks)（:504）。
    plan_prefill_rows_f32(:675)：q_anchor_pos < min_keys -> false（:686）；
    prompt_end-q_chunk_end < protected_tail -> false（:687）。
    plan_prefill_group(:725)：prompt_end-end < protected_tail -> false
    （:731）；min ceil-blocks 参与 adaptive 下界（:743）。
    valid_config(:48-:51)：四字段各 >=0 一票否决（编程式绕过 env 时的
    程序防线，与 env_int 下界独立，本域只锁原文锚）。
    精确基线（限 bfla_prefill.hip）：std::getenv( 全文 3 处（HERD_BFLA /
    HERD_BFLA_RATIO / env_int 内 name）；env_int( 5 处（定义 1 + 调用 4）；
    bad_env( 4 处（定义行计数排除后调用 3：HERD_BFLA/HERD_BFLA_RATIO/
    env_int 尾随）；四带引号全名各恰 1 处；std::abort() 恰 1、
    std::fprintf 恰 1（均在 bad_env 切片）。

有序需求（CCT 保持先后；Algorithm G 轴 = env 形态 × 站点四档
{MIN_KEYS(min=256,缺省2048) / 其余三(min=0)}，废除「统一缺省」别名后
在交点逐格实测）：
  R1 唯一解析体与计数基线（四全名/getenv/env_int/bad_env/abort/fprintf）。
  R2 逐字形态：bad_env 三行 + env_int 七行 + 四调用行 + 四缺省行须逐字
     在场且顺序固定；切片内 abort/fprintf/bad_env 调用基线写死。
  R3 消费点门控：sparse_tile 四锚 + 两 plan 函数 protected_tail/min_keys
     锚 + valid_config 四锚各恰 1 处（只读锚，不声称全仓唯一消费）。
  R4 编译语义表：截取真 bad_env + 真 env_int + 真四调用行（载体 = 真
     四缺省行）以 CCT 子进程逐项实测；每 env 一套表；abort 断言
     SIGABRT + 具名 stderr "BFLA: invalid <NAME>"。
  R5 变异体（内存副本、限包装器/站点切片，至少 3 个须判红）：
     M1 翻转 MIN_KEYS 缺省 2048->1、M2 MIN_KEYS 下界 256->1024、
     M3 SINK 下界 0->1、M4 删尾随校验（*end）、M5 删下界校验、
     M6 strtol base 10->0（"010" 区分：基线 10、变异 8）；另含剥离
     负例：删任一调用行后提取器判红非空转，逐个断言期望规则 ID。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_bfla_env_int_default_test.py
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
HIP_SRC = ROOT / "features/turboquant-kv/src/bfla_prefill.hip"
CU_SRC = ROOT / "features/turboquant-kv/src/bfla_prefill.cu"
INK_SRC = ROOT / "features/turboquant-kv/src/bfla_ink.cu"
HDR_SRC = ROOT / "features/turboquant-kv/include/bfla_prefill.hpp"

# ---- 逐字锚（开工 grep 复核，不得臆造） --------------------------------
BAD_ENV_ANCHOR = "[[noreturn]] void bad_env(const char* name) {"
BAD_ENV_FMT_LINE = r'std::fprintf(stderr, "BFLA: invalid %s\n", name);'
BAD_ENV_ABORT_LINE = "std::abort();"

ENV_INT_ANCHOR = "int env_int(const char* name, int current, int min_value) {"
ENV_S_LINE = "const char* s = std::getenv(name);"
ENV_UNSET_LINE = "if (!s || !*s) return current;"
ENV_ERRNO_LINE = "errno = 0;"
ENV_END_LINE = "char* end = nullptr;"
ENV_STRTOL_LINE = "long value = std::strtol(s, &end, 10);"
ENV_INVALID_LINE = (
    "if (errno || end == s || *end || value < min_value || "
    "value > std::numeric_limits<int>::max()) bad_env(name);"
)
ENV_RETURN_LINE = "return static_cast<int>(value);"

SITES = [
    ("min_keys", "HERD_BFLA_MIN_KEYS", 256, "int min_keys = kMinKeys;",
     'c.min_keys = env_int("HERD_BFLA_MIN_KEYS", c.min_keys, 256);'),
    ("sink_blocks", "HERD_BFLA_SINK", 0, "int sink_blocks = 4;",
     'c.sink_blocks = env_int("HERD_BFLA_SINK", c.sink_blocks, 0);'),
    ("recent_blocks", "HERD_BFLA_RECENT", 0, "int recent_blocks = 8;",
     'c.recent_blocks = env_int("HERD_BFLA_RECENT", c.recent_blocks, 0);'),
    ("protected_tail", "HERD_BFLA_TAIL", 0, "int protected_tail = 128;",
     'c.protected_tail = env_int("HERD_BFLA_TAIL", c.protected_tail, 0);'),
]
KMINS_LINE = "constexpr int kMinKeys = 2048;"

R_DEFAULT = "R_BFLAENV_DEFAULT_CURRENT"
R_PASS = "R_BFLAENV_PASS_THROUGH"
R_ABORT_TAIL = "R_BFLAENV_ABORT_TAIL_OR_NODATA"
R_ABORT_RANGE = "R_BFLAENV_ABORT_RANGE"

# R4 语义表：(字段, env 名, 用例 ID, env 值[None=unset], 期望kind, 期望值, 规则 ID)
# 仅 MIN_KEYS 下界 256、缺省 2048；其余三缺省 4/8/128、下界 0。
# "010" 锁定十进制基线（10）以区分 M6 基数变异（八进制 8）；
# "999999"/"2147483647" 锁 int 上界内直通；"2147483648"/超长溢出 -> abort。
SEMANTIC_TABLE = []
for field, env, mn, _hdr, _call in SITES:
    dflt = {"min_keys": 2048, "sink_blocks": 4, "recent_blocks": 8,
            "protected_tail": 128}[field]
    rows = [
        ("unset", None, "value", dflt, R_DEFAULT),
        ("empty", "", "value", dflt, R_DEFAULT),
        ("zero", "0", "abort" if mn else "value", None if mn else 0,
         R_ABORT_RANGE if mn else R_PASS),
        ("one", "1", "abort" if mn else "value", None if mn else 1,
         R_ABORT_RANGE if mn else R_PASS),
        ("neg5", "-5", "abort", None, R_ABORT_RANGE),
        ("010", "010", "abort" if mn else "value", None if mn else 10,
         R_ABORT_RANGE if mn else R_PASS),
    ]
    if field == "min_keys":
        rows += [
            ("255", "255", "abort", None, R_ABORT_RANGE),
            ("256", "256", "value", 256, R_PASS),
            ("2048", "2048", "value", 2048, R_PASS),
        ]
    else:
        rows += [("512", "512", "value", 512, R_PASS)]
    rows += [
        ("big999999", "999999", "value", 999999, R_PASS),
        ("intmax", "2147483647", "value", 2147483647, R_PASS),
        ("over_intmax", "2147483648", "abort", None, R_ABORT_RANGE),
        ("overflow", "999999999999999999999999", "abort", None, R_ABORT_RANGE),
        ("12abc", "12abc", "abort", None, R_ABORT_TAIL),
        ("abc", "abc", "abort", None, R_ABORT_TAIL),
        ("space512", " 512", "value", 512, R_PASS),
        ("space_neg5", " -5", "abort", None, R_ABORT_RANGE),
    ]
    for suffix, val, kind, exp, rule in rows:
        SEMANTIC_TABLE.append((field, env, f"{field}_{suffix}", val, kind, exp, rule))

# R5 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于内存副本切片。
MUTANTS = [
    ("M1_flip_minkeys_default_1", R_DEFAULT, "min_keys_unset"),
    ("M2_minkeys_bound_1024", R_ABORT_RANGE, "min_keys_256"),
    ("M3_sink_bound_1", R_ABORT_RANGE, "sink_blocks_zero"),
    ("M4_drop_tail_check", R_ABORT_TAIL, "sink_blocks_12abc"),
    ("M5_drop_lower_bound_check", R_ABORT_RANGE, "sink_blocks_neg5"),
    ("M6_strtol_base0", R_PASS, "sink_blocks_010"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _brace_end(src: str, start: int) -> int:
    """花括号平衡求块尾（start 为块起始下标，其后首个 '{' 起算）。"""
    brace = src.find("{", start)
    if brace < 0:
        raise AssertionError("BFLAENV SLICE UNTERMINATED: no body brace")
    # 跳过字符串/字符字面与行注释中的花括号（env_int/bad_env 切片内含
    # "BFLA: invalid %s\n" 字符串与单引号字符比较），避免误计深度。
    i = brace
    depth = 0
    while i < len(src):
        ch = src[i]
        if ch == '"':
            i += 1
            while i < len(src) and src[i] != '"':
                if src[i] == "\\":
                    i += 1
                i += 1
            i += 1
            continue
        if ch == "'":
            i += 1
            while i < len(src) and src[i] != "'":
                if src[i] == "\\":
                    i += 1
                i += 1
            i += 1
            continue
        if ch == "/" and i + 1 < len(src) and src[i + 1] == "/":
            nl = src.find("\n", i)
            i = len(src) if nl < 0 else nl
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise AssertionError("BFLAENV SLICE UNTERMINATED: unbalanced braces")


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
    raise AssertionError("BFLAENV HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _extract_parts(hip_src: str, hdr_src: str) -> dict:
    """从真 .hip/.hpp 抽取被测零件（内存副本，后续可变异）。"""
    _bs, _be, bad_env = _extract_slice(hip_src, BAD_ENV_ANCHOR, "R_BFLAENV_SLICE")
    _es, _ee, env_int = _extract_slice(hip_src, ENV_INT_ANCHOR, "R_BFLAENV_SLICE")
    calls = {}
    hdrs = {}
    for field, env, mn, hdr_line, call_line in SITES:
        if call_line not in hip_src:
            raise AssertionError(
                f"R_BFLAENV_SLICE VIOLATED: 调用行缺失 {call_line!r}"
            )
        if hdr_line == "int min_keys = kMinKeys;" and KMINS_LINE not in hdr_src:
            raise AssertionError("R_BFLAENV_SLICE VIOLATED: kMinKeys=2048 行缺失")
        if hdr_src.count(hdr_line) != 1:
            raise AssertionError(
                f"R_BFLAENV_SLICE VIOLATED: 头缺省行须恰 1 处 {hdr_line!r}"
            )
        calls[field] = call_line
        hdrs[field] = hdr_line
    return {"bad_env": bad_env, "env_int": env_int, "calls": calls, "hdrs": hdrs}


def _build(parts: dict) -> pathlib.Path:
    """真 bad_env + 真 env_int + 真四调用行（载体四真缺省）拼最小 harness。"""
    global _tmpdir_obj
    hdr_vals = {
        "min_keys": "2048",
        "sink_blocks": parts["hdrs"]["sink_blocks"].split("=")[1].strip().rstrip(";"),
        "recent_blocks": parts["hdrs"]["recent_blocks"].split("=")[1].strip().rstrip(";"),
        "protected_tail": parts["hdrs"]["protected_tail"].split("=")[1].strip().rstrip(";"),
    }
    # min_keys 头行本身是 kMinKeys 别名；载体值取 parts 中已校验的 2048
    # （变异 M1 经 hdrs 改写后在 _build 入口同步取数，保持单源）。
    if parts["hdrs"]["min_keys"] == "int min_keys = 1;":
        hdr_vals["min_keys"] = "1"
    call_block = "\n    ".join(parts["calls"][f] for f, *_ in SITES)
    body = (
        "#include <cerrno>\n#include <cstdio>\n#include <cstdlib>\n#include <limits>\n\n"
        + parts["bad_env"] + "\n\n"
        + parts["env_int"] + "\n\n"
        + "struct HarnessCfg { int min_keys; int sink_blocks; int recent_blocks;"
        + " int protected_tail; };\n"
        + "static HarnessCfg resolve_bfla_ints() {\n"
        + "    HarnessCfg c{"
        + hdr_vals["min_keys"] + ", " + hdr_vals["sink_blocks"] + ", "
        + hdr_vals["recent_blocks"] + ", " + hdr_vals["protected_tail"] + "};\n"
        + "    " + call_block + "\n"
        + "    return c;\n}\n"
        + "int main() {\n"
        + "    const char* f = std::getenv(\"HARNESS_FIELD\");\n"
        + "    HarnessCfg c = resolve_bfla_ints();\n"
        + "    int v = 0;\n"
        + "    if (f && f[0] == 'm') v = c.min_keys;\n"
        + "    else if (f && f[0] == 's') v = c.sink_blocks;\n"
        + "    else if (f && f[0] == 'r') v = c.recent_blocks;\n"
        + "    else v = c.protected_tail;\n"
        + "    std::printf(\"%d\\n\", v);\n"
        + "    return 0;\n}\n"
    )
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="bflaenv_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(body, encoding="utf-8")
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"BFLAENV HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, field: str, env: str, value: str | None) -> tuple:
    """合法 -> ("value", n)；非法 -> ("abort", stderr)（只认 SIGABRT）。"""
    run_env = dict(os.environ)
    for _f, e, _m, _h, _c in SITES:
        run_env.pop(e, None)
    run_env.pop("HARNESS_FIELD", None)
    if value is not None:
        run_env[env] = value
    run_env["HARNESS_FIELD"] = field
    proc = subprocess.run([str(exe)], env=run_env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        try:
            return ("value", int(proc.stdout.strip()))
        except ValueError as exc:
            raise AssertionError(
                f"BFLAENV HARNESS BAD OUTPUT field={field} value={value!r}: {proc.stdout!r}"
            ) from exc
    if proc.returncode == -signal.SIGABRT:
        return ("abort", proc.stderr)
    raise AssertionError(
        f"BFLAENV UNEXPECTED EXIT (field={field}, value={value!r}): "
        f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
    )


def _evaluate(parts: dict, case_ids: list[str] | None = None) -> dict:
    exe = _build(parts)
    out = {}
    for field, env, cid, val, _k, _e, _r in SEMANTIC_TABLE:
        if case_ids is not None and cid not in case_ids:
            continue
        out[cid] = _run_case(exe, field, env, val)
    return out


def _outcome_matches(got: tuple, kind: str, expected, env: str, value) -> bool:
    if kind == "value":
        return got == ("value", expected)
    # abort：须有 SIGABRT 且 stderr 具名 "BFLA: invalid <ENV_NAME>"。
    if got[0] != "abort":
        return False
    return f"BFLA: invalid {env}" in got[1]


class TestBflaEnvAnchors(unittest.TestCase):
    """R1-R3：唯一解析体、逐字形态、计数基线、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = _read(HIP_SRC)
        cls.cu = _read(CU_SRC)
        cls.ink = _read(INK_SRC)
        cls.hdr = _read(HDR_SRC)
        cls.b_start, cls.b_end, cls.b_slice = _extract_slice(
            cls.hip, BAD_ENV_ANCHOR, "R_BFLAENV_SLICE")
        cls.e_start, cls.e_end, cls.e_slice = _extract_slice(
            cls.hip, ENV_INT_ANCHOR, "R_BFLAENV_SLICE")
        cls.lines = cls.hip.splitlines()

    def test_r1_unique_parse_body_and_counts(self) -> None:
        # 唯一解析体只在 bfla_prefill.hip；.cu 仅一行 include 转发、ink 零命中。
        self.assertEqual(self.cu.count("HERD_BFLA"), 0,
                         "R_BFLAENV_COUNT: bfla_prefill.cu 不得含 HERD_BFLA 字面")
        self.assertEqual(self.cu.count("env_int("), 0,
                         "R_BFLAENV_COUNT: bfla_prefill.cu 不得含 env_int 调用")
        self.assertEqual(self.ink.count("HERD_BFLA"), 0,
                         "R_BFLAENV_COUNT: bfla_ink.cu 不得含 HERD_BFLA 字面")
        self.assertEqual(self.ink.count("env_int("), 0,
                         "R_BFLAENV_COUNT: bfla_ink.cu 不得含 env_int 调用")
        self.assertEqual(self.hip.count(BAD_ENV_ANCHOR), 1,
                         "R_BFLAENV_COUNT: bad_env 定义锚须恰 1 处")
        self.assertEqual(self.hip.count(ENV_INT_ANCHOR), 1,
                         "R_BFLAENV_COUNT: env_int 定义锚须恰 1 处")
        for field, env, mn, hdr_line, call_line in SITES:
            with self.subTest(site=env):
                self.assertEqual(self.hip.count(call_line), 1,
                                 f"R_BFLAENV_SITES: {env} 调用行须恰 1 处")
                self.assertEqual(self.hip.count(f'"{env}"'), 1,
                                 f"R_BFLAENV_SITES: 带引号全名 {env} 须恰 1 处")
                self.assertEqual(self.hdr.count(hdr_line), 1,
                                 f"R_BFLAENV_SITES: 头缺省行须恰 1 处 {hdr_line!r}")
        self.assertEqual(self.hdr.count(KMINS_LINE), 1,
                         "R_BFLAENV_SITES: kMinKeys=2048 行须恰 1 处")
        # 精确计数基线（限 bfla_prefill.hip）：getenv 3 / env_int( 6 / bad_env( 5。
        self.assertEqual(self.hip.count("std::getenv("), 3,
                         "R_BFLAENV_COUNT: std::getenv( 全文基线须为 3")
        self.assertEqual(self.hip.count("env_int("), 6,
                         "R_BFLAENV_COUNT: env_int( 全文基线须为 6（定义 1 + 调用 5）")
        self.assertEqual(self.hip.count("bad_env("), 5,
                         "R_BFLAENV_COUNT: bad_env( 全文基线须为 5（定义行 1 + 调用 4）")
        self.assertEqual(self.hip.count('std::getenv("HERD_BFLA")'), 1,
                         "R_BFLAENV_COUNT: 总开关 getenv 基线须为 1")
        self.assertEqual(self.hip.count('std::getenv("HERD_BFLA_RATIO")'), 1,
                         "R_BFLAENV_COUNT: RATIO getenv 基线须为 1")

    def test_r2_verbatim_wrapper_failclosed(self) -> None:
        body = self.b_slice
        for anchor in (BAD_ENV_ANCHOR, BAD_ENV_FMT_LINE, BAD_ENV_ABORT_LINE):
            self.assertIn(anchor, body, f"R_BFLAENV_SLICE VIOLATED: bad_env 切片须含 {anchor!r}")
        order = [body.index(a) for a in (BAD_ENV_ANCHOR, BAD_ENV_FMT_LINE, BAD_ENV_ABORT_LINE)]
        self.assertEqual(order, sorted(order),
                         "R_BFLAENV_SLICE VIOLATED: bad_env 关键行顺序须固定")
        self.assertEqual(body.count("std::abort()"), 1,
                         "R_BFLAENV_ABORT: bad_env 切片内 abort 基线须为 1")
        self.assertEqual(body.count("std::fprintf"), 1,
                         "R_BFLAENV_ABORT: bad_env 切片内 fprintf 基线须为 1")
        # 顺序铁律：fprintf 具名拒绝在 abort 之前（顺序即语义）。
        self.assertLess(body.index("std::fprintf"), body.index("std::abort()"),
                        "R_BFLAENV_ABORT: 具名 fprintf 须在 abort 之前")

    def test_r2_verbatim_env_int_wrapper(self) -> None:
        body = self.e_slice
        anchors = [ENV_INT_ANCHOR, ENV_S_LINE, ENV_UNSET_LINE, ENV_ERRNO_LINE,
                   ENV_END_LINE, ENV_STRTOL_LINE, ENV_INVALID_LINE, ENV_RETURN_LINE]
        for anchor in anchors:
            self.assertIn(anchor, body, f"R_BFLAENV_SLICE VIOLATED: env_int 切片须含 {anchor!r}")
        order = [body.index(a) for a in anchors]
        self.assertEqual(order, sorted(order),
                         "R_BFLAENV_SLICE VIOLATED: env_int 关键行顺序须固定")
        self.assertEqual(body.count("bad_env(name)"), 1,
                         "R_BFLAENV_ABORT: env_int 切片内 bad_env(name) 基线须为 1")
        self.assertEqual(body.count("std::abort()"), 0,
                         "R_BFLAENV_SLICE: env_int 切片内不得直接 abort（经 bad_env）")
        self.assertEqual(body.count("std::fprintf"), 0,
                         "R_BFLAENV_SLICE: env_int 切片内不得直接 fprintf（经 bad_env）")
        # 下界/上界字面写死：拒收界基线，非钳制（无 std::min/max 截断）。
        self.assertIn("value < min_value", body)
        self.assertIn("value > std::numeric_limits<int>::max()", body)
        self.assertNotIn("std::min", body)
        self.assertNotIn("std::max", body)
        self.assertIn(KMINS_LINE, self.hdr,
                      "R_BFLAENV_DEFAULT_CURRENT: 头文件 kMinKeys=2048 行须逐字在场")

    def test_r3_consumer_gates(self) -> None:
        # sparse_tile 四锚：min_keys 门/budget 下限/sink min/recent 减法。
        gate_anchors = [
            ("anchor < cfg.min_keys", "R_BFLAENV_CONSUMER"),
            ("std::max(cfg.min_keys,", "R_BFLAENV_CONSUMER"),
            ("std::min(kMaxKeys,", "R_BFLAENV_CONSUMER"),
            ("std::min(cfg.sink_blocks, blocks)", "R_BFLAENV_CONSUMER"),
            ("prefix - cfg.recent_blocks", "R_BFLAENV_CONSUMER"),
            ("q_anchor_pos < cfg.min_keys) return false;", "R_BFLAENV_CONSUMER"),
            ("prompt_end - q_chunk_end < cfg.protected_tail", "R_BFLAENV_CONSUMER"),
            ("prompt_end - end < cfg.protected_tail ||", "R_BFLAENV_CONSUMER"),
            ("(cfg.min_keys + int64_t(kBlockSize) - 1) / kBlockSize", "R_BFLAENV_CONSUMER"),
            ("c.min_keys >= 0", "R_BFLAENV_VALID"),
            ("c.sink_blocks >= 0", "R_BFLAENV_VALID"),
            ("c.recent_blocks >= 0", "R_BFLAENV_VALID"),
            ("c.protected_tail >= 0", "R_BFLAENV_VALID"),
        ]
        for anchor, rule in gate_anchors:
            with self.subTest(anchor=anchor[:40]):
                self.assertEqual(self.hip.count(anchor), 1,
                                 f"{rule} VIOLATED: 消费锚须恰 1 处 {anchor!r}")
        sparse_pos = self.hip.find("anchor < cfg.min_keys")
        sink_pos = self.hip.find("std::min(cfg.sink_blocks, blocks)")
        recent_pos = self.hip.find("prefix - cfg.recent_blocks")
        self.assertLess(sparse_pos, sink_pos,
                        "R_BFLAENV_CONSUMER VIOLATED: min_keys 门须在 sink 计算之前")
        self.assertLess(sink_pos, recent_pos,
                        "R_BFLAENV_CONSUMER VIOLATED: sink 须在 recent 计算之前")


class TestBflaEnvCompiledSemantics(unittest.TestCase):
    """R4-R5：编译真解析体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = _read(HIP_SRC)
        cls.hdr = _read(HDR_SRC)
        cls.parts = _extract_parts(cls.hip, cls.hdr)

    def test_r4_semantic_table(self) -> None:
        got = _evaluate(self.parts)
        for field, env, cid, val, kind, expected, rule in SEMANTIC_TABLE:
            with self.subTest(case=cid):
                self.assertTrue(
                    _outcome_matches(got[cid], kind, expected, env, val),
                    f"{rule} VIOLATED case={cid} value={val!r}: "
                    f"expected kind={kind} value={expected!r}, got {got[cid]!r}",
                )

    def test_r5_mutants_killed(self) -> None:
        expected_by_case = {
            cid: (kind, exp, env, val)
            for _f, env, cid, val, kind, exp, _r in SEMANTIC_TABLE
        }
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}

        def clone_parts() -> dict:
            return {
                "bad_env": self.parts["bad_env"],
                "env_int": self.parts["env_int"],
                "calls": dict(self.parts["calls"]),
                "hdrs": dict(self.parts["hdrs"]),
            }

        def mutations() -> dict[str, dict]:
            out = {}
            # M1 翻转 MIN_KEYS 缺省：kMinKeys 别名行 -> 字面 1（unset 变 1）。
            p = clone_parts()
            p["hdrs"]["min_keys"] = "int min_keys = 1;"
            out["M1_flip_minkeys_default_1"] = p
            # M2 改 MIN_KEYS 下界：256 -> 1024（256 由直通变 abort）。
            p = clone_parts()
            p["calls"]["min_keys"] = p["calls"]["min_keys"].replace(", 256);", ", 1024);", 1)
            out["M2_minkeys_bound_1024"] = p
            # M3 改 SINK 下界：0 -> 1（"0" 由直通 0 变 abort）。
            p = clone_parts()
            p["calls"]["sink_blocks"] = p["calls"]["sink_blocks"].replace(", 0);", ", 1);", 1)
            out["M3_sink_bound_1"] = p
            # M4 删尾随校验（*end）：12abc 由 abort 变直通 12。
            p = clone_parts()
            p["env_int"] = p["env_int"].replace(" || *end ||", " ||", 1)
            out["M4_drop_tail_check"] = p
            # M5 删下界校验（value < min_value）：-5 由 abort 变直通 -5。
            p = clone_parts()
            p["env_int"] = p["env_int"].replace("value < min_value || ", "", 1)
            out["M5_drop_lower_bound_check"] = p
            # M6 改 strtol 基数：10 -> 0（"010" 由十进制 10 变八进制 8）。
            p = clone_parts()
            p["env_int"] = p["env_int"].replace("std::strtol(s, &end, 10)", "std::strtol(s, &end, 0)", 1)
            out["M6_strtol_base0"] = p
            return out

        for mid, mutated in mutations().items():
            with self.subTest(mutant=mid):
                # 变异体空转双检：副本须真实改变，且提取切片须含差异。
                changed = any(mutated[k] != self.parts[k] for k in self.parts)
                self.assertTrue(changed, f"{mid}: 变异体为空转（副本未改变）")
                # 限切片隔离：兄弟站点 env 名不得被误混入变异副本载体外字段。
                # （调用行只允许含本站点 env 名；wrapper 切片只允许泛名 name。）
                joined_calls = " ".join(mutated["calls"].values())
                for _f, env, _m, _h, _c in SITES:
                    if env not in joined_calls:
                        self.fail(f"{mid}: 变异副本丢失站点 {env}（切片隔离失败）")
                distinguish = case_by_id[mid]
                kind, exp, env, val = expected_by_case[distinguish]
                got_one = _evaluate(mutated, case_ids=[distinguish])
                self.assertFalse(
                    _outcome_matches(got_one[distinguish], kind, exp, env, val),
                    f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} "
                    f"未在区分用例 {distinguish} 判红（got={got_one[distinguish]!r}）",
                )

    def test_r5_strip_parse_point_red(self) -> None:
        # 剥离负例 1：删 MIN_KEYS 调用行后提取器判红（非空转）。
        call = SITES[0][4]
        stripped = self.hip.replace(call + "\n", "", 1)
        self.assertNotIn(call, stripped)
        self.assertEqual(self.hip.count(call), 1,
                         "剥离前调用行基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_parts(stripped, self.hdr)
        # 剥离负例 2：删 env_int 定义锚后提取器判红（非空转）。
        stripped2 = self.hip.replace(ENV_INT_ANCHOR, "int env_int_gone(", 1)
        self.assertNotIn(ENV_INT_ANCHOR, stripped2)
        self.assertEqual(self.hip.count(ENV_INT_ANCHOR), 1,
                         "剥离前定义锚基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_parts(stripped2, self.hdr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
