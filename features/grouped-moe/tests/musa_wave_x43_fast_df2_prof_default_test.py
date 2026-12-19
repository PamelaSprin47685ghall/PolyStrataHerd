"""Wave X43 独立对抗性静态合同测试：HERD_MUSA_FAST_DF2_PROF 解析语义（锁定当前形态）。

被测源码（只读，禁止改）：
  features/grouped-moe/src/musa_fast_dflash2.hip / .hpp

现场锚（2026-12-17 grep 复核，带引号精确全名）：
  - 解析函数 musa_fast_df2_prof_enabled()：musa_fast_dflash2.hip:2100-2109（单站点）
  - std::getenv("HERD_MUSA_FAST_DF2_PROF")：musa_fast_dflash2.hip:2101；
    带引号精确全名全文计数基线 hip=1、hpp=0（FATAL 行 :2106 为无引号形态，不计入）
  - 判定形态（当前锁定语义，精确单字符 fail-closed，非存在性、非数值回落）：
        if (!v || v[0] == '\\0') return false;          // 缺省含空串 -> false
        if (v[0] == '1' && v[1] == '\\0') return true;   // 含末尾 \0 校验
        if (v[0] == '0' && v[1] == '\\0') return false;
        fprintf(stderr, "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_PROF='%s' (expected unset, 0, or 1)\\n", v);
        std::abort();
  - 消费点：musa_fast_dflash2.hip:3637
        profg.init(!im.async_enqueue_only && musa_fast_df2_prof_enabled());
    ON（且非 async_enqueue_only）-> ProfGuard 计时并在 finish() 打分段 stderr；
    OFF -> guard.on=false，mark/finish 为空操作，无事件、无打印。
    （本文件只锁门控锚点一行，不验真机执行。）

与既有覆盖分工（盘点来源：x19d/x39 已提及 PROF）：
  - musa_wave_x19d_fast_df2_u4_test.py R1 已在 U4×PROF 交叉矩阵覆盖
    unset/""/"0"/"1" 与非法子集 {"2","-1","true","01","1 ","abc"}，且有
    M03（删 PROF abort）变异；但其缺省翻转变异 M01 仅作用于 U4 函数，
    无 PROF 缺省翻转变异，亦无 "00"/"0x"/"10"/"1abc"/" 1" 形态，
    且未写死本文件要求的引号计数/逐字锚/消费行基线。故本文件补齐：
    12 形态全表 CCT + PROF 缺省翻转/尾校验删除变异 + 剥离负例 + 计数基线。
  - musa_wave_x39_fast_df2_fuse_shared_test.py 仅以 PROF 作隔离 env 名单
    与场景参数提及，未锁解析语义。
  - 主开关 HERD_MUSA_FAST_DF2（x15a）、TOPK_B16（x26b）、PART256 与 U4
    （另有 QA 域读同文件）各自独立，本文件带引号精确全名单独立行，
    变异严格限 musa_fast_df2_prof_enabled() 切片，禁止全文 replace 误伤兄弟开关。

只锁当前语义、非法处理与计数基线；不验真机、不主张收紧或翻默认。
纯 CPU：g++ -std=c++20 编译真提取解析体子进程 CCT；不连远端、不改源码。

Ordered requirements (N=5):
  R1_PROF_ANCHOR_AND_COUNT_BASELINE
  R2_PROF_CONSUMPTION_GATE_ANCHOR
  R3_PROF_SEMANTIC_TABLE_CCT
  R4_PROF_MUTANTS_KILLED
  R5_PROF_STRIP_NEGATIVE

Algorithm G 坐标轴：取值轴（unset/empty/0/1/尾随字符/前导空格/字母/多位数值）
× 处置轴（return false / return true / fprintf+abort），逐格实测。
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
DF2_HIP = ROOT / "features" / "grouped-moe" / "src" / "musa_fast_dflash2.hip"
DF2_HPP = ROOT / "features" / "grouped-moe" / "src" / "musa_fast_dflash2.hpp"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x43_prof_cache"

PROF_ENV = "HERD_MUSA_FAST_DF2_PROF"
PROF_FN = "musa_fast_df2_prof_enabled"
QUOTED_ENV = '"HERD_MUSA_FAST_DF2_PROF"'

# 当前锁定基线（现场 grep）：hip:2101 单站点；hpp 0 命中。
EXPECT_GETENV_LINES_HIP = [2101]
EXPECT_GETENV_LINES_HPP: List[int] = []
EXPECT_FN_CALL_LINES_HIP = [2100, 3637]  # 定义 + 唯一消费调用

# 语义表：(tag, env 值或 None=unset, 期望)；期望 True/False 为合法返回，
# "ABORT" 为具名 stderr + SIGABRT。判定形态为精确单字符（v[1]=='\0'）。
VALID_COORDS: List[Tuple[str, Optional[str], bool]] = [
    ("unset", None, False),
    ("empty", "", False),
    ("zero", "0", False),
    ("one", "1", True),
]
INVALID_COORDS: List[Tuple[str, str]] = [
    ("00", "00"),
    ("0X", "0x"),
    ("10", "10"),
    ("1ABC", "1abc"),
    ("ABC", "abc"),
    ("SPACE1", " 1"),
    ("TRUE", "true"),
    ("2", "2"),
]


# =============================================================================
# 源码解析辅助（与 x19d 同一既有约定：剥注释后按名提取函数体）
# =============================================================================


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    while i < len(src):
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def stmt_start_before(src: str, pos: int) -> int:
    i = pos
    while i > 0 and src[i - 1] not in ";{}":
        i -= 1
    while i < pos and src[i] in " \t\r\n":
        i += 1
    return i


def extract_plain_fn(clean: str, name: str) -> Optional[str]:
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean):
        paren = clean.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(clean, paren, "(", ")")
        if pclose < 0:
            continue
        rest = clean[pclose + 1:]
        mm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", rest)
        if not mm:
            continue
        brace = pclose + 1 + rest.find("{")
        bend = find_matching(clean, brace, "{", "}")
        if bend < 0:
            continue
        st = stmt_start_before(clean, m.start())
        return clean[st:bend + 1]
    return None


def compile_cpp(source: str, tag: str) -> Tuple[Optional[pathlib.Path], str]:
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    exe = _CACHE_DIR / f"{tag}_{key}"
    if exe.exists():
        return exe, ""
    src_file = _CACHE_DIR / f"{tag}_{key}.cpp"
    src_file.write_text(source)
    r = subprocess.run(
        ["g++", "-std=c++20", "-O2", str(src_file), "-o", str(exe)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        return None, r.stderr
    return exe, ""


def quoted_env_lines(text: str) -> List[int]:
    return [
        i + 1 for i, line in enumerate(text.splitlines()) if QUOTED_ENV in line
    ]


def fn_call_lines(clean: str) -> List[int]:
    lines: List[int] = []
    for i, line in enumerate(clean.splitlines()):
        if re.search(r"\b" + re.escape(PROF_FN) + r"\s*\(", line):
            lines.append(i + 1)
    return lines


# =============================================================================
# 审计：R1 锚/计数 + R2 消费门控 + R3 CCT 语义表（变异复用同一审计）
# =============================================================================

HARNESS_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

__PROF_FN__

int main() {
    const bool prof = musa_fast_df2_prof_enabled();
    std::printf("PROF=%d\n", prof ? 1 : 0);
    std::fflush(stdout);
    return 0;
}
"""

# 逐字锚（剥注释后函数切片内，顺序即现场顺序）
FN_ANCHORS: List[Tuple[str, str]] = [
    ("getenv", r'std::getenv\("HERD_MUSA_FAST_DF2_PROF"\)'),
    ("default_false", r"if\s*\(\s*!v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;"),
    ("one_true", r"if\s*\(\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;"),
    ("zero_false", r"if\s*\(\s*v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;"),
    ("fatal", r"\[herd-fast-df2\]\s+FATAL:\s+invalid\s+HERD_MUSA_FAST_DF2_PROF="),
    ("abort", r"std::abort\s*\(\s*\)\s*;"),
]


def _base_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop(PROF_ENV, None)
    return env


def audit_source(raw_hip: str, raw_hpp: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(raw_hip)

    # ---- R1: 解析点与引号计数基线（仅被测两文件） ----
    fn = extract_plain_fn(clean, PROF_FN)
    if fn is None:
        errs.append(("R_X43_PROF_ANCHOR_MISSING",
                     f"{PROF_FN}() not found in musa_fast_dflash2.hip"))
        return errs
    if quoted_env_lines(raw_hip) != EXPECT_GETENV_LINES_HIP:
        errs.append(("R_X43_PROF_GETENV_COUNT_MISMATCH",
                     f"hip quoted-env lines {quoted_env_lines(raw_hip)} != baseline {EXPECT_GETENV_LINES_HIP}"))
    if quoted_env_lines(raw_hpp) != EXPECT_GETENV_LINES_HPP:
        errs.append(("R_X43_PROF_GETENV_COUNT_MISMATCH",
                     f"hpp quoted-env lines {quoted_env_lines(raw_hpp)} != baseline {EXPECT_GETENV_LINES_HPP}"))
    pos = -1
    for name, pat in FN_ANCHORS:
        m = re.search(pat, fn)
        if not m:
            errs.append((f"R_X43_PROF_ANCHOR_{name.upper()}_MISSING",
                         f"anchor {name} missing in {PROF_FN}(): /{pat}/"))
            continue
        if m.start() <= pos:
            errs.append(("R_X43_PROF_ANCHOR_ORDER_BROKEN",
                         f"anchor {name} out of order in {PROF_FN}()"))
        pos = m.start()

    # ---- R2: 消费点门控锚（定义行 + 唯一调用行） ----
    if fn_call_lines(clean) != EXPECT_FN_CALL_LINES_HIP:
        errs.append(("R_X43_PROF_CALLSITE_MISMATCH",
                     f"{PROF_FN} lines {fn_call_lines(clean)} != baseline {EXPECT_FN_CALL_LINES_HIP}"))
    if "profg.init(!im.async_enqueue_only && musa_fast_df2_prof_enabled())" not in clean:
        errs.append(("R_X43_PROF_GATE_MISSING",
                     "consumption gate profg.init(!im.async_enqueue_only && "
                     "musa_fast_df2_prof_enabled()) missing in musa_fast_dflash2.hip"))

    # ---- R3: 编译截取真解析体 CCT 子进程语义表 ----
    cpp = HARNESS_TEMPLATE.replace("__PROF_FN__", fn)
    exe, cerr = compile_cpp(cpp, "x43_prof_cct")
    if exe is None:
        errs.append(("R_X43_PROF_CCT_COMPILE_FAILED", f"g++ failed: {cerr[:600]}"))
        return errs

    for tag, val, exp in VALID_COORDS:
        env = _base_env()
        if val is not None:
            env[PROF_ENV] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            errs.append(("R_X43_PROF_VALID_CRASH",
                         f"coord {tag}={val!r} rc={r.returncode} stderr={r.stderr[:200]!r}"))
            continue
        m = re.search(r"PROF=(\d+)", r.stdout)
        if not m:
            errs.append(("R_X43_PROF_CCT_BAD_OUTPUT", f"coord {tag} output {r.stdout[:200]!r}"))
            continue
        if (m.group(1) == "1") != exp:
            if tag in ("unset", "empty"):
                rid = "R_X43_PROF_DEFAULT_NOT_FALSE"
            elif tag == "zero":
                rid = "R_X43_PROF_ZERO_NOT_FALSE"
            else:
                rid = "R_X43_PROF_ONE_NOT_TRUE"
            errs.append((rid, f"coord {tag}={val!r}: got PROF={m.group(1)} expected={int(exp)}"))

    for tag, val in INVALID_COORDS:
        env = _base_env()
        env[PROF_ENV] = val
        rid = f"R_X43_PROF_INVALID_{tag}_NOT_FAILCLOSED"
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        if r.returncode != -signal.SIGABRT:
            errs.append((rid, f"{PROF_ENV}={val!r} expected SIGABRT ({-signal.SIGABRT}), got rc={r.returncode} stdout={r.stdout[:120]!r}"))
            continue
        if "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_PROF=" not in r.stderr \
                or f"='{val}'" not in r.stderr \
                or "(expected unset, 0, or 1)" not in r.stderr:
            errs.append((rid, f"{PROF_ENV}={val!r} aborted without named FATAL diagnostic: {r.stderr[:300]!r}"))
    return errs


# =============================================================================
# 变异体（内存副本，严格限 PROF 函数切片，防全文 replace 误伤兄弟开关）
# =============================================================================


def _mutate_fn_slice(raw_hip: str, old: str, new: str) -> Optional[str]:
    clean = strip_comments(raw_hip)
    fn = extract_plain_fn(clean, PROF_FN)
    if fn is None or old not in fn:
        return None
    mutated_fn = fn.replace(old, new, 1)
    if mutated_fn == fn:
        return None
    # 切片在原文中唯一（定义体逐字），仅替换该一处。
    if raw_hip.count(fn) != 1:
        return None
    return raw_hip.replace(fn, mutated_fn, 1)


def mut_prof_default_true(raw: str) -> Optional[str]:
    # M1 翻转缺省：unset/"" 分支 return false -> true。
    # 区分用例：unset_expect_false / empty_expect_false。
    return _mutate_fn_slice(
        raw, r"if (!v || v[0] == '\0') return false;",
        r"if (!v || v[0] == '\0') return true;")


def mut_prof_tail_guard_dropped(raw: str) -> Optional[str]:
    # M2 删末尾 \0 校验：'1' 分支只看首字符。
    # 区分用例："10"/"1abc" 应 abort，变异后误返 true。
    return _mutate_fn_slice(
        raw, r"v[0] == '1' && v[1] == '\0'", r"v[0] == '1'")


def mut_prof_abort_removed(raw: str) -> Optional[str]:
    # M3 删 abort 改回落 false：非法值仅打印后正常返回。
    # 区分用例：全部非法形态应 SIGABRT，变异后 rc=0。
    return _mutate_fn_slice(raw, "std::abort();", "return false;")


def mut_prof_fn_stripped(raw: str) -> Optional[str]:
    # M4 剥离负例：删整个解析函数，审计必须判红（防空转）。
    clean = strip_comments(raw)
    fn = extract_plain_fn(clean, PROF_FN)
    if fn is None or raw.count(fn) != 1:
        return None
    return raw.replace(fn, "/* x43 strip negative */", 1)


MUTANT_SPECS: List[Tuple[str, Callable[[str], Optional[str]], str]] = [
    ("M1_PROF_DEFAULT_FLIPPED_TRUE", mut_prof_default_true,
     "R_X43_PROF_DEFAULT_NOT_FALSE"),
    ("M2_PROF_TAIL_GUARD_DROPPED", mut_prof_tail_guard_dropped,
     "R_X43_PROF_INVALID_10_NOT_FAILCLOSED"),
    ("M3_PROF_ABORT_REMOVED", mut_prof_abort_removed,
     "R_X43_PROF_INVALID_ABC_NOT_FAILCLOSED"),
    ("M4_PROF_FN_STRIPPED", mut_prof_fn_stripped,
     "R_X43_PROF_ANCHOR_MISSING"),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


class TestX43FastDf2ProfDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_hip = DF2_HIP.read_text()
        cls.raw_hpp = DF2_HPP.read_text()

    def test_r1_r2_r3_static_anchors_and_semantic_table(self) -> None:
        """R1 锚/计数 + R2 消费门控 + R3 12 形态 CCT 全绿（锁当前语义）。"""
        errs = audit_source(self.raw_hip, self.raw_hpp)
        self.assertEqual([], errs, ";\n".join(f"{r}: {m}" for r, m in errs))

    def test_r4_mutants_killed_by_expected_rule(self) -> None:
        """R4 三个语义变异 + M2 尾校验，逐个按期望规则 ID 判红。"""
        for name, mut_fn, expected_rid in MUTANT_SPECS[:3]:
            with self.subTest(mutant=name):
                mutated = mut_fn(self.raw_hip)
                _require(mutated is not None and mutated != self.raw_hip,
                         f"{name}: slice mutation did not apply")
                errs = audit_source(mutated, self.raw_hpp)
                rids = {r for r, _ in errs}
                self.assertIn(expected_rid, rids,
                              f"{name}: expected {expected_rid}, got {sorted(rids)}")

    def test_r5_strip_negative_not_vacuous(self) -> None:
        """R5 剥离负例：删解析函数后审计必红 anchor-missing，非空转。"""
        mutated = mut_prof_fn_stripped(self.raw_hip)
        _require(mutated is not None and mutated != self.raw_hip,
                 "M4 strip mutation did not apply")
        errs = audit_source(mutated, self.raw_hpp)
        rids = {r for r, _ in errs}
        self.assertIn("R_X43_PROF_ANCHOR_MISSING", rids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
