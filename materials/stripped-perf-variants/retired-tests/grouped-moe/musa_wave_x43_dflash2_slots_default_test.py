"""Wave X43 独立对抗性静态合同测试：HERD_MUSA_DFLASH2_SLOTS 解析语义（锁定当前形态）。

被测源码（只读，禁止改）：
  features/grouped-moe/src/seams.cpp（函数 musa_dflash2_split_init 内解析切片）

现场锚（开工 grep 复核，带引号精确全名，行号仅当日记录、不写死定位）：
  - 开工 md5：a1d6c0ffa5207f5686e02339c92e822b（features/grouped-moe/src/seams.cpp）
  - 带引号精确全名 std::getenv("HERD_MUSA_DFLASH2_SLOTS")：当日 :14241，计数基线 = 1
    （限 grouped seams.cpp；:14245 FATAL 行为无引号形态，不计入；:14239 注释为 =2 字面，亦不计入）
  - 解析切片逐字形态（fail-closed 枚举，非数值 clamp、非 atoi 回落）：
        int n_slots = (want_fast_df2 || eng->opt_.batch <= 0) ? 1 : 2;
        if (const char* sl_env = std::getenv("HERD_MUSA_DFLASH2_SLOTS"); sl_env && sl_env[0] != '\\0') {
            if (sl_env[0] == '1' && sl_env[1] == '\\0') n_slots = 1;
            else if (sl_env[0] == '2' && sl_env[1] == '\\0') n_slots = 2;
            else {
                std::fprintf(stderr, "[herd-df2] FATAL: invalid HERD_MUSA_DFLASH2_SLOTS='%s' (expected 1|2)\\n", sl_env);
                std::abort();
            }
        }
    即 unset/"" 保留缺省（fast 或 batch<=0 -> 1，否则 2）；"1"->1、"2"->2 覆盖缺省；
    其余一切形态（含 "0"/"10"/"-1"/尾随字符/前导空格/多位数值）具名 fprintf 后 abort。
  - 消费点（只锁锚、不验执行）：当日 :14249 `for (int s = 0; s < n_slots; ++s) {`
    按槽加载 DFlash2Drafter；当日 :14447 日志 `[herd-df2] loaded %d-slot DFlash-2 on GPU1`
    以 n_slots 为首参打印。解析 < 循环 < 日志 顺序锁死。

与既有覆盖分工（去重精读结论，本域继续新建）：
  - musa_wave_x14_clean_harvest_and_df2_test.py:323-325（R3）仅函数级存在性：
    `"HERD_MUSA_DFLASH2_SLOTS" not in init_fn or "std::abort()" not in init_fn`
    即只断言名字与 abort 字样同在 musa_dflash2_split_init 函数文本内；
    无缺省双分支（fast/batch<=0）、无 "1"/"2" 映射、无 unset/""/尾随/空格/负数/超界
    语义表、无翻转缺省变异体、无引号计数基线。故不算已锁，本文件补齐。
  - HERD_MUSA_FAST_DF2（主开关）：musa_wave_x15a_fast_dflash2_test.py 已锁。
  - HERD_MUSA_FAST_DF2_TOPK_B16：musa_wave_x26b_fastdf2_topk_b16_test.py 已锁。
  - HERD_MUSA_DFLASH2_DEBUG：seams.cpp 当日 :13234 存在性读取（非空指针调试标志），
    盘点 grouped tests 无语义锁（另一待锁项），本文件不碰。
  本文件带引号精确全名单独立行（FAST_DF2 为其前缀兄弟开关，计数必须用带引号全名），
  变异严格限解析切片（内存副本），禁止全文 replace 误伤兄弟开关/相邻 env。

只锁当前语义、非法处理与计数基线；不验真机、不主张收紧或翻默认、不碰
musa_sym_pp_bgen_df2_tiktok 逻辑。纯 CPU：截取真解析切片编译子进程 CCT；
不连远端、不派子域、不改源码。

Ordered requirements (N=5):
  R1_SLOTS_ANCHOR_AND_COUNT_BASELINE
  R2_SLOTS_CONSUMPTION_GATE_ANCHOR
  R3_SLOTS_SEMANTIC_TABLE_CCT
  R4_SLOTS_MUTANTS_KILLED
  R5_SLOTS_STRIP_NEGATIVE

Algorithm G 坐标轴：缺省轴（want_fast_df2 × batch<=0）× 取值轴
（unset/empty/"1"/"2"/"0"/"3"/尾随/前导空格/负数/字母/多位数值），
逐格实测到整数槽数或 SIGABRT + 具名 stderr。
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
from typing import Callable, Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

_CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_wave_x43_slots_cache"

SLOTS_ENV = "HERD_MUSA_DFLASH2_SLOTS"
QUOTED_ENV = '"HERD_MUSA_DFLASH2_SLOTS"'

# 当前计数基线（现场 grep，限 grouped seams.cpp，带引号精确全名）。
EXPECT_GETENV_COUNT = 1

SLICE_START = "int n_slots = (want_fast_df2 || eng->opt_.batch <= 0) ? 1 : 2;"
SLICE_END = "for (int s = 0; s < n_slots; ++s) {"

# 逐字锚（解析切片内，顺序即现场顺序）。
SLICE_ANCHORS: List[Tuple[str, str]] = [
    ("default_ternary", r"int\s+n_slots\s*=\s*\(want_fast_df2\s*\|\|\s*eng->opt_\.batch\s*<=\s*0\)\s*\?\s*1\s*:\s*2\s*;"),
    ("getenv", r'std::getenv\("HERD_MUSA_DFLASH2_SLOTS"\)'),
    ("empty_guard", r"sl_env\s*&&\s*sl_env\[0\]\s*!=\s*'\\0'"),
    ("one_branch", r"sl_env\[0\]\s*==\s*'1'\s*&&\s*sl_env\[1\]\s*==\s*'\\0'\s*\)\s*n_slots\s*=\s*1\s*;"),
    ("two_branch", r"sl_env\[0\]\s*==\s*'2'\s*&&\s*sl_env\[1\]\s*==\s*'\\0'\s*\)\s*n_slots\s*=\s*2\s*;"),
    ("fatal", r"\[herd-df2\]\s+FATAL:\s+invalid\s+HERD_MUSA_DFLASH2_SLOTS='%s'\s*\(expected\s+1\|2\)"),
    ("abort", r"std::abort\s*\(\s*\)\s*;"),
]

CONSUMPTION_ANCHORS: List[Tuple[str, str]] = [
    ("loop", r"for\s*\(\s*int\s+s\s*=\s*0\s*;\s*s\s*<\s*n_slots\s*;\s*\+\+s\s*\)\s*\{"),
    ("loaded_log", r"\[herd-df2\]\s+loaded\s+%d-slot\s+DFlash-2\s+on\s+GPU1"),
]

# 合法坐标：(tag, want_fast_df2, batch, env 值或 None=unset, 期望槽数)。
# 切片逐字编入 harness，eng->opt_.batch 由伪 eng 提供，want_fast_df2 由 argv 提供。
VALID_COORDS: List[Tuple[str, bool, int, Optional[str], int]] = [
    ("unset_fast_posbatch", True, 2, None, 1),
    ("unset_slow_posbatch", False, 2, None, 2),
    ("unset_slow_zerobatch", False, 0, None, 1),
    ("empty_fast_posbatch", True, 2, "", 1),
    ("empty_slow_posbatch", False, 2, "", 2),
    ("empty_slow_zerobatch", False, 0, "", 1),
    ("one_fast_posbatch", True, 2, "1", 1),
    ("one_slow_posbatch", False, 2, "1", 1),
    ("two_fast_posbatch", True, 2, "2", 2),
    ("two_slow_posbatch", False, 2, "2", 2),
    ("two_slow_zerobatch", False, 0, "2", 2),
]

# 非法坐标：(tag, env 值)；一律期望具名 FATAL + SIGABRT，与缺省无关。
INVALID_COORDS: List[Tuple[str, str]] = [
    ("ZERO", "0"),
    ("THREE", "3"),
    ("TEN", "10"),
    ("NEG1", "-1"),
    ("ABC", "abc"),
    ("ONEABC", "1abc"),
    ("SPACE1", " 1"),
    ("BIG", "999999"),
    ("DOUBLEZERO", "00"),
]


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
    return [i + 1 for i, line in enumerate(text.splitlines()) if QUOTED_ENV in line]


def extract_slice(text: str) -> Optional[str]:
    # 以带引号 getenv 行定位、向前扩到 `int n_slots` 行、向后扩到消费循环行：
    # 容忍 M1 翻转缺省三元后 SLICE_START 逐字变化（锚检查另行判红）。
    gpos = text.find(QUOTED_ENV)
    if gpos < 0:
        return None
    start = text.rfind("int n_slots", 0, gpos)
    if start < 0:
        return None
    end = text.find(SLICE_END, gpos)
    if end < 0:
        return None
    sl = text[start:end]
    if sl.count("int n_slots") != 1 or sl.count(QUOTED_ENV) != 1:
        return None
    return sl


HARNESS_TEMPLATE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

struct FakeOpt { int batch; };
struct FakeEng { FakeOpt opt_; };
static FakeEng eng_obj;
static FakeEng* eng = &eng_obj;
static bool want_fast_df2 = false;

__SLOTS_SLICE__

int main(int argc, char** argv) {
    if (argc >= 3) {
        want_fast_df2 = std::strcmp(argv[1], "1") == 0;
        eng->opt_.batch = std::atoi(argv[2]);
    }
    __SLOTS_BODY__
    std::printf("SLOTS=%d\n", n_slots);
    std::fflush(stdout);
    return 0;
}
"""


def _base_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop(SLOTS_ENV, None)
    return env


def _valid_rule(tag: str, val: Optional[str], exp: int) -> str:
    if val is None or val == "":
        return "R_X43_SLOTS_DEFAULT_NOT_1" if exp == 1 else "R_X43_SLOTS_DEFAULT_NOT_2"
    return "R_X43_SLOTS_EXPLICIT_1_NOT_1" if val == "1" else "R_X43_SLOTS_EXPLICIT_2_NOT_2"


def audit_source(raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # ---- R1: 解析点、逐字锚顺序、带引号计数基线（限 grouped seams.cpp） ----
    qlines = quoted_env_lines(raw)
    if len(qlines) != EXPECT_GETENV_COUNT:
        errs.append(("R_X43_SLOTS_GETENV_COUNT_MISMATCH",
                     f"quoted-env lines {qlines} count != baseline {EXPECT_GETENV_COUNT}"))
    sl = extract_slice(raw)
    if sl is None:
        errs.append(("R_X43_SLOTS_SLICE_MISSING",
                     "slots parse slice (default ternary .. before loop) not found verbatim"))
        return errs
    pos = -1
    for name, pat in SLICE_ANCHORS:
        m = re.search(pat, sl)
        if not m:
            errs.append((f"R_X43_SLOTS_ANCHOR_{name.upper()}_MISSING",
                         f"anchor {name} missing in slots slice: /{pat}/"))
            continue
        if m.start() <= pos:
            errs.append(("R_X43_SLOTS_ANCHOR_ORDER_BROKEN",
                         f"anchor {name} out of order in slots slice"))
        pos = m.start()

    # ---- R2: 消费点门控锚 + 解析<循环<日志 顺序（只锁一行形态，不验执行） ----
    cpos = -1
    for name, pat in CONSUMPTION_ANCHORS:
        m = re.search(pat, raw)
        if not m:
            errs.append((f"R_X43_SLOTS_CONSUMPTION_{name.upper()}_MISSING",
                         f"consumption anchor {name} missing in seams.cpp: /{pat}/"))
            continue
        if m.start() <= cpos:
            errs.append(("R_X43_SLOTS_CONSUMPTION_ORDER_BROKEN",
                         f"consumption anchor {name} out of order"))
        cpos = m.start()
    if cpos >= 0 and raw.find(SLICE_START) > raw.find(SLICE_END):
        errs.append(("R_X43_SLOTS_CONSUMPTION_ORDER_BROKEN",
                     "slots slice must precede the n_slots loop"))

    # ---- R3: 编译截取真解析切片 CCT 语义表（缺省轴 × 取值轴） ----
    body = sl.strip()
    cpp = HARNESS_TEMPLATE.replace("__SLOTS_SLICE__", "").replace("__SLOTS_BODY__", body)
    exe, cerr = compile_cpp(cpp, "x43_slots_cct")
    if exe is None:
        errs.append(("R_X43_SLOTS_CCT_COMPILE_FAILED", f"g++ failed: {cerr[:600]}"))
        return errs

    for tag, want, batch, val, exp in VALID_COORDS:
        env = _base_env()
        if val is not None:
            env[SLOTS_ENV] = val
        r = subprocess.run([str(exe), "1" if want else "0", str(batch)],
                           env=env, capture_output=True, text=True)
        rid = _valid_rule(tag, val, exp)
        if r.returncode != 0:
            errs.append((rid, f"coord {tag} want={want} batch={batch} val={val!r} "
                              f"rc={r.returncode} stderr={r.stderr[:200]!r}"))
            continue
        m = re.search(r"SLOTS=(\d+)", r.stdout)
        if not m:
            errs.append(("R_X43_SLOTS_CCT_BAD_OUTPUT", f"coord {tag} output {r.stdout[:200]!r}"))
            continue
        if int(m.group(1)) != exp:
            errs.append((rid, f"coord {tag} want={want} batch={batch} val={val!r}: "
                              f"got SLOTS={m.group(1)} expected={exp}"))

    for tag, val in INVALID_COORDS:
        env = _base_env()
        env[SLOTS_ENV] = val
        rid = f"R_X43_SLOTS_INVALID_{tag}_NOT_FAILCLOSED"
        r = subprocess.run([str(exe), "0", "2"], env=env, capture_output=True, text=True)
        if r.returncode != -signal.SIGABRT:
            errs.append((rid, f"{SLOTS_ENV}={val!r} expected SIGABRT ({-signal.SIGABRT}), "
                              f"got rc={r.returncode} stdout={r.stdout[:120]!r}"))
            continue
        if "[herd-df2] FATAL: invalid HERD_MUSA_DFLASH2_SLOTS=" not in r.stderr \
                or f"='{val}'" not in r.stderr \
                or "(expected 1|2)" not in r.stderr:
            errs.append((rid, f"{SLOTS_ENV}={val!r} aborted without named FATAL diagnostic: "
                              f"{r.stderr[:300]!r}"))
    return errs


# =============================================================================
# 变异体（内存副本，严格限解析切片，逐个断言规则 ID；末位为剥离负例）
# =============================================================================


def _mutate_slice(raw: str, old: str, new: str) -> Optional[str]:
    sl = extract_slice(raw)
    if sl is None or old not in sl or raw.count(sl) != 1:
        return None
    mutated = sl.replace(old, new, 1)
    if mutated == sl:
        return None
    return raw.replace(sl, mutated, 1)


def mut_slots_default_flipped(raw: str) -> Optional[str]:
    # M1 翻转缺省三元：fast/batch<=0 -> 2，否则 -> 1。
    # 区分用例：unset_fast_posbatch（期望 1，变异得 2）/ unset_slow_posbatch（期望 2，得 1）。
    return _mutate_slice(
        raw,
        SLICE_START,
        "int n_slots = (want_fast_df2 || eng->opt_.batch <= 0) ? 2 : 1;")


def mut_slots_tail_guard_dropped(raw: str) -> Optional[str]:
    # M2 删 '1' 分支末尾 \0 校验：只看首字符。
    # 区分用例："10"/"1abc" 应 abort，变异后误得 1。
    return _mutate_slice(raw, r"sl_env[0] == '1' && sl_env[1] == '\0'", r"sl_env[0] == '1'")


def mut_slots_abort_removed(raw: str) -> Optional[str]:
    # M3 删 abort：非法值仅打印后落回缺省继续（rc=0）。
    # 区分用例：全部非法形态应 SIGABRT，变异后 rc=0。
    return _mutate_slice(raw, "std::abort();", "/* x43 abort removed */")


def mut_slots_slice_stripped(raw: str) -> Optional[str]:
    # M4 剥离负例：删整个解析切片，审计必须判红（防空转）。
    sl = extract_slice(raw)
    if sl is None or raw.count(sl) != 1:
        return None
    return raw.replace(sl, "/* x43 strip negative */\n", 1)


MUTANT_SPECS: List[Tuple[str, Callable[[str], Optional[str]], str]] = [
    ("M1_SLOTS_DEFAULT_FLIPPED", mut_slots_default_flipped,
     "R_X43_SLOTS_DEFAULT_NOT_1"),
    ("M2_SLOTS_TAIL_GUARD_DROPPED", mut_slots_tail_guard_dropped,
     "R_X43_SLOTS_INVALID_TEN_NOT_FAILCLOSED"),
    ("M3_SLOTS_ABORT_REMOVED", mut_slots_abort_removed,
     "R_X43_SLOTS_INVALID_ABC_NOT_FAILCLOSED"),
    ("M4_SLOTS_SLICE_STRIPPED", mut_slots_slice_stripped,
     "R_X43_SLOTS_SLICE_MISSING"),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


class TestX43Dflash2SlotsDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = SEAMS_CPP.read_text()

    def test_r1_r2_r3_static_anchors_and_semantic_table(self) -> None:
        """R1 锚/计数 + R2 消费门控 + R3 缺省轴×取值轴 CCT 全绿（锁当前语义）。"""
        errs = audit_source(self.raw)
        self.assertEqual([], errs, ";\n".join(f"{r}: {m}" for r, m in errs))

    def test_r4_mutants_killed_by_expected_rule(self) -> None:
        """R4 三个语义变异（翻缺省/删尾校验/删 abort）逐个按期望规则 ID 判红。"""
        for name, mut_fn, expected_rid in MUTANT_SPECS[:3]:
            with self.subTest(mutant=name):
                mutated = mut_fn(self.raw)
                _require(mutated is not None and mutated != self.raw,
                         f"{name}: slice mutation did not apply")
                errs = audit_source(mutated)
                rids = {r for r, _ in errs}
                self.assertIn(expected_rid, rids,
                              f"{name}: expected {expected_rid}, got {sorted(rids)}")

    def test_r5_strip_negative_not_vacuous(self) -> None:
        """R5 剥离负例：删解析切片后审计必红 slice-missing，非空转。"""
        mutated = mut_slots_slice_stripped(self.raw)
        _require(mutated is not None and mutated != self.raw,
                 "M4 strip mutation did not apply")
        errs = audit_source(mutated)
        rids = {r for r, _ in errs}
        self.assertIn("R_X43_SLOTS_SLICE_MISSING", rids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
