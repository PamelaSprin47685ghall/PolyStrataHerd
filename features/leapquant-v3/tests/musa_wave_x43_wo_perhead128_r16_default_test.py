#!/usr/bin/env python3
"""Wave X43 独立对抗静态合同: HERD_MUSA_WO_PERHEAD128_R16 解析缺省语义与 abort 形态。

被测对象: features/leapquant-v3/src/seams_qwen4.cpp
  `musa_wo_perhead128_r16_enabled()` (约 :286, getenv 约 :288) 与其 packed
  PerHead128 分发消费点 (约 :1551)。

现场以 grep/read 复核为真 (2026-12-17, 本地工作树):
  - 缺省 false: `if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;`
  - 合法真:     `if (v[0] == '1' && v[1] == '\\0') return true;`
  - 其余一切非法值: 具名 fprintf(stderr, "... HERD_MUSA_WO_PERHEAD128_R16='%s'
    (expected unset, 0, or 1); refusing to guess\\n", v) 后 std::abort()。
  此为严格 fail-closed 形态 (与盘点一致, 非数值/首字符松散模式); 含 v[1]=='\\0' 末尾校验。

只锁三件事:
  1. 当前语义表: unset/""/"0" -> false (缺省 OFF); "1" -> true;
     "2"/"10"/"01"/"abc"/" 1"/"true" -> SIGABRT 且具名 stderr。
     语义表以编译截取的真解析体 CCT 子进程逐项实测, 非手写复刻。
  2. 非法值处理形态: 具名 fprintf(含变量名 v)+abort 原文锚与顺序。
  3. getenv 精确计数基线 (限本文件): 精确 env 字符串
     `std::getenv("HERD_MUSA_WO_PERHEAD128_R16")` 全文恰 1 处 (该 1 处在解析切片内);
     消费点 `musa_wo_perhead128_r16_enabled()` 全文恰 2 处 (定义 1 + :1551 调用 1);
     锚限定解析切片, 禁止全文 replace 误杀 WO_PERHEAD128/IMMA 兄弟开关。

不验: 真机性能、R16 收益、KL/质量门。不主张收紧或翻默认 (保持 OFF)。
不验: abort 信号类型为验证手段 (rc==-SIGABRT), 非产品验收主张。

与既有覆盖分工 (已精读定性):
  - WO_PERHEAD128 (x8d/x43 已锁 `musa_wo_perhead128_enabled`, 缺省 ON): 本测试不碰。
  - WO_PERHEAD128_IMMA (imma_u4_experts.hip, x43 已锁): 本测试不碰 (本文件根本无此 env 名)。
  - 本域补的正是此前零覆盖面: R16 解析缺省语义表 + 翻转缺省/删 abort/删末尾校验
    变异体 + 精确计数基线。三目录 grep 精确 env 名与函数名零命中 (新建时复核)。

需求有序表 (CCT): R1 解析存在与 getenv 锚; R2 语义表 (含非法 abort);
  R3 非法形态 fprintf+abort 顺序; R4 消费点门控 `(n <= 8 || r16_enabled)`
  (OFF 时 packed 仅 n<=8, ON 时放行 n∈[9..16]; 历史 +3.01ms 回归故默认 OFF);
  R5 变异体 (翻转缺省/删 abort/删末尾校验/剥离负例) 须判红且规则 ID 命中。
"""
from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
ENV = "HERD_MUSA_WO_PERHEAD128_R16"
FN = "musa_wo_perhead128_r16_enabled"
CXX = os.environ.get("CXX", "c++")

GETENV_ANCHOR = 'std::getenv("HERD_MUSA_WO_PERHEAD128_R16")'
FALSE_ANCHOR = "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;"
TRUE_ANCHOR = "if (v[0] == '1' && v[1] == '\\0') return true;"
ABORT_AFTER = "std::fprintf(stderr,"
INVALID_NAME = "invalid HERD_MUSA_WO_PERHEAD128_R16='%s'"
EXPECTED_PHRASE = "(expected unset, 0, or 1); refusing to guess"
CONSUME_ANCHOR = "(n <= 8 || musa_wo_perhead128_r16_enabled())"


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n, in_str = 0, len(src), None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt); i += 2; continue
            if ch == in_str:
                in_str = None
            i += 1; continue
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
            i += 2; continue
        if ch in ('"', "'"):
            in_str = ch; out.append(ch); i += 1; continue
        out.append(ch); i += 1
    return "".join(out)


def _eval_pp(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)",
               lambda m: "1" if macros.get(m.group(1), 0) else "0", expr)
    s = re.sub(r"\bdefined\s+(\w+)\b",
               lambda m: "1" if macros.get(m.group(1), 0) else "0", s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if not re.fullmatch(r"[\s0-9()<>!=+\-*/&|^andornot]+", s):
        return False
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    clean = strip_comments(src)
    raw = clean.splitlines()
    lines: List[str] = []
    i = 0
    while i < len(raw):
        ln = raw[i]
        while ln.endswith("\\") and i + 1 < len(raw):
            ln = ln[:-1] + raw[i + 1]; i += 1
        lines.append(ln); i += 1
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    for ln in lines:
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", ln)
        if not m:
            if not stack or stack[-1][2]:
                out.append(ln)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw == "ifdef":
            parent = stack[-1][2] if stack else True
            cond = bool(macros.get(rest.split()[0], 0)) if rest else False
            stack.append((parent, parent and cond, parent and cond))
        elif kw == "ifndef":
            parent = stack[-1][2] if stack else True
            cond = not bool(macros.get(rest.split()[0], 0)) if rest else True
            stack.append((parent, parent and cond, parent and cond))
        elif kw == "if":
            parent = stack[-1][2] if stack else True
            cond = _eval_pp(rest, macros) if parent else False
            stack.append((parent, parent and cond, parent and cond))
        elif kw == "elif":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            cond = (not taken) and parent and _eval_pp(rest, macros)
            stack.append((parent, taken or cond, cond))
        elif kw == "else":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            stack.append((parent, True, parent and not taken))
        elif kw == "endif":
            if stack:
                stack.pop()
    return "\n".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth, i, n, in_str = 0, open_idx, len(src), None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2; continue
            if ch == in_str:
                in_str = None
            i += 1; continue
        if ch in ('"', "'"):
            in_str = ch; i += 1; continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start(); start = pos
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        prefix = clean[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::|=|\(|!|,|\?|&|\|)\s*$", prefix):
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        op = m.end() - 1
        cp = match_pair(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        mb = re.match(r"(?:(?:const|noexcept|override|final)\s*)*\{", clean[j:j + 200])
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(clean, bo, "{", "}")
        if bc < 0:
            continue
        fn_lines = clean[real_start:bc + 1].splitlines(keepends=True)
        while fn_lines and (fn_lines[0].strip() == "" or fn_lines[0].lstrip().startswith("#")):
            fn_lines.pop(0)
        return "".join(fn_lines)
    return None


def find_branch_body(fn_src: str, needle: str) -> Optional[Tuple[int, int, int, int]]:
    """定位含 `needle` 的 if(cond) stmt; 返回 (if_start, cond_l, cond_r, stmt_end)."""
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(fn_src):
        op = m.end() - 1
        cp = match_pair(fn_src, op, "(", ")")
        if cp < 0:
            continue
        if needle not in fn_src[op + 1:cp]:
            continue
        j = cp + 1
        while j < len(fn_src) and fn_src[j] in " \t\r\n":
            j += 1
        if j < len(fn_src) and fn_src[j] == "{":
            end = match_pair(fn_src, j, "{", "}")
            if end < 0:
                continue
            return (m.start(), op + 1, cp, end + 1)
        semi = fn_src.find(";", j)
        if semi < 0:
            continue
        return (m.start(), op + 1, cp, semi + 1)
    return None


def audit_static(seams_src: str) -> List[Tuple[str, str]]:
    """返回 (规则ID, 消息) 违规列表; air 副本同样走此评估器 (单一真源)."""
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)

    # R1: 解析点与精确 getenv 计数 (限本文件); 锚限定解析切片
    if clean.count(GETENV_ANCHOR) != 1:
        errs.append(("R1_GETENV_COUNT",
                     f"expected exactly 1 {GETENV_ANCHOR!r}, found {clean.count(GETENV_ANCHOR)}"))
    fn_on = extract_function_def(eval_preprocessor(seams_src, {"__MUSA_BUILD__": 1}), FN)
    fn_off = extract_function_def(eval_preprocessor(seams_src, {}), FN)
    if fn_on is None:
        errs.append(("R1_FN_MISSING", f"{FN}() missing under __MUSA_BUILD__"))
        return errs
    if fn_off is not None:
        errs.append(("R1_NON_MUSA_LEAK", f"{FN}() must stay inside #if defined(__MUSA_BUILD__)"))
    if GETENV_ANCHOR not in fn_on:
        errs.append(("R1_GETENV_NOT_IN_FN", f"{FN}() does not read exact {GETENV_ANCHOR!r}"))
    if clean.count(f"{FN}()") != 2:
        errs.append(("R1_FN_COUNT",
                     f"expected exactly 2 {FN}() (def+consume), found {clean.count(f'{FN}()')}"))

    # R1/R2: 缺省/合法分支逐字形态 (含 v[1] 末尾校验)
    if FALSE_ANCHOR not in fn_on:
        errs.append(("R2_FALSE_BRANCH_ANCHOR", f"missing verbatim: {FALSE_ANCHOR!r}"))
    if TRUE_ANCHOR not in fn_on:
        errs.append(("R2_TRUE_BRANCH_ANCHOR", f"missing verbatim: {TRUE_ANCHOR!r}"))
    if summon_cache_missing(fn_on):
        errs.append(("R2_STATIC_CACHE_MISSING", "must preserve `static const bool enabled` cache"))

    # R3: 非法形态具名 fprintf(含 v) + abort 原文锚及顺序
    fp = fn_on.find(ABORT_AFTER)
    na = fn_on.find(INVALID_NAME)
    ep = fn_on.find(EXPECTED_PHRASE)
    ab = fn_on.find("std::abort()")
    if fp < 0 or na < 0 or ep < 0:
        errs.append(("R3_NAMED_STDERR_MISSING",
                     "missing named fprintf(stderr) with var + expected-phrase"))
    elif not (fp < na < ep < ab):
        errs.append(("R3_STDERR_ABORT_ORDER",
                     f"expected fprintf<name<phrase<abort, got fp={fp} na={na} ep={ep} ab={ab}"))
    if ab < 0:
        errs.append(("R3_ABORT_MISSING", "missing std::abort() for invalid values"))
    elif not re.search(r"\bstderr\b", fn_on[max(0, fp):ab] if fp >= 0 else ""):
        errs.append(("R3_STDERR_NOT_BEFORE_ABORT", "fprintf must target stderr before abort"))

    # R4: 消费点门控原文 (packed 分发)
    if CONSUME_ANCHOR not in clean:
        errs.append(("R4_CONSUME_GATE_MISSING", f"missing verbatim gate {CONSUME_ANCHOR!r}"))
    return errs


def summon_cache_missing(fn_src: str) -> bool:
    return not re.search(r"\bstatic\s+const\s+bool\s+enabled\b", fn_src)


def audit_static_exported(seams_src: str) -> List[Tuple[str, str]]:
    return audit_static(seams_src)


HARNESS = r"""
#define _POSIX_C_SOURCE 200809L
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace {
@FN_SOURCE@
}  // namespace
int main() {
    const bool r = musa_wo_perhead128_r16_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
"""


def compile_harness(fn_src: str, workdir: pathlib.Path, tag: str) -> pathlib.Path:
    cpp = workdir / f"{tag}.cpp"
    exe = workdir / f"{tag}.bin"
    cpp.write_text(HARNESS.replace("@FN_SOURCE@", fn_src), encoding="utf-8")
    cmd = [CXX, "-std=c++20", "-O1", "-Wall", "-Wextra",
           "-fsanitize=undefined", "-fno-sanitize-recover=all",
           "-D__MUSA_BUILD__=1", str(cpp), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(f"compile {tag} failed:\n{res.stdout}\n{res.stderr}")
    return exe


@dataclass(frozen=True)
class Row:
    case_id: str
    env_val: Optional[str]  # None = unset
    expect_abort: bool
    expect_stdout: str


# 判定形态 (当前锁定语义): 严格 fail-closed。仅 "1" 为真; unset/""/"0" 为假;
# "2"/"10"/"01"/"abc"/" 1"/"true" 一律 abort+具名 stderr。
ROWS: Tuple[Row, ...] = (
    Row("unset", None, False, "0"),
    Row("empty", "", False, "0"),
    Row("zero", "0", False, "0"),
    Row("one", "1", False, "1"),
    Row("two", "2", True, ""),
    Row("ten", "10", True, ""),
    Row("zero_one", "01", True, ""),
    Row("abc", "abc", True, ""),
    Row("space_one", " 1", True, ""),
    Row("true_word", "true", True, ""),
)


def run_semantics(exe: pathlib.Path) -> List[Tuple[str, str]]:
    failures: List[Tuple[str, str]] = []
    base = {k: v for k, v in os.environ.items() if k != ENV}
    for row in ROWS:
        env = dict(base)
        if row.env_val is not None:
            env[ENV] = row.env_val
        res = subprocess.run([str(exe)], env=env, capture_output=True,
                             text=True, timeout=15, check=False)
        got = res.stdout.strip()
        err = res.stderr
        if row.expect_abort:
            if res.returncode != -signal.SIGABRT:
                failures.append((row.case_id,
                                 f"expected SIGABRT rc={-signal.SIGABRT}, got rc={res.returncode} stdout={got!r} stderr={err!r}"))
                continue
            if got != "":
                failures.append((row.case_id, f"expected empty stdout on abort, got {got!r}"))
            if ENV not in err:
                failures.append((row.case_id, f"stderr missing env name: {err!r}"))
            if row.env_val not in err:
                failures.append((row.case_id, f"stderr missing offending value {row.env_val!r}: {err!r}"))
            if "refusing to guess" not in err:
                failures.append((row.case_id, f"stderr missing 'refusing to guess': {err!r}"))
        else:
            if res.returncode != 0:
                failures.append((row.case_id, f"expected rc=0, got {res.returncode} stderr={err!r}"))
                continue
            if got != row.expect_stdout:
                failures.append((row.case_id, f"expected stdout={row.expect_stdout!r}, got {got!r}"))
            if err != "":
                failures.append((row.case_id, f"expected clean stderr, got {err!r}"))
    return failures


class TestR16Default(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS.read_text(encoding="utf-8")
        cls.live_fn = extract_function_def(
            eval_preprocessor(cls.src, {"__MUSA_BUILD__": 1}), FN)
        cls.tmp = tempfile.TemporaryDirectory(prefix="wave_x43_r16_")
        cls.dir = pathlib.Path(cls.tmp.name)
        cls.exe: Optional[pathlib.Path] = None
        if cls.live_fn is not None:
            cls.exe = compile_harness(cls.live_fn, cls.dir, "live")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_r1_r2_r3_r4_static(self) -> None:
        """{R1,R2,R3,R4}: 静态合同 (计数/分支锚/abort 顺序/消费门控) 零违规."""
        errs = audit_static(self.src)
        self.assertEqual(errs, [], "static violations:\n" +
                         "\n".join(f"  - {r}: {m}" for r, m in errs))

    def test_r2_semantics_cct(self) -> None:
        """{R2}: 真解析体 CCT 10 项 (unset/""/0/1 合法; 2/10/01/abc/' 1'/true abort 具名)."""
        self.assertIsNotNone(self.exe, f"{FN}() extraction failed under __MUSA_BUILD__")
        assert self.exe is not None
        fails = run_semantics(self.exe)
        self.assertEqual(fails, [], "semantic failures:\n" +
                         "\n".join(f"  - {c}: {m}" for c, m in fails))

    def test_r1_slice_isolation_no_sibling_kill(self) -> None:
        """{R1}: 切片隔离: WO_PERHEAD128 无后缀 getenv 恰 1 且不在 R16 fn 内; 本文件 IMMA 名零."""
        clean = strip_comments(self.src)
        self.assertEqual(clean.count('std::getenv("HERD_MUSA_WO_PERHEAD128")'), 1)
        self.assertEqual(clean.count("HERD_MUSA_WO_PERHEAD128_IMMA"), 0)
        self.assertIsNotNone(self.live_fn)
        assert self.live_fn is not None
        # R16 fn 内不得出现无后缀兄弟的精确 getenv (排除后缀误判)
        self.assertNotIn('std::getenv("HERD_MUSA_WO_PERHEAD128")', self.live_fn)
        self.assertIn(GETENV_ANCHOR, self.live_fn)
        # WO fn 存在且独立 (跨 null 字节防御: 不能靠子串包含判)
        wo = extract_function_def(
            eval_preprocessor(self.src, {"__MUSA_BUILD__": 1}), "musa_wo_perhead128_enabled")
        self.assertIsNotNone(wo)
        assert wo is not None
        self.assertNotIn("HERD_MUSA_WO_PERHEAD128_R16", wo)

    def test_r5_static_mutants_killed(self) -> None:
        """{R5}: 4 静态单故障变异体须被对应规则 ID 判红 (内存副本)."""
        self.assertEqual(audit_static(self.src), [])
        self.assertIsNotNone(self.live_fn)
        assert self.live_fn is not None
        fn = self.live_fn
        m = re.search(rf"\b{re.escape(FN)}\s*\(\s*\)", self.src)
        self.assertIsNotNone(m)
        assert m is not None
        bo = self.src.find("{", m.end())
        bc = match_pair(self.src, bo, "{", "}")
        self.assertGreater(bc, bo)

        def repl(new_fn: str) -> str:
            return self.src[:m.start()] + new_fn + self.src[bc + 1:]  # type: ignore[operator]

        abort_span = find_branch_body(fn, "'1'")
        self.assertIsNotNone(abort_span)

        mutants: List[Tuple[str, str, str]] = [
            # 翻转缺省: false 分支改为 return true -> R2_FALSE_BRANCH_ANCHOR
            ("MUT_FLIP_DEFAULT",
             repl(fn.replace(FALSE_ANCHOR,
                             "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return true;", 1)),
             "R2_FALSE_BRANCH_ANCHOR"),
            # 删 abort: 去掉 invalid 后的 abort -> R3_ABORT_MISSING
            ("MUT_DELETE_ABORT",
             repl(fn.replace("std::abort();", "", 1)),
             "R3_ABORT_MISSING"),
            # 删末尾校验: true 分支去掉 v[1]=='\0' -> R2_TRUE_BRANCH_ANCHOR
            ("MUT_DROP_NUL_CHECK",
             repl(fn.replace("v[0] == '1' && v[1] == '\\0'", "v[0] == '1'", 1)),
             "R2_TRUE_BRANCH_ANCHOR"),
            # 剥离负例: 删整个解析函数 -> R1_FN_MISSING (非空转)
            ("MUT_STRIP_PARSE_FN",
             self.src[:m.start()] + self.src[bc + 1:],
             "R1_FN_MISSING"),
        ]
        for name, msrc, rule in mutants:
            with self.subTest(mutant=name):
                self.assertTrue(msrc != self.src, f"{name} no-op")
                ids = {r for r, _ in audit_static(msrc)}
                self.assertIn(rule, ids, f"{name} not killed by {rule}; got {ids}")

    def test_r5_dynamic_mutants_killed_by_semantics(self) -> None:
        """{R5}: 2 动态变异体 (翻转缺省/删末尾校验) 编译后须被语义表对应行判红."""
        self.assertIsNotNone(self.live_fn)
        assert self.live_fn is not None
        fn = self.live_fn

        flip = fn.replace("return false;", "return true;", 1)
        self.assertNotEqual(flip, fn)
        exe1 = compile_harness(flip, self.dir, "mut_flip")
        f1 = {c for c, _ in run_semantics(exe1)}
        for killer in ("unset", "empty", "zero"):
            self.assertIn(killer, f1, f"flip-default survived {killer}: {f1}")

        nonul = fn.replace("v[0] == '1' && v[1] == '\\0'", "v[0] == '1'", 1)
        self.assertNotEqual(nonul, fn)
        exe2 = compile_harness(nonul, self.dir, "mut_nonul")
        f2 = {c for c, _ in run_semantics(exe2)}
        for killer in ("ten",):
            self.assertIn(killer, f2, f"drop-nul survived {killer}: {f2}")


if __name__ == "__main__":
    unittest.main()
