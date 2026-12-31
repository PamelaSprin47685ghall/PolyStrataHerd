#!/usr/bin/env python3
"""对抗性静态合同测试：HERD_LEAP 解析缺省语义（当前锁定语义）。

只锁当前语义，不验真机、不主张增删别名或翻默认：
- 缺省 OFF：unset / "" / "0" / "off" / "none" -> enabled=false；
- 合法 ON 别名：仅 "1" / "on" -> enabled=true；
- 其余一切值（含 "false"/"no"/"true"/大写变体/" 1"/"01"/"2"）-> 具名
  fprintf(stderr, "leapquant: invalid HERD_LEAP=...") 后 std::abort()（fail-closed）；
- 大小写敏感，现场无 "false"/"no" 别名（按现场字符串逐字锁定，禁止臆造别名）。

独立性：与 HERD_LEAP_WINDOW / HERD_LEAP_RANK 同函数相邻但合同独立；
本文件只锁 HERD_LEAP 本身，harness 中 parse_int_env 为隔离 stub，
不锁兄弟开关。测试只读 gdn_leap.hip（不读 seams.cpp），全部变异在
内存副本/临时切片内完成，不改被测源码。

与既有覆盖分工：
- gdn_leap_gpu_test.cpp::test_env_config L263-297 锁合法别名+缺省
  false，但不锁非法值 abort、不跑子进程语义表、无翻转缺省变异体；
- cuda_release_gate_test.py 仅以 fake-exe/真机二选一锁 "2" 一例非法，
  自测用内嵌假可执行文件而非真解析体编译截取；
- cross_model_matrix_test.py:563 仅参数传递 ("HERD_LEAP","1")，定性弱命中；
- rocm_wave_r1b 锁消费门控 parse_config_from_env().enabled 分支，不锁本 env 语义表。
本域补：编译截取真解析体的缺省/别名/非法 CCT 语义表、abort+具名 stderr
子进程实测、精确计数基线、翻转缺省/删 abort/删别名/剥离解析点变异体。

计数基线（限 gdn_leap.hip 全文）：std::getenv("HERD_LEAP") 恰 1 处；
"HERD_LEAP" 精确字面量（含引号）恰 1 处（8760 行）；HERD_LEAP 子串共 4
（8760 getenv + 8767 fprintf 内嵌名 + 8770 WINDOW + 8771 RANK）。
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src" / "gdn_leap.hip"

# ---- 现场锚（2026-12-14 复核，以 grep 逐字为准） ----
ANCHOR_GETENV = 'std::getenv("HERD_LEAP")'  # gdn_leap.hip:8760
ANCHOR_INVALID = "leapquant: invalid HERD_LEAP='%s' (expected none|off|0|on|1)"
FUNC_SIG = "Config parse_config_from_env() {"

# 别名清单（当前锁定语义，注释逐项标明；大小写敏感）
FALSE_ALIASES = ["0", "off", "none"]  # unset 与 "" 另由缺省/空串分支处理
TRUE_ALIASES = ["1", "on"]
# 以下均须走非法 abort 分支（现场不认，禁止臆造别名）：
ILLEGAL = [
    "false", "no", "true", "yes", "abc", "2", "-1", "01", " 1", "1 ",
    "ON", "OFF", "None", "NONE", "FALSE", "TRUE", "On", "oFf",
]

HARNESS_PRELUDE = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
// --- harness 隔离 stub（仅隔离兄弟开关 WINDOW/RANK，本文件不锁其语义） ---
struct Config { bool enabled = false; int window = 16; int rank = 4; };
static const int kMaxWindow = 16;
static const int kMaxRank = 4;
static bool parse_int_env(const char*, int, int, int&) { return false; }
"""

HARNESS_MAIN = r"""
int main() {
    Config cfg = parse_config_from_env();
    std::printf("enabled=%d window=%d rank=%d\n",
                cfg.enabled ? 1 : 0, cfg.window, cfg.rank);
    return 0;
}
"""


def extract_func_slice(text: str) -> str:
    """截取 parse_config_from_env 本体切片（首个 \\n}\\n 收尾）；缺失则空串。"""
    i = text.find(FUNC_SIG)
    if i < 0:
        return ""
    j = text.find("\n}\n", i)
    if j < 0:
        return ""
    return text[i : j + 3]


def expected_slice(text: str) -> str:
    return extract_func_slice(text)


def evaluate_static(text: str) -> list[str]:
    """静态评估器：返回违规规则 ID 列表（空 = 通过）。供变异体判红复用。"""
    bad: list[str] = []
    sl = expected_slice(text)
    # R4：解析切片形态锚
    if not sl:
        bad.append("R4_PARSE_SLICE_MISSING")
        return bad
    if ANCHOR_GETENV not in sl:
        bad.append("R4_GETENV_ANCHOR_MISSING")
    if ANCHOR_INVALID not in sl:
        bad.append("R4_INVALID_MSG_MISSING")
    if "std::abort();" not in sl:
        bad.append("R4_ABORT_MISSING")
    for alias in FALSE_ALIASES + TRUE_ALIASES:
        if f'std::strcmp(raw, "{alias}") == 0' not in sl:
            bad.append(f"R2_ALIAS_MISSING:{alias}")
    if "cfg.enabled = false;" not in sl:
        bad.append("R1_DEFAULT_FALSE_MISSING")
    if "cfg.enabled = true;" not in sl:
        bad.append("R2_DEFAULT_TRUE_MISSING")
    # R3：具名 fprintf 必须在 abort 之前（顺序）
    p_msg, p_ab = sl.find(ANCHOR_INVALID), sl.find("std::abort();")
    if p_msg >= 0 and p_ab >= 0 and not (p_msg < p_ab):
        bad.append("R3_MSG_AFTER_ABORT")
    # R4：全文精确计数基线（BASIS: gdn_leap.hip 8760 行唯一 getenv；隧道锚限定于本切片不波及兄弟）
    if text.count(ANCHOR_GETENV) != 1:
        bad.append(f"R4_GETENV_COUNT:{text.count(ANCHOR_GETENV)}!=1")
    if text.count('"HERD_LEAP"') != 1:
        bad.append(f"R4_LEAP_LITERAL_COUNT:{text.count(chr(34)+'HERD_LEAP'+chr(34))}!=1")
    return bad


def run_semantics(slice_text: str, tmpdir: Path) -> dict[str, tuple]:
    """编译截取真解析体子进程，逐项实测语义表。返回 {label:(kind,enabled,stderr)}。

    kind: 'false' | 'true' | 'abort'
    """
    src = tmpdir / "harness.cpp"
    exe = tmpdir / "harness"
    src.write_text(HARNESS_PRELUDE + slice_text + HARNESS_MAIN, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=60,
    )
    if comp.returncode != 0:
        raise AssertionError(f"harness 编译失败：\n{comp.stderr[-3000:]}")
    cases: list[tuple[str, str | None]] = (
        [("unset", None), ("empty", "")]
        + [(f"false:{a}", a) for a in FALSE_ALIASES]
        + [(f"true:{a}", a) for a in TRUE_ALIASES]
        + [(f"illegal:{a!r}", a) for a in ILLEGAL]
    )
    out: dict[str, tuple] = {}
    for label, val in cases:
        env = {k: v for k, v in os.environ.items()
               if k not in ("HERD_LEAP", "HERD_LEAP_WINDOW", "HERD_LEAP_RANK")}
        if val is not None:
            env["HERD_LEAP"] = val
        p = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=20)
        if p.returncode < 0:
            sig = -p.returncode
            kind = "abort" if sig == signal.SIGABRT else f"signal{sig}"
            out[label] = (kind, None, p.stderr)
        elif p.returncode == 0:
            m = re.search(r"enabled=(\d)", p.stdout)
            en = m.group(1) == "1" if m else None
            out[label] = ("true" if en else "false", en, p.stderr)
        else:
            out[label] = (f"exit{p.returncode}", None, p.stderr)
    return out


class TestLeapEnableDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8", errors="replace")
        cls.slice_text = expected_slice(cls.text)

    # ---- 核查项 1/3/4：静态形态锚与计数 ----
    def test_static_anchors_and_counts(self) -> None:
        self.assertTrue(SRC.is_file(), f"被测源码缺失：{SRC}")
        self.assertIn(FUNC_SIG, self.text, "R4: parse_config_from_env 解析点缺失")
        bad = evaluate_static(self.text)
        self.assertEqual(bad, [], f"静态锚/计数违规：{bad}")
        # 逐字行锚（行号以 grep 为准复核于撰写时；此处以内容锚不断言行号防漂移）
        lines = self.text.splitlines()
        self.assertTrue(any(ANCHOR_GETENV in ln for ln in lines), "R4: getenv HERD_LEAP 行缺失")
        self.assertTrue(any(ANCHOR_INVALID in ln for ln in lines), "R3: 具名非法信息行缺失")

    # ---- 核查项 2：编译截取真解析体 CCT 语义表 ----
    def test_semantic_table_compiled_from_real_slice(self) -> None:
        self.assertTrue(self.slice_text, "R4: 解析切片为空，无法编译实测")
        with tempfile.TemporaryDirectory(prefix="leap-default-") as td:
            res = run_semantics(self.slice_text, Path(td))
        # R1：缺省/空串 -> false（默认 OFF）
        for lab in ("unset", "empty"):
            self.assertEqual(res[lab][0], "false", f"R1 {lab} 期望 false，实得 {res[lab]}")
        # R2：false 别名清单（现场锁定语义，逐项）
        for a in FALSE_ALIASES:
            self.assertEqual(res[f"false:{a}"][0], "false", f"R2 false别名 {a!r} 应 false，实得 {res[f'false:{a}']}")
        for a in TRUE_ALIASES:
            self.assertEqual(res[f"true:{a}"][0], "true", f"R2 true别名 {a!r} 应 true，实得 {res[f'true:{a}']}")
        # R3：非法值一律 SIGABRT + 具名 stderr（现场无 false/no/true 别名，大小写敏感）
        for a in ILLEGAL:
            kind, _en, err = res[f"illegal:{a!r}"]
            self.assertEqual(kind, "abort", f"R3 非法值 {a!r} 应 abort，实得 kind={kind} err={err[-400:]!r}")
            self.assertIn("invalid HERD_LEAP=", err, f"R3 非法值 {a!r} stderr 缺具名信息：{err[-400:]!r}")
            self.assertIn(a, err, f"R3 非法值 {a!r} stderr 应回显原值：{err[-400:]!r}")

    # ---- 核查项 5：变异体（内存副本，限解析切片作用域：切片内替换后拼回全文评估） ----
    def test_mutants_killed(self) -> None:
        base = self.text
        sl = self.slice_text
        self.assertEqual(evaluate_static(base), [], "基线静态评估必须先全绿（变异判红前提）")

        def splice(new_slice: str) -> str:
            i = base.find(FUNC_SIG)
            j = base.find("\n}\n", i)
            self.assertGreaterEqual(i, 0, "splice: 解析点缺失")
            self.assertGreater(j, i, "splice: 解析切片收尾缺失")
            return base[:i] + new_slice + base[j + 3 :]

        mutants: list[tuple[str, str, str, str]] = [
            # (mid, 期望规则ID子串, old, new) —— old/new 均限解析切片内形态
            ("M1_FLIP_DEFAULT", "R1_DEFAULT_FALSE_MISSING",
             "        cfg.enabled = false;", "        cfg.enabled = true;"),
            ("M2_REMOVE_ABORT", "R4_ABORT_MISSING",
             "        std::abort();", "        cfg.enabled = false;  // MUTANT: abort removed"),
            ("M3_REMOVE_OFF_ALIAS", "R2_ALIAS_MISSING:off",
             '\n        std::strcmp(raw, "off") == 0 ||', ""),
        ]
        seen_ids: set[str] = set()
        for mid, expect_id, old, new in mutants:
            self.assertIn(old, sl, f"{mid}: 切片未找到变异锚 {old!r}（现场漂移需复核）")
            mutated = splice(sl.replace(old, new, 1))
            bad = evaluate_static(mutated)
            self.assertTrue(bad, f"{mid}: 变异体存活（评估器未判红），期望 {expect_id}")
            self.assertTrue(any(expect_id in b for b in bad),
                            f"{mid}: 期望规则 {expect_id}，实得 {bad}")
            seen_ids.add(expect_id)
        # M3 语义坐实：删 off 支后 "off" 应落入 abort（编译截取变异切片实测）
        mut_slice = sl.replace('\n        std::strcmp(raw, "off") == 0 ||', "", 1)
        self.assertTrue(mut_slice, "M3: 变异后切片为空")
        with tempfile.TemporaryDirectory(prefix="leap-mut-") as td:
            mres = run_semantics(mut_slice, Path(td))
        self.assertEqual(mres["false:off"][0], "abort",
                         f"M3: 删 off 支后 off 应 abort，实得 {mres['false:off']}")
        # M0 剥离负例：删解析点（getenv 行）后判红非空转（同法切片内删除后拼回）
        stripped = splice(sl.replace(f"    const char* raw = {ANCHOR_GETENV};\n", "", 1))
        self.assertNotEqual(stripped, base, "M0: 剥离锚未命中（现场漂移需复核）")
        bad0 = evaluate_static(stripped)
        self.assertTrue(bad0, "M0: 删解析点后评估器必须判红（防空转）")
        self.assertTrue(any(b.startswith("R4_") for b in bad0), f"M0: 期望 R4 规则，实得 {bad0}")
        # 兄弟开关不受误杀声明：M1/M2/M3 变异均以 HERD_LEAP 专属形态为锚（切片作用域），
        # 且基线 HERD_LEAP 子串计数 4 中 WINDOW/RANK 两处须原样存活于变异副本
        for _mid, _eid, old, new in mutants:
            m = splice(sl.replace(old, new, 1))
            self.assertIn('parse_int_env("HERD_LEAP_WINDOW"', m, "兄弟开关 HERD_LEAP_WINDOW 被误杀")
            self.assertIn('parse_int_env("HERD_LEAP_RANK"', m, "兄弟开关 HERD_LEAP_RANK 被误杀")

    # ---- 核查项 4：消费点门控（限本文件） ----
    def test_consumption_gate_in_slice(self) -> None:
        sl = self.slice_text
        self.assertTrue(sl, "R4: 解析切片为空")
        # 解析结果写入 Config：cfg.enabled 的 false/true 两赋值点在本切片内
        self.assertEqual(sl.count("cfg.enabled = false;"), 1, "R4: 切片内 cfg.enabled=false 应恰 1 处")
        self.assertEqual(sl.count("cfg.enabled = true;"), 1, "R4: 切片内 cfg.enabled=true 应恰 1 处")
        # 本文件内 parse_config_from_env 定义恰一处（消费在 seams*.cpp，本域禁止读，不锚）
        self.assertEqual(self.text.count(FUNC_SIG), 1, "R4: 本文件内解析点定义应恰 1 处")


if __name__ == "__main__":
    unittest.main(verbosity=2)
