#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_MUSA_QSA_FAST_TOPK 双解析站点语义（当前锁定语义）。

分工与边界（只锁当前语义，不主张收紧）：
  - 只锁 `features/turboquant-kv/src/seams_cuda.cpp` 中两处同名 lambda
    `static const bool qsa_fast_topk_on = []() noexcept -> bool { ... }();`
    的当前解析语义、缺省值、非法值处理与精确 env 读取计数基线；
    不验真机吞吐/质量，不主张改 fail-closed、不主张翻默认。
  - 现场判定形态（逐站复核，2026-12-17，行号以 grep 为准）：
        站点 1（FP16 稀疏支，getenv 在 :1592）与站点 2（SAW4 稀疏支，
        getenv 在 :1691）逻辑行逐字相同（仅缩进不同：站 1 为 12 空格、
        站 2 为 8 空格），均为精确 0|1 + 具名 abort 形态：
            const char* v = std::getenv("HERD_MUSA_QSA_FAST_TOPK");
            if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;
            if (v[0] == '0' && v[1] == '\\0') return false;
            std::fprintf(stderr,
                         "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK='%s' "
                         "(expected 0|1); refusing to guess\\n",
                         v);
            std::abort();
    即「默认 ON（含 unset/空串/精确 "1"），精确单字符 "0" OFF，其余一切
    值（"2"/"10"/"01"/"abc"/" 1"/"true"）具名 stderr 后 std::abort()」。
    两站无松散首字符、无静默回落：本表按现场 fail-closed 形态写死，
    非法值以退出信号 + 具名 stderr 断言。
  - 与兄弟开关无关、禁止混写：HERD_MUSA_QSA_FP16_KV、
    HERD_MUSA_QSA_5IN1、HERD_MUSA_QSA_HOT_TAIL 均不在本域；本测试对
    兄弟开关只做计数未被误杀的健全性锚（限本文件），语义表只覆盖
    FAST_TOPK 双站本身。消费窗口锚限定各解析切片之后，禁止全文
    replace 误杀兄弟开关。
  - 与既有覆盖分工（不冒充首锁）：`musa_wave_cdm15b_qsa_topk_cold16_test.py`
    的 `extract_env_parser_snippet` 以 `find` 只抽首个命中站点并校验其
    fail-closed 语义（:885 一带），翻转第二站点不会判红；其 M13 变异体
    也只作用于首站文本。本域补：双站点真源锚（逐站逐字形态+顺序）、
    双站分别编译的完整语义表、逐站翻转缺省/删尾随校验/删 abort 变异体、
    精确 getenv 计数基线（全文 2）与逐站消费点门控。

有序需求（CCT，保持先后；Algorithm G 轴：站点 {S1,S2} × env 形态
{unset,empty,exact0,exact1,other-single,multi-char,tail-padded,word}）：
  R1 双站点存在与计数：`std::getenv("HERD_MUSA_QSA_FAST_TOPK")` 在
     seams_cuda.cpp 全文恰 2 处（:1592、:1691），env 名全文恰 4 处
     （2 getenv + 2 具名 fprintf）；`static const bool qsa_fast_topk_on`
     与消费 `if (qsa_fast_topk_on)` 全文各恰 2 处。
  R2 逐字形态与顺序（逐站）：true 行、false 行、具名 fprintf（含变量名
     v 与 "(expected 0|1); refusing to guess"）、std::abort() 逐字在场
     且顺序 getenv < true 行 < false 行 < fprintf < abort；每站切片内
     getenv/fprintf/abort 各恰 1 次；两站逻辑行（去缩进）逐字一致。
  R3 编译语义表（两站分别编译截取真 lambda 体逐项实测）：
     unset/空/"1" -> 1，"0" -> 0，非法值 -> abort + 具名 stderr。
  R4 消费点门控（逐站限窗）：解析后 ON 走
     `q4_qsa_score_musa`/`q4_qsa_topk_musa`，OFF 回退既有
     `q4_qsa_score`/`q4_qsa_topk`。
  R5 变异体（内存副本、限解析切片，两站各测，至少 3 个须判红）：
     翻转缺省（true->false）、删尾随校验（v[1]=='\\0'）、删 abort；
     逐个断言评估器在区分用例判红并写期望规则 ID。
  R6 剥离负例：删任一站点（或双删）后评估器判红非空转。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_fast_topk_dual_default_test.py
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
ENV_NAME = "HERD_MUSA_QSA_FAST_TOPK"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_FAST_TOPK")'
SIG = "static const bool qsa_fast_topk_on"
# 现场行号基线（grep 复核：getenv 在 :1592 与 :1691）。
GETENV_LINES = (1592, 1691)

TRUE_LINE = "if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;"
FALSE_LINE = "if (v[0] == '0' && v[1] == '\\0') return false;"
FPRINTF_HEAD = "[herd-musa] invalid HERD_MUSA_QSA_FAST_TOPK='%s' "
FPRINTF_TAIL = "(expected 0|1); refusing to guess\\n"

# R3 语义表：(用例 ID, env 值[None=unset], 期望结果["1"/"0"/"abort"], 期望规则 ID)
# 判定形态 = 当前锁定语义「默认 ON，精确 "0" OFF，非法具名 abort」（双站同）。
SEMANTIC_TABLE = [
    ("unset", None, "1", "R_FAST_TOPK_DEFAULT_ON"),
    ("empty", "", "1", "R_FAST_TOPK_DEFAULT_ON"),
    ("exact_0", "0", "0", "R_FAST_TOPK_EXACT0_OFF"),
    ("exact_1", "1", "1", "R_FAST_TOPK_EXACT1_ON"),
    ("single_2", "2", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
    ("long_10", "10", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
    ("tail_01", "01", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
    ("word_abc", "abc", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
    ("space_1", " 1", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
    ("word_true", "true", "abort", "R_FAST_TOPK_FAIL_CLOSED_ABORT"),
]

# R5 变异体：(ID, 站点序号, 期望规则 ID, 区分用例 ID)。变异只作用于该站切片副本。
MUTANTS = [
    ("M1_flip_default_S1", 0, "R_FAST_TOPK_DEFAULT_ON", "unset"),
    ("M1_flip_default_S2", 1, "R_FAST_TOPK_DEFAULT_ON", "unset"),
    ("M2_drop_tail_check_S1", 0, "R_FAST_TOPK_FAIL_CLOSED_ABORT", "long_10"),
    ("M2_drop_tail_check_S2", 1, "R_FAST_TOPK_FAIL_CLOSED_ABORT", "long_10"),
    ("M3_drop_abort_S1", 0, "R_FAST_TOPK_FAIL_CLOSED_ABORT", "single_2"),
    ("M3_drop_abort_S2", 1, "R_FAST_TOPK_FAIL_CLOSED_ABORT", "single_2"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read() -> str:
    return SEAMS_CUDA.read_text(encoding="utf-8", errors="replace")


def _line_of(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def _extract_sites(src: str):
    """按出现顺序截取全部 `static const bool qsa_fast_topk_on = []...{...}();` 切片。

    返回 [(签名位, 切片全文, lambda 体内文), ...]；花括号平衡，缺失即空表。
    """
    sites = []
    pos = 0
    while True:
        idx = src.find(SIG, pos)
        if idx < 0:
            break
        brace = src.find("{", idx)
        if brace < 0:
            break
        depth = 0
        end = -1
        for i in range(brace, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end < 0:
            break
        tail = src[end:end + 3]
        if tail != "();":
            raise AssertionError(
                f"FAST_TOPK SITE MALFORMED at line {_line_of(src, idx)}: "
                f"lambda tail {tail!r} != '();'"
            )
        sites.append((idx, src[idx:end + 3], src[brace + 1:end - 1]))
        pos = end + 3
    return sites


def _norm_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("FAST_TOPK HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _build(body: str) -> pathlib.Path:
    """把截取的真 lambda 体拼进最小 harness 编译（缓存于临时目录）。"""
    global _tmpdir_obj
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="fast_topk_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    src_p = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    src_p.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + "static bool test_env_fn() noexcept {\n" + body + "\n}\n"
        + "int main(){ std::printf(\"%d\\n\", test_env_fn()?1:0); return 0; }\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O2", "-w", str(src_p), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"FAST_TOPK HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None) -> str:
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        out = proc.stdout.strip()
        n = proc.returncode
        if out not in ("0", "1"):
            return f"bad_output:{out!r}"
        return out
    # 非法值须具名 abort：非零退出（信号）且 stderr 含具名诊断。
    diag = f"[herd-musa] invalid {ENV_NAME}="
    if diag in proc.stderr and "(expected 0|1); refusing to guess" in proc.stderr:
        return "abort"
    return f"abort_no_diag:rc={proc.returncode} stderr={proc.stderr[:300]!r}"


def _evaluate(body: str) -> dict[str, str]:
    exe = _build(body)
    return {cid: _run_case(exe, val) for cid, val, _exp, _rule in SEMANTIC_TABLE}


class TestFastTopkDualAnchors(unittest.TestCase):
    """R1, R2, R4：双站点计数、逐字形态与顺序、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.sites = _extract_sites(cls.src)

    def test_r1_dual_sites_and_full_counts(self) -> None:
        self.assertEqual(len(self.sites), 2,
                         "R_FAST_TOPK_COUNT: 解析站点须恰 2 处（:1592/:1691）")
        self.assertEqual(self.src.count(GETENV_ANCHOR), 2,
                         "R_FAST_TOPK_COUNT: getenv 全文须恰 2 处（限本文件基线）")
        self.assertEqual(self.src.count(ENV_NAME), 4,
                         "R_FAST_TOPK_COUNT: env 名全文须恰 4 处（2 getenv + 2 具名 fprintf）")
        self.assertEqual(self.src.count(SIG), 2,
                         "R_FAST_TOPK_COUNT: static const bool qsa_fast_topk_on 须恰 2 处")
        self.assertEqual(self.src.count("if (qsa_fast_topk_on)"), 2,
                         "R_FAST_TOPK_CONSUMER_COUNT: 消费比较须恰 2 处")
        for (idx, _full, _body), want_line in zip(self.sites, GETENV_LINES):
            seg = self.src[idx:idx + 2000]
            gpos = seg.index(GETENV_ANCHOR)
            self.assertEqual(_line_of(self.src, idx + gpos), want_line,
                             f"R_FAST_TOPK_SITE_LINE: getenv 行须为 :{want_line}")
            line_txt = self.src.splitlines()[want_line - 1].strip()
            self.assertEqual(line_txt, f'const char* v = {GETENV_ANCHOR};')

    def test_r2_verbatim_forms_and_order_per_site(self) -> None:
        for si, (_idx, full, body) in enumerate(self.sites):
            with self.subTest(site=si + 1):
                self.assertIn(GETENV_ANCHOR, body)
                self.assertIn(TRUE_LINE, body,
                              "R_FAST_TOPK_DEFAULT_ON: true 行须逐字在场（含 v[1]=='\\0'）")
                self.assertIn(FALSE_LINE, body,
                              "R_FAST_TOPK_EXACT0_OFF: false 行须逐字在场（含 v[1]=='\\0'）")
                self.assertIn(FPRINTF_HEAD, body,
                              "R_FAST_TOPK_FAIL_CLOSED_ABORT: 具名 fprintf 头须逐字在场")
                self.assertIn(FPRINTF_TAIL, body,
                              "R_FAST_TOPK_FAIL_CLOSED_ABORT: 具名 fprintf 尾须逐字在场")
                self.assertEqual(body.count(GETENV_ANCHOR), 1,
                                 "R_FAST_TOPK_COUNT: 每站 getenv 恰 1 次")
                self.assertEqual(body.count("std::fprintf(stderr,"), 1,
                                 "R_FAST_TOPK_FAIL_CLOSED_ABORT: 每站 fprintf 恰 1 次")
                self.assertEqual(body.count("std::abort();"), 1,
                                 "R_FAST_TOPK_FAIL_CLOSED_ABORT: 每站 abort 恰 1 次")
                order = [body.index(a) for a in
                         (GETENV_ANCHOR, TRUE_LINE, FALSE_LINE, "std::fprintf(stderr,", "std::abort();")]
                self.assertEqual(order, sorted(order),
                                 "R_FAST_TOPK_FAIL_CLOSED_ABORT: 顺序须 getenv<true<false<fprintf<abort")
                self.assertIn("v);", full, "具名 fprintf 须带变量名 v 收尾")

    def test_r2b_two_sites_same_logic_form(self) -> None:
        # 现场形态：两站逻辑行逐字一致，仅缩进不同 —— 去缩进后须全等。
        self.assertEqual(_norm_lines(self.sites[0][1]), _norm_lines(self.sites[1][1]),
                         "R_FAST_TOPK_DUAL_FORM: 双站逻辑形态须一致（缩进差异除外）")

    def test_r4_consumer_gate_per_site_window(self) -> None:
        # 站 1 消费窗：站 1 切片尾 -> 站 2 签名之前；站 2 消费窗：站 2 切片尾 -> +3000 字符。
        w1 = self.src[self.sites[0][0] + len(self.sites[0][1]):self.sites[1][0]]
        w2 = self.src[self.sites[1][0] + len(self.sites[1][1]):
                      self.sites[1][0] + len(self.sites[1][1]) + 3000]
        for si, w in enumerate((w1, w2)):
            with self.subTest(site=si + 1):
                self.assertIn("if (qsa_fast_topk_on)", w,
                              "R_FAST_TOPK_CONSUMER: 消费比较须在该站切片之后")
                self.assertIn("q4_qsa_score_musa(", w,
                              "R_FAST_TOPK_CONSUMER: ON 支须调 q4_qsa_score_musa")
                self.assertIn("q4_qsa_topk_musa(", w,
                              "R_FAST_TOPK_CONSUMER: ON 支须调 q4_qsa_topk_musa")
                self.assertIn("q4_qsa_score(", w,
                              "R_FAST_TOPK_CONSUMER: OFF 支须回退 q4_qsa_score")
                self.assertIn("q4_qsa_topk(", w,
                              "R_FAST_TOPK_CONSUMER: OFF 支须回退 q4_qsa_topk")
                # 窗内不得混入兄弟开关解析（禁止全文锚误杀/混写）。
                self.assertNotIn('std::getenv("HERD_MUSA_QSA_FP16_KV")', w)
                self.assertNotIn('std::getenv("HERD_MUSA_QSA_5IN1")', w)

    def test_r8_sibling_counts_not_collateral(self) -> None:
        # 健全性锚：兄弟开关计数基线未被波及（限本文件写死）。
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_FP16_KV")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_5IN1")'), 4)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_HOT_TAIL")'), 1)


class TestFastTopkDualCompiled(unittest.TestCase):
    """R3, R5, R6：双站编译语义表 + 逐站变异体 + 剥离负例（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.sites = _extract_sites(cls.src)

    def test_r3_semantic_table_per_site(self) -> None:
        for si, (_idx, _full, body) in enumerate(self.sites):
            with self.subTest(site=si + 1):
                got = _evaluate(body)
                for cid, _val, expected, rule in SEMANTIC_TABLE:
                    self.assertEqual(
                        got[cid], expected,
                        f"{rule} VIOLATED site={si + 1} case={cid}: "
                        f"expected {expected!r}, got {got[cid]!r}",
                    )

    def test_r5_mutants_killed_per_site(self) -> None:
        expected_by_case = {cid: exp for cid, _v, exp, _r in SEMANTIC_TABLE}
        for mid, si, rule, distinguish in MUTANTS:
            with self.subTest(mutant=mid):
                body = self.sites[si][2]
                if mid.startswith("M1_"):
                    mutated = body.replace(TRUE_LINE, TRUE_LINE.replace(
                        "return true;", "return false;"), 1)
                elif mid.startswith("M2_"):
                    mutated = body.replace(
                        "(v[0] == '1' && v[1] == '\\0')", "(v[0] == '1')", 1)
                else:  # M3 删 abort 分支（以 return true 替代，合法分支变异）
                    mutated = body.replace("std::abort();", "return true;", 1)
                self.assertNotEqual(mutated, body,
                                    f"{mid}: 变异体为空转（切片副本未改变）")
                got = _evaluate(mutated)
                self.assertNotEqual(
                    got[distinguish], expected_by_case[distinguish],
                    f"{rule} VIOLATED: 变异体 {mid} 未在区分用例 {distinguish} "
                    f"判红（got={got[distinguish]!r}，期望 {expected_by_case[distinguish]!r}）",
                )

    def test_r6_strip_one_or_both_sites_red(self) -> None:
        # 剥离负例：删任一站点后站点数必 != 2（评估器判红非空转，含双删）。
        for si in (0, 1):
            with self.subTest(stripped_site=si + 1):
                idx, full, _body = self.sites[si]
                stripped = self.src[:idx] + self.src[idx + len(full):]
                self.assertEqual(len(_extract_sites(stripped)), 1,
                                 f"R_FAST_TOPK_COUNT: 删站点 {si + 1} 后须只剩 1 站并判红")
                self.assertEqual(stripped.count(GETENV_ANCHOR), 1)
        both = self.src
        for idx, full, _body in sorted(self.sites, key=lambda s: -s[0]):
            both = both[:idx] + both[idx + len(full):]
        self.assertEqual(_extract_sites(both), [],
                         "R_FAST_TOPK_COUNT: 双删后须 0 站并判红（非空转）")
        self.assertEqual(both.count(GETENV_ANCHOR), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
