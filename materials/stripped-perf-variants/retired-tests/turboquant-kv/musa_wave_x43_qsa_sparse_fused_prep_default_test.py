#!/usr/bin/env python3
"""Wave X43：HERD_MUSA_QSA_SPARSE_FUSED_PREP 三站点缺省语义锁定（只读静态合同，无真机）。

分工与边界（本域只做下列事情）：
  只锁当前语义——``features/turboquant-kv/src/seams_cuda.cpp`` 三个解析站点
  （q4attn / herd_q4_drw2_prep_pair / herd_q4_drw2b_prep_all，变量同名
  ``qsa_sparse_fused_prep_on``）缺省 ON、仅精确 ``"0"`` 关的逐字形态，
  及逐站编译实测语义表、getenv 精确计数基线与逐站 abort 计数基线。
  三站点形态经现场复核完全一致（同为 ``return !(v && v[0] == '0' && v[1] ==
  '\\0');``，无 abort、无数值模式），故逐站同表锁定。

  当前判定形态为「松散」：未设 / 空串 / ``"00"`` / ``"0x"`` / ``"01"`` / ``"1*"`` /
  ``"abc"`` / ``" 1"`` / ``"true"`` / ``"2"`` 一律 ON，仅精确 ``"0"`` 关；
  非法值不 abort、不具名拒绝，计数基线逐站 abort=0。是否收紧为
  fail-closed（或翻转缺省）待产品裁决——本域只如实锁定现状，不修复、不主张。
  注：任务书宽松预设把 ``"00"``/``"0x"`` 写为 OFF，但现场含末尾校验
  ``v[1] == '\\0'``，逐站编译实测为 ON，本测试按实测锁定并在此注明修正。

  不验真机；与 HERD_MUSA_QSA_5IN1（已由 x43_qsa_5in1_default_test 四站
  合同结算）/ HERD_MUSA_QSA_FAST_TOPK / HERD_MUSA_QSA_FP16_KV 的开关语义
  无关（兄弟计数仅作防全文 replace 误杀的健全性锚，变异一律限本域三站
  解析切片）。与 cdm13c 单站点（q4attn）执行级路由覆盖分工：本域补三站
  解析语义表、逐站翻转变异体与计数基线，不冒充首锁。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_sparse_fused_prep_default_test.py
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_PATH = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
ENV_NAME = "HERD_MUSA_QSA_SPARSE_FUSED_PREP"
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP");'
RETURN_LINE = r"return !(v && v[0] == '0' && v[1] == '\0');"
GETENV_TOKEN = 'std::getenv("HERD_MUSA_QSA_SPARSE_FUSED_PREP")'

# 三站点现场基线（行号以 2026-12-17 grep 为准）：站点 -> (函数, 变量名, getenv 行, 首消费行)
SITES: Dict[int, Dict[str, object]] = {
    1: {"func": "q4attn", "var": "qsa_sparse_fused_prep_on",
        "getenv_line": 2639, "consume_lines": (2643,)},
    2: {"func": "herd_q4_drw2_prep_pair", "var": "qsa_sparse_fused_prep_on",
        "getenv_line": 4041, "consume_lines": (4045,)},
    3: {"func": "herd_q4_drw2b_prep_all", "var": "qsa_sparse_fused_prep_on",
        "getenv_line": 4198, "consume_lines": (4229,)},
}
# 兄弟开关精确 getenv 计数（全文锁定，仅防本域 replace 误杀；语义不在本域）
SIBLING_COUNTS = {
    'std::getenv("HERD_MUSA_QSA_5IN1")': 4,
    'std::getenv("HERD_MUSA_QSA_FAST_TOPK")': 2,
    'std::getenv("HERD_MUSA_QSA_FP16_KV")': 1,
}

# (用例 ID, env 值（None=unset）, 期望 ON?) —— 松散锁定语义，逐站同表（00/0x 经实测为 ON）
SEMANTIC_TABLE: List[Tuple[str, Optional[str], bool]] = [
    ("unset", None, True),
    ("empty", "", True),
    ("zero", "0", False),
    ("zero_zero", "00", True),
    ("zero_x", "0x", True),
    ("one", "1", True),
    ("one_zero", "10", True),
    ("zero_one", "01", True),
    ("abc", "abc", True),
    ("space_one", " 1", True),
    ("true_word", "true", True),
    ("two", "2", True),
]


def _read_lines() -> List[str]:
    return SRC_PATH.read_text(encoding="utf-8").splitlines()


def _blocks(lines: List[str]) -> List[Dict[str, object]]:
    """按精确 getenv 行序提取三解析块：decl(i-1) / getenv(i) / return(i+1) / close(i+2)。"""
    out: List[Dict[str, object]] = []
    decl_re = re.compile(r"static const bool (\w+) = \[\] \{")
    for idx, line in enumerate(lines):
        if line.strip() != GETENV_LINE:
            continue
        decl = lines[idx - 1] if idx >= 1 else ""
        m = decl_re.search(decl)
        out.append({
            "getenv_idx": idx,                       # 0-based
            "getenv_line": idx + 1,                  # 1-based
            "var": m.group(1) if m else None,
            "decl_strip": decl.strip(),
            "getenv_strip": line.strip(),
            "return_strip": lines[idx + 1].strip() if idx + 1 < len(lines) else "",
            "close_strip": lines[idx + 2].strip() if idx + 2 < len(lines) else "",
            "raw": "\n".join(lines[max(0, idx - 1): idx + 3]),
        })
    return out


def _consume_lines(lines: List[str], blocks: List[Dict[str, object]], site: int) -> List[int]:
    """站点窗口（本块 decl 行 .. 下一站点 decl 行-1 或 EOF）内变量出现行（1-based，排除 decl）。"""
    blk = blocks[site - 1]
    start = int(blk["getenv_idx"])          # decl 为 idx-1，其下一行起算；从 decl 行号-1 起亦可
    end = int(blocks[site]["getenv_idx"]) if site < len(blocks) else len(lines)
    var = str(blk["var"])
    pat = re.compile(rf"\b{re.escape(var)}\b")
    found: List[int] = []
    for j in range(max(0, start - 1), end):
        if j == int(blk["getenv_idx"]) - 1:
            continue
        if pat.search(lines[j]):
            found.append(j + 1)
    return found


def evaluate_structure(src: str) -> List[str]:
    """结构评定器：返回规则 ID 列表（空=通过）。供 live 与内存变异副本共用。"""
    errs: List[str] = []
    lines = src.splitlines()
    if src.count(GETENV_TOKEN) != 3:
        errs.append("R_COUNT_GETENV")
    blocks = _blocks(lines)
    if len(blocks) != 3:
        errs.append("R_BLOCKS_3")
        return errs
    for site in (1, 2, 3):
        blk = blocks[site - 1]
        exp_var = SITES[site]["var"]
        if blk["var"] != exp_var:
            errs.append(f"R_VAR_S{site}")
        if blk["getenv_strip"] != GETENV_LINE:
            errs.append(f"R_GETENV_S{site}")
        if blk["return_strip"] != RETURN_LINE:
            errs.append(f"R_RETURN_S{site}")
        if blk["close_strip"] != "}();":
            errs.append(f"R_CLOSE_S{site}")
        if "abort" in str(blk["raw"]) or "exit(" in str(blk["raw"]):
            errs.append(f"R_ABORT_S{site}")
        if blk["getenv_line"] != SITES[site]["getenv_line"]:
            errs.append(f"R_LINE_S{site}")
        consumed = _consume_lines(lines, blocks, site)
        for ln in SITES[site]["consume_lines"]:  # type: ignore[arg-type]
            if ln not in consumed:
                errs.append(f"R_CONSUME_S{site}@{ln}")
    return errs


def _harness_source(blk: Dict[str, object]) -> str:
    return (
        "#include <cstdlib>\n#include <cstdio>\n"
        "static bool probe() {\n"
        f"    {blk['getenv_strip']}\n"
        f"    {blk['return_strip']}\n"
        "}\n"
        "int main(){ std::printf(\"%d\\n\", probe() ? 1 : 0); return 0; }\n"
    )


def _compile_harness(src_text: str, tag: str) -> pathlib.Path:
    d = pathlib.Path(tempfile.mkdtemp(prefix=f"x43spf_{tag}_"))
    cxx = d / "probe.cpp"
    exe = d / "probe"
    cxx.write_text(src_text, encoding="utf-8")
    proc = subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
                           "-Werror", str(cxx), "-o", str(exe)],
                          capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AssertionError(f"harness compile failed ({tag}): {proc.stderr.strip()}")
    return exe


def semantic_errors(blocks: List[Dict[str, object]], exes: Dict[int, pathlib.Path]) -> List[str]:
    """逐站点编译截取真解析体，按语义表逐项实测；不一致记 R_SEM_S<站>_<用例>。"""
    errs: List[str] = []
    for site in (1, 2, 3):
        for cid, val, expected_on in SEMANTIC_TABLE:
            env = dict(os.environ)
            env.pop(ENV_NAME, None)
            if val is not None:
                env[ENV_NAME] = val
            proc = subprocess.run([str(exes[site])], env=env,
                                  capture_output=True, text=True, timeout=15)
            got = proc.stdout.strip()
            want = "1" if expected_on else "0"
            if proc.returncode != 0 or got != want:
                errs.append(f"R_SEM_S{site}_{cid}")
    return errs


class TestSparseFusedPrepStructure(unittest.TestCase):
    """R1-R4：三站点逐字形态 / 行号 / 消费门控 / 计数基线（含兄弟防误杀）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_PATH.read_text(encoding="utf-8")
        cls.lines = cls.src.splitlines()
        cls.blocks = _blocks(cls.lines)

    def test_r1_three_sites_verbatim(self) -> None:
        self.assertEqual(evaluate_structure(self.src), [])
        self.assertEqual(len(self.blocks), 3)
        for site in (1, 2, 3):
            blk = self.blocks[site - 1]
            self.assertEqual(blk["var"], SITES[site]["var"], f"S{site} var")
            self.assertEqual(blk["getenv_line"], SITES[site]["getenv_line"], f"S{site} line")
            self.assertEqual(blk["return_strip"], RETURN_LINE, f"S{site} return")

    def test_r2_getenv_count_baseline(self) -> None:
        # 精确 env 字符串 getenv 全文计数写死基线（限本文件）
        self.assertEqual(self.src.count(GETENV_TOKEN), 3)

    def test_r3_no_abort_baseline(self) -> None:
        # 松散站：逐块 abort/exit 计数基线为 0（非法值静默 ON，非 fail-closed）
        for site in (1, 2, 3):
            raw = str(self.blocks[site - 1]["raw"])
            self.assertNotIn("abort", raw, f"S{site}")
            self.assertNotIn("exit(", raw, f"S{site}")

    def test_r4_consume_gates(self) -> None:
        # ON 走 sparse fused prep、OFF 回退既有 prep：逐站窗口内消费行锁定（见 SITES.consume_lines）
        for site in (1, 2, 3):
            got = _consume_lines(self.lines, self.blocks, site)
            for ln in SITES[site]["consume_lines"]:  # type: ignore[arg-type]
                self.assertIn(ln, got, f"S{site}@{ln}")

    def test_r4b_sibling_counts_not_collateral(self) -> None:
        for tok, n in SIBLING_COUNTS.items():
            self.assertEqual(self.src.count(tok), n, tok)


class TestSparseFusedPrepCompiledSemantics(unittest.TestCase):
    """R5：编译三站点真解析体，12 值语义表逐站实测（松散锁定语义）。"""

    exes: Dict[int, pathlib.Path] = {}

    @classmethod
    def setUpClass(cls) -> None:
        blocks = _blocks(_read_lines())
        assert len(blocks) == 3, f"expected 3 blocks, got {len(blocks)}"
        for site in (1, 2, 3):
            cls.exes[site] = _compile_harness(_harness_source(blocks[site - 1]), f"s{site}")

    def test_r5_semantic_table_all_sites(self) -> None:
        blocks = _blocks(_read_lines())
        self.assertEqual(semantic_errors(blocks, self.exes), [])


class TestSparseFusedPrepMutants(unittest.TestCase):
    """R6：变异体须被杀（内存副本、限切片；逐个断言规则 ID）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_PATH.read_text(encoding="utf-8")
        cls.lines = cls.src.splitlines()

    def _replace_site_return(self, site: int, new_return: str) -> str:
        lines = list(self.lines)
        gi = int(_blocks(lines)[site - 1]["getenv_idx"])
        lines[gi + 1] = new_return
        return "\n".join(lines) + "\n"

    def _strip_site(self, mut_src: str, site: int) -> str:
        """剥离一站点：四行块替换为常量 true（去 getenv），其余不动。"""
        lines = mut_src.splitlines()
        blk = _blocks(lines)[site - 1]
        gi = int(blk["getenv_idx"])
        lines[gi - 1: gi + 3] = [f'    static const bool {blk["var"]} = true;']
        return "\n".join(lines) + "\n"

    def test_m1_flip_default_first_and_last_site(self) -> None:
        # 翻转缺省 ON->OFF：return !(...) -> return (...)。
        # 抽样理由：三站形态逐字相同且已由 R5 逐站编译证同值，翻转变异取
        # 首站 S1（q4attn，函数级首站）与末站 S3（herd_q4_drw2b_prep_all，
        # 函数级末站）各测一次即可覆盖「首/尾两端」对称性，中站 S2 已由
        # R_RETURN_S2 结构锚 + R5 语义表锁定；unset/"" 须由 ON 翻为 OFF，
        # 对应 R_SEM_S<站>_unset 判红（见断言）。
        orig = RETURN_LINE
        flipped = orig.replace("return !(", "return (")
        self.assertNotEqual(flipped, orig)
        for site in (1, 3):
            mut = self._replace_site_return(site, flipped)
            errs = evaluate_structure(mut)
            self.assertIn(f"R_RETURN_S{site}", errs, f"S{site}")
            mblocks = _blocks(mut.splitlines())
            exe = _compile_harness(_harness_source(mblocks[site - 1]), f"flip{site}")
            env = dict(os.environ); env.pop(ENV_NAME, None)
            proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
            # unset 期望 ON(1)，翻转后实测 0 -> 对应 R_SEM_S<site>_unset 判红
            self.assertEqual(proc.stdout.strip(), "0", f"S{site} unset flipped")

    def _mutate_return_all(self, new_return: str) -> str:
        """仅改三解析块 return 行（限切片，禁止全文 replace 误杀 5IN1 兄弟开关）。"""
        lines = list(self.lines)
        for blk in _blocks(lines):
            lines[int(blk["getenv_idx"]) + 1] = new_return
        return "\n".join(lines) + "\n"

    def test_m2_first_char_flip(self) -> None:
        # 改首字符判定 '0'->'1'：区分用例 "0"（期望 OFF）与 "1"（期望 ON）同步翻转。
        new_ret = RETURN_LINE.replace("'0'", "'1'")
        mut = self._mutate_return_all(new_ret)
        mblocks = _blocks(mut.splitlines())
        self.assertEqual(sum(b["return_strip"] == new_ret for b in mblocks), 3)
        errs = evaluate_structure(mut)
        for site in (1, 2, 3):
            self.assertIn(f"R_RETURN_S{site}", errs, f"S{site}")
        exe = _compile_harness(_harness_source(mblocks[0]), "firstchar")
        for val, want in (("0", "1"), ("1", "0")):
            env = dict(os.environ); env[ENV_NAME] = val
            proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.stdout.strip(), want, f"val={val!r}")

    def test_m3_tail_check_removed(self) -> None:
        # 现场含末尾校验 v[1]=='\0'（精确 "0" 才关）；变异删除之 -> 长值 "00" 由 ON 翻 OFF。
        # 区分用例："00"（期望 ON）。按现场形态删除末尾校验，三站点各以限切片替换。
        new_ret = RETURN_LINE.replace(r" && v[1] == '\0'", "")
        mut = self._mutate_return_all(new_ret)
        mblocks = _blocks(mut.splitlines())
        self.assertEqual(sum(b["return_strip"] == new_ret for b in mblocks), 3)
        errs = evaluate_structure(mut)
        for site in (1, 2, 3):
            self.assertIn(f"R_RETURN_S{site}", errs, f"S{site}")
        exe = _compile_harness(_harness_source(mblocks[1]), "notail")
        env = dict(os.environ); env[ENV_NAME] = "00"
        proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.stdout.strip(), "0")  # "00" 被误判 OFF

    def test_m4_strip_single_site_red(self) -> None:
        # 剥离负例：删首站或末站任一站点 -> R_COUNT_GETENV（只剩 2）+ R_BLOCKS_3
        for site in (1, 3):
            errs = evaluate_structure(self._strip_site(self.src, site))
            self.assertIn("R_COUNT_GETENV", errs, f"S{site}")
            self.assertIn("R_BLOCKS_3", errs, f"S{site}")

    def test_m5_strip_all_sites_red(self) -> None:
        mut = self.src
        for site in (3, 2, 1):
            mut = self._strip_site(mut, site)
        errs = evaluate_structure(mut)
        self.assertIn("R_COUNT_GETENV", errs)
        self.assertIn("R_BLOCKS_3", errs)
        self.assertEqual(mut.count(GETENV_TOKEN), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
