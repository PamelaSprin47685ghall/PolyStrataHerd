#!/usr/bin/env python3
"""Wave X43 对抗性静态合同测试：HERD_MUSA_DETAIL 零站点缺省基线（现场实测）。

被测候选（只读，禁止改源码）：env 缺口清点 uncovered 项 `HERD_MUSA_DETAIL`。
现场锚复核结论（2026-12-17 本地实测，行号以 grep 为准）：

  * 带引号精确全名 `"HERD_MUSA_DETAIL"` 与裸名 `HERD_MUSA_DETAIL` 在
    features/grouped-moe/src（33 文件）、features/turboquant-kv/src（26 文件）、
    features/leapquant-v3/src（9 文件）、features/batch-copy-draft/src（5 文件）
    四目录命中数均为 0；四目录 `std::getenv("HERD_MUSA_DETAIL")` 计数均为 0。
  * features/ + modules 全量 `"HERD_..."` 字面枚举共 297 个唯一 env 名，
    无 `HERD_MUSA_DETAIL`，无任何含 `DET` 子串的 HERD_ 字面（近邻仅
    HERD_BFLA_TAIL / HERD_MUSA_DECOUPLE_MOE_COMBINE / HERD_MUSA_DENSE_* /
    HERD_MUSA_QSA_HOT_TAIL）；`HERD_DETAIL` 前缀变体同样零命中。
  * 大小写不敏感 `detail` 在四目录仅命中小写命名空间词
    （imma_gr_u4_asym.hpp `namespace detail`、saw4_prefill_detail、
    yarn::detail、leapquant::detail 等），无 env 字面。
  * 全仓（排除 third_party/build/.git）固定串 `HERD_MUSA_DETAIL` 零命中；
    `git log --all -S HERD_MUSA_DETAIL` 无历史；工作区 diff 无该名。
    字节全树遍历唯一 `DETAIL` 命中为 runtime tokenizer 数据
    （merges.txt `_DETAIL` 条目、vocab.json），与本 env 无关。
  * third_party/upstream 内精确名零命中（仅上游 docs/DETAILS.md 注释）。

因此现场不存在解析点、解析函数与消费点：无缺省语义可截取。
本文件按零站点基线写死（计数基线 == 0），语义表 12 项取值
（unset/""/"0"/"00"/"0x"/"1"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）
在现场全部无对应解析分支；R2 以「解析体提取必失败」逐项锁定，
并以三形态参考体（松散首字符 / 存在性 / 精确末尾校验）编译子进程
实测其语义表互不相同，证明未来若落地任一形态，本基线变异体
（注入各形态解析点）必判红，须同步改写本测试而非静默放行。

本测试只锁定当前语义：零解析点、零消费点、零具名拒绝（无解析切片
可含 abort/FATAL）、四目录精确 getenv 计数与 env 名全文计数基线；
不验真机，不主张收紧为 fail-closed，不主张新增/翻转该 env；
不验运行时行为。与同族 DETAIL 变体分工：现场穷举无同族变体存在，
本文件不混写任何 *_DETAIL / HERD_DETAIL* 其它 env；与相邻 env 合同
分工：HERD_MUSA_PROFILE_*、HERD_MUSA_*_TRACE/DEBUG 等相邻诊断开关
各自合同独立，本文件只读四目录 src 树计数 HERD_MUSA_DETAIL 精确名，
不读其解析切片。去重结论：四目录 tests 内精确名与解析函数名检索
零命中（仅通用变量名 detail/detail_str 与本 env 无关），无既有测试
同时断言缺省语义并含翻转变异体，故新建本文件。

变异体（内存副本、限注入点替换，逐个断言期望规则 ID）：
  M1 向 grouped 注入松散首字符解析点 -> R1_GROUPED_GETENV_COUNT
  M2 向 turboquant 注入存在性解析点 -> R1_TURBOQUANT_GETENV_COUNT
  M3 向 leapquant 注入精确末尾校验解析点 -> R1_LEAPQUANT_GETENV_COUNT
  M4 向 batch-copy 仅注入注释提及 -> R1_BATCHCOPY_NAME_COUNT 红且
     R1_BATCHCOPY_GETENV_COUNT 不红（注释与真解析点严格区分）
  M5 向 turboquant 注入、断言 grouped 规则不误报（逐目录归属）

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x43_herd_detail_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]

# 四目录 src 树（现场锚范围）；计数只限 src 树，不含 tests 文档自引用。
SRC_TREES: Dict[str, pathlib.Path] = {
    "GROUPED": ROOT / "features" / "grouped-moe" / "src",
    "TURBOQUANT": ROOT / "features" / "turboquant-kv" / "src",
    "LEAPQUANT": ROOT / "features" / "leapquant-v3" / "src",
    "BATCHCOPY": ROOT / "features" / "batch-copy-draft" / "src",
}

ENV_VAR = "HERD_MUSA_DETAIL"
GETENV_EXACT = 'std::getenv("HERD_MUSA_DETAIL")'

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x43_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 语义表 12 项取值（None=unset）。现场无解析体，此表仅用于参考形态对照与变异体区分。
SEMANTIC_VALUES: List[Tuple[str, Optional[str]]] = [
    ("UNSET", None),
    ("EMPTY", ""),
    ("ZERO", "0"),
    ("ZEROZERO", "00"),
    ("ZEROX", "0x"),
    ("ONE", "1"),
    ("TRAILING10", "10"),
    ("TRAILING1ABC", "1abc"),
    ("ABC", "abc"),
    ("SPACE1", " 1"),
    ("TRUEWORD", "true"),
    ("TWO", "2"),
]

# 三参考形态在 12 项取值表上的期望真值（仅参考体，非现场语义）：
# 松散首字符 v && v[0]=='1'：仅 "1"/"10"/"1abc" 为真。
# 精确形态 v && v[0]=='1' && v[1]=='\0'：仅 "1" 为真。
# 存在性 v != nullptr：除 unset 外全为真（含 "" 与 "0"）。
REF_LOOSE = {"ONE", "TRAILING10", "TRAILING1ABC"}
REF_EXACT = {"ONE"}
REF_EXISTENCE = {
    cid for cid, _ in SEMANTIC_VALUES if cid != "UNSET"
}

REFERENCE_FORMS: Dict[str, Tuple[str, set]] = {
    "LOOSE": (
        "const char* v = std::getenv(\"HERD_MUSA_DETAIL\");\n"
        "    return v && v[0] == '1';",
        REF_LOOSE,
    ),
    "EXACT": (
        "const char* v = std::getenv(\"HERD_MUSA_DETAIL\");\n"
        "    return v && v[0] == '1' && v[1] == '\\0';",
        REF_EXACT,
    ),
    "EXISTENCE": (
        "return std::getenv(\"HERD_MUSA_DETAIL\") != nullptr;",
        REF_EXISTENCE,
    ),
}


# ---------------------------------------------------------------------------
# 源码树装载与评估器（零站点基线 + 逐目录归属）
# ---------------------------------------------------------------------------

def load_trees() -> Dict[str, Dict[str, str]]:
    trees: Dict[str, Dict[str, str]] = {}
    for label, base in SRC_TREES.items():
        files: Dict[str, str] = {}
        for p in sorted(base.rglob("*")):
            if p.is_file():
                try:
                    files[str(p.relative_to(base))] = p.read_text(
                        errors="ignore")
                except OSError:
                    continue
        trees[label] = files
    return trees


def evaluate(trees: Dict[str, Dict[str, str]]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    total_getenv = 0
    total_name = 0
    env_files: List[str] = []

    for label in ("GROUPED", "TURBOQUANT", "LEAPQUANT", "BATCHCOPY"):
        files = trees.get(label, {})
        n_getenv = 0
        n_name = 0
        for rel, text in files.items():
            g = text.count(GETENV_EXACT)
            n = text.count(ENV_VAR)
            n_getenv += g
            n_name += n
            if n:
                env_files.append(f"{label}/{rel}")
        total_getenv += n_getenv
        total_name += n_name
        # R1: 逐目录计数基线写死 0（精确 getenv 与 env 名全文各一规则）
        if n_getenv != 0:
            errs.append((f"R1_{label}_GETENV_COUNT",
                         f"{label} getenv exact count={n_getenv} want 0 "
                         f"(zero-site baseline; a new parse point must "
                         f"rewrite this contract)"))
        if n_name != 0:
            errs.append((f"R1_{label}_NAME_COUNT",
                         f"{label} env name total count={n_name} want 0 "
                         f"(even comments mentioning the name turn red)"))

    if total_getenv != 0:
        errs.append(("R1_TOTAL_GETENV_COUNT",
                     f"total getenv exact count={total_getenv} want 0"))
    if total_name != 0:
        errs.append(("R1_TOTAL_NAME_COUNT",
                     f"total env name count={total_name} want 0"))

    # R2: 无解析体可截取。任一命中即同时证明解析体出现（与 R1 双锁）。
    if total_getenv == 0:
        pass  # 期望路径：提取失败即锁定语义（见 test_r2_*）
    else:
        errs.append(("R2_PARSE_BODY_PRESENT",
                     f"parse body now exists at {env_files}; zero-site "
                     f"baseline superseded, rewrite semantic table"))

    # R3: 非法值处理基线。无解析切片 => abort/具名拒绝计数基线为 0，
    # 且不存在含 env 名的文件可藏拒绝路径。
    if env_files:
        errs.append(("R3_NO_REJECTION_SLICE",
                     f"env mentioned in {env_files}; locked baseline has "
                     f"no parse slice and no named rejection"))
    return errs


def rule_ids(errs: List[Tuple[str, str]]) -> List[str]:
    return [r for r, _ in errs]


# ---------------------------------------------------------------------------
# 参考形态编译子进程（仅证三形态语义表互异，非现场断言）
# ---------------------------------------------------------------------------

def compile_reference(form_name: str, body: str) -> Tuple[Optional[pathlib.Path], str]:
    key = hashlib.sha256(f"{form_name}:{body}".encode()).hexdigest()[:16]
    exe = CACHE_DIR / f"x43_detail_ref_{form_name.lower()}_{key}"
    if exe.exists():
        return exe, ""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None, "no host C++ compiler"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        f"static bool detail_ref() {{\n    {body}\n}}\n"
        'int main() { std::printf("%d\\n", detail_ref() ? 1 : 0); return 0; }\n'
    )
    src = CACHE_DIR / f"x43_detail_ref_{form_name.lower()}_{key}.cpp"
    src.write_text(code)
    r = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe), str(src)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None, r.stderr[-2000:]
    return exe, ""


def run_reference_table(form_name: str) -> List[Tuple[str, str]]:
    body, expected_true = REFERENCE_FORMS[form_name]
    exe, err = compile_reference(form_name, body)
    if exe is None:
        return [(f"R2_REF_{form_name}_COMPILE", f"compile failed: {err}")]
    errs: List[Tuple[str, str]] = []
    for case_id, value in SEMANTIC_VALUES:
        env = dict(os.environ)
        env.pop(ENV_VAR, None)
        if value is not None:
            env[ENV_VAR] = value
        r = subprocess.run([str(exe)], capture_output=True, text=True,
                           env=env, timeout=10)
        want = "1" if case_id in expected_true else "0"
        if r.returncode != 0 or r.stdout.strip() != want:
            errs.append((f"R2_REF_{form_name}_SEMANTIC_{case_id}",
                         f"case {case_id}={value!r} rc={r.returncode} "
                         f"out={r.stdout.strip()!r} want {want}"))
    return errs


# ---------------------------------------------------------------------------
# 变异体注入（内存副本；注入锚为各树首个 .cpp 文件尾部，限注入点）
# ---------------------------------------------------------------------------

LOOSE_SNIPPET = (
    "\nstatic const bool herd_detail_probe_m1 = []() noexcept -> bool {\n"
    "    const char* v = std::getenv(\"HERD_MUSA_DETAIL\");\n"
    "    return v && v[0] == '1';\n}();\n"
)
EXISTENCE_SNIPPET = (
    "\nstatic const bool herd_detail_probe_m2 =\n"
    "    std::getenv(\"HERD_MUSA_DETAIL\") != nullptr;\n"
)
EXACT_SNIPPET = (
    "\nstatic const bool herd_detail_probe_m3 = []() noexcept -> bool {\n"
    "    const char* v = std::getenv(\"HERD_MUSA_DETAIL\");\n"
    "    return v && v[0] == '1' && v[1] == '\\0';\n}();\n"
)
COMMENT_SNIPPET = "\n// HERD_MUSA_DETAIL reserved (comment-only mutant)\n"


def inject(trees: Dict[str, Dict[str, str]], label: str,
           snippet: str) -> Dict[str, Dict[str, str]]:
    """深拷贝树字典后向 label 首个 .cpp 尾部注入 snippet（不触源文件）。"""
    mutant: Dict[str, Dict[str, str]] = {
        k: dict(v) for k, v in trees.items()
    }
    files = mutant[label]
    cpp_keys = sorted(k for k in files if k.endswith(".cpp"))
    assert cpp_keys, f"no .cpp anchor file in tree {label}"
    anchor = cpp_keys[0]
    files[anchor] = files[anchor] + snippet
    return mutant


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

class TestHerdDetailZeroSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.trees = load_trees()

    def test_r1_live_zero_counts_all_dirs(self) -> None:
        errs = evaluate(self.trees)
        self.assertEqual(errs, [], f"live zero-site baseline must pass: {errs}")

    def test_r1_per_dir_getenv_counts_written_dead(self) -> None:
        for label, files in self.trees.items():
            n_getenv = sum(t.count(GETENV_EXACT) for t in files.values())
            n_name = sum(t.count(ENV_VAR) for t in files.values())
            self.assertEqual(n_getenv, 0, f"{label} getenv count must be 0")
            self.assertEqual(n_name, 0, f"{label} env name count must be 0")

    def test_r2_no_parse_body_to_extract(self) -> None:
        # 12 项取值表无解析体可截取：提取结果必须为空（锁定语义=不存在）。
        for label, files in self.trees.items():
            for rel, text in files.items():
                self.assertNotIn(
                    GETENV_EXACT, text,
                    f"{label}/{rel} unexpectedly contains a parse point")

    def test_r2_reference_forms_semantics_distinct(self) -> None:
        # 参考形态编译实测（非现场断言）：三形态语义表须逐项合乎期望，
        # 且三表互不相同（TRAILING10 与 ZERO 区分用例各锁一种形态）。
        tables: Dict[str, set] = {}
        for form_name in ("LOOSE", "EXACT", "EXISTENCE"):
            errs = run_reference_table(form_name)
            self.assertEqual(errs, [], f"reference form {form_name}: {errs}")
            tables[form_name] = set(REFERENCE_FORMS[form_name][1])
        self.assertNotEqual(tables["LOOSE"], tables["EXACT"])
        self.assertNotEqual(tables["LOOSE"], tables["EXISTENCE"])
        self.assertNotEqual(tables["EXACT"], tables["EXISTENCE"])
        self.assertIn("TRAILING10", tables["LOOSE"])
        self.assertNotIn("TRAILING10", tables["EXACT"])
        self.assertIn("ZERO", tables["EXISTENCE"])
        self.assertNotIn("ZERO", tables["LOOSE"])

    # ---- 变异体：逐个须被期望规则 ID 杀死（内存副本、限注入点）----

    def test_m1_inject_loose_grouped_killed(self) -> None:
        m = inject(self.trees, "GROUPED", LOOSE_SNIPPET)
        errs = evaluate(m)
        ids = rule_ids(errs)
        self.assertIn("R1_GROUPED_GETENV_COUNT", ids, f"got {errs}")
        self.assertIn("R1_TOTAL_GETENV_COUNT", ids, f"got {errs}")
        self.assertIn("R2_PARSE_BODY_PRESENT", ids, f"got {errs}")

    def test_m2_inject_existence_turboquant_killed(self) -> None:
        m = inject(self.trees, "TURBOQUANT", EXISTENCE_SNIPPET)
        errs = evaluate(m)
        ids = rule_ids(errs)
        self.assertIn("R1_TURBOQUANT_GETENV_COUNT", ids, f"got {errs}")
        self.assertIn("R1_TOTAL_GETENV_COUNT", ids, f"got {errs}")

    def test_m3_inject_exact_leapquant_killed(self) -> None:
        m = inject(self.trees, "LEAPQUANT", EXACT_SNIPPET)
        errs = evaluate(m)
        ids = rule_ids(errs)
        self.assertIn("R1_LEAPQUANT_GETENV_COUNT", ids, f"got {errs}")
        self.assertIn("R1_TOTAL_GETENV_COUNT", ids, f"got {errs}")

    def test_m4_comment_only_batchcopy_name_red_getenv_clean(self) -> None:
        # 剥离/区分负例：仅注释提及须红在 NAME 规则、不得误红 GETENV 规则
        m = inject(self.trees, "BATCHCOPY", COMMENT_SNIPPET)
        errs = evaluate(m)
        ids = rule_ids(errs)
        self.assertIn("R1_BATCHCOPY_NAME_COUNT", ids, f"got {errs}")
        self.assertNotIn("R1_BATCHCOPY_GETENV_COUNT", ids,
                         f"comment-only must not fake a parse point: {errs}")
        self.assertNotIn("R1_TOTAL_GETENV_COUNT", ids, f"got {errs}")

    def test_m5_injection_attribution_no_cross_dir_false_positive(self) -> None:
        # 注入仅一目录时，另一目录规则不得误报（逐目录归属锁定）
        m = inject(self.trees, "TURBOQUANT", LOOSE_SNIPPET)
        ids = rule_ids(evaluate(m))
        self.assertNotIn("R1_GROUPED_GETENV_COUNT", ids, f"got {ids}")
        self.assertNotIn("R1_LEAPQUANT_GETENV_COUNT", ids, f"got {ids}")
        self.assertNotIn("R1_BATCHCOPY_GETENV_COUNT", ids, f"got {ids}")

    def test_live_tree_not_mutated_by_inject(self) -> None:
        # 注入只作用于内存副本：live 评估恒绿（防变异体污染源字典）
        _ = inject(self.trees, "GROUPED", LOOSE_SNIPPET)
        self.assertEqual(evaluate(self.trees), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
