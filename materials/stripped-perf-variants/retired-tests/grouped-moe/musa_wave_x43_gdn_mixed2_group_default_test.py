#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_GDN_MIXED2_GROUP 解析缺省合同（静态 + 编译真体求值）。

被测对象（只读）: features/grouped-moe/src/imma_repack.hip
  imma_musa_gdn_mixed2_group()，函数头现场第 19935 行，getenv 现场第 19937 行
  （行号仅记录于注释；断言以原文锚 + 平衡括号提取切片为准）。

当前锁定语义（待产品裁决，本域不改源码、不主张改 fail-closed）:
  未设/空 -> 1；精确单字符 "0"/"1"/"2"/"3"（含 v[1] == '\\0' 末尾校验）-> 对应整数；
  其余值 ("4","-1","01","10","abc"," 0") 静默回落 1。解析切片内 std::abort()==0、
  具名 fprintf 拒绝==0，此静默回落与末尾校验是当前语义，是否收紧为 fail-closed
  待产品裁决，列为已知缺口而非本域修复项。

分工（不冒充首锁）:
  - musa_wave_m10u12_packed_r3a_u3r8_test.py R1.1（约 :521-540）已有同组 12 例语义表，
    用 eval_int_env_lambda 符号求值；其变异体 M01 为「未设/空回落 1 改 3」、
    M03 为「尾回落 1 改 3」、M02 为 '"0"->1'。它没有本域要求的
    「回落 1 改 0」精确翻转、「删末尾校验」「删 "3" 分支」变异体，
    也没有 getenv/abort 计数基线与消费点锁定。故本域新建补缺口。
  - musa_wave_m10s4_gdn_o07_serp_seqs4_wor4_test.py（约 :768-823）仅静态存在性/
    守卫检查（env 串出现、serp G=1/2/3 发射、nb_wqkv 整除/ba 守卫），不锁数值语义，
    不算已锁。
  - 本域求值方式与 m10u12 区分：编译截取的真解析体为独立子进程 harness，
    每例一进程（解析体 static 缓存只初始化一次），setenv/unsetenv 后打印返回值。

与 HERD_MUSA_GDN_MEGA / HERD_MUSA_GDN_MEGA_FUSED / HERD_MUSA_GDN_SPLIT_V 无关，
禁止混写；它们有各自合同域。同形锚只限定在本解析函数切片内，
计数基线写死：全文 std::getenv("HERD_MUSA_GDN_MIXED2_GROUP") == 1（无裸 getenv 直读），
切片内 abort==0、fprintf==0，调用 const int grp 处出现 3 次、seqs4 int grp 处 1 次。

只锁当前数值语义（默认回落 1 + 精确单字符）与计数基线；不声称已验真机。
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
ENV_NAME = "HERD_MUSA_GDN_MIXED2_GROUP"
FN_NAME = "imma_musa_gdn_mixed2_group"

# 现场逐字锚（以 imma_repack.hip:19936-19946 为准；分行形式现场即如此写）
ANCHOR_FN_HEADER = "static inline int imma_musa_gdn_mixed2_group() noexcept {"
ANCHOR_GETENV = 'const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");'
ANCHOR_UNSET = "if (!v || !v[0]) return 1;"
ANCHOR_0 = "if (v[0] == '0' && v[1] == '\\0') return 0;"
ANCHOR_1 = "if (v[0] == '1' && v[1] == '\\0') return 1;"
ANCHOR_2 = "if (v[0] == '2' && v[1] == '\\0') return 2;"
ANCHOR_3 = "if (v[0] == '3' && v[1] == '\\0') return 3;"
ANCHOR_TAIL = "return 1;\n    }();"

SEMANTIC_TABLE: List[Tuple[Optional[str], int]] = [
    (None, 1), ("", 1), ("0", 0), ("1", 1), ("2", 2), ("3", 3),
    ("4", 1), ("-1", 1), ("01", 1), ("10", 1), ("abc", 1), (" 0", 1),
]


def extract_parse_slice(src: str) -> str:
    """平衡括号提取 imma_musa_gdn_mixed2_group() 定义原文切片。"""
    start = src.find(ANCHOR_FN_HEADER)
    if start < 0:
        return ""
    brace = src.find("{", start)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    return ""


def compile_harness(slice_src: str, tmpdir: str) -> Optional[str]:
    """把解析切片编进独立进程 harness；每例一进程避免 static 缓存跨例污染。"""
    if not slice_src:
        return None
    cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        return None
    main = [
        "#include <cstdlib>",
        "#include <cstdio>",
        slice_src,
        "int main(int argc, char** argv) {",
        f'    if (argc > 1) setenv("{ENV_NAME}", argv[1], 1);'
        f' else unsetenv("{ENV_NAME}");',
        f"    std::printf(\"%d\\n\", {FN_NAME}());",
        "    return 0;",
        "}",
        "",
    ]
    src_path = pathlib.Path(tmpdir) / "x43_grp_harness.cpp"
    exe_path = pathlib.Path(tmpdir) / "x43_grp_harness"
    src_path.write_text("\n".join(main))
    proc = subprocess.run(
        [cxx, "-std=gnu++17", "-O2", "-Wall", "-Wextra",
         str(src_path), "-o", str(exe_path)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        return None
    return str(exe_path)


def run_harness(exe: str, value: Optional[str]) -> int:
    args = [exe] if value is None else [exe, value]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"harness rc={proc.returncode}: {proc.stderr.strip()}")
    return int(proc.stdout.strip())


def eval_slice_cases(slice_src: str, cases: List[Tuple[Optional[str], int]]) -> List[str]:
    """编译并求值给定切片的用例，返回失败描述列表（变异评估器用）。"""
    failures: List[str] = []
    if not slice_src:
        return ["slice-empty: parse function missing"]
    with tempfile.TemporaryDirectory() as td:
        exe = compile_harness(slice_src, td)
        if exe is None:
            return ["harness-compile-failed"]
        for value, expected in cases:
            try:
                got = run_harness(exe, value)
            except Exception as exc:  # noqa: BLE001 - 评估器只关心判红与否
                failures.append(f"{value!r}: harness-error {exc}")
                continue
            if got != expected:
                failures.append(f"{value!r}: got {got}, expected {expected}")
    return failures


class TestGdnMixed2GroupDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = HIP.read_text(errors="replace")
        cls.slice_src = extract_parse_slice(cls.src)

    # ---- 规则 1: 解析函数存在与逐字锚 ------------------------------------
    def test_r1_parse_function_anchors(self) -> None:
        self.assertTrue(self.slice_src, "imma_musa_gdn_mixed2_group slice not extracted")
        for anchor in (ANCHOR_FN_HEADER, ANCHOR_GETENV, ANCHOR_UNSET,
                       ANCHOR_0, ANCHOR_1, ANCHOR_2, ANCHOR_3, ANCHOR_TAIL):
            self.assertIn(anchor, self.slice_src, f"missing anchor: {anchor!r}")

    # ---- 规则 2: 数值语义表（编译真解析体子进程） -------------------------
    def test_r2_semantic_table_compiled_true_body(self) -> None:
        failures = eval_slice_cases(self.slice_src, SEMANTIC_TABLE)
        self.assertEqual(failures, [], "semantic table mismatch: " + "; ".join(failures))

    # ---- 规则 3: 静默回落形态——切片内无 abort / 无具名拒绝 --------------
    def test_r3_silent_fallback_no_abort_no_named_reject(self) -> None:
        # 当前锁定语义：非法值静默回落 1；切片内 abort/fprintf 计数基线写死为 0。
        self.assertEqual(self.slice_src.count("std::abort"), 0,
                         "parse slice unexpectedly calls std::abort (fail-closed drift)")
        self.assertEqual(self.slice_src.count("std::fprintf"), 0,
                         "parse slice unexpectedly has named fprintf reject")

    # ---- 规则 4: 消费点与裸 getenv 计数基线 -----------------------------
    def test_r4_consumers_and_no_bare_getenv(self) -> None:
        src = self.src
        # 全文精确 env 的 getenv 恰 1 处（只在解析函数内），基线写死。
        self.assertEqual(src.count(f'std::getenv("{ENV_NAME}")'), 1)
        # 三个 serp launcher 以 const int grp 取值并 fail-closed 守卫（现场 19955/19989/20023）。
        self.assertEqual(src.count("const int grp = imma_musa_gdn_mixed2_group();"), 3)
        self.assertEqual(src.count("if (grp < 1 || grp > 3) return false;"), 3)
        # seqs4 消费点（现场 20500）：越界/非法回落 1 再逐级降 grp。
        # 行首精确锚以免被 3 处 "const int grp" 包含计数污染。
        self.assertEqual(src.count("\n    int grp = imma_musa_gdn_mixed2_group();"), 1)
        self.assertEqual(src.count("if (grp < 1 || grp > 3) grp = 1;"), 1)
        # G 路径发射模板存在（r1 launcher 内 G=1/2/3 分派；回落 1 走 <1> 路径）。
        for frag in ("imma_mixed2_gdn_conv_gates_serp_r1_kernel<1>",
                     "imma_mixed2_gdn_conv_gates_serp_r1_kernel<2>",
                     "imma_mixed2_gdn_conv_gates_serp_r1_kernel<3>",
                     "imma_mixed2_gdn_conv_gates_serp_r2_kernel<1>",
                     "imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1>",
                     "imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3>"):
            self.assertIn(frag, src, f"missing G-dispatch fragment: {frag}")

    # ---- 规则 5: 变异体（内存副本作用域限解析切片） ----------------------
    def _expect_killed(self, mutant_id: str, mutated: str,
                       cases: List[Tuple[Optional[str], int]]) -> None:
        failures = eval_slice_cases(mutated, cases)
        self.assertTrue(
            failures,
            f"{mutant_id} survived: evaluator green over cases {cases!r}",
        )

    def test_r5_mutant_flip_default_return1_to_return0(self) -> None:
        # 期望规则 ID: R2 semantic（unset/"" 期望 1，变异后得 0 判红）
        self.assertIn(ANCHOR_UNSET, self.slice_src)
        mutated = self.slice_src.replace(
            ANCHOR_UNSET, "if (!v || !v[0]) return 0;", 1)
        self._expect_killed("M1_FLIP_DEFAULT_1_TO_0", mutated, [(None, 1), ("", 1)])

    def test_r5_mutant_delete_terminator_checks(self) -> None:
        # 期望规则 ID: R2 semantic（删 v[1]=='\0' 后 "01" 由回落 1 变 0 判红）
        mutated = self.slice_src
        for digit in ("0", "1", "2", "3"):
            mutated = mutated.replace(
                f"v[0] == '{digit}' && v[1] == '\\0'", f"v[0] == '{digit}'")
        self.assertNotEqual(mutated, self.slice_src)
        self._expect_killed("M2_DELETE_TERMINATOR", mutated,
                            [("01", 1), ("10", 1), ("30", 1)])

    def test_r5_mutant_delete_branch_3(self) -> None:
        # 期望规则 ID: R2 semantic（删 "3" 分支后 "3" 由 3 变回落 1 判红）
        self.assertIn(ANCHOR_3, self.slice_src)
        mutated = self.slice_src.replace(ANCHOR_3 + "\n        ", "", 1)
        self._expect_killed("M3_DELETE_BRANCH_3", mutated, [("3", 3)])

    def test_r5_strip_negative_parse_function_removed(self) -> None:
        # 剥离负例：删解析函数后评估器必须判红（非空转）
        failures = eval_slice_cases("", SEMANTIC_TABLE)
        self.assertTrue(failures, "empty slice must be judged red")


if __name__ == "__main__":
    unittest.main(verbosity=2)
