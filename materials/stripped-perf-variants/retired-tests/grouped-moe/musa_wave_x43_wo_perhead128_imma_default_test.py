#!/usr/bin/env python3
"""Wave X43 独立对抗静态合同测试: HERD_MUSA_WO_PERHEAD128_IMMA 解析缺省语义。

被测对象 (现场复核, features/grouped-moe/src/imma_u4_experts.hip):
  - 解析函数 imma_musa_wo_perhead128_imma_enabled @:4807
      const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128_IMMA");       (:4809)
      if (!v || !v[0] || (v[0] == '0' && v[1] == '\\0')) return false;    (缺省行, 逐字锚)
      if (v[0] == '1' && v[1] == '\\0') return true;                        (精确 "1", 含末尾校验)
      其余: 具名 fprintf(含 env 名) + std::abort()                        (fail-closed)
    判定形态为当前锁定语义: strict 默认 OFF (unset/""/"0"->false, "1"->true,
    "2"/"true"/"01"/"10"/" 1"/"1abc" 以 abort 非法项计, 非松散首字符判定)。
  - 消费点 @:24028 imma_u4_dense_decode_perhead128 内
      if (imma_musa_wo_perhead128_imma_enabled()) -> 原生 IMMA 核
        imma_u4_c64_perhead128_souter_imma_n8_kernel<R> 后 return true;
      #endif 后 false 回退既有路径 (slc_direct / 256cta_rN __dp4a 核)。

计数基线 (现场冻结, 本域写死; 变更须先复核源码再同步本测试):
  - getenv("HERD_MUSA_WO_PERHEAD128_IMMA") 全文件精确出现 == 1 次 (仅解析函数内,
    无裸直读绕过解析)
  - imma_musa_wo_perhead128_imma_enabled 全文件 == 2 次 (定义 1 + 消费点 1)
  说明: 全文 env 名共 4 行 (解析 getenv 1 + fprintf 具名 1 + 注释 2 @:23563/:24027),
  本测试只锁精确 getenv 计数与函数名计数, 切片内锚限定解析函数内, 禁止全文
  replace 误杀兄弟开关。

分工与边界:
  - 本域补: 解析缺省语义表 (unset/""/"0"/"1"/"2"/"true"/"01"/"10"/" 1"/"1abc")、
    翻转缺省变异体、计数基线与消费点门控锚; 不冒充派发首锁。
    复核后结论: tests/ 内此前无任何文件提及 HERD_MUSA_WO_PERHEAD128_IMMA 或
    imma_musa_wo_perhead128_imma_enabled (grep 空), 故不存在已锁覆盖可去重,
    本测试为该解析语义的首次独立锁定。
  - 与既有 musa_wave_x4_perhead128_wo_test.py 的分工: 该文件锁的是 seams_qwen4.cpp
    中宿主门控旧开关 HERD_MUSA_WO_PERHEAD128 (无 _IMMA 后缀, 另一文件另一函数),
    与本域 imma_u4_experts.hip 内原生 IMMA 开关完全独立, 禁止混写。
  - 与同文件 HERD_MUSA_GDN_SCALE_128CTA (另一解析函数, @:25284) 及
    HERD_MUSA_WO_SLC_DIRECT 均独立, 禁止混写; 计数只数精确 env 名。
  - 静态合同只锁当前默认 false 与现场判定形态; 不验真机, 不主张翻转默认。
    历史注记 (台账, 非本测试裁决): 该原生 IMMA 核注释记 whole-segment fmaf
    累加或与 dp4a 核差数 ULP, ELF VGPR 74-76 未压悬崖内, 故保持默认 OFF。
  - 只读 imma_u4_experts.hip 本文件; 不读 seams.cpp (他域编辑中); 不改实现源码;
    不连远端; 不派子域。
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ENV_KEY = "HERD_MUSA_WO_PERHEAD128_IMMA"
FN_NAME = "imma_musa_wo_perhead128_imma_enabled"
CONSUMER_FN = "imma_u4_dense_decode_perhead128"

# 现场逐字锚 (strip_comments 后函数切片内须逐字命中; '\0' 为源码字符字面量)
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_WO_PERHEAD128_IMMA")'
ANCHOR_DEFAULT = "if (!v || !v[0] || (v[0] == '0' && v[1] == '\\0')) return false;"
ANCHOR_ONE = "if (v[0] == '1' && v[1] == '\\0') return true;"
ANCHOR_ABORT = "std::abort();"

# 计数基线 (现场复核): 精确 getenv == 1, 解析函数名全文件 == 2
BASELINE_GETENV_COUNT = 1
BASELINE_FN_OCCURRENCES = 2

# 语义表: (标签, env 值或 None=unset, 期望) 期望 True/"TRUE", 否则 False 或 "ABORT"
# 判定形态为当前锁定语义 (strict fail-closed): 非法长值/空空格一律 abort。
SEMANTIC_TABLE: List[Tuple[str, Optional[str], object]] = [
    ("unset", None, False),
    ("empty", "", False),
    ("zero", "0", False),
    ("one", "1", True),
    ("invalid_2", "2", "ABORT"),
    ("invalid_true", "true", "ABORT"),
    ("invalid_01", "01", "ABORT"),
    ("invalid_10", "10", "ABORT"),
    ("invalid_space1", " 1", "ABORT"),
    ("invalid_1abc", "1abc", "ABORT"),
    ("invalid_1space", "1 ", "ABORT"),
]


# =============================================================================
# 源码解析工具 (自包含, 结构同既有默认测试范式但只服务本域)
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


def mask_source(src: str) -> str:
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
            continue
        if c in ('"', "'"):
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\":
                    out[i] = " "
                    if i + 1 < n:
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == q:
                    out[i] = " "
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, oc: str = "{", cc: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == oc:
            depth += 1
        elif src[i] == cc:
            depth -= 1
            if depth == 0:
                return i
    return -1


def find_body_spans(src: str, name: str) -> List[Tuple[int, int]]:
    masked = mask_source(src)
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", masked):
        paren = masked.find("(", m.start())
        if paren < 0:
            continue
        pclose = find_matching(masked, paren, "(", ")")
        if pclose < 0:
            continue
        j = pclose + 1
        while j < len(masked) and masked[j].isspace():
            j += 1
        matched = True
        while matched and j < len(masked):
            matched = False
            qm = re.match(r"(?:const|noexcept|override|final|volatile)\b", masked[j:])
            if qm:
                j += qm.end()
                while j < len(masked) and masked[j].isspace():
                    j += 1
                if j < len(masked) and masked[j] == "(":
                    c2 = find_matching(masked, j, "(", ")")
                    if c2 > 0:
                        j = c2 + 1
                        while j < len(masked) and masked[j].isspace():
                            j += 1
                matched = True
        if j < len(masked) and masked[j] == "{":
            bend = find_matching(masked, j, "{", "}")
            if bend > 0:
                spans.append((j, bend))
    return spans


def extract_decl_clean(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    spans = find_body_spans(clean, name)
    if not spans:
        return None
    bo, bc = spans[0]
    matches = list(re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean[:bo]))
    if not matches:
        return None
    name_start = matches[-1].start()
    start = clean.rfind("\n", 0, name_start) + 1
    while start > 0:
        prev_end = start - 1
        prev_start = clean.rfind("\n", 0, prev_end) + 1
        prev_line = clean[prev_start:prev_end].strip()
        if prev_line.startswith(("template", "__global__", "__device__", "inline",
                                 "static", "__forceinline__", "__launch_bounds__")):
            start = prev_start
            continue
        break
    return clean[start : bc + 1]


def fn_slice_offsets(src: str, name: str) -> Optional[Tuple[int, int, int, int]]:
    clean = strip_comments(src)
    spans = find_body_spans(clean, name)
    if not spans:
        return None
    bo, bc = spans[0]
    matches = list(re.finditer(r"\b" + re.escape(name) + r"\s*\(", clean[:bo]))
    if not matches:
        return None
    start = clean.rfind("\n", 0, matches[-1].start()) + 1
    while start > 0:
        prev_end = start - 1
        prev_start = clean.rfind("\n", 0, prev_end) + 1
        prev_line = clean[prev_start:prev_end].strip()
        if prev_line.startswith(("template", "__global__", "__device__", "inline",
                                 "static", "__forceinline__", "__launch_bounds__")):
            start = prev_start
            continue
        break
    return (start, bo, bc, bc + 1)


# =============================================================================
# CCT 评估器: 编译截取的真解析体, 语义表逐项子进程 (退出信号为据)
# =============================================================================

def compile_probe(fn_src: str, td: pathlib.Path) -> Optional[Tuple[pathlib.Path, str]]:
    cpp = td / "probe.cpp"
    exe = td / "probe"
    cpp.write_text(
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
        + fn_src
        + f"\nint main() {{\n    bool r = {FN_NAME}();\n"
        '    std::printf("%s\\n", r ? "TRUE" : "FALSE");\n'
        "    return r ? 0 : 1;\n}\n"
    )
    p = subprocess.run(["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stderr[:600]
    return exe, ""


def run_one(exe: pathlib.Path, value: Optional[str]) -> Tuple[int, str, str]:
    env = os.environ.copy()
    env.pop(ENV_KEY, None)
    if value is not None:
        env[ENV_KEY] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr


def evaluate_semantics(fn_src: Optional[str]) -> List[str]:
    """返回命中的规则 ID 列表; 空 = 全绿。规则 ID 供变异体区分断言。"""
    if fn_src is None or FN_NAME not in fn_src:
        return ["RULE_FN_MISSING"]
    errs: List[str] = []
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        built = compile_probe(fn_src, td)
        if built[0] is None:
            return ["RULE_COMPILE_FAILED"]
        exe = built[0]
        for label, value, want in SEMANTIC_TABLE:
            rc, out, errcaged = run_one(exe, value)
            if want == "ABORT":
                aborted = rc == -signal.SIGABRT or rc == 134
                if not aborted:
                    errs.append(f"RULE_INVALID_NOT_ABORTED[{label}]")
                elif ENV_KEY not in errcaged:
                    errs.append(f"RULE_INVALID_NO_NAMED_STDERR[{label}]")
            elif want is True:
                if rc != 0 or out != "TRUE":
                    errs.append(f"RULE_ONE_NOT_TRUE[{label}]")
            else:
                if rc != 1 or out != "FALSE":
                    # "0" 子项单列以便与翻转缺省变异体区分
                    if label == "zero":
                        errs.append("RULE_ZERO_NOT_FALSE[zero]")
                    else:
                        errs.append(f"RULE_DEFAULT_NOT_FALSE[{label}]")
    return errs


# =============================================================================
# 变异体 (内存副本, 作用域限解析函数切片)
# =============================================================================

def mutate_flip_default(fn_src: str) -> Optional[str]:
    """M1: 缺省行 return false -> return true (unset/""/"0" 整行翻转)。"""
    if "return false;" not in fn_src:
        return None
    return fn_src.replace("return false;", "return true;", 1)


def mutate_delete_abort(fn_src: str) -> Optional[str]:
    """M2: 删非法值 abort 分支 (abort -> return true)。"""
    if ANCHOR_ABORT not in fn_src:
        return None
    return fn_src.replace(ANCHOR_ABORT, "return true;", 1)


def mutate_one_mapping(fn_src: str) -> Optional[str]:
    """M3: "1" 映射改判 '9' (v[0] == '1' -> v[0] == '9')。"""
    old = "v[0] == '1'"
    if old not in fn_src:
        return None
    return fn_src.replace(old, "v[0] == '9'", 1)


def mutate_drop_trailing_check(fn_src: str) -> Optional[str]:
    """M4: 删 "1" 分支末尾校验 (&& v[1] == '\\0'), 使 "10"/"1abc" 变 true。

    与 M2 区分: M4 只放行以 '1' 开头的长值 (invalid_10/invalid_1abc),
    "2"/"true"/"01"/" 1" 仍 abort; M2 一概放行全部非法项。
    """
    old = "if (v[0] == '1' && v[1] == '\\0') return true;"
    new = "if (v[0] == '1') return true;"
    if old not in fn_src:
        return None
    return fn_src.replace(old, new, 1)


def mutate_zero_subbranch(fn_src: str) -> Optional[str]:
    """M5: 剥离 "0" 子条件 (子项加 && false), 使 "0" 落入 abort 分支。

    与 M1 区分: M1 同时翻转 unset/""/"0"; M5 只影响 "0", unset/"" 仍 FALSE。
    """
    old = "(v[0] == '0' && v[1] == '\\0')"
    new = "(v[0] == '0' && v[1] == '\\0' && false)"
    if old not in fn_src:
        return None
    return fn_src.replace(old, new, 1)


# =============================================================================
# 测试
# =============================================================================

class TestWaveX43WoPerhead128ImmaDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.raw)
        cls.fn_src = extract_decl_clean(cls.raw, FN_NAME)
        cls.consumer_src = extract_decl_clean(cls.raw, CONSUMER_FN)

    # --- R1: 解析函数存在 + 逐字锚 + fprintf/abort 顺序 + 计数基线 ---
    def test_r1_parse_fn_anchors_order_and_counts(self) -> None:
        self.assertIsNotNone(self.fn_src, "RULE_FN_MISSING: 解析函数缺失")
        fn = self.fn_src or ""
        self.assertIn(ANCHOR_GETENV, fn, "getenv 锚未命中解析函数切片")
        self.assertIn(ANCHOR_DEFAULT, fn, "缺省行锚未逐字命中 (现场形态变更须复核)")
        self.assertIn(ANCHOR_ONE, fn, '精确 "1" 行锚未逐字命中 (含 v[1] 末尾校验)')
        self.assertIn(ANCHOR_ABORT, fn, "abort 锚未命中")
        self.assertIn("std::fprintf(stderr,", fn, "具名 fprintf 锚未命中")
        self.assertIn(f"invalid {ENV_KEY}=", fn, "fprintf 须具名含 env 名")

        # 顺序: 缺省行 < "1" 行 < 具名 fprintf < std::abort()
        i_def = fn.index(ANCHOR_DEFAULT)
        i_one = fn.index(ANCHOR_ONE)
        i_fmt = fn.index("std::fprintf(stderr,")
        i_abort = fn.index(ANCHOR_ABORT)
        self.assertLess(i_def, i_one, "判定顺序漂移: 缺省行须在 \"1\" 行之前")
        self.assertLess(i_one, i_fmt, "判定顺序漂移: \"1\" 行须在 fprintf 之前")
        self.assertLess(i_fmt, i_abort, "判定顺序漂移: 具名 fprintf 须在 abort 之前")

        # 计数基线: 精确 env 名的 getenv 全文件 == 1 (无裸直读绕过解析)
        n_getenv = len(re.findall(r'getenv\(\s*"HERD_MUSA_WO_PERHEAD128_IMMA"\s*\)', self.clean))
        self.assertEqual(n_getenv, BASELINE_GETENV_COUNT,
                         f"getenv 精确 env 计数基线漂移: got {n_getenv} want {BASELINE_GETENV_COUNT}")
        n_fn = len(re.findall(r"\b" + re.escape(FN_NAME) + r"\b", self.clean))
        self.assertEqual(n_fn, BASELINE_FN_OCCURRENCES,
                         f"解析函数名计数基线漂移: got {n_fn} want {BASELINE_FN_OCCURRENCES}")

        # 独立性哨兵: 本切片不得混入兄弟开关 (GDN_SCALE / WO_PERHEAD128 宿主门控),
        # 切片锚只认精确 env 名; 兄弟 env 名全文出现形态不计入本域基线。
        self.assertNotIn("HERD_MUSA_GDN_SCALE_128CTA", fn,
                         "解析切片混入 HERD_MUSA_GDN_SCALE_128CTA (兄弟开关混写)")
        self.assertNotIn('getenv("HERD_MUSA_WO_PERHEAD128")', fn,
                         "解析切片混入旧开关 HERD_MUSA_WO_PERHEAD128 (兄弟开关混写)")

    # --- R2: 语义表 CCT (真解析体子进程逐项实测) ---
    def test_r2_semantic_table_cct(self) -> None:
        errs = evaluate_semantics(self.fn_src)
        self.assertEqual(errs, [], f"语义表未全绿: {errs}")

    # --- R3: 消费点门控 (true 走原生 IMMA 核, false 回退既有 256cta 路径) ---
    def test_r3_consumer_gate(self) -> None:
        self.assertIsNotNone(self.consumer_src, "消费函数切片缺失")
        cons = self.consumer_src or ""
        gate = "if (" + FN_NAME + "())"
        self.assertEqual(cons.count(gate), 1, "消费点门控须恰出现一次")
        i_gate = cons.index(gate)
        tail = cons[i_gate:]
        i_imma = tail.index("imma_u4_c64_perhead128_souter_imma_n8_kernel")
        i_ret = tail.index("return true;", i_imma)
        self.assertLess(i_imma, i_ret, "IMMA 分发须在门控内且其后 return true")
        # false 回退既有 __dp4a 路径: 门控之后仍有 256cta_rN 核分发 (else 链)。
        # Wave X44 修4: 默认回退统一 <4> 模板(取消 rows<=2 -> <2>), 与
        # rows>=2 的 <4> 路径同模板, 消除 n=1/2 与 rows>=3 的模板不对称。
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<4>", tail,
                      "false 回退既有 256cta_rN<4> 路径锚未命中")

    # --- R4: 变异体须被杀 (5 个 + 剥离负例, 逐个断言期望规则 ID) ---
    def test_r4_mutants_killed(self) -> None:
        fn = self.fn_src
        self.assertIsNotNone(fn)
        self.assertEqual(evaluate_semantics(fn), [], "原文评估器须全绿 (变异杀伤前提)")

        # M1 翻转缺省
        m1 = mutate_flip_default(fn or "")
        self.assertIsNotNone(m1, "M1 应用失败")
        errs1 = evaluate_semantics(m1)
        self.assertTrue(any(e.startswith("RULE_DEFAULT_NOT_FALSE") for e in errs1),
                        f"M1 翻转缺省未被杀 (期望 RULE_DEFAULT_NOT_FALSE): {errs1}")

        # M2 删 abort 分支
        m2 = mutate_delete_abort(fn or "")
        self.assertIsNotNone(m2, "M2 应用失败")
        errs2 = evaluate_semantics(m2)
        self.assertTrue(any(e.startswith("RULE_INVALID_NOT_ABORTED") for e in errs2),
                        f"M2 删 abort 未被杀 (期望 RULE_INVALID_NOT_ABORTED): {errs2}")

        # M3 "1" 映射改判 '9'
        m3 = mutate_one_mapping(fn or "")
        self.assertIsNotNone(m3, "M3 应用失败")
        errs3 = evaluate_semantics(m3)
        self.assertTrue(any(e.startswith("RULE_ONE_NOT_TRUE") for e in errs3),
                        f"M3 映射变异未被杀 (期望 RULE_ONE_NOT_TRUE): {errs3}")

        # M4 删 "1" 末尾校验: 长值放行, 与 M2 区分 (M2 放行全部非法项)
        m4 = mutate_drop_trailing_check(fn or "")
        self.assertIsNotNone(m4, "M4 应用失败")
        errs4 = evaluate_semantics(m4)
        self.assertTrue(any(e == "RULE_INVALID_NOT_ABORTED[invalid_10]" for e in errs4),
                        f"M4 删末尾校验未被杀 (期望 invalid_10): {errs4}")
        self.assertFalse(any(e == "RULE_INVALID_NOT_ABORTED[invalid_2]" for e in errs4),
                         f"M4 与 M2 未区分 (M4 误伤 invalid_2): {errs4}")

        # M5 "0" 子分支独立剥离 (区分用例: zero)
        m5 = mutate_zero_subbranch(fn or "")
        self.assertIsNotNone(m5, "M5 应用失败")
        errs5 = evaluate_semantics(m5)
        self.assertTrue(any(e.startswith("RULE_ZERO_NOT_FALSE") for e in errs5),
                        f"M5 zero 子分支未被杀 (期望 RULE_ZERO_NOT_FALSE): {errs5}")
        self.assertFalse(any(e.startswith("RULE_DEFAULT_NOT_FALSE") for e in errs5),
                         f"M5 与 M1 未区分 (M5 误伤缺省项): {errs5}")

        # M6 剥离负例: 删解析函数后评估器判红 (非空转)
        self.assertEqual(evaluate_semantics(None), ["RULE_FN_MISSING"])
        stripped_full = self.clean
        offs = fn_slice_offsets(self.raw, FN_NAME)
        self.assertIsNotNone(offs, "剥离定位失败")
        if offs is not None:
            s0, _bo, _bc, e0 = offs
            mutated_full = stripped_full[:s0] + stripped_full[e0:]
            self.assertIsNone(extract_decl_clean(mutated_full, FN_NAME),
                              "剥离变异后解析函数仍可提取 (剥离无效)")


if __name__ == "__main__":
    unittest.main()
