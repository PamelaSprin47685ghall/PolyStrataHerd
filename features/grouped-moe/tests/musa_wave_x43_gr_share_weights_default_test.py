#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：``HERD_MUSA_GR_SHARE_WEIGHTS`` 三站点首字符语义静态锁定。

被测对象（只读）：``features/grouped-moe/src/imma_repack.hip`` 内
``std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS")`` 的恰 3 处解析点（现场基线 3，
见 ``test_01``；现场字面与候选名一致，无前缀变体）：

- 站点 S1（``imma_repack.hip:16987``，``imma_gr_fused_norm_down_and_up_gate_mean``
  内 ``share_weights`` lambda）：``return !v || v[0] != '0';``
- 站点 S2（``imma_repack.hip:18688``，
  ``imma_gr_r16_single_launch_norm_down_and_up_gate_mean`` 内同名 lambda）：同上。
- 站点 S3（``imma_repack.hip:19541``，
  ``imma_gr_r8_imma_norm_down_and_up_gate_mean`` 内的非 lambda 门控）：
  ``if (share_v && share_v[0] == '0') return false;``（S3 无结果变量，
  仅以早退实现同一开关，故语义值表统一记为「允许走 GR 权重共享路径」）。

判定形态为当前锁定语义：**存在性 + 首字符判据**（与严格整串开关不同）。
三站点均无 ``v[1]`` 末尾校验、无 ``fprintf``/``abort`` fail-closed：
仅首字符为 ``'0'`` 时关；未设、空串（``v[0]=='\\0'``）与一切其他首字符
（``"1"``、``"10"``、``"1abc"``、``"abc"``、``" 1"``、``"true"``、``"2"``）
一律开；以 ``'0'`` 开头的 ``"00"``/``"0x"`` 亦关。本测试只锁当前语义、
非法值回落形态与计数基线；不验真机、不主张收紧或翻默认。

与相邻合同分工（互不混写、互不锚定对方 env）：

- ``HERD_MUSA_GR_FUSE_FINISH``（已结算，
  ``musa_wave_x43_gr_fuse_finish_default_test.py``）：严格整串
  ``v[0]=='0'/'1' && v[1]=='\\0'`` + 具名 ``FATAL`` + ``abort``，
  本文件不锚定其解析体；
- ``HERD_MUSA_GR_R8_IMMA_FUSE_FINISH``（默认 0，
  ``musa_wave_x39_gr_r8_imma_test.py``）：独立开关，本文件仅在
  ``test_03`` 以子串防护断言三切片不含该名。

前置去重结论（2026-12-17 现场带引号精确全名检索
``features/grouped-moe/tests/``，排除其他 ``GR_*`` 命中，逐文件定性）：
无同时锁定三站点缺省 + 12 值全语义表且含翻转缺省变异体的既有测试，
故新建：

- ``musa_wave_m6a_gr_weight_sharing_test.py``（:1030 一带）：对 S1 函数
  切片用 240 字符窗正则断言「默认 ON」（拒绝 ``v && v[0]=='1'`` 形态、
  要求 ``!v || v[0] != '0'`` 或等价形态），变异体 M19
  （``return !(v && v[0] == '0')`` -> ``return v && v[0] == '1'``，
  :2336 一带）锁的是等价旧形态而非现场字面；不覆盖 S2/S3 站点、
  计数基线与 ``""``/``"00"``/``"0x"``/``"10"``/``"1abc"``/``" 1"`` 逐项
  编译语义，故不算已锁；
- ``musa_wave_x39_gr_r8_imma_test.py``（:78/:2692/:2865）：``ENV_SHARE``
  仅作托管 env 清单成员与一条 reject 案 ``{ENV_SHARE: "0"}``，不锁缺省；
- ``musa_wave_n10_o20_gr_r2_exact_test.py``（:28/:622）：仅以
  ``SHARE_ENV='1'`` 置位运行，不锁其余取值语义；
- ``musa_wave_x3_inplace_r_and_route_test.py``（:1172）、
  ``musa_wave_cdm9g_gr_fuse_finish_test.py``（:1605）：仅 env ``pop``
  清单提及；``musa_wave_m10s1_r4b_decouple_moe_and_step4_test.py``
  （:1543）：测试内嵌 dispatch 副本字面，非被测源码扫描。

边界：禁区已核——三解析点均在 ``imma_repack.hip``
（``seams.cpp`` / ``imma_u4_experts.hip`` 带引号精确名 0 命中），
本文件只读 ``imma_repack.hip``。盘点来源：env 缺口盘点弱项。
"""

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe" / "src" / "imma_repack.hip"
ENV_NAME = "HERD_MUSA_GR_SHARE_WEIGHTS"
ENV_EXACT = 'std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS")'
LAMBDA_DECL = "static const bool share_weights = []() noexcept -> bool {"
LAMBDA_RETURN = "return !v || v[0] != '0';"
GATE_LINE = "if (share_v && share_v[0] == '0') return false;"

TEXT = HIP.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(ENV_EXACT), TEXT)]


def _find_from(marker, start=0):
    p = TEXT.find(marker, start)
    return p


F1 = "bool imma_gr_fused_norm_down_and_up_gate_mean("
F_SINGLE = "bool imma_gr_singlepass_norm_down_and_up_gate_mean("
F2 = "bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean("
F3 = "bool imma_gr_r8_imma_norm_down_and_up_gate_mean("
P_F1 = TEXT.find(F1)
P_SINGLE = TEXT.find(F_SINGLE)
P_F2 = TEXT.find(F2)
P_F3 = TEXT.find(F3)
P_F3DECL = TEXT.find(F3, OFFS[2]) if len(OFFS) == 3 else -1

# (env 值, 规则名后缀, 期望「开」): 首字符判据 —— 仅首字符 '0' 关。
CASES = [
    (None, "UNSET", True),
    ("", "EMPTY", True),
    ("0", "ZERO", False),
    ("00", "ZEROZERO", False),
    ("0x", "ZEROX", False),
    ("1", "ONE", True),
    ("10", "TEN", True),
    ("1abc", "ONEABC", True),
    ("abc", "ABC", True),
    (" 1", "SPACEONE", True),
    ("true", "TRUE", True),
    ("2", "TWO", True),
]

CACHE = Path(tempfile.gettempdir()) / "herd_qa_x43_gr_share_weights_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def _lambda_slice(off):
    start = TEXT.rfind("static const bool share_weights", 0, off)
    end = TEXT.find("}();", off) + len("}();")
    return TEXT[start:end]


def _gate_slice(off):
    start = TEXT.rfind("const char* share_v", 0, off)
    line_end = TEXT.find("return false;", off) + len("return false;")
    end = TEXT.find("\n", line_end) + 1
    return TEXT[start:end]


def slices():
    assert len(OFFS) == 3, f"getenv 基线应为 3，现场 {len(OFFS)}"
    return [_lambda_slice(OFFS[0]), _lambda_slice(OFFS[1]), _gate_slice(OFFS[2])]


class _EnvStr:
    """非空 C 字符串指针的 Python 替身：恒真（指针非空）、v[0]/v[1] 按 C 语义。"""

    def __init__(self, s):
        self._s = s

    def __bool__(self):
        return True

    def __getitem__(self, i):
        if i == 0:
            return self._s[0] if self._s else "\0"
        if i == 1:
            return self._s[1] if len(self._s) > 1 else "\0"
        raise IndexError(i)


def _lambda_value(expr, env):
    """按切片内 return 表达式字面求值；空指针解引用记为 "UB"。"""
    expr_py = expr.replace("||", " or ").replace("&&", " and ")
    expr_py = re.sub(r"!(?!=)", "not ", expr_py)
    val = None if env is None else _EnvStr(env)
    try:
        return bool(eval(expr_py, {"__builtins__": {}}, {"v": val}))
    except Exception:
        return "UB"


def _eval_lambda(s, tag):
    errs = []
    if s.count(ENV_EXACT) != 1:
        errs.append(f"{tag}_GETENV_COUNT")
    if LAMBDA_DECL not in s:
        errs.append(f"{tag}_DECL_MISSING")
    m = re.search(r"return\s+(.+?);", s, re.S)
    expr = m.group(1).strip() if m else ""
    null_safe = bool(re.search(r"!\s*v\s*\|\|", expr)) or expr.startswith("!(")
    if not null_safe:
        errs.append(f"{tag}_NULLGUARD_MISSING")
    if not re.search(r"v\[0\]\s*!=\s*'0'", expr):
        errs.append(f"{tag}_OPEN_COND_MISSING")
    if "v[1]" in s:
        errs.append(f"{tag}_UNEXPECTED_ENDCHECK")
    for env, name, want in CASES:
        got = _lambda_value(expr, env) if expr else "UB"
        if got != want:
            errs.append(f"{tag}_SEM_{name}")
    return errs


def _eval_gate(s, tag):
    """S3 门控静态评估：结果为「允许走共享路径」（门控不早退）。"""
    errs = []
    if s.count(ENV_EXACT) != 1:
        errs.append(f"{tag}_GETENV_COUNT")
    if GATE_LINE not in s.rstrip("\n"):
        errs.append(f"{tag}_GATE_ANCHOR_MISSING")
    null_guard = "share_v &&" in s
    if not null_guard:
        errs.append(f"{tag}_NULLGUARD_MISSING")
    if "share_v[1]" in s:
        errs.append(f"{tag}_UNEXPECTED_ENDCHECK")
    eq0 = "share_v[0] == '0'" in s
    ne0 = "share_v[0] != '0'" in s
    if not (eq0 or ne0):
        errs.append(f"{tag}_FIRSTCHAR_MISSING")

    def gate_value(env):
        if env is None:
            # 无判空守卫时对空指针读 share_v[0] 即 UB（与 C++ 短路缺失同义）。
            return True if null_guard else "UB"
        if "share_v[1]" in s:  # 严格化形态：仅整串 "0" 才早退
            fires = env == "0"
        elif eq0:
            fires = bool(env) and env[0] == "0"
        elif ne0:
            fires = bool(env) and env[0] != "0"
        else:
            return "UB"
        return not fires

    for env, name, want in CASES:
        if gate_value(env) != want:
            errs.append(f"{tag}_SEM_{name}")
    return errs


def _eval(s, tag, kind):
    return _eval_lambda(s, tag) if kind == "lambda" else _eval_gate(s, tag)


def _compile(cpp_src, tag):
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    exe = CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    src_path = CACHE / f"{tag}_{digest}.cpp"
    tmp = CACHE / f".tmp_{tag}_{digest}_{os.getpid()}"
    src_path.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror=return-type",
         str(src_path), "-o", str(tmp)],
        text=True, capture_output=True)
    if res.returncode != 0:
        raise AssertionError(f"g++ failed for {tag}:\n{res.stderr}\n--- {src_path} ---")
    tmp.replace(exe)
    return exe


def _lambda_probe(s):
    return ("#include <cstdio>\n#include <cstdlib>\n" + s
            + '\nint main() { std::printf("%d\\n", share_weights ? 1 : 0); return 0; }\n')


def _gate_probe(s):
    return ("#include <cstdio>\n#include <cstdlib>\n"
            + "static bool parse_gate() {\n" + s
            + "    return true;\n}\n"
            + 'int main() { std::printf("%d\\n", parse_gate() ? 1 : 0); return 0; }\n')


class GrShareWeightsDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1, cls.s2, cls.s3 = slices()
        cls.probe_s1 = _compile(_lambda_probe(cls.s1), "x43grsw_lam_s1")
        cls.probe_s2 = _compile(_lambda_probe(cls.s2), "x43grsw_lam_s2")
        cls.probe_s3 = _compile(_gate_probe(cls.s3), "x43grsw_gate_s3")

    def _run(self, exe, env_val):
        env = os.environ.copy()
        env.pop(ENV_NAME, None)
        if env_val is not None:
            env[ENV_NAME] = env_val
        return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)

    def _check_probe(self, exe, tag):
        for env, name, want in CASES:
            p = self._run(exe, env)
            self.assertEqual(p.returncode, 0, f"{tag} env={env!r}: {p.stderr}")
            self.assertEqual(p.stdout.strip(), "1" if want else "0",
                             f"{tag} env={env!r} 期望 {want}")
            self.assertEqual(p.stderr, "", f"{tag} env={env!r} 不应有 fail-closed 输出")

    def test_01_total_getenv_count_baseline3(self):
        # 基线 3 写死：带引号精确全名计数（限被测文件 imma_repack.hip）。
        self.assertEqual(TEXT.count(ENV_EXACT), 3)
        self.assertEqual(TEXT.count(f'"{ENV_NAME}"'), 3)
        self.assertEqual(len(OFFS), 3)

    def test_02_sites_ordered_inside_three_entries(self):
        self.assertTrue(0 <= P_F1 < OFFS[0] < P_SINGLE < P_F2 < OFFS[1]
                        < P_F3 < OFFS[2] < P_F3DECL,
                        f"三入口/三站点次序错乱: {P_F1},{OFFS},{P_SINGLE},{P_F2},{P_F3},{P_F3DECL}")
        self.assertEqual(TEXT[P_F1:P_SINGLE].count(ENV_EXACT), 1)
        self.assertEqual(TEXT[OFFS[1]:OFFS[2]].count(ENV_EXACT), 1)
        self.assertEqual(TEXT[P_F3:P_F3DECL].count(ENV_EXACT), 1)

    def test_03_site_verbatim_anchors_and_isolation(self):
        for tag, s in (("S1", self.s1), ("S2", self.s2)):
            with self.subTest(site=tag):
                self.assertEqual(s.count(ENV_EXACT), 1)
                self.assertIn(LAMBDA_DECL, s)
                self.assertIn('const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");', s)
                self.assertIn(LAMBDA_RETURN, s)
                self.assertNotIn("v[1]", s)
                self.assertNotIn("std::abort", s)
                self.assertNotIn("std::fprintf", s)
        s3 = self.s3
        self.assertEqual(s3.count(ENV_EXACT), 1)
        self.assertIn('const char* share_v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");', s3)
        self.assertIn(GATE_LINE, s3)
        self.assertNotIn("share_v[1]", s3)
        self.assertNotIn("std::abort", s3)
        self.assertNotIn("std::fprintf", s3)
        # 与 GR_FUSE_FINISH / GR_R8_IMMA_FUSE_FINISH 合同隔离：三切片互不含对方 env 名。
        for s in (self.s1, self.s2, self.s3):
            self.assertNotIn("HERD_MUSA_GR_FUSE_FINISH", s)
            self.assertNotIn("HERD_MUSA_GR_R8_IMMA_FUSE_FINISH", s)

    def test_04_semantics_static_three_sites(self):
        # 静态评估器逐项核 12 值语义表（与 test_05 编译实测互证）：
        # 当前锁定首字符判据，不主张收紧为严格整串或翻默认。
        for tag, s, kind in (("S1", self.s1, "lambda"), ("S2", self.s2, "lambda"),
                             ("S3", self.s3, "gate")):
            with self.subTest(site=tag):
                self.assertEqual(_eval(s, tag, kind), [],
                                 f"{tag} 评估错误: {_eval(s, tag, kind)}")

    def test_05_compiled_probes_12cases(self):
        self._check_probe(self.probe_s1, "S1")
        self._check_probe(self.probe_s2, "S2")
        self._check_probe(self.probe_s3, "S3")

    def test_06_consumers_gate_paths(self):
        # S1 消费（一句话：开 -> use_fast_down/use_fast_up 可在 mode/rows/余量门
        # 内走共享快速路径；关（首字符 '0'）-> 两者皆假，走非 fast 路径）。
        region1 = TEXT[OFFS[0]:P_SINGLE]
        self.assertIn("&& share_weights && rows >= gr_fast_min_rows", region1)
        self.assertIn("const bool use_fast_down = (gr_fast_mode == 1 || gr_fast_mode == 3) "
                      "&& share_weights", region1)
        self.assertIn("const bool use_fast_up = (gr_fast_mode == 1 || gr_fast_mode == 2) "
                      "&& share_weights", region1)
        # S2 消费（一句话：关 -> 整函数 return false 回落旧路径；开 -> 继续单发射）。
        region2 = TEXT[OFFS[1]:P_F3]
        self.assertIn("if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;",
                      region2)
        # S3 消费（一句话：关 -> return false 回落非 r8_imma 路径；开 -> 继续 r8_imma）。
        region3 = TEXT[OFFS[2]:P_F3DECL]
        self.assertIn(GATE_LINE, region3)

    def test_07_mutants_killed(self):
        # 变异限切片内精确锚（带引号全名），内存副本逐个断言期望规则 ID。
        muts = [
            ("FLIP_DEFAULT_S1", self.s1, "S1", "lambda",
             LAMBDA_RETURN, "return v && v[0] == '1';",
             ["S1_OPEN_COND_MISSING", "S1_SEM_UNSET", "S1_SEM_EMPTY", "S1_SEM_ABC"]),
            ("INVERT_GUARD_S2", self.s2, "S2", "lambda",
             LAMBDA_RETURN, "return v && v[0] != '0';",
             ["S2_NULLGUARD_MISSING", "S2_SEM_UNSET"]),
            ("DROP_NULLGUARD_S1", self.s1, "S1", "lambda",
             LAMBDA_RETURN, "return v[0] != '0';",
             ["S1_NULLGUARD_MISSING", "S1_SEM_UNSET"]),
            ("STRICT_TAIL_S2", self.s2, "S2", "lambda",
             LAMBDA_RETURN, "return !v || (v[0] != '0' && v[1] == '\\0');",
             ["S2_UNEXPECTED_ENDCHECK", "S2_SEM_TEN", "S2_SEM_ONEABC"]),
            ("FLIP_GATE_S3", self.s3, "S3", "gate",
             GATE_LINE, "if (share_v && share_v[0] != '0') return false;",
             ["S3_GATE_ANCHOR_MISSING", "S3_SEM_ZERO", "S3_SEM_ONE"]),
            ("DROP_NULLGUARD_S3", self.s3, "S3", "gate",
             "if (share_v && share_v[0] == '0')", "if (share_v[0] == '0')",
             ["S3_NULLGUARD_MISSING", "S3_GATE_ANCHOR_MISSING", "S3_SEM_UNSET"]),
        ]
        for name, src, tag, kind, old, new, rules in muts:
            with self.subTest(mutant=name):
                self.assertEqual(src.count(old), 1, f"{name}: 变异锚应恰 1 处")
                mutated = src.replace(old, new, 1)
                errs = _eval(mutated, tag, kind)
                self.assertTrue(errs, f"{name}: 变异体逃逸（空转）")
                joined = " ".join(errs)
                for rule in rules:
                    self.assertIn(rule, joined, f"{name}: 期望规则 {rule}，实得 {errs}")

    def test_08_strip_each_site_is_red_not_vacuous(self):
        for tag, s, kind in (("S1", self.s1, "lambda"), ("S2", self.s2, "lambda"),
                             ("S3", self.s3, "gate")):
            with self.subTest(strip_site=tag):
                self.assertEqual(_eval(s, tag, kind), [])
                errs = _eval("", tag, kind)
                self.assertTrue(errs)
                self.assertIn(f"{tag}_GETENV_COUNT", " ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
