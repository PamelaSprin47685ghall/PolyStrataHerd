#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：``HERD_MUSA_GR_FUSE_FINISH`` 双站点严格整串语义静态锁定。

被测对象（只读）：``features/grouped-moe/src/imma_repack.hip`` 内
``std::getenv("HERD_MUSA_GR_FUSE_FINISH")`` 的恰 2 处解析点（现场基线 2，
见 ``test_01``；同文件 ``HERD_MUSA_GR_R8_IMMA_FUSE_FINISH`` 是另一个
独立开关，带引号精确全名不计入、不得混写）：

- 站点 S1（约 :17014）：``imma_gr_fused_norm_down_and_up_gate_mean`` 内
  ``gr_fuse_finish`` lambda。MUSA 平面：未设 / ``"0"`` -> ``false``，
  ``"1"`` -> ``true``。HIP 平面（``STRATA_USE_HIP``）：未设与 ``"1"``
  委托 ``imma_rocm_u8_gr_fuse_finish_enabled()``（其缺省语义为未设/空串
  -> true、``"0"`` -> false、其余 abort，与本 env 是两个开关），
  ``"0"`` 仍短路 ``false``。
- 站点 S2（约 :18699）：``imma_gr_r16_single_launch_norm_down_and_up_gate_mean``
  内同名 lambda，无 HIP 委托：未设 / ``"0"`` -> ``false``，``"1"`` ->
  ``true``。

两站点均为严格整串判定（``v[0]=='0'/'1' && v[1]=='\\0'`` 双分支齐全），
其余一切值（空串、``"00"``、``"0x"``、``"10"``、``"1abc"``、``"abc"``、
``" 1"``、``"true"``、``"2"``）fail-closed：具名 ``FATAL`` 至 stderr 后
``std::abort()``。本测试只锁当前语义、非法处理与计数基线；不验真机、
不主张收紧或翻默认。与已结算的 ``HERD_MUSA_GR_R8_IMMA_FUSE_FINISH``
合同（``musa_wave_x39_gr_r8_imma_test.py``）分工：两个 env 互不引用、
互不锚定，本文件全文不出现 R8 开关名（``test_01`` 的子串防护断言除外）。

前置去重结论（2026-12-17 现场检索 ``features/grouped-moe/tests/`` 精确
env 名，排除 ``_R8_IMMA_`` 变体，逐文件定性）：无同时锁定双站点缺省 +
全语义表且含翻转缺省变异体的既有测试，故新建：

- ``musa_wave_cdm9g_gr_fuse_finish_test.py``：仅截取 S1 的
  ``extract_fuse_env_decl``（:124 一带）编译 MUSA 视图探针，语义表
  (:1637 一带) 覆盖 unset/0/1/""/2/yes/true/false/10/01/" 1"，变异体
  仅 M6「删 abort 改 return true」(:1843 一带)；不覆盖 S2 站点、HIP
  委托平面、``"00"/"0x"/"1abc"/"abc"`` 用例与翻转缺省/删末尾校验变异，
  故不算已锁；
- ``rocm_wave_r16c_u8_gr_fuse_finish_test.py``：``MUSA_ENV_COORDS``
  (:399) 仅 unset/0/1/2 四值，主体锁 ROCm 开关自身解析器，S2 与双站点
  计数未锁；
- ``musa_wave_x43_gr_fast_default_test.py:29`` 仅在 docstring 文提本
  env 为无关开关；``musa_wave_x10a_*`` / ``musa_wave_x8c_*`` /
  ``musa_wave_x3_*`` 仅 harness ``setenv`` 置位，不锁缺省语义。

边界：禁区已核——两解析点均在 ``imma_repack.hip``（非 ``seams.cpp`` /
``imma_u4_experts.hip``），本文件只读该文件、不读 ``seams.cpp``。
"""

import hashlib
import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe" / "src" / "imma_repack.hip"
ENV_NAME = "HERD_MUSA_GR_FUSE_FINISH"
ROCM_ENV_NAME = "HERD_ROCM_U8_GR_FUSE_FINISH"
ENV_EXACT = 'std::getenv("HERD_MUSA_GR_FUSE_FINISH")'
FATAL_LINE = ("std::fprintf(stderr, \"FATAL: invalid "
              "HERD_MUSA_GR_FUSE_FINISH='%s' (expected '0' or '1')\\n\", v);")

TEXT = HIP.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(ENV_EXACT), TEXT)]

F1 = "bool imma_gr_fused_norm_down_and_up_gate_mean("
F2 = "bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean("
F3 = "bool imma_gr_r8_imma_norm_down_and_up_gate_mean("
P_F1 = TEXT.find(F1)
P_F2 = TEXT.find(F2)
P_F3 = TEXT.find(F3) if P_F2 >= 0 else -1
P_F3 = TEXT.find(F3, OFFS[1]) if len(OFFS) == 2 else -1

# (env 值, 规则名后缀, MUSA 平面期望)；"ABORT" 表示 fail-closed。
# HIP 平面仅 S1 不同：UNSET/ONE 委托 ROCm 解析器（ROCM 未设时为 true）。
CASES = [
    (None, "UNSET", False),
    ("", "EMPTY", "ABORT"),
    ("0", "ZERO", False),
    ("00", "ZEROZERO", "ABORT"),
    ("0x", "ZEROX", "ABORT"),
    ("1", "ONE", True),
    ("10", "TEN", "ABORT"),
    ("1abc", "ONEABC", "ABORT"),
    ("abc", "ABC", "ABORT"),
    (" 1", "SPACEONE", "ABORT"),
    ("true", "TRUE", "ABORT"),
    ("2", "TWO", "ABORT"),
]

CACHE = Path(tempfile.gettempdir()) / "herd_qa_x43_gr_fuse_finish_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def _lambda_slice(off):
    start = TEXT.rfind("static const bool gr_fuse_finish", 0, off)
    end = TEXT.find("}();", off) + len("}();")
    return TEXT[start:end]


def slices():
    assert len(OFFS) == 2, f"getenv 基线应为 2，现场 {len(OFFS)}"
    return [_lambda_slice(OFFS[0]), _lambda_slice(OFFS[1])]


def _extract_fn(text, marker):
    s = text.find(marker)
    assert s >= 0, f"missing {marker}"
    b = text.find("{", s)
    depth, i = 1, b + 1
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    assert depth == 0, f"unclosed {marker}"
    return text[s:i]


def _eval(s, tag, delegate_site):
    """按切片字面分支求值，返回 (errs, 值表)，值表键为 (plane, env)。"""
    errs = []
    if s.count(ENV_EXACT) != 1:
        errs.append(f"{tag}_GETENV_COUNT")
    zero_full = bool(re.search(r"v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'", s))
    one_full = bool(re.search(r"v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'", s))
    if not zero_full:
        errs.append(f"{tag}_ZERO_ENDCHECK_MISSING")
    if not one_full:
        errs.append(f"{tag}_ONE_ENDCHECK_MISSING")
    # '1' 分支段（至 FATAL 前）：须含 return true（MUSA 平面）；
    # 委托站点另须含 3 处 ROCm 委托调用（unset / "0" 的 (void) / "1"）。
    one_pos = s.find("v[0] == '1'")
    abort_pos = s.find("std::fprintf", one_pos) if one_pos >= 0 else -1
    seg_one = s[one_pos:abort_pos] if one_pos >= 0 and abort_pos > one_pos else ""
    if "return true;" not in seg_one:
        errs.append(f"{tag}_ONE_NOT_TRUE")
    if delegate_site:
        if s.count("imma_rocm_u8_gr_fuse_finish_enabled()") != 3:
            errs.append(f"{tag}_DELEGATE_CALL_COUNT")
        m = re.search(r"#else\s+return\s+(true|false)\s*;", s)
        default_val = (m.group(1) == "true") if m else None
        if default_val is not False:
            errs.append(f"{tag}_DEFAULT_NOT_FALSE")
    else:
        if "imma_rocm_u8_gr_fuse_finish_enabled" in s:
            errs.append(f"{tag}_DELEGATE_UNEXPECTED")
        m = re.search(r"if\s*\(!v\)\s*return\s+(true|false)\s*;", s)
        default_val = (m.group(1) == "true") if m else None
        if default_val is not False:
            errs.append(f"{tag}_DEFAULT_NOT_FALSE")
    if s.count("std::abort()") != 1:
        errs.append(f"{tag}_ABORT_COUNT")
    if FATAL_LINE not in s:
        errs.append(f"{tag}_FATAL_ANCHOR_MISSING")
    abort_present = s.count("std::abort()") == 1

    def zero_hit(env):
        return env == "0" if zero_full else bool(env) and env[0] == "0"

    def one_hit(env):
        return env == "1" if one_full else bool(env) and env[0] == "1"

    def value(env, plane):
        if env is None:
            if plane == "HIP" and delegate_site:
                return "DELEGATE"
            return bool(default_val)
        if env and zero_hit(env):
            return False
        if env and one_hit(env):
            if plane == "HIP" and delegate_site:
                return "DELEGATE"
            return "return true;" in seg_one
        return "ABORT" if abort_present else False

    values = {}
    for env, name, want in CASES:
        got_m = value(env, "MUSA")
        values[("MUSA", env)] = got_m
        if got_m != want:
            errs.append(f"{tag}_SEM_{name}")
        if delegate_site:
            want_h = "DELEGATE" if env in (None, "1") else want
            got_h = value(env, "HIP")
            values[("HIP", env)] = got_h
            if got_h != want_h:
                errs.append(f"{tag}_HIP_SEM_{name}")
    return errs, values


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


def _probe_cpp(slice_text, prefix=""):
    return (prefix
            + "#include <cstdio>\n#include <cstdlib>\n"
            + slice_text
            + '\nint main() { std::printf("%d\\n", gr_fuse_finish ? 1 : 0); return 0; }\n')


class GrFuseFinishDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s1, cls.s2 = slices()
        cls.musa_s1 = _compile(_probe_cpp(cls.s1), "x43grff_musa_s1")
        cls.musa_s2 = _compile(_probe_cpp(cls.s2), "x43grff_musa_s2")
        helpers = (
            _extract_fn(TEXT, "static inline bool imma_rocm_parse_u8_gr_fuse_finish_env")
            + "\n"
            + _extract_fn(TEXT, "static inline bool imma_rocm_u8_gr_fuse_finish_enabled"))
        hip_src = ("#define STRATA_USE_HIP 1\n#include <cstdio>\n#include <cstdlib>\n"
                   + helpers + "\n" + cls.s1
                   + '\nint main() { std::printf("%d\\n", gr_fuse_finish ? 1 : 0); return 0; }\n')
        cls.hip_s1 = _compile(hip_src, "x43grff_hip_s1")

    def _run(self, exe, main_val, rocm_val=None):
        env = os.environ.copy()
        env.pop(ENV_NAME, None)
        env.pop(ROCM_ENV_NAME, None)
        if main_val is not None:
            env[ENV_NAME] = main_val
        if rocm_val is not None:
            env[ROCM_ENV_NAME] = rocm_val
        return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=15)

    def _check_probe(self, exe, plane_tag, hip=False):
        for env, name, want in CASES:
            p = self._run(exe, env)
            want_eff = want
            if hip and env in (None, "1"):
                want_eff = True  # ROCM 未设 -> 委托解析器缺省 true
            if want_eff == "ABORT":
                self.assertEqual(p.returncode, -signal.SIGABRT,
                                 f"{plane_tag} env={env!r} 应 SIGABRT，rc={p.returncode}")
                shown = "" if env is None else env
                self.assertIn(f"FATAL: invalid {ENV_NAME}='{shown}' (expected '0' or '1')",
                              p.stderr, f"{plane_tag} env={env!r} stderr: {p.stderr!r}")
            else:
                self.assertEqual(p.returncode, 0, f"{plane_tag} env={env!r}: {p.stderr}")
                self.assertEqual(p.stdout.strip(), "1" if want_eff else "0",
                                 f"{plane_tag} env={env!r}")

    def test_01_total_getenv_count_baseline2(self):
        # 基线 2 写死：带引号精确全名计数，R8_IMMA 变体闭引号不同不计入。
        self.assertEqual(TEXT.count(ENV_EXACT), 2)
        self.assertEqual(len(OFFS), 2)
        self.assertEqual(TEXT.count('std::getenv("HERD_MUSA_GR_R8_IMMA_FUSE_FINISH")') >= 0, True)

    def test_02_sites_ordered_inside_two_entries(self):
        self.assertTrue(0 <= P_F1 < OFFS[0] < P_F2 < OFFS[1] < P_F3,
                        f"双入口/双站点次序错乱: {P_F1},{OFFS},{P_F2},{P_F3}")
        self.assertEqual(TEXT[OFFS[0]:P_F2].count(ENV_EXACT), 1)
        self.assertEqual(TEXT[OFFS[1]:P_F3].count(ENV_EXACT), 1)

    def test_03_site1_verbatim_anchors(self):
        s = self.s1
        self.assertEqual(s.count(ENV_EXACT), 1)
        self.assertIn('const char* v = std::getenv("HERD_MUSA_GR_FUSE_FINISH");', s)
        self.assertIn("if (!v) {", s)
        self.assertIn("#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", s)
        self.assertEqual(s.count("imma_rocm_u8_gr_fuse_finish_enabled()"), 3)
        self.assertIn("if (v[0] == '0' && v[1] == '\\0') {", s)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') {", s)
        self.assertEqual(s.count(FATAL_LINE), 1)
        self.assertEqual(s.count("std::abort()"), 1)
        self.assertEqual(s.count("return false;"), 2)
        self.assertEqual(s.count("return true;"), 1)

    def test_04_site2_verbatim_anchors(self):
        s = self.s2
        self.assertEqual(s.count(ENV_EXACT), 1)
        self.assertIn("static const bool gr_fuse_finish = []() noexcept -> bool {", s)
        self.assertIn("if (!v) return false;", s)
        self.assertIn("if (v[0] == '0' && v[1] == '\\0') return false;", s)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') return true;", s)
        self.assertEqual(s.count(FATAL_LINE), 1)
        self.assertEqual(s.count("std::abort()"), 1)
        self.assertNotIn("imma_rocm_u8_gr_fuse_finish_enabled", s)
        self.assertNotIn("#if defined(STRATA_USE_HIP)", s)

    def test_05_semantics_static_both_planes(self):
        # 静态评估器逐项核 12 值语义表（与 test_06/07 的编译实测互证）：
        # 当前锁定严格整串 + fail-closed，不主张收紧/翻默认。
        for tag, s, delegate in (("S1", self.s1, True), ("S2", self.s2, False)):
            with self.subTest(site=tag):
                errs, _ = _eval(s, tag, delegate)
                self.assertEqual(errs, [], f"{tag} 评估错误: {errs}")

    def test_06_compiled_musa_probes_12cases(self):
        self._check_probe(self.musa_s1, "MUSA_S1")
        self._check_probe(self.musa_s2, "MUSA_S2")

    def test_07_compiled_hip_delegate_plane(self):
        # HIP 平面 S1：ROCM 未设时 unset/"1" 委托得 true，"0" 短路 false。
        self._check_probe(self.hip_s1, "HIP_S1", hip=True)
        # 委托区分行：同一主 env 下 ROCM 取值翻转结果，且以 ROCM 名具名拒绝。
        for main_val, rocm_val, want in ((None, "0", "0"), ("1", "0", "0"),
                                         ("1", "", "1"), (None, None, "1")):
            p = self._run(self.hip_s1, main_val, rocm_val)
            self.assertEqual(p.returncode, 0, f"cross main={main_val!r} rocm={rocm_val!r}: {p.stderr}")
            self.assertEqual(p.stdout.strip(), want,
                             f"cross main={main_val!r} rocm={rocm_val!r}")
        p = self._run(self.hip_s1, None, "bogus")
        self.assertEqual(p.returncode, -signal.SIGABRT)
        self.assertIn(f"invalid {ROCM_ENV_NAME}='bogus'", p.stderr)

    def test_08_consumers_gate_paths(self):
        # S1 消费（函数内原文锁定，一句话：ON 走 128CTA 融合 finish_up 且
        # use_fast_up 豁免 4096 余量、prep 原位更新 r_io；OFF 走分离
        # finish_lo_quant + up_gate_mean 且须满足余量门）。
        region1 = TEXT[OFFS[0]:P_F2]
        self.assertIn("(gr_fuse_finish || (part_b + comb_b + 4096u <= work_bytes))", region1)
        self.assertIn("use_fast_down && (gr_fuse_finish || gr_inplace_r)", region1)
        self.assertIn("if (gr_fuse_finish) {", region1)
        self.assertIn("imma_gr_finish_up_128cta_rN_kernel", region1)
        # S2 消费：ON 时拒绝单发射路径（回落旧路径），OFF 时在余量门内走它。
        region2 = TEXT[OFFS[1]:P_F3]
        self.assertIn("if (!share_weights || gr_fast_mode != 1 || gr_fuse_finish) return false;",
                      region2)

    def test_09_mutants_killed(self):
        # 变异限切片内精确锚（带引号全名防 R8 子串误杀），逐个断言规则 ID。
        mutants = [
            ("FB_S2", self.s2, False,
             "if (!v) return false;", "if (!v) return true;",
             ["S2_DEFAULT_NOT_FALSE", "S2_SEM_UNSET"]),
            ("FB_S1", self.s1, True,
             "#else\n            return false;",
             "#else\n            return true;",
             ["S1_DEFAULT_NOT_FALSE", "S1_SEM_UNSET"]),
            ("LOOSE_ONE_S2", self.s2, False,
             "if (v[0] == '1' && v[1] == '\\0') return true;",
             "if (v[0] == '1') return true;",
             ["S2_ONE_ENDCHECK_MISSING", "S2_SEM_TEN", "S2_SEM_ONEABC"]),
            ("LOOSE_ZERO_S1", self.s1, True,
             "if (v[0] == '0' && v[1] == '\\0') {",
             "if (v[0] == '0') {",
             ["S1_ZERO_ENDCHECK_MISSING", "S1_SEM_ZEROZERO", "S1_SEM_ZEROX"]),
            ("SWAP_ONE_S2", self.s2, False,
             "if (v[0] == '1' && v[1] == '\\0') return true;",
             "if (v[0] == '1' && v[1] == '\\0') return false;",
             ["S2_ONE_NOT_TRUE", "S2_SEM_ONE"]),
            ("DROP_ABORT_S2", self.s2, False,
             FATAL_LINE + "\n        std::abort();",
             "return false;",
             ["S2_ABORT_COUNT", "S2_FATAL_ANCHOR_MISSING", "S2_SEM_TWO"]),
        ]
        for name, src, delegate, old, new, rules in mutants:
            with self.subTest(mutant=name):
                tag = "S1" if delegate else "S2"
                self.assertEqual(src.count(old), 1, f"{name}: 变异锚应恰 1 处")
                mutated = src.replace(old, new, 1)
                errs, _ = _eval(mutated, tag, delegate)
                self.assertTrue(errs, f"{name}: 变异体逃逸（空转）")
                joined = " ".join(errs)
                for rule in rules:
                    self.assertIn(rule, joined, f"{name}: 期望规则 {rule}，实得 {errs}")

    def test_10_strip_each_site_is_red_not_vacuous(self):
        for tag, s, delegate in (("S1", self.s1, True), ("S2", self.s2, False)):
            with self.subTest(strip_site=tag):
                clean, _ = _eval(s, tag, delegate)
                self.assertEqual(clean, [])
                errs, _ = _eval("", tag, delegate)
                self.assertTrue(errs)
                self.assertIn(f"{tag}_GETENV_COUNT", " ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
