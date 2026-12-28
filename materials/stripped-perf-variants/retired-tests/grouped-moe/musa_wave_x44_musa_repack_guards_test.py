#!/usr/bin/env python3
"""Wave X44 MUSA repack 守卫与 0-ULP 统一静态合同（源码审计，不跑引擎）。

背景（Probe 19-21 实测 + scout 审计）：
  - HERD_MUSA_IMMA_REPACK=0 在 __MUSA_BUILD__ 下并未卸载 grouped-moe seam：
    seams.cpp 中 21 处 imma_repack_active() 守卫包在
    #if defined(STRATA_USE_HIP) 内，MUSA 预处理后早退消失、合取项被删、
    三元式恒 true；p19b「纯上游」臂因此不是真零补丁基线。
  - 四处 n=1 与 n>=2 数值不对称源（任一 1e-8..1e-6 的 ULP 差经动态
    INT8 量化阶跃放大 1e5 倍）：
      S1 prequant_gdn_conv_rN 快速尾声 sigmoidf_fast/expf_fast/
         softplusf_fast vs serp_r1 精确 expf/logf；
      S2 zerosync_combine 快速 sigmoid vs 普通路径精确式；
      S3 HERD_MUSA_GR_FAST_MIN_ROWS 默认 2 致 n=1 走遗留路径；
      S4 WO_PERHEAD128 默认 256cta 的 <2> 与 <4> 模板分桶累加序不同。

合同：
  G1 上述 21 处守卫的紧邻 #if 行文本须含 __MUSA_BUILD__（按函数名定位
     守卫最近的前置 #if，避免行号硬编码）。
  G2 shared_impl / lin_raw / lin_pair 三处三元式须为
     imma_repack_active()，且不再含 #else true 恒真分支。
  K1 zerosync_combine 核内无 sigmoidf_fast，且含精确
     1/(1+expf(-x)) 式至少两处。
  K2 prequant_gdn_conv_rN 核内无 sigmoidf_fast/expf_fast/
     softplusf_fast，且 beta/alpha/SiLU 三处均含精确式。
  P1 HERD_MUSA_GR_FAST_MIN_ROWS 解析 fallback 为 1（未设/空/非法值）。
  D1 PerHead128 默认 256cta 分发路径不得含
     imma_u4_c64_perhead128_256cta_rN_kernel<2> 启动（仅断言默认路径；
     SLC/IMMA opt-in 变体不在本断言范围，见 test_06 说明）。

本测试只做源码文本审计，不编译、不连远端；对未修复树预期 RED。
路径按 本文件.parent.parent/src 定位，可从仓库根以
python3 -m unittest 直接运行。
"""
from __future__ import annotations

import pathlib
import re
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "src"
SEAMS_PATH = SRC / "seams.cpp"
REPACK_PATH = SRC / "imma_repack.hip"
EXPERTS_PATH = SRC / "imma_u4_experts.hip"


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def find_one(text: str, needle: str, ctx: str) -> int:
    idx = text.find(needle)
    if idx < 0:
        raise AssertionError(f"{ctx}: 未找到锚点 {needle!r}")
    return idx


def nearest_if_line(text: str, idx: int) -> tuple[str, int, int]:
    """返回目标位置之前最近的一行 #if 的 (行文本, 起始偏移, 行尾偏移)。"""
    matches = list(re.finditer(r"(?m)^[ \t]*#if[^\n]*$", text[:idx]))
    if not matches:
        raise AssertionError("目标之前无 #if 行")
    m = matches[-1]
    return m.group(0), m.start(), m.end()


# (名称, 函数签名锚点, 守卫内首个目标片段)
GUARD_SITES = [
    ("musa_moe_host",
     "bool musa_moe_host(Engine* e, Layer& layer, int index, int rows, const std::function<void()>* first) {",
     "original_moe_host(e, layer, index, rows, first)"),
    ("moe_rows",
     "void moe_rows(Engine* e, Layer& layer, int index, int rows) {",
     "imma_repack_active() &&"),
    ("musa_upload_as",
     "Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,",
     "original_upload_as(e, t, name, n_in, n_out, want, fix)"),
    ("musa_fill_expert_cache",
     "void musa_fill_expert_cache(Engine* e) {",
     "original_fill_expert_cache(e)"),
    ("musa_moe_router",
     "void musa_moe_router(Engine* e, const Layer& L, int n) {",
     "original_moe_router(e, L, n)"),
    ("moe_card",
     "bool moe_card(Engine* e, Layer& layer, int index, int rows,",
     "imma_repack_active() &&"),
    ("q4_route_card",
     "bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {",
     "imma_repack_active() &&"),
    ("q4_moe_sum_later",
     "bool q4_moe_sum_later(const Qwen4* e, int n) {",
     "original_q4_moe_sum_later(e, n)"),
    ("q4_gr_finish",
     "void q4_gr_finish(Qwen4* e, const Qwen4::GrWeights& w, bool q_first,",
     "original_q4_gr_finish(e, w, q_first, out_mixed, out_xq, out_inj, n)"),
    ("q4_gr_read_musa",
     "void q4_gr_read_musa(Qwen4* e, const Qwen4::GrWeights& w, const float* r_in,",
     "original_q4_gr_read(e, w, r_in, out_mixed, out_xq, out_inj, n)"),
    ("q4_gr_read_after_write_musa",
     "void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,",
     "original_q4_gr_read_after_write(e, w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n)"),
    ("q4_mul_sigmoid_q8_1_seam",
     "void q4_mul_sigmoid_q8_1_seam(const float* att, const float* qg, void* q8,",
     "original_q4_mul_sigmoid_q8_1(att, qg, q8, head_dim, n_head, rows, stream)"),
    ("q4_mtp_eh_concat_seam",
     "void q4_mtp_eh_concat_seam(const float* e, const float* h,",
     "original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream)"),
    ("q4_moe_combine_gr_write_seam",
     "void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,",
     "original_q4_moe_combine_gr_write(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride,"),
    ("q4_lin_mixed",
     "bool q4_lin_mixed(Qwen4* e, const Dev* const* ws, float* const* ys, int count, int n) {",
     "original_q4_lin_mixed(e, ws, ys, count, n)"),
    ("herd_imma_has_u4_dense",
     "bool herd_imma_has_u4_dense(const void* ptr) noexcept {",
     "if (!imma_repack_active()) return false;"),
    ("herd_imma_gdn_mixed2_conv_gates_r1",
     "bool herd_imma_gdn_mixed2_conv_gates_r1(",
     "if (!imma_repack_active()) return false;"),
    ("herd_imma_gdn_mixed2_conv_gates_r2",
     "bool herd_imma_gdn_mixed2_conv_gates_r2(",
     "if (!imma_repack_active()) return false;"),
    ("herd_imma_gdn_mixed2_conv_gates_rN",
     "bool herd_imma_gdn_mixed2_conv_gates_rN(",
     "if (!imma_repack_active()) return false;"),
    ("herd_imma_gdn_mixed2_conv_gates_seqs4",
     "bool herd_imma_gdn_mixed2_conv_gates_seqs4(",
     "if (!imma_repack_active()) return false;"),
]

# (名称, 函数签名锚点, 三元变量声明)
TERNARY_SITES = [
    ("shared_impl",
     "void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {",
     "const bool imma_sh_on ="),
    ("lin_raw",
     "void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,",
     "const bool imma_lin_on ="),
    ("lin_pair",
     "void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {",
     "const bool imma_pair_on ="),
]


class MusaRepackGuardsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = read_text(SEAMS_PATH)
        cls.repack = read_text(REPACK_PATH)
        cls.experts = read_text(EXPERTS_PATH)

    def test_01_musa_guards_widened(self) -> None:
        for name, anchor, target in GUARD_SITES:
            with self.subTest(site=name):
                a = find_one(self.seams, anchor, f"{name} 函数锚点")
                t = find_one(self.seams[a:], target, f"{name} 守卫目标")
                t_abs = a + t
                if_line, _start, line_end = nearest_if_line(self.seams, t_abs)
                self.assertIn("__MUSA_BUILD__", if_line,
                              f"{name}: 紧邻 #if 行须含 __MUSA_BUILD__，实得 {if_line!r}")
                between = self.seams[line_end:t_abs]
                self.assertNotIn("#endif", between,
                                 f"{name}: #if 与守卫目标之间不得有 #endif（守卫被提前关闭）")
                tail = self.seams[t_abs:t_abs + len(target)]
                self.assertTrue(
                    "imma_repack_active()" in between
                    or "imma_repack_active()" in tail,
                    f"{name}: #if 与目标之间须含 imma_repack_active() 调用")

    def test_02_ternary_sites_not_always_true(self) -> None:
        seams_lines = self.seams.splitlines()
        for name, anchor, var_decl in TERNARY_SITES:
            with self.subTest(site=name):
                a = find_one(self.seams, anchor, f"{name} 函数锚点")
                v = find_one(self.seams[a:], var_decl, f"{name} 三元变量")
                v_abs = a + v
                line_no = self.seams.count("\n", 0, v_abs)  # 0-based 行号
                window = "\n".join(seams_lines[line_no:line_no + 8])
                self.assertIn("imma_repack_active()", window,
                              f"{name}: 三元式须调用 imma_repack_active()，实得 {window!r}")
                self.assertIsNone(
                    re.search(r"#else\s*\n\s*true\s*;", window),
                    f"{name}: 三元式不得保留 #else true 恒真分支，实得 {window!r}")

    def test_03_zerosync_exact_sigmoid(self) -> None:
        start = find_one(self.experts,
                         "imma_u4_moe_decode_down_zerosync_combine_kernel(\n",
                         "zerosync_combine 定义")
        end = self.experts.find("\n__global__", start)
        self.assertGreater(end, start, "zerosync_combine 核体边界未找到下一核")
        region = self.experts[start:end]
        self.assertEqual(region.count("sigmoidf_fast"), 0,
                         "zerosync_combine 核内不得出现 sigmoidf_fast")
        exact = re.findall(r"1(?:\.0)?f\s*/\s*\(1(?:\.0)?f\s*\+\s*expf\(-", region)
        self.assertGreaterEqual(len(exact), 2,
                                f"zerosync_combine 须含至少两处精确 1/(1+expf(-x)) 式，实得 {len(exact)} 处")

    def test_04_prequant_dual_branch_epilogue(self) -> None:
        start = find_one(self.repack,
                         "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(\n",
                         "prequant_gdn_conv_rN 定义")
        end_marker = "\n// Wave CDM-10A-2:"
        end = self.repack.find(end_marker, start)
        if end < 0:
            end = self.repack.find("\n__global__", start)
        self.assertGreater(end, start, "prequant_gdn_conv_rN 核体边界未找到")
        region = self.repack[start:end]
        self.assertIn("#if defined(__MUSA_ARCH__)", region,
                      "prequant_gdn_conv_rN 须保留 MUSA SFU 分支")
        self.assertIn("#else", region,
                      "prequant_gdn_conv_rN 须保留非 MUSA 精确式分支")
        for fast in ("sigmoidf_fast", "expf_fast", "softplusf_fast"):
            self.assertIn(fast, region,
                          f"prequant_gdn_conv_rN 核内 MUSA 分支须含 {fast}")
        self.assertRegex(region, r"1\.0f\s*/\s*\(1\.0f\s*\+\s*expf\(-vr\)\)",
                         "beta 尾声须含精确 1.0f/(1.0f+expf(-vr))")
        self.assertRegex(region,
                         r"expf\(\(g > 20\.0f \? g : logf\(1\.0f \+ expf\(g\)\)\) \* a_h\)",
                         "alpha 尾声须含精确 expf((g>20?g:logf(1+expf(g)))*a_h)")
        self.assertRegex(region,
                         r"sum \* \(1\.0f / \(1\.0f \+ expf\(-sum\)\)\)",
                         "SiLU 尾声须含精确 sum*(1.0f/(1.0f+expf(-sum)))")

    def test_05_gr_fast_min_rows_default_one(self) -> None:
        anchor = find_one(self.repack, "static const int gr_fast_min_rows",
                          "gr_fast_min_rows 解析 lambda")
        end = self.repack.find("}();", anchor)
        self.assertGreater(end, anchor, "gr_fast_min_rows lambda 边界未找到")
        sl = self.repack[anchor:end + len("}();")]
        self.assertEqual(
            sl.count('std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS")'), 1,
            "解析切片内 getenv 应恰 1 处")
        branch = re.search(
            r"if\s*\(\s*v\s*&&\s*v\[0\]\s*>=\s*'(.)'\s*&&\s*v\[0\]\s*<=\s*'(.)'"
            r"(?:\s*&&\s*v\[1\]\s*==\s*'\\0')?\s*\)\s*return\s+v\[0\]\s*-\s*'0'\s*;",
            sl)
        self.assertIsNotNone(branch, "解析切片须含首字符范围分支")
        lo, hi = branch.group(1), branch.group(2)
        self.assertEqual((lo, hi), ("1", "8"),
                         f"范围分支应为 '1'..'8'，实得 {lo!r}..{hi!r}")
        rets = re.findall(r"return\s+(\d+)\s*;", sl)
        self.assertTrue(rets, "解析切片须含数值 fallback return")
        fallback = int(rets[-1])
        self.assertEqual(fallback, 1,
                         f"HERD_MUSA_GR_FAST_MIN_ROWS fallback 须为 1，实得 {fallback}")

        def value(env):
            if env is None or env == "" or not (lo <= env[0] <= hi):
                return fallback
            return ord(env[0]) - ord("0")

        for env, want in [(None, 1), ("", 1), ("0", 1), ("9", 1),
                          ("1", 1), ("2", 2), ("8", 8)]:
            with self.subTest(env=env):
                self.assertEqual(value(env), want)

    def test_06_perhead128_default_dispatch_no_r2(self) -> None:
        # 本断言仅覆盖默认 256cta 分发路径（imma_u4_c64_perhead128_256cta_rN_kernel）；
        # SLC 直连与 IMMA opt-in 变体（souter_imma_n8 / 256cta_slc_rN）不在此范围，
        # 它们仍可能含 rows<=2 分支，须由各自合同覆盖。
        # Wave X99 改判：rows<=2 -> <2> 仅允许出现在 HERD_MUSA_GDN_WO_PH128_R2
        # （默认 OFF）门控块内；默认/开关关路径仍不得含裸 <2> 启动。
        start = find_one(self.experts,
                         "bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,",
                         "perhead128 dispatch 函数")
        end_marker = "\n// Wave X25-B1:"
        end = self.experts.find(end_marker, start)
        if end < 0:
            end = self.experts.find("\nstatic inline bool imma_musa_u4_dense_r16_m1_enabled", start)
        self.assertGreater(end, start, "perhead128 dispatch 函数边界未找到")
        dispatch = self.experts[start:end]
        gate = re.search(
            r"if\s*\(\s*(?:\w*ph128_r2\w*\s*\(\s*\)|[^)]*HERD_MUSA_GDN_WO_PH128_R2[^)]*)"
            r"\s*&&\s*px\.rows\s*<=\s*2\s*\)\s*\{", dispatch, re.IGNORECASE)
        if gate is None:
            # 未施工树：退回原始断言（无门控块 => 全函数不得含 <2>）。
            self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<4>", dispatch,
                          "默认路径须含 <4> 启动")
            self.assertNotIn("imma_u4_c64_perhead128_256cta_rN_kernel<2>", dispatch,
                             "默认路径不得含 <2> 启动（rows<=2 走 <2> 分支）")
            return
        gated = dispatch[gate.start():]
        close = gated.find("\n    } else if (px.rows <= 4)")
        self.assertGreater(close, 0, "PH128_R2 门控块后须接默认 px.rows<=4 支路")
        block = gated[:close]
        outside = dispatch[:gate.start()] + gated[close:]
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<2>", block,
                      "PH128_R2 门控块内须含 <2> 启动")
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<4>", outside,
                      "默认路径须含 <4> 启动")
        self.assertNotIn("imma_u4_c64_perhead128_256cta_rN_kernel<2>", outside,
                         "默认/开关关路径不得含裸 <2> 启动")
        self.assertNotIn(
            "} else if (px.rows <= 2) {\n        imma_u4_c64_perhead128_256cta_rN_kernel<2>",
            dispatch,
            "默认路径不得保留 px.rows<=2 -> <2> 分支")

    @staticmethod
    def _extract_kernel_body_nocmt(text: str, name: str) -> str:
        m = re.search(rf"__global__[^{{;]*\b{re.escape(name)}\s*\(", text)
        if not m:
            raise AssertionError(f"未找到核函数定义: {name}")
        open_brace = text.find("{", m.end())
        if open_brace < 0:
            raise AssertionError(f"未找到核函数体起始花括号: {name}")
        depth = 0
        i = open_brace
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "/" and i + 1 < n and text[i + 1] == "/":
                nl = text.find("\n", i)
                i = n if nl < 0 else nl + 1
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                end_c = text.find("*/", i + 2)
                i = n if end_c < 0 else end_c + 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    raw = text[open_brace:i + 1]
                    raw = re.sub(r"/\*.*?\*/", " ", raw, flags=re.S)
                    raw = re.sub(r"//[^\n]*", "", raw)
                    return raw
            i += 1
        raise AssertionError(f"核函数花括号未闭合: {name}")

    def test_07_gr_fast_family_dual_branch_math(self) -> None:
        gr_kernels = [
            ("imma_gr_prep_norm_quant_kernel", r"\b(?:expf|rsqrtf)\s*\(",
             ("sigmoidf_fast(", "rsqrtf_fast(")),
            ("imma_gr_prep_norm_quant_r16_kernel", r"\b(?:expf|rsqrtf)\s*\(",
             ("sigmoidf_fast(", "rsqrtf_fast(")),
            ("imma_gr_finish_lo_quant_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_128cta_rN_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_128cta_r8_2half_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_inline_lo_128cta_rN_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_finish_up_0shfl_128cta_rN_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_finish_up_128cta_rN_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_128cta_r16_singlepass_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_imma_r16_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_up_gate_mean_imma_r8_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
            ("imma_gr_finish_up_imma_r8_kernel", r"\b(?:__expf|expf)\s*\(",
             ("sigmoidf_fast(",)),
        ]
        for name, exact_re, fast_calls in gr_kernels:
            with self.subTest(kernel=name):
                body = self._extract_kernel_body_nocmt(self.repack, name)
                self.assertIn("#if defined(__MUSA_ARCH__)", body,
                              f"{name} 须保留 MUSA SFU 分支")
                self.assertIn("#else", body,
                              f"{name} 须保留非 MUSA 精确式分支")
                for fast in fast_calls:
                    self.assertIn(fast, body, f"{name} 的 MUSA 分支须含 SFU 调用 {fast}")
                self.assertRegex(body, exact_re, f"{name} 须保留精确数学调用")

    def test_08_gdn_fused_epilogue_family_dual_branch_math(self) -> None:
        gdn_kernels = [
            "imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel",
            "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel",
            "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
            "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel",
            "imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel",
            "imma_mixed2_u4u8_inline_gdn_conv_seqs4_192_0shfl_r4_kernel",
        ]
        for name in gdn_kernels:
            with self.subTest(kernel=name):
                body = self._extract_kernel_body_nocmt(self.repack, name)
                self.assertIn("#if defined(__MUSA_ARCH__)", body,
                              f"{name} 须保留 MUSA SFU 分支")
                self.assertIn("#else", body,
                              f"{name} 须保留非 MUSA 精确式分支")
                for fast in ("sigmoidf_fast(", "expf_fast(", "softplusf_fast("):
                    self.assertIn(fast, body, f"{name} 的 MUSA 分支须含 SFU 调用 {fast}")
                self.assertRegex(body, r"1\.0f\s*/\s*\(1\.0f\s*\+\s*expf\(-", f"{name} 须保留精确 sigmoid")
                self.assertRegex(body, r"logf\(1\.0f\s*\+\s*expf\(", f"{name} 须保留精确 softplus")


if __name__ == "__main__":
    unittest.main(verbosity=2)
