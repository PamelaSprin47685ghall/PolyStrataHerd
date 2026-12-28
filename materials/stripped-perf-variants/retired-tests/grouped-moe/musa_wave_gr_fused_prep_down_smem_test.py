#!/usr/bin/env python3
"""Wave GR-FUSED-PREP-DOWN SMEM 合同静态对抗测试（只读源码，不改实现）。

锁定 `features/grouped-moe/src/imma_repack.hip` 中 GR 融合 prep+down 核的
已退役语义（远端第二集成 ELF 实证：仅剩 4 核 R2，VGPR 75/79、SMEM 2532 B，
4724 B 四核已消失）。Wave VGPR-relief 拆核后：prep 独立核 + down-only 核消费 seg_*，
4 实例 VGPR 待远端 ELF 复验（本机无 mcc，未验）：

  R1  融合核模板只准 R==2（核内 static_assert 原文锚，行首形式逐字）；
  R2  launch_fpd_up 内 static_assert(R == 2) 且其唯一标签分派为 R=2，
      不存在融合核的 `<4` 发射点（`<R, ...>` 模板转发恰 2 处：U4/down + U8/down）；
  R3  SMEM 预算式收敛为 `<= 2656u` 单式（硬门 3072 B），无 4704 预算残留；
      kSxWords 硬编码 512（R==2），无 1024 赋值残留；
  R4  门控语义 imma_musa_gr_fuse_prep_down_mode：缺省 return 1、显式
      "1"/"2" 同映射 1、"0" off、非法值 fprintf + abort（原文锚）；
  R5  use_2launch_fpd 的 rows 上界为 2（`rows == 2`）；
  R6  fallback 完好：rows>=3 三发射路径（prep_norm_quant +
      down_prequant_64cta + finish_up_0shfl）仍在，且 launch_down_up 的
      R=4/R=8 分派未被删。
  R7  VGPR 拆核：prep 独立核 imma_gr_fused_prep_r2_kernel 的 <true>/<false> 发射各
      恰 2 处（U4 分支 + U8 分支）且 prep 锚（wn4/seg 预算/seg_sc 写）在位；down-only 切片禁
      q_lo/q_hi/r_io 形参/WRITE_R_INPLACE（Phase0 寄存器保活已拆走，防回退融合）。

变异体（内存字符串替换，逐个断言判红）：
  M1  恢复 4704 预算（2656u -> 4704u）；
  M2  恢复 rows<=(mode==2?4:2) 上界（rows == 2 -> rows <= (fpd_mode == 2 ? 4 : 2)）；
  M3  恢复缺省 mode=2 且保留 R4 发射（缺省 return 1 -> 2，唯一分派 2 -> 4）；
  M4  删核内 static_assert(R == 2, ...) 整行；
  M5  kSxWords 512 -> 1024；
  M6  非法值不再 abort（std::abort() -> return 1;）；
  NEG 剥离负例：仅删注释中退休值提及（4724B 字样），合同必须仍判绿
      （证明断言锚定代码而非注释）。

坐标（Algorithm G）：轴 A=模板 R（{2} 合法 / {4} 退休）、轴 B=缺省门控值
（{1} 默认 / {2} 旧）、轴 C=发射分派标签（{2} 唯一 / {4} 残留）、轴 D=SMEM
预算（{2656u} / {4704u}）。同一分派子集 {R2} 的合法形态与变异形态仅在
一轴上翻转，合同逐轴可证伪。
"""

import re
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "imma_repack.hip"

KERNEAL_ANCHOR = "imma_gr_fused_prep_down_64cta_rN_kernel(const uint4*"
KERNEAL_ASSERT = 'static_assert(R == 2, "gr_fused_prep_down_64cta_rN_kernel: R==4 retired (SMEM 4724B > 3072B hard limit); rows>=3 use the 3-launch fallback");'
BUDGET_ANCHOR = 'static_assert(sizeof(sm) + sizeof(sr_w) + sizeof(s_xsc) + sizeof(s_xsu) + sizeof(sr_inj) + sizeof(sr_inj_w) <= 2656u,'
MODE_ANCHOR = "static inline int imma_musa_gr_fuse_prep_down_mode() noexcept {"
FUNC_ANCHOR = "bool imma_gr_64cta_fused_norm_down_and_up_gate_mean("
PREP_ANCHOR = "imma_gr_fused_prep_r2_kernel(float* __restrict__ r_io,"
PREP_BUDGET_ANCHOR = 'static_assert(sizeof(sm0) + sizeof(sr0) <= 2656u,'
PREP_SEG_ANCHOR = "seg_sc[seg_idx] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;"
PREP_WN4_ANCHOR = 'const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);'


def _kernel_slice(text: str) -> str:
    """融合核定义头 -> SMEM 预算断言行止（含 R==2 锚、kSxWords、2656u）。"""
    start = text.index(KERNEAL_ANCHOR)
    end = text.index(BUDGET_ANCHOR, start)
    end = text.index("\n", text.index('"gr_fused_prep_down_64cta raw SMEM exceeded budget");', end))
    return text[start:end]


def _prep_slice(text: str) -> str:
    """prep 独立核定义头 -> seg_sc 写行止（含预算行、wn4 行、seg_sc 写行三锚）。"""
    start = text.index(PREP_ANCHOR)
    end = text.index(PREP_SEG_ANCHOR, start)
    end = text.index("\n", end)
    return text[start:end]


def _down_slice(text: str) -> str:
    """down-only 核定义头 -> finish_lo_quant 核头前（禁 Phase0 保活符号回退）。"""
    start = text.index(KERNEAL_ANCHOR)
    end = text.index("imma_gr_finish_lo_quant_kernel(const float*", start)
    return text[start:end]


def _mode_slice(text: str) -> str:
    start = text.index(MODE_ANCHOR)
    end = text.index("return mode;", start)
    return text[start:end]


def _func_slice(text: str) -> str:
    """imma_gr_64cta_fused_norm_down_and_up_gate_mean 函数体全文。"""
    start = text.index(FUNC_ANCHOR)
    marker = "launch_down_up(std::integral_constant<int, 2>{});"
    pos = text.index(marker, start)
    close = text.index("return true;", pos)
    close = text.index("\n}", close)
    return text[start:close + 2]


def check_contract(text: str) -> list:
    """返回违例清单；为空即合同全绿。纯函数，供变异体复用。"""
    errors = []
    try:
        kern = _kernel_slice(text)
    except ValueError:
        return ["R3: kernel slice anchor missing (budget/static_assert anchor removed)"]
    mode = _mode_slice(text)
    func = _func_slice(text)

    # R1：融合核模板只准 R==2（原文锚逐字命中恰 1 次）
    if kern.count(KERNEAL_ASSERT) != 1:
        errors.append("R1: kernel static_assert(R == 2, ...) anchor missing/duplicated")

    # R2：launch_fpd_up 内 static_assert(R == 2)，`<R,...>` 转发恰 2 处（拆核后
    #     down-only 发射：R=<2,true,false> + R=<2,false,false>），
    #     唯一标签分派为 R=2，无 `<4`/R=4 发射残留
    if func.count('static_assert(R == 2, "launch_fpd_up: fused prep+down is R==2 only') != 1:
        errors.append("R2: launch_fpd_up static_assert(R == 2) anchor missing")
    if func.count("imma_gr_fused_prep_down_64cta_rN_kernel<R,") != 2:
        errors.append("R2: fused kernel template-forward launches must be exactly 2 (<R,...>)")
    if re.search(r"imma_gr_fused_prep_down_64cta_rN_kernel<4\b", func):
        errors.append("R2: fused kernel <4 explicit launch residue")
    if func.count("launch_fpd_up(std::integral_constant<int, 2>{});") != 1:
        errors.append("R2: unique launch_fpd_up integral_constant<int, 2> dispatch missing")
    if "launch_fpd_up(std::integral_constant<int, 4>" in func:
        errors.append("R2: launch_fpd_up R=4 dispatch residue")

    # R3：SMEM 预算单式 <= 2656u 且无 4704 预算残留；kSxWords 硬编码 512
    if kern.count(BUDGET_ANCHOR) != 1:
        errors.append("R3: SMEM budget <=2656u static_assert line must appear exactly once in kernel slice")
    if re.search(r"<=\s*4704u\b", kern) or "4704u" in kern:
        errors.append("R3: 4704 budget residue in kernel slice")
    if re.search(r"<=+\s*3072u", kern):
        errors.append("R3: budget must be the single <=2656u form, not a bare <=3072u form")
    if kern.count("constexpr int kSxWords = 512;") != 1:
        errors.append("R3: constexpr int kSxWords = 512; must appear exactly once")
    if re.search(r"kSxWords\s*=\s*1024", kern):
        errors.append("R3: kSxWords = 1024 residue")

    # R4：门控语义原文锚（缺省 1 / "0" off / "1"|"2" 同映射 1 / 非法 abort）
    if "if (!v || !v[0]) return 1;" not in mode:
        errors.append('R4: default-missing must return 1 (if (!v || !v[0]) return 1;)')
    if "if (v[0] == '0' && v[1] == '\\0') return 0;" not in mode:
        errors.append('R4: explicit "0" must return 0')
    if "if ((v[0] == '1' || v[0] == '2') && v[1] == '\\0') return 1;" not in mode:
        errors.append('R4: explicit "1"/"2" must both map to 1')
    if "std::abort();" not in mode:
        errors.append("R4: invalid value must abort (std::abort() missing in mode fn)")
    if 'FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN' not in mode:
        errors.append("R4: invalid-value diagnostic anchor missing in mode fn")

    # R5：use_2launch_fpd 的 rows 上界为 2
    if "const bool use_2launch_fpd = (!do_moe) && (fpd_mode > 0) && (rows == 2);" not in func:
        errors.append("R5: use_2launch_fpd rows bound must be exactly (rows == 2)")
    if re.search(r"rows\s*<=\s*\(?\s*fpd_mode", func):
        errors.append("R5: mode-dependent rows upper bound residue")

    # R6：fallback 三发射 + launch_down_up 的 R=4/R=8 分派完好
    for frag in (
        "imma_gr_prep_norm_quant_kernel<true, false, true>",
        "imma_gr_prep_norm_quant_kernel<false, true, true>",
        "imma_gr_prep_norm_quant_kernel<false, false, false>",
        "imma_gr_down_prequant_64cta_rN_kernel<R, true>",
        "imma_gr_down_prequant_64cta_rN_kernel<R, false>",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<R, true>",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<R, false>",
        "auto launch_down_up = [&](auto r_tag)",
        "if (rows >= 5) launch_down_up(std::integral_constant<int, 8>{});",
        "else if (rows >= 3) launch_down_up(std::integral_constant<int, 4>{});",
        "else launch_down_up(std::integral_constant<int, 2>{});",
    ):
        if frag not in func:
            errors.append(f"R6: fallback residue missing: {frag}")

    # R7：VGPR 拆核（R7 锚随 prep/down 切片判）。prep <true>/<false> 发射恰各 2 处
    #     （U4 分支 + U8 分支），prep 三锚在位；down-only 禁 q_lo/q_hi/r_io/
    #     WRITE_R_INPLACE/wn4 回退（Phase0 寄存器保活已拆走，防回退融合）。
    try:
        prep = _prep_slice(text)
        down = _down_slice(text)
    except ValueError:
        errors.append("R7: prep/down slice anchor missing")
        return errors
    if prep.count(PREP_WN4_ANCHOR) != 1:
        errors.append("R7: prep wn4 anchor missing/duplicated (expected 1)")
    if prep.count(PREP_BUDGET_ANCHOR) != 1:
        errors.append("R7: prep SMEM budget static_assert must appear exactly once in prep slice")
    if prep.count(PREP_SEG_ANCHOR) != 1:
        errors.append("R7: prep seg_sc write anchor missing/duplicated (expected 1)")
    for frag, cnt_err in (
        ("imma_gr_fused_prep_r2_kernel<true><<<prep_grid, 256, 0, s>>>(", "R7: prep <true> launches must appear exactly 2x (U4+U8 branches)"),
        ("imma_gr_fused_prep_r2_kernel<false><<<prep_grid, 256, 0, s>>>(", "R7: prep <false> launches must appear exactly 2x (U4+U8 branches)"),
    ):
        if func.count(frag) != 2:
            errors.append(cnt_err)
    for bad in ("q_lo", "q_hi", "WRITE_R_INPLACE", "wn4"):
        if bad in down:
            errors.append(f"R7: down-only must not reference {bad!r} (Phase0 liveness must stay split)")
    if "r_io" in down:
        errors.append("R7: down-only must not reference r_io (prep owns it)")

    return errors


class TestGrFusedPrepDownSmemContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SRC.read_text(encoding="utf-8", errors="strict")

    def test_live_contract_green(self):
        self.assertEqual(check_contract(self.text), [])

    # ---- 变异体：逐个须被杀（合同判红） ----

    def _mutant(self, old, new, count=1):
        self.assertIn(old, self.text, f"mutant anchor absent (cannot apply): {old[:80]!r}")
        mutated = self.text.replace(old, new, count)
        self.assertNotEqual(mutated, self.text)
        return check_contract(mutated)

    def test_m1_restore_4704_budget_killed(self):
        # 变异 down 预算单式（唯一命中 _kernel_slice）；prep 预算行亦含 <= 2656u，
        # 不用裸串替换以免改错行。
        errs = self._mutant(BUDGET_ANCHOR, BUDGET_ANCHOR.replace("<= 2656u", "<= 4704u"))
        self.assertTrue(errs, "M1 (4704 budget) must be killed")
        self.assertTrue(any(e.startswith("R3") for e in errs), errs)

    def test_m2_restore_mode_dependent_rows_bound_killed(self):
        errs = self._mutant(
            "(!do_moe) && (fpd_mode > 0) && (rows == 2)",
            "(!do_moe) && (fpd_mode > 0) && (rows <= (fpd_mode == 2 ? 4 : 2))",
        )
        self.assertTrue(errs, "M2 (rows<=(mode==2?4:2)) must be killed")
        self.assertTrue(any(e.startswith("R5") for e in errs), errs)

    def test_m3_restore_default_mode2_and_r4_dispatch_killed(self):
        mutated = self.text
        old_default = "if (!v || !v[0]) return 1;"
        old_dispatch = "launch_fpd_up(std::integral_constant<int, 2>{});"
        self.assertIn(old_default, mutated)
        self.assertIn(old_dispatch, mutated)
        mutated = mutated.replace(old_default, "if (!v || !v[0]) return 2;", 1)
        mutated = mutated.replace(old_dispatch, "launch_fpd_up(std::integral_constant<int, 4>{});", 1)
        errs = check_contract(mutated)
        self.assertTrue(errs, "M3 (default mode=2 + R4 dispatch) must be killed")
        self.assertTrue(any(e.startswith("R4") for e in errs), errs)
        self.assertTrue(any(e.startswith("R2") for e in errs), errs)

    def test_m4_delete_kernel_static_assert_killed(self):
        errs = self._mutant(KERNEAL_ASSERT + "\n", "")
        self.assertTrue(errs, "M4 (deleted static_assert) must be killed")
        self.assertTrue(any(e.startswith("R1") for e in errs), errs)

    def test_m5_ksxwords_1024_killed(self):
        errs = self._mutant("constexpr int kSxWords = 512;", "constexpr int kSxWords = 1024;")
        self.assertTrue(errs, "M5 (kSxWords=1024) must be killed")
        self.assertTrue(any(e.startswith("R3") for e in errs), errs)

    def test_m6_invalid_value_no_abort_killed(self):
        old = (
            "std::fprintf(stderr, \"FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN='%s' "
            "(expected '0', '1', or '2')\\n\", v);\n        std::abort();"
        )
        new = (
            "std::fprintf(stderr, \"FATAL: invalid HERD_MUSA_GR_FUSE_PREP_DOWN='%s' "
            "(expected '0', '1', or '2')\\n\", v);\n        return 1;"
        )
        errs = self._mutant(old, new)
        self.assertTrue(errs, "M6 (abort removed) must be killed")
        self.assertTrue(any(e.startswith("R4") for e in errs), errs)

    def test_neg_strip_retired_value_comment_still_green(self):
        # 剥离负例：仅删注释行中退休值提及（4724B），代码字符串锚不触碰，合同必须仍全绿。
        lines = self.text.splitlines(keepends=True)
        mutated = "".join(
            line.replace("4724B", "XXXXB") if line.lstrip().startswith("//") else line
            for line in lines
        )
        self.assertNotEqual(mutated, self.text)
        self.assertEqual(check_contract(mutated), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
