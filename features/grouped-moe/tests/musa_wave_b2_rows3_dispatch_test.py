#!/usr/bin/env python3
"""Wave B=2 rows=3 分派合同对抗测试（静态源码审计，RED 先行）。

背景（§7.16.2/§7.16.3 已结算侦察）：B=2 wlen=3 时每槽行数 rows=3 落入多处
R4 模板空转（mixed decode else->R4、GR down rows>=3-><4>、MoE n=3->R4、
QSA prep 硬门 rows∈{1,2}），beat +28.8% 吃掉有效产出 +23%。而 GDN conv
与 U4 dense 大矩阵已有真 R3 / R8souter 覆盖（须防回归），DRW5/DRW6
kept_cur==3 调用点已在 seams.cpp 接线（须防误删）。

Algorithm G 坐标：旧地图单格 `rows=3` 实际是四轴碰撞——
每槽 wlen ∈ {2,3,4} × packed 总行 n ∈ {2..8} × 模板 R ∈ {2,4,8} ×
draft 路径 ∈ {DRW2, DRW5, DRW6, DRFT, fallback}。
约束：R >= wlen 且 R ∈ {2,4,8}；hybrid 需 wlogits_rows >= wlen+mtp_steps。
本测试按需求子集 {R1..R5} 逐项映射可观察签名（源码分派锚点存在性），
不按开关名判覆盖。

合同：
  R1 mixed decode：rows==3 不得落入无条件 else->R4（须 rows==3 专属
     分派 <3>，或 2+1 分解分派）。
  R2 GR down：rows==3 不得直接用 imma_gr_down_prequant_rN_kernel<4>
     （须 rows==3 专属 <3> 路径，或 2+1 分解）。
  R3 QSA prep：herd_imma_qsa_mixed_prep_rN 不再把 rows==3 fail-closed
     （旧守卫 `(rows != 1 && rows != 2)` 必须消失且放行条件须容纳 3）。
  R4 防回归：GDN conv prequant_rN <3> 实例化在位；U4 dense r8 souter
     默认 mode=1 且分派窗 rows∈[3..8] 在位。
  R5 防回归：seams.cpp 中 DRW5/DRW6 定义 + kept_cur==3 调用点在位
     （sym_pp_draft_rows2_step0_fused_argmax / _2step_dev_embed_argmax）。

每条含：live 源码断言（当前预期 R1/R2/R3 RED、R4/R5 PASS）、
正例控制（修复形态片段须通过）、变异体（旧形态片段须被杀）。
纯标准库静态审计，不编译、不连远端、不改源码。
运行：python3 features/grouped-moe/tests/musa_wave_b2_rows3_dispatch_test.py
"""
from __future__ import annotations

import pathlib
import re
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "src"
REPACK_PATH = SRC / "imma_repack.hip"
EXPERTS_PATH = SRC / "imma_u4_experts.hip"
SEAMS_PATH = SRC / "seams.cpp"


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def slice_from(text: str, start_re: str, end_re: str | None = None, length: int = 9000) -> str:
    m = re.search(start_re, text)
    if not m:
        return ""
    s = m.start()
    e = s + length
    if end_re:
        m2 = re.search(end_re, text[s + 1:])
        if m2:
            e = s + 1 + m2.start()
    return text[s:e]


# ---------------------------------------------------------------------------
# 纯文本评估器（live 与控制片段共用同一判据，防自证）
# ---------------------------------------------------------------------------

def _rows3_decomp_launches(window: str, kernel_re: str, arg_re: str) -> bool:
    vals = re.findall(arg_re, window)
    return vals.count("2") >= 1 and (vals.count("1") >= 1 or vals.count("2") >= 2)


def mixed_rows3_ok(region: str) -> bool:
    """R1: launch_rN 区段内 rows==3 须有专属 <3> 分派或 2+1 分解。"""
    if not region or not re.search(r"rows\s*==\s*3", region):
        return False
    if re.search(r"integral_constant\s*<\s*int\s*,\s*3\s*>", region):
        return True
    if re.search(r"_kernel\s*<\s*3\s*>", region):
        return True
    m = re.search(r"rows\s*==\s*3", region)
    window = region[m.start(): m.start() + 1500]
    return _rows3_decomp_launches(
        window, r"launch_rN", r"launch_rN\s*\(\s*std::integral_constant\s*<\s*int\s*,\s*([12])\s*>"
    )


def gr_down_rows3_ok(text: str) -> bool:
    """R2: 全文件须存在 rows==3 专属 GR down <3> 路径，或 rows==3 分支内 2+1 分解。"""
    if re.search(
        r"rows\s*==\s*3[^;]{0,400}imma_gr_down_prequant_rN_kernel\s*<\s*3\s*,", text, re.S
    ):
        return True
    for m in re.finditer(r"rows\s*==\s*3", text):
        window = text[m.start(): m.start() + 1200]
        if "imma_gr_down_prequant_rN_kernel" not in window:
            continue
        if _rows3_decomp_launches(
            window,
            r"imma_gr_down_prequant_rN_kernel",
            r"imma_gr_down_prequant_rN_kernel\s*<\s*([12])\s*,",
        ):
            return True
    return False


def qsa_prep_rows3_ok(text: str) -> bool:
    """R3: herd_imma_qsa_mixed_prep_rN 函数头区段不得 fail-closed rows==3，
    且守卫须显式容纳 3（==3 / <=3 / <4 / >3 上界）。"""
    i = text.find("herd_imma_qsa_mixed_prep_rN(")
    if i < 0:
        return False
    region = text[i: i + 3500]
    if re.search(r"rows\s*!=\s*1\s*&&\s*rows\s*!=\s*2", region):
        return False
    head = region[:1500]
    return bool(re.search(r"rows\s*==\s*3|rows\s*<=\s*3|rows\s*<\s*4|rows\s*>\s*3", head))


def gdn_conv_r3_ok(text: str) -> bool:
    """R4a: GDN conv prequant_rN <3> 实例化在位。"""
    return bool(
        re.search(r"imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel\s*<\s*3\s*>", text)
    )


def u4_r8_souter_ok(text: str) -> bool:
    """R4b: mode 默认 1（unset->1）且分派窗 rows∈[3..8] + souter<1,false> 在位。"""
    mode_region = slice_from(text, r"imma_musa_u4_dense_r8_souter_mode\(\)", length=1500)
    if not re.search(r"if\s*\(\s*!v\s*\|\|\s*v\[0\]\s*==\s*'\\0'\s*\)\s*return\s*1\s*;", mode_region):
        return False
    disp_region = slice_from(text, r"imma_u4_try_r8_souter_dispatch\(", length=1800)
    if not re.search(r"cx\.rows\s*<\s*3\s*\|\|\s*cx\.rows\s*>\s*8", disp_region):
        return False
    return bool(re.search(r"souter_decode_n8_kernel\s*<\s*1\s*,\s*false\s*>", disp_region))


def drw_calls_ok(text: str) -> bool:
    """R5: DRW5/DRW6 定义+调用点在位（各 >=3 次出现：1 定义 + >=2 调用），
    且 kept_cur==3 分支字面在位。"""
    if text.count("sym_pp_draft_rows2_step0_fused_argmax(") < 3:
        return False
    if text.count("sym_pp_draft_rows2_2step_dev_embed_argmax(") < 3:
        return False
    return bool(re.search(r"kept_cur\s*==\s*3", text))


# ---------------------------------------------------------------------------
# 控制片段（正例 = 修复形态；变异体 = 旧形态，必须被对应评估器杀死）
# ---------------------------------------------------------------------------

MIXED_GOOD = """
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    if (rows == 3) return launch_rN(std::integral_constant<int, 3>{});
    return launch_rN(std::integral_constant<int, 4>{});
"""
MIXED_DECOMP_GOOD = """
    if (rows == 3) {
        launch_rN(std::integral_constant<int, 2>{});
        launch_rN(std::integral_constant<int, 1>{});
        return true;
    }
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    return launch_rN(std::integral_constant<int, 4>{});
"""
MIXED_OLD = """
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    return launch_rN(std::integral_constant<int, 4>{});
"""

GR_GOOD = """
        } else if (rows == 3) {
            imma_gr_down_prequant_rN_kernel<3, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
        } else if (rows == 4) {
            imma_gr_down_prequant_rN_kernel<4, true><<<dgrid, 256, 0, s>>>(
                wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
"""
GR_DECOMP_GOOD = """
        if (rows == 3) {
            imma_gr_down_prequant_rN_kernel<2, true><<<dgrid, 256, 0, s>>>(wd_u4, seg, sc, su, partials, n_in, n_pad, rows);
            imma_gr_down_prequant_rN_kernel<1, true><<<dgrid, 256, 0, s>>>(wd_u4, seg, sc, su, partials, n_in, n_pad, rows);
        }
"""
GR_OLD = """
        } else if (rows >= 3) {
            if (w_down.is_u4) {
                imma_gr_down_prequant_rN_kernel<4, true><<<dgrid, 256, 0, s>>>(
                    wd_u4, fast_seg_u32, fast_seg_sc, fast_seg_su, partials, w_down.n_in, n_pad, rows);
"""

QSA_GOOD = """
extern "C" bool herd_imma_qsa_mixed_prep_rN(const void* wq_p, int rows) noexcept {
    if ((rows < 1 || rows > 3) || wq_n_in != 2048) return false;
"""
QSA_OLD = """
extern "C" bool herd_imma_qsa_mixed_prep_rN(const void* wq_p, int rows) noexcept {
    if ((rows != 1 && rows != 2) || wq_n_in != 2048) return false;
"""

GDN_GOOD = "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>("
GDN_MUTANT = "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, s>>>("

SOUTER_GOOD = r"""
static inline int imma_musa_u4_dense_r8_souter_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_U4_DENSE_R8_SOUTER");
        if (!v || v[0] == '\0') return 1;
        if (v[0] == '1' && v[1] == '\0') return 1;
        return 0;
    }();
    return mode;
}
static inline bool imma_u4_try_r8_souter_dispatch(...) noexcept {
    if (mode <= 0 || cx.rows < 3 || cx.rows > 8) return false;
    imma_u4_c64_souter_decode_n8_kernel<1, false><<<blocks_r8, 128, 0, st>>>(
}
"""
SOUTER_MUTANT = SOUTER_GOOD.replace("return 1;", "return 0;", 1)  # unset 默认被改 0，须被杀

DRW_GOOD = """
bool sym_pp_draft_rows2_step0_fused_argmax(Qwen4* e, int32_t a, int32_t b, int32_t c) { return true; }
bool sym_pp_draft_rows2_2step_dev_embed_argmax(Qwen4* e, int32_t a, int32_t b, int32_t c) { return true; }
if (kept_cur == 3) { sym_pp_draft_rows2_step0_fused_argmax(e, t1, t2, nxt); }
if (kept_cur == 3) { sym_pp_draft_rows2_2step_dev_embed_argmax(e, t1, t2, nxt); }
sym_pp_draft_rows2_step0_fused_argmax(e, t1, t2, nxt);
sym_pp_draft_rows2_2step_dev_embed_argmax(e, t1, t2, nxt);
"""
DRW_MUTANT = """
bool sym_pp_draft_rows2_step0_fused_argmax(Qwen4* e, int32_t a, int32_t b, int32_t c) { return true; }
bool sym_pp_draft_rows2_2step_dev_embed_argmax(Qwen4* e, int32_t a, int32_t b, int32_t c) { return true; }
"""


class TestB2Rows3Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack = read_text(REPACK_PATH)
        cls.experts = read_text(EXPERTS_PATH)
        cls.seams = read_text(SEAMS_PATH)
        cls.mixed_region = slice_from(
            cls.repack,
            r"auto launch_rN",
            end_re=r"\nbool imma_mixed_u4u8_decode_r1",
            length=9000,
        )

    # R1 mixed decode ------------------------------------------------------
    def test_r1_live_mixed_rows3_dispatch(self) -> None:
        self.assertTrue(
            mixed_rows3_ok(self.mixed_region),
            "R1 RED: imma_mixed_u4u8_decode launch_rN 区段无 rows==3 专属分派"
            "（<3> 或 2+1 分解），rows=3 仍落 else->R4 空转"
            "（imma_repack.hip launch_rN / rows==2?R2:else R4 锚点）",
        )

    def test_r1_controls(self) -> None:
        self.assertTrue(mixed_rows3_ok(MIXED_GOOD), "R1 正例控制未通过")
        self.assertTrue(mixed_rows3_ok(MIXED_DECOMP_GOOD), "R1 分解正例控制未通过")
        self.assertFalse(mixed_rows3_ok(MIXED_OLD), "R1 变异体（旧 else->R4）未被杀")

    # R2 GR down -----------------------------------------------------------
    def test_r2_live_gr_down_rows3_dispatch(self) -> None:
        self.assertTrue(
            gr_down_rows3_ok(self.repack),
            "R2 RED: imma_gr_down_prequant_rN 无 rows==3 专属 <3> 路径或 2+1 分解，"
            "rows=3 仍由 rows>=3-><4> 服务（imma_repack.hip GR down 分派锚点）",
        )

    def test_r2_controls(self) -> None:
        self.assertTrue(gr_down_rows3_ok(GR_GOOD), "R2 正例控制未通过")
        self.assertTrue(gr_down_rows3_ok(GR_DECOMP_GOOD), "R2 分解正例控制未通过")
        self.assertFalse(gr_down_rows3_ok(GR_OLD), "R2 变异体（旧 rows>=3-><4>）未被杀")

    # R3 QSA prep ----------------------------------------------------------
    def test_r3_live_qsa_prep_rows3_guard(self) -> None:
        self.assertTrue(
            qsa_prep_rows3_ok(self.seams),
            "R3 RED: herd_imma_qsa_mixed_prep_rN 仍 fail-closed rows==3"
            "（旧守卫 `(rows != 1 && rows != 2)` 在 seams.cpp 函数头区段在位）",
        )

    def test_r3_controls(self) -> None:
        self.assertTrue(qsa_prep_rows3_ok(QSA_GOOD), "R3 正例控制未通过")
        self.assertFalse(qsa_prep_rows3_ok(QSA_OLD), "R3 变异体（旧守卫）未被杀")

    # R4 防回归 ------------------------------------------------------------
    def test_r4_live_no_regression(self) -> None:
        self.assertTrue(
            gdn_conv_r3_ok(self.repack),
            "R4a 回归: GDN conv prequant_rN <3> 实例化丢失（imma_repack.hip 锚点）",
        )
        self.assertTrue(
            u4_r8_souter_ok(self.experts),
            "R4b 回归: U4 dense r8 souter 默认 mode=1 或 rows∈[3..8] 分派丢失"
            "（imma_u4_experts.hip imma_musa_u4_dense_r8_souter_mode 锚点）",
        )

    def test_r4_controls(self) -> None:
        self.assertTrue(gdn_conv_r3_ok(GDN_GOOD), "R4a 正例控制未通过")
        self.assertFalse(gdn_conv_r3_ok(GDN_MUTANT), "R4a 变异体（<3>→<8>）未被杀")
        self.assertTrue(u4_r8_souter_ok(SOUTER_GOOD), "R4b 正例控制未通过")
        self.assertFalse(u4_r8_souter_ok(SOUTER_MUTANT), "R4b 变异体（默认 1→0）未被杀")

    # R5 防回归 ------------------------------------------------------------
    def test_r5_live_drw_calls_present(self) -> None:
        self.assertTrue(
            drw_calls_ok(self.seams),
            "R5 回归: DRW5/DRW6 定义或 kept_cur==3 调用点丢失"
            "（seams.cpp sym_pp_draft_rows2_* 锚点）",
        )

    def test_r5_controls(self) -> None:
        self.assertTrue(drw_calls_ok(DRW_GOOD), "R5 正例控制未通过")
        self.assertFalse(drw_calls_ok(DRW_MUTANT), "R5 变异体（调用点删除）未被杀")


if __name__ == "__main__":
    unittest.main(verbosity=2)
