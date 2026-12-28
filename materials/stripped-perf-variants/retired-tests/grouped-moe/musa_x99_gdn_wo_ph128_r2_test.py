#!/usr/bin/env python3
"""Wave X99 GDN wo PH128_R2 钢铁人静态合同（源码审计，不跑引擎、不连远端）。

背景（AGENTS §6.2 战役二主刀 2A 第 2 点 + X94/X95 窄负例复盘）：
  - fast 栈 HERD_MUSA_WO_PERHEAD128=0 时，GDN head32（32x512T @93V）写 FP32
    gated_，随后通用 wo 分支发 2-CTA fast_quant_compact_u8(n=4096)
    + imma_u4_c64_prequant_256cta_rN<2>，每层一次独立量化发射。
  - 旧负例只关闭窄命题：WRITE_PH128=true 让 head32 涨到 119V 且 wo 分发
    写死 <4>（k_p=4，rows=2 一半行组填充空转）；X94 HEAD_AMAX 只省 amax
    重算、仍发独立 64CTA 量化核走 CompactX 语义。
  - 本刀（A1+A2 组合）：head32 本体零改动；在原 fast_quant 发射位替换为
    独立 __global__ per-head128 打包核（目标 <=48V，0-shfl，0-atomic），
    消费者 imma_u4_dense_decode_perhead128 首次放行 rows<=2 -> <2>。
    量化语义由全行单 scale 变为 per-head 128 分块，<2> 与 <4> 归约树不同，
    均非 0-ULP；数值裁决须走远端 KL 门，本测试不验数值，只锁结构与门控。

合同（需求子集 {ph128r2 开关, perhead dispatch, fallback} 保留不同见证行，
不按需求名去重）：
  S1 HERD_MUSA_GDN_WO_PH128_R2 解析器全局唯一、默认 OFF、非法值
     fprintf+std::abort fail-closed（防远端猜值触发 abort 事故链之外的
     静默 OFF 假绿）。
  S2 新量化核为独立 __global__ 定义（不在 gdn_leap.hip、未塞进 head32
     body 模板——O-24：往热核模板塞循环曾使 34V->95V）；核体内
     无 __shfl、无 atomic*（热核 0 全局原子红线）。
  S3 宿主资格门含 rows<=2、w.n_in==4096、scratch 容量、!xq，任一不满足
     不发新路而落回旧 imma_quant_compact_u8+prequant 路（fail-safe 而非
     静默换语义）。
  S4 开关关（默认）时旧路源码仍在且仍被原分支调用——默认位一致。
  S5 perhead128 分发：rows<=2-><2> 仅出现在 HERD_MUSA_GDN_WO_PH128_R2
     门控块内；门控块之外默认路径保持 <4>/<8>/<16>（与 x44 test_06
     改判互为见证）。

本测试只做源码文本审计；对未施工树预期 RED（新开关/新核缺失）。
路径按本文件定位 grouped-moe/src 与 leapquant-v3/src，可从仓库根直接
python3 运行。
"""
from __future__ import annotations

import pathlib
import re
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent  # features/grouped-moe/tests -> repo root
EXPERTS_PATH = HERE.parent / "src" / "imma_u4_experts.hip"
EXPERTS_HPP_PATH = HERE.parent / "src" / "imma_u4_experts.hpp"
GROUPED_HIP_PATH = HERE.parent / "src" / "grouped.hip"
REPACK_PATH = HERE.parent / "src" / "imma_repack.hip"
GDN_LEAP_PATH = REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

ENV_NAME = "HERD_MUSA_GDN_WO_PH128_R2"
PACK_KERNEL_RX = re.compile(r"\b\w*ph128\w*_kernel\b", re.IGNORECASE)


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parser_windows(text: str, radius: int = 700) -> list[str]:
    """每个 getenv(ENV) 命中处取前后窗口，作解析器切片。"""
    wins = []
    for m in re.finditer(rf'std::getenv\s*\(\s*"{ENV_NAME}"\s*\)', text):
        lo = max(0, m.start() - radius)
        hi = min(len(text), m.end() + radius)
        wins.append(text[lo:hi])
    return wins


def extract_kernel_bodies(text: str, name_rx: re.Pattern) -> dict[str, str]:
    """按 __global__ 定义抽核体（花括号配平，去注释）。"""
    bodies: dict[str, str] = {}
    for m in re.finditer(r"__global__\b", text):
        open_brace = text.find("{", m.end())
        semi = text.find(";", m.end())
        if open_brace < 0 or (0 <= semi < open_brace):
            continue
        header = text[m.start():open_brace]
        candidates = [c for c in re.findall(r"\b([A-Za-z_]\w*)\s*\(", header)
                      if c != "__launch_bounds__"]
        if not candidates:
            continue
        name = candidates[-1]
        if not name_rx.fullmatch(name):
            continue
        depth, i, n = 0, open_brace, len(text)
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
                    bodies[name] = strip_comments(text[open_brace:i + 1])
                    break
            i += 1
        else:
            raise AssertionError(f"核函数花括号未闭合: {name}")
    return bodies


class MusaX99GdnWoPh128R2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.experts = read_text(EXPERTS_PATH)
        cls.experts_hpp = read_text(EXPERTS_HPP_PATH)
        cls.grouped = read_text(GROUPED_HIP_PATH)
        cls.repack = read_text(REPACK_PATH)
        cls.gdn = read_text(GDN_LEAP_PATH)
        cls.impl_files = {
            "imma_u4_experts.hip": cls.experts,
            "imma_u4_experts.hpp": cls.experts_hpp,
            "grouped.hip": cls.grouped,
            "imma_repack.hip": cls.repack,
            "gdn_leap.hip": cls.gdn,
        }

    def _dispatch_slice(self) -> str:
        start = self.experts.find(
            "bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,")
        self.assertGreaterEqual(start, 0, "未找到 perhead128 dispatch 函数")
        end = self.experts.find("\n// Wave X25-B1:", start)
        if end < 0:
            end = self.experts.find("\nstatic inline bool imma_musa_u4_dense_r16_m1_enabled", start)
        self.assertGreater(end, start, "perhead128 dispatch 函数边界未找到")
        return self.experts[start:end]

    def test_s1_env_single_parser_fail_closed_default_off(self) -> None:
        wins: list[str] = []
        for fname, text in self.impl_files.items():
            with self.subTest(file=fname):
                wins.extend(parser_windows(text))
        self.assertEqual(len(wins), 1,
                         f"{ENV_NAME} 解析器须全局恰 1 处，实得 {len(wins)}")
        win = strip_comments(wins[0])
        # fail-closed：非法值显式打印开关名并 abort，禁止静默归 OFF。
        self.assertIn("std::fprintf", win, "解析器须含 fprintf fail-closed 报错")
        self.assertIn("std::abort()", win, "解析器须含 std::abort()")
        self.assertIn(ENV_NAME, win)
        # 默认 OFF：未设/空串在 abort 之前早退 false，且 '0' 归 false、'1' 归 true。
        abort_pos = win.find("std::abort()")
        default_re = re.compile(
            r"if\s*\(\s*!\s*v\b[^)]*\)\s*(?:\{\s*)?return\s+false\s*;")
        m = default_re.search(win)
        self.assertIsNotNone(m, "解析器须对未设 env 早退 return false（默认 OFF）")
        self.assertLess(m.start(), abort_pos, "默认 OFF 早退须在非法值 abort 之前")
        self.assertRegex(win, r"'0'\s*&&\s*v\[1\]\s*==\s*'\\0'[^}]*return\s+false",
                         "解析器须把 '0' 显式归 false")
        self.assertRegex(win, r"'1'\s*&&\s*v\[1\]\s*==\s*'\\0'[^}]*return\s+true",
                         "解析器须把 '1' 显式归 true")
        # 禁止 cdm_overlap_env_on 式静默口径（仅 strcmp=="1" 则归 OFF）。
        self.assertNotRegex(win, r"return\s+v\s*&&\s*std::strcmp\s*\(\s*v\s*,\s*\"1\"\s*\)",
                            "禁止 strcmp 静默 OFF 口径")

    def test_s2_pack_kernel_standalone_zero_shfl_zero_atomic(self) -> None:
        # 新开关不得出现在 head32 所在地文件：A2 要求 head32 本体零改动。
        self.assertNotIn(ENV_NAME, self.gdn,
                         "gdn_leap.hip 不得出现新开关（head32 93V 本体零改动）")
        bodies = extract_kernel_bodies(self.experts, PACK_KERNEL_RX)
        packers = {k: v for k, v in bodies.items() if "pack" in k.lower()}
        self.assertTrue(packers,
                        "须存在独立 __global__ per-head128 打包核（名含 ph128+pack）于 "
                        "imma_u4_experts.hip")
        for name, body in packers.items():
            with self.subTest(kernel=name):
                self.assertIsNone(re.search(r"__shfl\w*", body),
                                  f"{name} 不得含 __shfl（0-shfl 红线）")
                self.assertIsNone(re.search(r"\batomic\w*", body),
                                  f"{name} 不得含 atomic*（热核 0 全局原子）")
        self.assertNotIn("leap_q4_gdn_raw_fp16_head32_512_musa_body", "".join(packers),
                         "打包核不得塞进 head32 body")

    def test_s3_host_gate_and_fallback(self) -> None:
        # 资格门与新路发射应位于通用 dense decode 函数内：取该函数切片。
        anchors = [m.start() for m in re.finditer(
            rf"\b\w*{ENV_NAME.lower()}\w*\s*\(\s*\)|{ENV_NAME}", self.experts)]
        self.assertTrue(anchors, "imma_u4_experts.hip 须出现新开关/新路接线")
        fn_start = self.experts.rfind(
            "bool imma_u4_dense_decode(", 0, anchors[-1])
        self.assertGreaterEqual(fn_start, 0,
                                "新路应接线于 imma_u4_dense_decode 通用分发内")
        nxt = self.experts.find("\n// Wave CDM-7B", fn_start)
        fn = strip_comments(self.experts[fn_start:nxt if nxt > 0 else fn_start + 12000])
        self.assertRegex(fn, r"rows\s*<=\s*2", "资格门须含 rows<=2")
        self.assertRegex(fn, r"w\.n_in\s*==\s*4096", "资格门须含 w.n_in==4096")
        self.assertRegex(fn, r"!\s*xq\b", "资格门须含 !xq（FP32 输入限定）")
        self.assertRegex(fn, r"\b\w*scratch\w*\b", "资格门须核 scratch 容量")
        self.assertRegex(fn, r"imma_ph128_row_bytes|4352",
                         "PH128 布局应经 imma_ph128_row_bytes 定尺寸（4352B/行）")
        disabled = re.search(
            r"if\s*\(([^()]*(?:\)[^()]*)*?)\)\s*(?:imma_quant_compact_u8|return\s+imma_u4_dense_decode_prequant)",
            fn)
        self.assertIn("imma_quant_compact_u8(", fn,
                      "旧路 imma_quant_compact_u8 调用须在同一分发内保留（fallback）")
        self.assertIn("imma_u4_dense_decode_prequant(", fn,
                      "旧路 imma_u4_dense_decode_prequant 须保留（fallback）")
        self.assertTrue(disabled or "imma_quant_compact_u8(" in fn)

    def test_s4_old_path_intact_when_switch_off(self) -> None:
        # 默认（开关关）尾段旧路逐字保留：quant -> prequant 两连调用。
        tail = ("ImmaCompactX cx{};\n"
                "    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, "
                "x_scratch_bytes, stream, &cx, w_smooth)) return false;\n"
                "    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);")
        self.assertIn(tail, self.experts,
                      "旧路尾段（imma_quant_compact_u8+prequant）须逐字保留")

    def test_s5_perhead_r2_only_inside_env_gate(self) -> None:
        dispatch = self._dispatch_slice()
        marker_rx = re.compile(rf"if\s*\([^)]*\)\s*\{{[^}}]*{ENV_NAME}|{ENV_NAME}|\w*ph128_r2\w*\s*\(\s*\)",
                               re.IGNORECASE)
        self.assertTrue(marker_rx.search(dispatch) or
                        re.search(r"ph128_r2", dispatch, re.IGNORECASE),
                        "perhead128 分发须含 PH128_R2 门控块")
        gate = re.search(r"if\s*\(\s*(?:\w*ph128_r2\w*\s*\(\s*\)|[^)]*HERD_MUSA_GDN_WO_PH128_R2[^)]*)"
                         r"\s*&&\s*px\.rows\s*<=\s*2\s*\)\s*\{", dispatch, re.IGNORECASE)
        self.assertIsNotNone(gate,
                             "须有 if (新开关使能 && px.rows<=2) 门控块")
        gated = dispatch[gate.start():]
        close = gated.find("\n    } else if (px.rows <= 4)")
        self.assertGreater(close, 0, "门控块后应接默认 px.rows<=4 支路")
        block = gated[:close]
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<2>", block,
                      "门控块内须含 perhead128_256cta_rN_kernel<2> 启动")
        outside = dispatch[:gate.start()] + gated[close:]
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<4>", outside,
                      "默认路径须保留 <4> 启动")
        self.assertNotIn("imma_u4_c64_perhead128_256cta_rN_kernel<2>", outside,
                         "门控块外默认路径不得含裸 <2> 启动")


if __name__ == "__main__":
    unittest.main()
