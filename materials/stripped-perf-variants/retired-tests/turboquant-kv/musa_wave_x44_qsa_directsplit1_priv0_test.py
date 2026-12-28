#!/usr/bin/env python3
"""Wave X44: ``ov_saw_regq_hottail_scan`` kDirectSplit1 MUSA 尾声去 priv=64 静态契约测试（RED 合同）。

背景（scout-attnprivscout + §7.23.2 ELF PASS2）:
- ``QsaFuseMode::kDirectSplit1 == 1`` 是短上下文（``bound <= 64``、``splits == 1``）
  默认可达生产路径（非 ``HERD_MUSA_QSA_FUSE_MERGE`` 控制的 ``kFusedMulti == 2``）。
- 远端 ELF PASS2 中 ``ov_saw_skinny_hot`` 与 ``ov_saw_skinny_window_hot`` 两个精确族下
  ``FuseMode == 1`` 的 6 枚核全部 ``priv=64``（含 2 枚默认可达 ``false/false`` 核），
  而 ``kSplit`` / ``kFusedMulti`` 的 ``false/false`` 核均为 ``priv=0``。
- 根因锚点：``ov_saw_regq_hottail_scan`` 声明 ``float acc[8][2]{}``（精确 64 B），
  全函数唯一未展开的动态下标访问位于 ``kDirectSplit1`` 的 MUSA 尾声块
  （``#pragma unroll 1`` 修饰 ``for (int hh = 0; hh < 8; ++hh)`` 并读 ``acc[hh][0..1]``），
  阻断 LLVM SROA 标量化导致整块 64 B 数组落私有栈。

合同（Option A，仅改 kDirectSplit1 MUSA 尾声块）:
  P1 禁止动态下标：尾声块内不得出现 ``acc[hh]``（阻断动态索引溢栈）。
  P2 保留外层防膨胀循环：尾声块内仍保留 ``#pragma unroll 1``、
     ``for (int hh = 0; hh < 8; ++hh)`` 与 ``ov_saw_wht128_store_smem_128t(``。
  P3 完整 8 路常量分发：尾声块内含 ``switch (hh)``，每个 ``k in 0..7`` 对应
     ``case k:`` 支内均含常量下标 ``acc[k][0]`` 与 ``acc[k][1]``，并将标量结果
     经 ``ov_signed`` 写入 ``smem_v[0][d0]`` 与 ``smem_v[0][d0 + 1]``。
  P4 零新增违禁原语：尾声块内不得出现 ``atomicAdd``、``__shfl``、``__ballot``、
     ``__musa_barrier_slc``。
  P5 护栏未回退：128T 目标扫描体无 ``sa.query`` 且保留 ``!QrSmem`` 下 ``<= 3072u``
     SMEM ``static_assert``；独立 ``__shared__ float s_shrink`` 仍在；
     双核 ``ov_saw_regq_hottail_scan_256t_dual`` 仍保留停放 ``s_args.query``。

变异体（全部须被对应评估器杀死）:
  M1 把 ``switch (hh)`` 还原为 ``acc[hh][0]`` / ``acc[hh][1]`` 动态索引（杀 P1 & P3）；
  M2 删除 ``case 7`` 常量支（杀 P3）；
  M3 把 ``case 3`` 的 ``acc[3][1]`` 篡改为 ``acc[3][0]``（杀 P3）；
  M4 删除尾声块内 ``#pragma unroll 1``（杀 P2）；
  外加 stripped 负控（删尾声块后 P1–P4 全假）与 P5 护栏负控（防评估器空转）。

本测试仅锁源码静态形态；真实 ``priv=0`` / VGPR / SMEM 须经远端单次编译与 ELF 审计独立证实。
运行: PYTHONDONTWRITEBYTECODE=1 python3 <本文件>
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"

TARGET_SCAN = "ov_saw_regq_hottail_scan("
TARGET_DUAL = "ov_saw_regq_hottail_scan_256t_dual("
TARGET_MERGE = "ov_saw_skinny_fuse_merge_kh("

DIRECT_SPLIT1_COND = "if constexpr (FuseMode == QsaFuseMode::kDirectSplit1)"
MUSA_GUARD = "#if defined(__MUSA_BUILD__)"

OPTION_A_EPILOGUE = """            // Wave X2 (CF-06): 0-shfl ping-pong SMEM WHT128 (reuses smem_v[2][256], 0 extra SMEM, 0-ULP).
#pragma unroll 1
            for (int hh = 0; hh < 8; ++hh) {
                const int d0 = tid * 2;
                float a0 = 0.0f, a1 = 0.0f;
                switch (hh) {
                    case 0: a0 = acc[0][0]; a1 = acc[0][1]; break;
                    case 1: a0 = acc[1][0]; a1 = acc[1][1]; break;
                    case 2: a0 = acc[2][0]; a1 = acc[2][1]; break;
                    case 3: a0 = acc[3][0]; a1 = acc[3][1]; break;
                    case 4: a0 = acc[4][0]; a1 = acc[4][1]; break;
                    case 5: a0 = acc[5][0]; a1 = acc[5][1]; break;
                    case 6: a0 = acc[6][0]; a1 = acc[6][1]; break;
                    case 7: a0 = acc[7][0]; a1 = acc[7][1]; break;
                    default: break;
                }
                smem_v[0][d0]     = ov_signed(a0, ov_sign2, d0 & 127);
                smem_v[0][d0 + 1] = ov_signed(a1, ov_sign2, (d0 + 1) & 127);
                __syncthreads();
                const float total = shrink[hh];
                const float denom = total > 0.f ? kUnit / total : 0.f;
                ov_saw_wht128_store_smem_128t(smem_v, denom, out_e, kh_e * 8 + hh, tid);
                if (hh < 7) __syncthreads();
            }
"""

def strip_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释（替换为空格，保持长度/行号不变），保留字符串与预处理指令。"""
    out = list(src)
    i, n = 0, len(src)
    state = "code"
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            elif c == "/" and nxt == "/":
                state = "line"
                out[i] = out[i + 1] = " "
                i += 2
                continue
            elif c == "/" and nxt == "*":
                state = "block"
                out[i] = out[i + 1] = " "
                i += 2
                continue
        elif state in ("str", "chr"):
            quote = '"' if state == "str" else "'"
            if c == "\\":
                i += 2
                continue
            if c == quote:
                state = "code"
        elif state == "line":
            if c == "\n":
                state = "code"
            else:
                out[i] = " "
        elif state == "block":
            if c == "*" and nxt == "/":
                out[i] = out[i + 1] = " "
                state = "code"
                continue
            if c != "\n":
                out[i] = " "
        i += 1
    return "".join(out)

def extract_body(src: str, marker: str) -> str:
    """从 marker 处第一个 '{' 起括号平衡提取完整函数体。"""
    idx = src.find(marker)
    if idx < 0:
        return ""
    brace = src.find("{", idx)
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
                return src[idx : i + 1]
    return ""

def _extract_brace_block(text: str, start_idx: int) -> tuple[int, int]:
    """返回从 start_idx 后首个 '{' 起匹配 '}' 的起止切片区间 (s, e)，失败返回 (-1, -1)。"""
    brace = text.find("{", start_idx)
    if brace < 0:
        return -1, -1
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start_idx, i + 1
    return -1, -1

def find_kdirectsplit1_musa_epilogue_span(src: str) -> tuple[int, int]:
    """定位 ov_saw_regq_hottail_scan 内 kDirectSplit1 的 MUSA 尾声块 (#if..#else 之间)。

    注意：函数体含两处 kDirectSplit1（首部空 split 64B 快速返回与尾部 WHT128 尾声），
    只选取含 ``#if defined(__MUSA_BUILD__)`` 的尾声块。返回在 ``src`` 中的 [start, end) 偏移。
    """
    code = strip_comments(src)
    fn_idx = code.find(TARGET_SCAN)
    if fn_idx < 0:
        return -1, -1
    fn_body = extract_body(code, TARGET_SCAN)
    if not fn_body:
        return -1, -1

    pos = 0
    while True:
        hit = fn_body.find(DIRECT_SPLIT1_COND, pos)
        if hit < 0:
            return -1, -1
        blk_s, blk_e = _extract_brace_block(fn_body, hit)
        if blk_s < 0:
            return -1, -1
        blk = fn_body[blk_s:blk_e]
        m_if = blk.find(MUSA_GUARD)
        if m_if >= 0:
            # 跳过 #if 行本身，向下追踪预处理嵌套直至顶层 #else。
            after_if = blk.find("\n", m_if)
            if after_if < 0:
                return -1, -1
            body_start = after_if + 1
            depth = 1
            cur = body_start
            while cur < len(blk):
                nl = blk.find("\n", cur)
                line_end = len(blk) if nl < 0 else nl + 1
                stripped = blk[cur:line_end].lstrip()
                if stripped.startswith("#if"):
                    depth += 1
                elif stripped.startswith("#endif"):
                    depth -= 1
                    if depth == 0:
                        return -1, -1
                elif stripped.startswith("#else") and depth == 1:
                    abs_s = fn_idx + blk_s + body_start
                    abs_e = fn_idx + blk_s + cur
                    return abs_s, abs_e
                cur = line_end
            return -1, -1
        pos = blk_e

def extract_epilogue(src: str) -> str:
    """提取剥离注释后的 kDirectSplit1 MUSA 尾声块文本。"""
    s, e = find_kdirectsplit1_musa_epilogue_span(src)
    if s < 0 or e <= s:
        return ""
    return strip_comments(src)[s:e]

# ---------------------------------------------------------------------------
# 评估器（P1–P5，live 与变异体共用同一判据）
# ---------------------------------------------------------------------------

def no_dynamic_acc_index_ok(src: str) -> bool:
    """P1：尾声块非空且绝对不得出现动态下标 acc[hh]。"""
    ep = extract_epilogue(src)
    if not ep:
        return False
    return ("acc[hh]" not in ep) and (re.search(r"\bacc\s*\[\s*hh\b", ep) is None)

def outer_unroll1_loop_ok(src: str) -> bool:
    """P2：保留外层 #pragma unroll 1、for (int hh = 0; hh < 8; ++hh) 与 WHT128 存储调用。"""
    ep = extract_epilogue(src)
    if not ep:
        return False
    return (
        re.search(r"#\s*pragma\s+unroll\s+1\b", ep) is not None
        and re.search(r"for\s*\(\s*int\s+hh\s*=\s*0\s*;\s*hh\s*<\s*8\s*;\s*\+\+hh\s*\)", ep) is not None
        and "ov_saw_wht128_store_smem_128t(" in ep
    )

def const_switch8_dispatch_ok(src: str) -> bool:
    """P3：完整 8 路 switch(hh) 常量分发（case 0..7 均含 acc[k][0] 与 acc[k][1]）并经 ov_signed 写入 smem_v。"""
    ep = extract_epilogue(src)
    if not ep:
        return False
    m_sw = re.search(r"\bswitch\s*\(\s*hh\s*\)", ep)
    if not m_sw:
        return False
    sw_s, sw_e = _extract_brace_block(ep, m_sw.start())
    if sw_s < 0:
        return False
    sw_block = ep[sw_s:sw_e]

    for k in range(8):
        m_case = re.search(rf"\bcase\s+{k}\s*:", sw_block)
        if not m_case:
            return False
        after = sw_block[m_case.end() :]
        m_next = re.search(r"\b(?:case\s+\d+\s*:|default\s*:)", after)
        arm = after[: m_next.start()] if m_next else after
        if re.search(rf"\bacc\s*\[\s*{k}\s*\]\s*\[\s*0\s*\]", arm) is None:
            return False
        if re.search(rf"\bacc\s*\[\s*{k}\s*\]\s*\[\s*1\s*\]", arm) is None:
            return False

    has_d0 = re.search(r"smem_v\s*\[\s*0\s*\]\s*\[\s*d0\s*\]\s*=\s*ov_signed\s*\(", ep) is not None
    has_d1 = re.search(r"smem_v\s*\[\s*0\s*\]\s*\[\s*d0\s*\+\s*1\s*\]\s*=\s*ov_signed\s*\(", ep) is not None
    return has_d0 and has_d1

def no_forbidden_primitives_ok(src: str) -> bool:
    """P4：尾声块非空且零新增 atomicAdd/__shfl/__ballot/__musa_barrier_slc。"""
    ep = extract_epilogue(src)
    if not ep:
        return False
    banned = ("atomicAdd", "__shfl", "__ballot", "__musa_barrier_slc")
    return all(tok not in ep for tok in banned)

def fences_intact_ok(src: str) -> bool:
    """P5：三道既有护栏均未回退（128T 裸参+SMEM3072、独立 s_shrink、双核停放 s_args.query）。"""
    code = strip_comments(src)
    hottail = extract_body(code, TARGET_SCAN)
    dual = extract_body(code, TARGET_DUAL)
    merge = extract_body(code, TARGET_MERGE)
    if not hottail or not dual or not merge:
        return False

    # 128T 目标扫描体无 sa.query 且保留 !QrSmem <= 3072u SMEM static_assert。
    if re.search(r"\bsa\.query\b", hottail) is not None:
        return False
    if re.search(
        r"if\s+constexpr\s*\(\s*!QrSmem\s*\)\s*\{[^}]*static_assert\s*\([^;]*?<=\s*3072u\b",
        hottail,
        re.S,
    ) is None:
        return False

    # 独立 __shared__ float s_shrink 仍在 ov_saw_skinny_fuse_merge_kh 内。
    if re.search(r"__shared__\s+float\s+s_shrink\s*;", merge) is None:
        return False

    # 双核 ov_saw_regq_hottail_scan_256t_dual 仍保留停放 s_args.query。
    if re.search(r"\bs_args\.query\b", dual) is None:
        return False

    return True

EPILOGUE_EVALUATORS = [
    no_dynamic_acc_index_ok,
    outer_unroll1_loop_ok,
    const_switch8_dispatch_ok,
    no_forbidden_primitives_ok,
]

ALL_EVALUATORS = EPILOGUE_EVALUATORS + [fences_intact_ok]

def evaluate(src: str) -> list[str]:
    """返回全部未通过规则名列表（空 = 全绿）。"""
    checks = [
        ("P1_DYNAMIC_ACC_HH_PRESENT", no_dynamic_acc_index_ok),
        ("P2_OUTER_UNROLL1_LOOP_BROKEN", outer_unroll1_loop_ok),
        ("P3_CONST_SWITCH8_DISPATCH_BROKEN", const_switch8_dispatch_ok),
        ("P4_FORBIDDEN_PRIMITIVE_PRESENT", no_forbidden_primitives_ok),
        ("P5_FENCES_REGRESSED", fences_intact_ok),
    ]
    return [name for name, fn in checks if not fn(src)]

# ---------------------------------------------------------------------------
# 变异体构造（优先基于 live 文本；RED 阶段 live 未落 Option A 时自动构造等价绿基线再变异）
# ---------------------------------------------------------------------------

def _make_green_base(live: str) -> str:
    if not evaluate(live):
        return live
    s, e = find_kdirectsplit1_musa_epilogue_span(live)
    if s < 0 or e <= s:
        return live
    return live[:s] + OPTION_A_EPILOGUE + live[e:]

def _mutate_m1_restore_dynamic_acc(base: str) -> str:
    """M1：把 switch (hh) 还原为动态下标 acc[hh][0]/acc[hh][1]。"""
    s, e = find_kdirectsplit1_musa_epilogue_span(base)
    if s < 0:
        return base
    ep = base[s:e]
    ep_code = strip_comments(ep)
    m_sw = re.search(r"\bswitch\s*\(\s*hh\s*\)", ep_code)
    if not m_sw:
        return base
    sw_s, sw_e = _extract_brace_block(ep_code, m_sw.start())
    if sw_s < 0:
        return base
    mut_ep = ep[:sw_s] + "a0 = acc[hh][0]; a1 = acc[hh][1];" + ep[sw_e:]
    return base[:s] + mut_ep + base[e:]

def _mutate_m2_drop_case7(base: str) -> str:
    """M2：删除尾声块内 case 7 常量支（基于去注释等长索引，免疫注释干扰）。"""
    s, e = find_kdirectsplit1_musa_epilogue_span(base)
    if s < 0:
        return base
    ep = base[s:e]
    ep_code = strip_comments(ep)
    m = re.search(r"(?m)^[^\n]*\bcase\s+7\s*:[^\n]*\n?", ep_code)
    if not m:
        return base
    mut_ep = ep[: m.start()] + ep[m.end() :]
    return base[:s] + mut_ep + base[e:]

def _mutate_m3_corrupt_case3_lane1(base: str) -> str:
    """M3：把 case 3 的 acc[3][1] 篡改为 acc[3][0]，漏掉通道 1 常量下标。"""
    s, e = find_kdirectsplit1_musa_epilogue_span(base)
    if s < 0:
        return base
    ep = base[s:e]
    ep_code = strip_comments(ep)
    m = re.search(r"\bacc\s*\[\s*3\s*\]\s*\[\s*1\s*\]", ep_code)
    if not m:
        return base
    mut_ep = ep[: m.start()] + "acc[3][0]" + ep[m.end() :]
    return base[:s] + mut_ep + base[e:]

def _mutate_m4_drop_unroll1(base: str) -> str:
    """M4：删除尾声块内真正的 #pragma unroll 1 预处理行（不误删注释）。"""
    s, e = find_kdirectsplit1_musa_epilogue_span(base)
    if s < 0:
        return base
    ep = base[s:e]
    ep_code = strip_comments(ep)
    m = re.search(r"(?m)^\s*#\s*pragma\s+unroll\s+1\b[^\n]*\n?", ep_code)
    if not m:
        return base
    mut_ep = ep[: m.start()] + ep[m.end() :]
    return base[:s] + mut_ep + base[e:]

class TestQsaDirectSplit1Priv0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC.read_text(encoding="utf-8", errors="replace")
        cls.green_base = _make_green_base(cls.src)

    def test_p1_no_dynamic_acc_index(self) -> None:
        self.assertTrue(
            no_dynamic_acc_index_ok(self.src),
            "P1: kDirectSplit1 MUSA 尾声块不得含动态下标 acc[hh]（阻断 SROA 导致 priv=64）",
        )

    def test_p2_outer_unroll1_loop(self) -> None:
        self.assertTrue(
            outer_unroll1_loop_ok(self.src),
            "P2: kDirectSplit1 MUSA 尾声块须保留 #pragma unroll 1 + for(hh=0..7) + ov_saw_wht128_store_smem_128t",
        )

    def test_p3_const_switch8_dispatch(self) -> None:
        self.assertTrue(
            const_switch8_dispatch_ok(self.src),
            "P3: kDirectSplit1 MUSA 尾声块须用 switch(hh) 8 路常量下标 acc[0..7][0..1] 并经 ov_signed 写 smem_v[0][d0/d0+1]",
        )

    def test_p4_no_forbidden_primitives(self) -> None:
        self.assertTrue(
            no_forbidden_primitives_ok(self.src),
            "P4: kDirectSplit1 MUSA 尾声块不得新增 atomicAdd/__shfl/__ballot/__musa_barrier_slc",
        )

    def test_p5_fences_intact(self) -> None:
        self.assertTrue(
            fences_intact_ok(self.src),
            "P5: 既有护栏回退（128T 无 sa.query + !QrSmem<=3072u / 独立 s_shrink / 双核保留 s_args.query）",
        )

    def test_positive_control_live(self) -> None:
        self.assertEqual([], evaluate(self.src), f"live 合同失败项: {evaluate(self.src)}")

    def test_mutants_killed(self) -> None:
        # 先验证变异母本本身通过全部 P1–P5 评估器（防母本失效导致假杀）。
        self.assertEqual([], evaluate(self.green_base), f"变异母本未通过正例检查: {evaluate(self.green_base)}")

        m1 = _mutate_m1_restore_dynamic_acc(self.green_base)
        self.assertNotEqual(m1, self.green_base, "M1 变异未生效")
        self.assertFalse(no_dynamic_acc_index_ok(m1), "M1 逃逸：未被 P1 (no_dynamic_acc_index_ok) 杀死")
        self.assertFalse(const_switch8_dispatch_ok(m1), "M1 逃逸：未被 P3 (const_switch8_dispatch_ok) 杀死")

        m2 = _mutate_m2_drop_case7(self.green_base)
        self.assertNotEqual(m2, self.green_base, "M2 变异未生效")
        self.assertFalse(const_switch8_dispatch_ok(m2), "M2 逃逸：删 case 7 未被 P3 杀死")

        m3 = _mutate_m3_corrupt_case3_lane1(self.green_base)
        self.assertNotEqual(m3, self.green_base, "M3 变异未生效")
        self.assertFalse(const_switch8_dispatch_ok(m3), "M3 逃逸：篡改 case 3 acc[3][1]->acc[3][0] 未被 P3 杀死")

        m4 = _mutate_m4_drop_unroll1(self.green_base)
        self.assertNotEqual(m4, self.green_base, "M4 变异未生效")
        self.assertFalse(outer_unroll1_loop_ok(m4), "M4 逃逸：删 #pragma unroll 1 未被 P2 杀死")

    def test_stripped_negative_control(self) -> None:
        s, e = find_kdirectsplit1_musa_epilogue_span(self.green_base)
        self.assertGreater(e, s, "未能定位 kDirectSplit1 MUSA 尾声块")
        stripped = self.green_base[:s] + self.green_base[e:]
        for ev in EPILOGUE_EVALUATORS:
            self.assertFalse(ev(stripped), f"删尾声块后评估器仍真（空转）: {ev.__name__}")

        # P5 护栏独立负控：破坏任一护栏必须令 fences_intact_ok 返回 False。
        no_shrink = self.green_base.replace("__shared__ float s_shrink;", "float s_shrink;", 1)
        self.assertNotEqual(no_shrink, self.green_base)
        self.assertFalse(fences_intact_ok(no_shrink), "P5 负控失败：删 __shared__ float s_shrink 未被杀死")

        dual_unparked = self.green_base.replace("s_args.query", "s_args.dropped_query")
        self.assertNotEqual(dual_unparked, self.green_base)
        self.assertFalse(fences_intact_ok(dual_unparked), "P5 负控失败：双核删 s_args.query 未被杀死")

if __name__ == "__main__":
    unittest.main(verbosity=2)
