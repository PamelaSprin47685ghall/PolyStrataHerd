#!/usr/bin/env python3
"""Wave DF2-DUAL Contract RED Suite (S80 B=2 DFlash-2 wiring).

静态合同测试（只读源码，不编译、不跑真机）。逐条钉死 DFlash-2「2 流转伪多流」
接线完成后应成立的合同；对当前未接线代码预期 RED，失败点必须指向合同缺失。
接线域（seams.cpp 归属释放后）按本文件逐条落盘即可转绿。

Ordered Requirement List（N = 4， preserves precedence）:
  C1_DUAL_TIKTOK_DISPATCH     : 双流不再被写死短接——新函数
                                musa_sym_pp_bgen_df2_tiktok 存在且被分派，
                                或短接点在 DF2 双流开启条件下改走 DF2 路径。
  C2_DUAL_BATCH_MTP_ALLOW     : musa_dual_batch_mtp_enabled 对 DF2 双流放行
                                （HERD_MUSA_BATCH_MTP 之外有 DF2 双流 opt-in）。
  C3_DUAL_SLOT_INDEPENDENT    : 双槽独立 tap/state——seams 侧每槽独立 FastDF2
                                实例/克隆接线，或 Impl 出现第二槽字段；
                                且共享权重经 clone_shared_weights_from 复用。
  C4_PENDING_GUARD            : df2_pending_n_ 不误触发——on_read_done 消费前
                                校验 pending 位置与本次读区间连续。

当前阻塞点锚点（侦察实测，HEAD 9c84c1f）：
  - seams.cpp:14091-14093 musa_dflash2_split_init 写死 q4_1->draft_=false /
    block_guess_=true；入口门 musa_sym_pp_bgen_mtp_tiktok(seams.cpp:17653)
    要求 e1->draft_；分派点 seams.cpp:20205-20206 if(e0.steps_guesses())。
  - batch-copy-draft/src/seams.cpp:531,551,571,596 musa_dual_batch_mtp_enabled
    （及三路 ROCm 门）拒绝 block_guess_；无 DF2 双流 opt-in。
  - musa_fast_dflash2.hip Impl(:2143) 单槽字段；clone_shared_weights_from
    (:3128)/draft_launch(:3773)/draft_finish(:3870) 已声明已实现，但
    seams.cpp 零调用；SplitState(:13716) 仅 slots[2] 上游壳 + 单 fast_df2。
  - seams.cpp:14223 on_read_done 无位置连续校验即 context() 消费 pending；
    guess_block(:14280) 已有 df2_pending_pos0_+n_==pos_ 校验可镜像。
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
SEAMS_CPP = GM_SRC / "seams.cpp"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"
FAST_HPP = GM_SRC / "musa_fast_dflash2.hpp"
BATCH_SEAMS_CPP = REPO_ROOT / "features" / "batch-copy-draft" / "src" / "seams.cpp"


def strip_comments(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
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
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                out_ch = ch
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str) -> str | None:
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?(?:[A-Za-z_]\w*::)*\b{re.escape(name)}\s*\("
    )
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        while True:
            prev_nl = src.rfind("\n", 0, max(0, start - 1))
            if prev_nl < 0:
                break
            prev_ln = src[prev_nl + 1 : start].strip()
            if any(
                k in prev_ln
                for k in ("__global__", "__device__", "__host__", "__launch_bounds__", "template", "__forceinline__")
            ):
                start = prev_nl + 1
                continue
            break
        return src[start : rb + 1]
    return None


def _safe_read(path: pathlib.Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


# =============================================================================
# C1: 双流分派合同
# =============================================================================

def audit_c1(seams_clean: str) -> list[str]:
    errs: list[str] = []
    df2_fn = extract_function(seams_clean, "musa_sym_pp_bgen_df2_tiktok")
    if df2_fn is None:
        errs.append(
            "C1_DF2_TIKTOK_MISSING: musa_sym_pp_bgen_df2_tiktok 未定义"
            "（seams.cpp:14091-14093 写死 q4_1->draft_=false/block_guess_=true，"
            "seams.cpp:17653 TikTok 入口门要求 e1->draft_，永假）"
        )
        return errs
    # 存在定义后还要被分派点引用（定义与引用两处）。
    refs = len(re.findall(r"\bmusa_sym_pp_bgen_df2_tiktok\s*\(", seams_clean))
    if refs < 2:
        errs.append(
            f"C1_DF2_TIKTOK_NOT_DISPATCHED: 仅 {refs} 处引用，未在分派点被调用"
            "（分派点 seams.cpp:20205-20206 if(e0.steps_guesses())）"
        )
    return errs


# =============================================================================
# C2: dual_batch_mtp 放行合同
# =============================================================================

def audit_c2(batch_clean: str) -> list[str]:
    errs: list[str] = []
    fn = extract_function(batch_clean, "musa_dual_batch_mtp_enabled")
    if fn is None:
        return ["C2_GATE_FN_MISSING: musa_dual_batch_mtp_enabled 未找到"]
    # DF2 双流放行证据：在门函数内出现 DF2 相关 opt-in 标识（环境变量、helper 或字段）。
    df2_markers = [
        r"DF2|DFlash2|dflash",
        r"musa_dflash2|musa_fast_dflash2|herd_musa_df2",
        r"HERD_MUSA_(?:DF2|DFLASH2)",
        r"df2_dual|df2.*dual|dual.*df2",
        r"block_guess_.*(?:allow|permit|bypass|df2)",
    ]
    if not any(re.search(p, fn) for p in df2_markers):
        errs.append(
            "C2_NO_DF2_ALLOW: musa_dual_batch_mtp_enabled 无 DF2 双流放行证据"
            "（batch-copy-draft/src/seams.cpp:531 等四处对 block_guess_ 硬拒）"
        )
    return errs


# =============================================================================
# C3: 双槽独立合同（双端互斥 witness）
# =============================================================================

def _seams_dual_slot_witness(seams_clean: str) -> bool:
    """seams 侧第二槽证据：SplitState 出现第二 FastDF2 实例/数组槽位，
    或 clone_shared_weights_from 被调用完成双槽接线。"""
    st = extract_function(seams_clean, "struct MusaDflash2SplitState") or ""
    # extract_function 对 struct 不适用，退化为窗口搜索。
    m = re.search(r"struct\s+MusaDflash2SplitState\s*\{", seams_clean)
    window = seams_clean[m.start() : m.start() + 2500] if m else ""
    patterns = [
        r"fast_df2\s*\[\s*2\s*\]",
        r"fast_df2_\w*\s*\[",
        r"std::array\s*<\s*(?:gm::)?MusaFastDflash2",
        r"std::unique_ptr\s*<\s*(?:gm::)?MusaFastDflash2\s*>\s*\w*\s*\[",
        r"second(_slot|_df2|_fast)|fast_df2_1\b|fdf2_1\b|df2_slot_1|tap_slots",
    ]
    if any(re.search(p, window) for p in patterns):
        return True
    # 接线证据：split_init 内第二槽创建/赋值或 clone 调用。
    init_fn = extract_function(seams_clean, "musa_dflash2_split_init") or ""
    if "clone_shared_weights_from" in init_fn:
        return True
    if re.search(r"(?:fast_df2|fdf2)\s*(?:_|\[|->|\.)\s*(?:1|second|slot_?1)", init_fn):
        return True
    if len(re.findall(r"make_unique\s*<\s*(?:gm::)?MusaFastDflash2\s*>", init_fn)) >= 2:
        return True
    return False


def _impl_second_slot_witness(hip_clean: str) -> bool:
    """Impl 侧第二槽证据：Impl 结构体出现第二槽字段（区别于 SharedWeights 共享本体）。"""
    m = re.search(r"struct\s+MusaFastDflash2::Impl\s*\{", hip_clean)
    if not m:
        return False
    lb = hip_clean.find("{", m.start())
    rb = find_matching(hip_clean, lb, "{", "}")
    if rb < 0:
        return False
    body = hip_clean[lb : rb + 1]
    # 去掉 SharedWeights 子结构体与 LayerW，剩余字段区找第二槽。
    body_wo_shared = re.sub(r"struct\s+SharedWeights\s*\{.*?\n\s*\};", "", body, flags=re.S)
    body_wo_layer = re.sub(r"struct\s+LayerW\s*\{.*?\n\s*\};", "", body_wo_shared, flags=re.S)
    patterns = [
        r"\[\s*2\s*\]\s*;?\s*$",
        r"(?:slot|Slot|SLOT)\s*_?\s*[12]\b",
        r"second(_slot)?\b",
        r"tap_slots|slots\s*\[",
        r"std::array\s*<[^>]*,\s*2\s*>",
        r"std::unique_ptr\s*<\s*(?:MusaFastDflash2|Impl)",
    ]
    for p in patterns:
        for hit in re.finditer(p, body_wo_layer, flags=re.M):
            # 排除仅出现在注释之外的真字段行需含分号或数组声明形态由 strip_comments 保证。
            line_start = body_wo_layer.rfind("\n", 0, hit.start()) + 1
            line_end = body_wo_layer.find("\n", hit.end())
            line = body_wo_layer[line_start : line_end if line_end >= 0 else len(body_wo_layer)]
            if ";" in line:
                return True
    return False


def audit_c3(seams_clean: str, hip_clean: str, hpp_clean: str) -> list[str]:
    errs: list[str] = []
    # 前置：共享/异步 API 本体须在位（当前已在位，防接线域误删）。
    for sym, code in (
        ("clone_shared_weights_from", "C3_API_MISSING_CLONE"),
        ("draft_launch", "C3_API_MISSING_LAUNCH"),
        ("draft_finish", "C3_API_MISSING_FINISH"),
    ):
        if sym not in hpp_clean and sym not in hip_clean:
            errs.append(f"{code}: {sym} 在公开 API 中缺失")
    # 核心：双端互斥 witness —— Impl 第二槽，或 seams 每槽独立实例 + clone 复用。
    impl_w = _impl_second_slot_witness(hip_clean)
    seams_w = _seams_dual_slot_witness(seams_clean)
    init_fn = extract_function(seams_clean, "musa_dflash2_split_init") or ""
    clone_wired = "clone_shared_weights_from" in init_fn
    if not (impl_w or seams_w):
        errs.append(
            "C3_NO_DUAL_SLOT: Impl 无第二槽字段且 seams 无每槽独立 FastDF2 实例证据"
            "（Impl 单槽字段 musa_fast_dflash2.hip:2143；SplitState 仅单 fast_df2 seams.cpp:13723；"
            "clone_shared_weights_from 在 seams.cpp 零调用）"
        )
    elif seams_w and not clone_wired and not impl_w:
        errs.append(
            "C3_SECOND_SLOT_NOT_CLONEWIRED: seams 已有第二槽形态但未见 clone_shared_weights_from "
            "共享权重接线（双槽须共享权重、独立状态）"
        )
    return errs


# =============================================================================
# C4: pending 守卫合同
# =============================================================================

def audit_c4(seams_clean: str) -> list[str]:
    errs: list[str] = []
    fn = extract_function(seams_clean, "musa_q4_on_read_done")
    if fn is None:
        return ["C4_FN_MISSING: musa_q4_on_read_done 未找到"]
    # 消费 pending 的 context() 调用必须被位置连续校验支配：
    # 函数内在 ->context( 之前出现 df2_pending_pos0_ 与 pos 的等式/区间校验。
    ctx_pos = fn.find("->context(")
    if ctx_pos < 0:
        # 退化形态：用其他抽取名找 context 调用样式，仍须守卫。
        ctx_pos = fn.find("context(")
    if ctx_pos < 0:
        return ["C4_NO_CONTEXT_CALL: on_read_done 内未找到 context() 消费点"]
    head = fn[:ctx_pos]
    guard_pats = [
        r"df2_pending_pos0_\s*\+\s*self->df2_pending_n_\s*==\s*(?:self->)?pos_",
        r"df2_pending_pos0_\s*\+\s*self->df2_pending_n_\s*==\s*pos0\s*\+\s*(?:\(?\s*int64_t\s*\)?\s*)?n\b",
        r"df2_pending_pos0_\s*==\s*(?:self->)?pos_",
        r"df2_pending_pos0_\s*==\s*pos0\b",
        r"pending.*(?:contin|align|match|guard|skip|stale)",
    ]
    if not any(re.search(p, head) for p in guard_pats):
        errs.append(
            "C4_PENDING_UNGUARDED: on_read_done 在无位置连续校验下消费 df2_pending_n_"
            "（seams.cpp:14223-14232；对比 guess_block seams.cpp:14281 已有 "
            "df2_pending_pos0_+n_==pos_ 校验，on_read_done 须镜像）"
        )
    return errs


# =============================================================================
# 合成夹具（正例/变异体自检，证明合同非恒真/恒假）
# =============================================================================

GOOD_SEAMS = r"""
bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* s, SymSlotLayout* slots,
                                 const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    return false;
}
bool musa_sym_pp_bgen_df2_tiktok(Engine& e0, void* s, SymSlotLayout* slots,
                                 const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    return true;
}
bool dispatch_here(Engine& e0, void* s, SymSlotLayout* slots,
                   const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_df2_tiktok(e0, s, slots, active_b, is_eos_fn);
    }
    return musa_sym_pp_bgen_mtp_tiktok(e0, s, slots, active_b, is_eos_fn);
}
struct MusaDflash2SplitState {
    std::unique_ptr<gm::MusaFastDflash2> fast_df2[2];
    bool active = false;
};
bool musa_dflash2_split_init(Engine* eng, const Options& o) noexcept {
    auto fdf2 = std::make_unique<gm::MusaFastDflash2>();
    std::string err;
    if (!fdf2->load(dir, 1, err)) return false;
    auto second = std::make_unique<gm::MusaFastDflash2>();
    if (!second->clone_shared_weights_from(*fdf2, err)) return false;
    st->fast_df2[0] = std::move(fdf2);
    st->fast_df2[1] = std::move(second);
    return true;
}
void musa_q4_on_read_done(Qwen4* self, int64_t pos0, int n) {
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_read_done(self, pos0, n);
        return;
    }
    if (self->df2_pending_n_ > 0) {
        if (self->df2_pending_pos0_ + self->df2_pending_n_ == self->pos_) {
            if (!st->fast_df2->context(self->df2_->landing(), self->df2_pending_n_,
                                       self->df2_pending_pos0_, st->fast_df2->stream(), err)) {
                throw std::runtime_error("ctx failed");
            }
            self->df2_pending_n_ = 0;
        }
    }
}
"""

GOOD_BATCH = r"""
bool musa_dual_batch_mtp_enabled(const Engine* e0) noexcept {
    if (!on || !e0 || !e0->opt_.batch_mtp) return false;
    const Engine* e1 = e0->next_.get();
    if (musa_df2_dual_enabled(e0)) return true;
    if (e0->block_guess_ || e1->block_guess_) return false;
    return true;
}
"""

GOOD_HIP_IMPL_SECOND = r"""
struct MusaFastDflash2::Impl {
    struct SharedWeights { int device = -1; };
    struct LayerW { int x = 0; };
    std::shared_ptr<SharedWeights> shared;
    float* slot_1_kv = nullptr;
    bool draft_inflight = false;
};
"""


class TestDf2DualContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        seams_src = _safe_read(SEAMS_CPP)
        hip_src = _safe_read(FAST_HIP)
        hpp_src = _safe_read(FAST_HPP)
        batch_src = _safe_read(BATCH_SEAMS_CPP)
        cls.assertIsNotNone(cls, seams_src, f"missing {SEAMS_CPP}")
        cls.assertIsNotNone(cls, hip_src, f"missing {FAST_HIP}")
        cls.assertIsNotNone(cls, batch_src, f"missing {BATCH_SEAMS_CPP}")
        cls.seams = strip_comments(seams_src or "")
        cls.hip = strip_comments(hip_src or "")
        cls.hpp = strip_comments(hpp_src or "")
        cls.batch = strip_comments(batch_src or "")

    def test_c1_df2_tiktok_dispatch(self) -> None:
        errs = audit_c1(self.seams)
        self.assertEqual(errs, [], "C1 failures:\n" + "\n".join(errs))

    def test_c2_dual_batch_mtp_allow(self) -> None:
        errs = audit_c2(self.batch)
        self.assertEqual(errs, [], "C2 failures:\n" + "\n".join(errs))

    def test_c3_dual_slot_independent(self) -> None:
        errs = audit_c3(self.seams, self.hip, self.hpp)
        self.assertEqual(errs, [], "C3 failures:\n" + "\n".join(errs))

    def test_c4_pending_guard(self) -> None:
        errs = audit_c4(self.seams)
        self.assertEqual(errs, [], "C4 failures:\n" + "\n".join(errs))

    def test_synthetic_good_fixtures_pass(self) -> None:
        gs = strip_comments(GOOD_SEAMS)
        gb = strip_comments(GOOD_BATCH)
        gh = strip_comments(GOOD_HIP_IMPL_SECOND)
        self.assertEqual(audit_c1(gs), [])
        self.assertEqual(audit_c2(gb), [])
        errs3 = audit_c3(gs, gh, "clone_shared_weights_from draft_launch draft_finish")
        self.assertEqual(errs3, [], f"synthetic C3 should pass, got {errs3}")
        self.assertEqual(audit_c4(gs), [])

    def test_synthetic_mutants_killed(self) -> None:
        gs = strip_comments(GOOD_SEAMS)
        # M-C1：删分派引用只剩定义。
        m1 = gs.replace("return musa_sym_pp_bgen_df2_tiktok(e0, s, slots, active_b, is_eos_fn);",
                        "return false;")
        self.assertNotEqual(m1, gs)
        self.assertTrue(any(c.startswith("C1_") for c in audit_c1(m1)), "M-C1 survived")
        # M-C2：去掉 DF2 放行行。
        gb = strip_comments(GOOD_BATCH)
        m2 = gb.replace("if (musa_df2_dual_enabled(e0)) return true;", "")
        self.assertNotEqual(m2, gb)
        self.assertTrue(any(c.startswith("C2_") for c in audit_c2(m2)), "M-C2 survived")
        # M-C4：去掉位置连续校验。
        m4 = gs.replace("if (self->df2_pending_pos0_ + self->df2_pending_n_ == self->pos_) {", "if (true) {")
        self.assertNotEqual(m4, gs)
        self.assertTrue(any(c.startswith("C4_") for c in audit_c4(m4)), "M-C4 survived")


if __name__ == "__main__":
    unittest.main()
