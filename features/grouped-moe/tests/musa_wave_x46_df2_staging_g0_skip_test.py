#!/usr/bin/env python3
"""Wave X46 DF2 staging GPU0-tap overwrite fix 静态合同。

只读审计 `features/grouped-moe/src/seams.cpp`，不编译、不连远端、不跑 GPU。

背景（scout 审计 + 逐行复核）：
  `musa_q4_on_eval_done` 在函数开头用 `musa_df2_adopt_gpu0_ring` 消费并清掉
  `st->g0_ring_dirty`。随后 dual staging 分支（`HERD_MUSA_DF2_DUAL=1` 且
  `bound_==0`、`!in_read_`、`n<=kMaxRows`）无条件按整片 `landing` 覆盖
  `h_df2_ring_`，再调用 `musa_df2_stage_gpu0_eval_taps` 用 `d_g0_tap_cur`
  覆盖 GPU0 槽。当本次 eval 来自 `Engine::read` 的 `n<=8` 块时，GPU0 taps
  已由 `musa_q4_layer_tail` 的 `in_read_` 分支 D2H 进 `h_df2_ring_` 并置
  `g0_ring_dirty=true`，此时 `landing` 的 GPU0 槽与 `d_g0_tap_cur` 均是陈旧
  数据，整片覆盖会毁掉正确 ring 行。

本合同钉死 4 条不变量：
  1. `g0_ring_before` 在 `musa_df2_adopt_gpu0_ring` 之前捕获
     `(st && st->g0_ring_dirty)`。
  2. staging 分支内存在 `if (g0_ring_before)`：为真时调用带 `st` 跳过参数的
     `musa_df2_stage_landing_to_ring(self, pos0, n, st)`，且不调用
     `musa_df2_stage_gpu0_eval_taps`。
  3. 为假（else）分支保持原行为：调用不带跳过参数的
     `musa_df2_stage_landing_to_ring(self, pos0, n)` 并调用
     `musa_df2_stage_gpu0_eval_taps(st, pos0, n)`。
  4. `musa_df2_stage_landing_to_ring` 带可选的 `skip_g0` 参数；`skip_g0`
     非空且列出 `g0_slot_ids` 时跳过这些列（`continue`），其余列按槽拷贝；
     无 skip 时保留整行拷贝。

自带 GOOD 夹具与变异自检，证明审计规则不是恒真/恒假。
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

EVAL_FN = "musa_q4_on_eval_done"
LANDING_FN = "musa_df2_stage_landing_to_ring"


# =============================================================================
# C++ 源码工具
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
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
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&]*?\s+)?"
        rf"(?:[A-Za-z_]\w*::)*\b{re.escape(name)}\s*\("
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
        return src[ls : rb + 1]
    return None


def find_branches(code: str) -> List[Dict[str, Any]]:
    """解析所有 `if (cond) {...} else {...}` 块，返回 cond 与位置/文本。"""
    out: List[Dict[str, Any]] = []
    for m in re.finditer(r"\bif\s*\(", code):
        lp = m.end() - 1
        rp = find_matching(code, lp, "(", ")")
        if rp < 0:
            continue
        cond = code[lp + 1 : rp]
        i = rp + 1
        while i < len(code) and code[i].isspace():
            i += 1
        if i < len(code) and code[i] == "{":
            tb = find_matching(code, i, "{", "}")
            if tb < 0:
                continue
            tstart, tend = i, tb
            after = tb + 1
        else:
            semi = code.find(";", i)
            if semi < 0:
                continue
            tstart, tend = i, semi
            after = semi + 1
        estart = eend = -1
        j = after
        while j < len(code) and code[j].isspace():
            j += 1
        if code.startswith("else", j):
            k = j + 4
            while k < len(code) and code[k].isspace():
                k += 1
            if k < len(code) and code[k] == "{":
                eb = find_matching(code, k, "{", "}")
                if eb > k:
                    estart, eend = k, eb
            elif code.startswith("if", k):
                mm = re.match(r"if\s*\(", code[k:])
                if mm:
                    lp2 = k + mm.end() - 1
                    rp2 = find_matching(code, lp2, "(", ")")
                    if rp2 > 0:
                        q = rp2 + 1
                        while q < len(code) and code[q].isspace():
                            q += 1
                        if q < len(code) and code[q] == "{":
                            eb = find_matching(code, q, "{", "}")
                            if eb > q:
                                estart, eend = k, eb
            else:
                semi = code.find(";", k)
                if semi > 0:
                    estart, eend = k, semi
        out.append(
            {
                "cond": cond,
                "start": m.start(),
                "then": code[tstart : tend + 1],
                "else": code[estart : eend + 1] if estart >= 0 else "",
            }
        )
    return out


# =============================================================================
# 审计
# =============================================================================


def audit_landing_fn(fn: Optional[str]) -> List[str]:
    errs: List[str] = []
    if fn is None:
        return ["LANDING_FN_MISSING: musa_df2_stage_landing_to_ring 未定义"]
    sig = fn.split("{", 1)[0]
    if not re.search(r"\bskip_g0\b", sig):
        errs.append(
            "LANDING_SKIP_PARAM_MISSING: musa_df2_stage_landing_to_ring 缺少可选 skip_g0 参数"
        )
    if "g0_slot_ids" not in fn:
        errs.append(
            "LANDING_G0_SLOT_IDS_MISSING: landing->ring 拷贝未读取 skip_g0->g0_slot_ids"
        )
    if not re.search(
        r"skip_g0\s*!=\s*nullptr\s*&&\s*!\s*skip_g0\s*->\s*g0_slot_ids\s*\.\s*empty\s*\(\s*\)",
        fn,
    ):
        errs.append(
            "LANDING_HAS_G0_GUARD_MISSING: 须以 skip_g0 != nullptr && !skip_g0->g0_slot_ids.empty() "
            "决定是否分槽拷贝（无 skip 时保持整行拷贝）"
        )
    if not re.search(
        r"for\s*\(\s*const\s+int\s+gs\s*:\s*skip_g0\s*->\s*g0_slot_ids\s*\)\s*\{",
        fn,
    ):
        errs.append(
            "LANDING_G0_LOOP_MISSING: 未见 for (const int gs : skip_g0->g0_slot_ids) 跳过判定"
        )
    if not re.search(r"if\s*\(\s*gs\s*==\s*slot\s*\)", fn):
        errs.append(
            "LANDING_G0_MATCH_MISSING: 未见 if (gs == slot) 的 GPU0 槽匹配"
        )
    if not re.search(r"if\s*\(\s*skip\s*\)\s*continue\s*;", fn):
        errs.append(
            "LANDING_G0_SKIP_CONTINUE_MISSING: GPU0 槽命中后必须 continue 跳过，不得覆盖 ring 对应列"
        )
    if not re.search(
        r"cudaMemcpyAsync\s*\(\s*dst\s*\+\s*off\s*,\s*src\s*\+\s*off\s*,\s*n_embd\s*\*\s*sizeof\s*\(\s*float\s*\)",
        fn,
    ):
        errs.append(
            "LANDING_SLOT_COPY_MISSING: 非 GPU0 槽须按 slot*n_embd 偏移拷贝"
        )
    # 旧行为（无 skip）必须保留整行拷贝调用。
    if not re.search(
        r"if\s*\(\s*!\s*has_g0\s*\)\s*\{[\s\S]*?cudaMemcpyAsync\s*\(\s*dst\s*,\s*src\s*,\s*tap_floats\s*\*\s*sizeof\s*\(\s*float\s*\)",
        fn,
    ):
        errs.append(
            "LANDING_FULL_COPY_MISSING: 无 skip_g0 时须保留整行 cudaMemcpyAsync(dst, src, tap_floats*sizeof(float))"
        )
    return errs


def audit_eval_done_fn(fn: Optional[str]) -> List[str]:
    errs: List[str] = []
    if fn is None:
        return ["EVAL_FN_MISSING: musa_q4_on_eval_done 未定义"]

    decl = re.search(
        r"const\s+bool\s+g0_ring_before\s*=\s*\(\s*st\s*&&\s*st\s*->\s*g0_ring_dirty\s*\)\s*;",
        fn,
    )
    if not decl:
        errs.append(
            "G0_RING_BEFORE_DECL_MISSING: 未在 adopt 前以 const bool g0_ring_before = "
            "(st && st->g0_ring_dirty); 捕获状态"
        )
    adopt = re.search(r"\bmusa_df2_adopt_gpu0_ring\s*\(", fn)
    if not adopt:
        errs.append("ADOPT_CALL_MISSING: musa_q4_on_eval_done 未见 musa_df2_adopt_gpu0_ring 调用")
    elif decl and decl.start() > adopt.start():
        errs.append(
            "G0_RING_BEFORE_AFTER_ADOPT: g0_ring_before 必须在 musa_df2_adopt_gpu0_ring 之前捕获"
            "（adopt 会清掉 st->g0_ring_dirty）"
        )

    stage_branch: Optional[Dict[str, Any]] = None
    for br in find_branches(fn):
        if re.search(r"\bmusa_df2_dual_stage_active\s*\(", br["cond"]):
            stage_branch = br
            break
    if stage_branch is None:
        errs.append("STAGE_BRANCH_MISSING: on_eval_done 未见 if (musa_df2_dual_stage_active(...)) 分支")
        return errs
    stage_body = stage_branch["then"]

    g0_branch: Optional[Dict[str, Any]] = None
    for br in find_branches(stage_body):
        if re.search(r"\bg0_ring_before\b", br["cond"]):
            g0_branch = br
            break
    if g0_branch is None:
        errs.append(
            "G0_BRANCH_MISSING: staging 分支内未见 if (g0_ring_before) 条件分流"
            "（为真时跳过 GPU0 槽且不调 gpu0_eval_taps）"
        )
        return errs

    g0_then = g0_branch["then"]
    g0_else = g0_branch["else"]

    if not re.search(
        r"musa_df2_stage_landing_to_ring\s*\(\s*self\s*,\s*pos0\s*,\s*n\s*,\s*st\s*\)",
        g0_then,
    ):
        errs.append(
            "G0_BRANCH_SKIP_CALL_MISSING: g0_ring_before 为真分支须调用 "
            "musa_df2_stage_landing_to_ring(self, pos0, n, st) 跳过 GPU0 槽"
        )
    if re.search(r"musa_df2_stage_gpu0_eval_taps\s*\(", g0_then):
        errs.append(
            "G0_BRANCH_CALLS_GPU0_EVAL_TAPS: g0_ring_before 为真时不得调用 "
            "musa_df2_stage_gpu0_eval_taps（d_g0_tap_cur 为陈旧数据）"
        )
    if re.search(r"musa_df2_stage_landing_to_ring\s*\(\s*self\s*,\s*pos0\s*,\s*n\s*\)", g0_then):
        errs.append(
            "G0_BRANCH_FULL_COPY_PRESENT: g0_ring_before 为真分支不得做不带跳过的整片 landing 拷贝"
        )

    if not g0_else:
        errs.append(
            "G0_BRANCH_ELSE_MISSING: 需要显式 else 分支保持原行为（整片拷贝 + gpu0_eval_taps）"
        )
    else:
        if not re.search(
            r"musa_df2_stage_landing_to_ring\s*\(\s*self\s*,\s*pos0\s*,\s*n\s*\)",
            g0_else,
        ):
            errs.append(
                "ELSE_BRANCH_PLAIN_CALL_MISSING: else 分支须保持 "
                "musa_df2_stage_landing_to_ring(self, pos0, n) 原调用"
            )
        if not re.search(
            r"musa_df2_stage_gpu0_eval_taps\s*\(\s*st\s*,\s*pos0\s*,\s*n\s*\)",
            g0_else,
        ):
            errs.append(
                "ELSE_BRANCH_GPU0_EVAL_TAPS_MISSING: else 分支须保持 "
                "musa_df2_stage_gpu0_eval_taps(st, pos0, n) 调用"
            )
        if re.search(
            r"musa_df2_stage_landing_to_ring\s*\(\s*self\s*,\s*pos0\s*,\s*n\s*,\s*st\s*\)",
            g0_else,
        ):
            errs.append(
                "ELSE_BRANCH_SKIPS_G0: else 分支不得跳过 GPU0 槽（该路径 d_g0_tap_cur 是本拍新数据）"
            )
    return errs


def audit_source(src: str) -> List[str]:
    errs: List[str] = []
    errs.extend(audit_landing_fn(extract_function(src, LANDING_FN)))
    errs.extend(audit_eval_done_fn(extract_function(src, EVAL_FN)))
    return errs


# =============================================================================
# GOOD 夹具与变异自检
# =============================================================================

GOOD_SOURCE = r'''
static bool musa_df2_stage_landing_to_ring(Qwen4* self, int64_t pos0, int n,
                                           const MusaDflash2SplitState* skip_g0 = nullptr) noexcept {
    if (!self || !self->df2_ || !self->h_df2_ring_ || n <= 0) return false;
    const int nt = self->df2_->n_taps();
    if (nt <= 0) return false;
    const size_t n_embd = size_t(self->n_embd_);
    const size_t tap_floats = size_t(nt) * n_embd;
    const float* landing = self->df2_->landing();
    if (!landing) return false;
    const bool has_g0 = (skip_g0 != nullptr && !skip_g0->g0_slot_ids.empty());
    cudaStream_t st = static_cast<cudaStream_t>(self->st_);
    for (int r = 0; r < n; ++r) {
        const int64_t p = pos0 + int64_t(r);
        const int rslot = int(int(p % Qwen4::kDf2Ring));
        const float* src = landing + size_t(r) * tap_floats;
        float* dst = self->h_df2_ring_ + size_t(rslot) * tap_floats;
        if (!has_g0) {
            if (cudaMemcpyAsync(dst, src, tap_floats * sizeof(float),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            continue;
        }
        for (int slot = 0; slot < nt; ++slot) {
            bool skip = false;
            for (const int gs : skip_g0->g0_slot_ids) {
                if (gs == slot) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            const size_t off = size_t(slot) * n_embd;
            if (cudaMemcpyAsync(dst + off, src + off, n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}

void musa_q4_on_eval_done(Qwen4* self, int64_t pos0, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    const bool g0_ring_before = (st && st->g0_ring_dirty);
    if (st && st->g0_ring_dirty) musa_df2_adopt_gpu0_ring(self, st);
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_eval_done(self, pos0, n);
        return;
    }
    if (musa_df2_dual_stage_active(self, st)) {
        int stage_dev = 0;
        (void)cudaGetDevice(&stage_dev);
        (void)cudaSetDevice(1);
        if (!self->in_read_) {
            const bool landing_taps = (n <= gm::MusaFastDflash2::kMaxRows);
            if (landing_taps) {
                if (g0_ring_before) {
                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;
                } else {
                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;
                    if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;
                }
            }
        }
        musa_df2_record_stage_range(st, pos0, int64_t(n));
        self->df2_pending_n_ = 0;
        (void)cudaSetDevice(stage_dev);
        return;
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
    gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
    if (!route) { self->df2_pending_n_ = 0; return; }
    if (self->df2_pending_n_ > 0) {
        musa_df2_flush_pending_fast(self, st, route, pos0, "eval pending: ");
    }
    if (self->df2_ring_dirty_) {
        musa_df2_upload_ring_fast(self, route, pos0, n);
    } else {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(self->ev_df2_tap_),
                              static_cast<cudaStream_t>(self->st_));
        self->df2_pending_pos0_ = pos0;
        self->df2_pending_n_ = n;
    }
}
'''


class TestDf2StagingG0Skip(unittest.TestCase):
    def test_live_seams_contract(self) -> None:
        src = strip_cpp_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        errs = audit_source(src)
        self.assertEqual(errs, [], "STAGING_G0_SKIP live failures:\n" + "\n".join(errs))

    def test_live_landing_fn_contract(self) -> None:
        src = strip_cpp_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        errs = audit_landing_fn(extract_function(src, LANDING_FN))
        self.assertEqual(errs, [], "LANDING failures:\n" + "\n".join(errs))

    def test_live_eval_done_contract(self) -> None:
        src = strip_cpp_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        errs = audit_eval_done_fn(extract_function(src, EVAL_FN))
        self.assertEqual(errs, [], "EVAL_DONE failures:\n" + "\n".join(errs))

    def test_good_fixture_passes(self) -> None:
        self.assertEqual(audit_source(GOOD_SOURCE), [])

    # ---- 变异体：必须被杀 ----

    def test_mutant_decl_after_adopt_killed(self) -> None:
        old = (
            "    const bool g0_ring_before = (st && st->g0_ring_dirty);\n"
            "    if (st && st->g0_ring_dirty) musa_df2_adopt_gpu0_ring(self, st);\n"
        )
        new = (
            "    if (st && st->g0_ring_dirty) musa_df2_adopt_gpu0_ring(self, st);\n"
            "    const bool g0_ring_before = (st && st->g0_ring_dirty);\n"
        )
        self.assertIn(old, GOOD_SOURCE)
        mut = GOOD_SOURCE.replace(old, new, 1)
        errs = audit_source(mut)
        self.assertTrue(
            any("G0_RING_BEFORE_AFTER_ADOPT" in e for e in errs),
            "M-decl-after-adopt must be killed: " + repr(errs),
        )

    def test_mutant_true_branch_no_skip_killed(self) -> None:
        mut = GOOD_SOURCE.replace(
            "musa_df2_stage_landing_to_ring(self, pos0, n, st)", "musa_df2_stage_landing_to_ring(self, pos0, n)", 1
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        errs = audit_source(mut)
        self.assertTrue(
            any("G0_BRANCH_SKIP_CALL_MISSING" in e for e in errs),
            "M-true-no-skip must be killed: " + repr(errs),
        )

    def test_mutant_true_branch_calls_gpu0_eval_taps_killed(self) -> None:
        old = (
            "                if (g0_ring_before) {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;\n"
            "                } else {\n"
        )
        new = (
            "                if (g0_ring_before) {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;\n"
            "                    if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;\n"
            "                } else {\n"
        )
        self.assertIn(old, GOOD_SOURCE)
        mut = GOOD_SOURCE.replace(old, new, 1)
        errs = audit_source(mut)
        self.assertTrue(
            any("G0_BRANCH_CALLS_GPU0_EVAL_TAPS" in e for e in errs),
            "M-true-calls-gpu0-eval-taps must be killed: " + repr(errs),
        )

    def test_mutant_else_drops_gpu0_eval_taps_killed(self) -> None:
        old = (
            "                } else {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;\n"
            "                    if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;\n"
            "                }\n"
        )
        new = (
            "                } else {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;\n"
            "                }\n"
        )
        self.assertIn(old, GOOD_SOURCE)
        mut = GOOD_SOURCE.replace(old, new, 1)
        errs = audit_source(mut)
        self.assertTrue(
            any("ELSE_BRANCH_GPU0_EVAL_TAPS_MISSING" in e for e in errs),
            "M-else-drops-gpu0-eval-taps must be killed: " + repr(errs),
        )

    def test_mutant_else_skips_g0_killed(self) -> None:
        old = (
            "                } else {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;\n"
        )
        new = (
            "                } else {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;\n"
        )
        self.assertIn(old, GOOD_SOURCE)
        mut = GOOD_SOURCE.replace(old, new, 1)
        errs = audit_source(mut)
        self.assertTrue(
            any("ELSE_BRANCH_SKIPS_G0" in e or "ELSE_BRANCH_PLAIN_CALL_MISSING" in e for e in errs),
            "M-else-skips-g0 must be killed: " + repr(errs),
        )

    def test_mutant_no_g0_branch_killed(self) -> None:
        old = (
            "                if (g0_ring_before) {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;\n"
            "                } else {\n"
            "                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;\n"
            "                    if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;\n"
            "                }\n"
        )
        new = (
            "                if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;\n"
            "                if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;\n"
        )
        self.assertIn(old, GOOD_SOURCE)
        mut = GOOD_SOURCE.replace(old, new, 1)
        errs = audit_source(mut)
        self.assertTrue(
            any("G0_BRANCH_MISSING" in e for e in errs),
            "M-no-g0-branch must be killed: " + repr(errs),
        )

    def test_mutant_landing_ignores_skip_killed(self) -> None:
        mut = GOOD_SOURCE.replace("if (skip) continue;", "", 1)
        self.assertNotEqual(mut, GOOD_SOURCE)
        errs = audit_source(mut)
        self.assertTrue(
            any("LANDING_G0_SKIP_CONTINUE_MISSING" in e for e in errs),
            "M-landing-ignores-skip must be killed: " + repr(errs),
        )

    def test_mutant_landing_no_skip_param_killed(self) -> None:
        old = "const MusaDflash2SplitState* skip_g0 = nullptr) noexcept"
        mut = GOOD_SOURCE.replace(old, ") noexcept", 1)
        self.assertNotEqual(mut, GOOD_SOURCE)
        errs = audit_source(mut)
        self.assertTrue(
            any("LANDING_SKIP_PARAM_MISSING" in e or "LANDING_HAS_G0_GUARD_MISSING" in e for e in errs),
            "M-landing-no-skip-param must be killed: " + repr(errs),
        )

    def test_mutant_landing_match_removed_killed(self) -> None:
        mut = GOOD_SOURCE.replace("if (gs == slot)", "if (false)", 1)
        self.assertNotEqual(mut, GOOD_SOURCE)
        errs = audit_source(mut)
        self.assertTrue(
            any("LANDING_G0_MATCH_MISSING" in e for e in errs),
            "M-landing-match-removed must be killed: " + repr(errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
