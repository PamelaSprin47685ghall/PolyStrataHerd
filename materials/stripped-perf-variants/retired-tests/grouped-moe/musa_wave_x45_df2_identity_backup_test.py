#!/usr/bin/env python3
"""Wave X45 DF2 step1 身份绑定与 per-slot backup 静态合同。

只读审计 `grouped-moe/src/seams.cpp`，不编译、不连远端。step1 的不变量是：
prompt 读入与生成拍环使用同一张持久 seq -> FastDF2 槽位绑定表；每个槽位
各持一块 landing backup；拍环只接受恰好两个活跃流；共享 pending 捕获并
深拷贝后只清一次。异步重叠与 ndraft>1 不在本合同范围内，静态全绿也不
冒充真机双流已验证。
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

HELPER = "musa_df2_slot_for_seq"
READ_FN = "musa_q4_on_read_done"
RESET_FN = "musa_q4_on_reset"
BEAT_FN = "musa_sym_pp_bgen_df2_tiktok"
PARSER_FN = "musa_df2_dual_tiktok_enabled"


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
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", src[rp + 1 :])
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb >= 0:
            return src[ls : rb + 1]
    return None


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.S) is not None


def _state_struct(src: str) -> str:
    m = re.search(r"struct\s+MusaDflash2SplitState\s*\{", src)
    if not m:
        return ""
    lb = src.find("{", m.start())
    rb = find_matching(src, lb)
    return src[lb : rb + 1] if rb >= 0 else ""


def audit_identity(src: str) -> list[str]:
    """返回身份绑定合同错误码；内存变异自检亦直接调用本函数。"""
    errs: list[str] = []
    state = _state_struct(src)
    helper = extract_function(src, HELPER) or ""
    read_fn = extract_function(src, READ_FN) or ""
    reset_fn = extract_function(src, RESET_FN) or ""
    beat_fn = extract_function(src, BEAT_FN) or ""
    parser_fn = extract_function(src, PARSER_FN) or ""

    if not state:
        errs.append("X_STATE_MISSING: MusaDflash2SplitState missing")
    else:
        if not _has(r"\bint\s+df2_seq_owner\s*\[\s*2\s*\]", state):
            errs.append("X_STATE_OWNER: state lacks int df2_seq_owner[2]")
        if not _has(r"\bfloat\s*\*\s*df2_backup_slots\s*\[\s*2\s*\]", state):
            errs.append("X_STATE_BACKUPS: state lacks float* df2_backup_slots[2]")

    if not helper:
        errs.append("X_HELPER_MISSING: musa_df2_slot_for_seq missing")
    else:
        if not _has(r"if\s*\(\s*!st\s*\|\|\s*seq\s*<\s*0\s*\)\s*return\s+-1\s*;", helper):
            errs.append("X_HELPER_REJECT: helper must reject null state or negative seq")
        if not _has(
            r"st->df2_seq_owner\[slot\]\s*==\s*seq\s*\)\s*return\s+slot\s*;",
            helper,
        ):
            errs.append("X_HELPER_LOOKUP: helper must return an existing seq owner slot")
        if not _has(r"st->df2_seq_owner\[slot\]\s*=\s*seq\s*;", helper):
            errs.append("X_HELPER_ALLOCATE: helper must persist a newly allocated seq owner")
        if helper.count("return -1;") < 2:
            errs.append("X_HELPER_EXHAUSTED: helper must fail closed when no slot is free")

    if not read_fn:
        errs.append("X_READ_MISSING: musa_q4_on_read_done missing")
    elif not _has(
        rf"\b{HELPER}\s*\(\s*st\s*,\s*self->bound_\s*,\s*true\s*\)",
        read_fn,
    ):
        errs.append("X_READ_HELPER: prompt reads must allocate through musa_df2_slot_for_seq")

    if not reset_fn:
        errs.append("X_RESET_MISSING: musa_q4_on_reset missing")
    else:
        for slot in (0, 1):
            if not _has(rf"st->df2_seq_owner\[{slot}\]\s*=\s*-1\s*;", reset_fn):
                errs.append(f"X_RESET_OWNER_{slot}: reset must clear df2_seq_owner[{slot}]")

    if not beat_fn:
        errs.append("X_BEAT_MISSING: musa_sym_pp_bgen_df2_tiktok missing")
        return errs

    if not _has(r"struct\s+Df2TikSlot\s*\{[^}]*\bint\s+df2_slot\s*(?:=|;)", beat_fn):
        errs.append("X_TIKSLOT_FIELD: Df2TikSlot lacks its own df2_slot field")
    if not _has(
        rf"st_slot\.df2_slot\s*=\s*{HELPER}\s*\(\s*df2_st\s*,\s*st_slot\.seq\s*,\s*true\s*\)",
        beat_fn,
    ):
        errs.append("X_BEAT_HELPER: beat loop must resolve each seq through the shared helper")

    gate = re.search(r"\bif\s*\(\s*N\s*!=\s*2\s*\)\s*return\s+false\s*;", beat_fn)
    stage_positions = [
        beat_fn.find("sym_pp_window_stage0"),
        beat_fn.find("sym_pp_window_stage1"),
    ]
    hold_m = re.search(r"(?:->|\.)hold\s*\(", beat_fn)
    stage_positions.append(hold_m.start() if hold_m else -1)
    if gate is None:
        errs.append("X_N2_GATE_MISSING: beat loop lacks if (N != 2) return false")
    elif any(pos < 0 or gate.start() > pos for pos in stage_positions):
        errs.append("X_N2_GATE_LATE: N!=2 decline must precede stage0/stage1/hold")

    if re.search(r"\bidx\s*==\s*0\b", beat_fn):
        errs.append("X_ROUTE_IDX: beat loop routes a FastDF2 instance by active idx")
    if not _has(r"if\s*\(\s*cur\.df2_slot\s*==\s*0\s*\)", beat_fn):
        errs.append("X_ROUTE_SLOT: draft instance must be selected by cur.df2_slot")
    if not _has(r"df2_st->fast_df2->draft_launch\s*\(", beat_fn) or not _has(
        r"df2_st->fast_df2_1->draft_launch\s*\(", beat_fn
    ):
        errs.append("X_ROUTE_INSTANCES: both FastDF2 instances must remain wired")

    if not _has(
        r"float\s*\*\s*const\s+backup\s*=\s*df2_st->df2_backup_slots\[cur\.df2_slot\]\s*;",
        beat_fn,
    ):
        errs.append("X_BACKUP_TARGET: tap backup must be df2_backup_slots[cur.df2_slot]")
    if not _has(r"cudaMemcpyAsync\s*\(\s*backup\s*,\s*q4_1->df2_->landing\(\)", beat_fn):
        errs.append("X_BACKUP_COPY: landing taps must be copied into the per-slot backup")

    clear_pat = r"q4_1->df2_pending_n_\s*=\s*0\s*;"
    clears = list(re.finditer(clear_pat, beat_fn))
    ending_if = beat_fn.find("if (!alive")
    ending_continue = beat_fn.find("continue;", ending_if) if ending_if >= 0 else -1
    if len(clears) != 1:
        errs.append(
            f"X_PENDING_CLEAR_COUNT: expected exactly one q4_1 pending clear, got {len(clears)}"
        )
    elif ending_if < 0 or ending_continue < 0 or clears[0].start() > ending_if:
        errs.append("X_PENDING_CLEAR_ORDER: sole pending clear must precede the ending-slot continue")

    if not parser_fn:
        errs.append("X_PARSER_MISSING: musa_df2_dual_tiktok_enabled missing")
    else:
        if 'std::getenv("HERD_MUSA_DF2_DUAL")' not in parser_fn:
            errs.append("X_PARSER_ENV: DF2_DUAL parser must read HERD_MUSA_DF2_DUAL")
        if not _has(
            r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\|\|\s*\(\s*v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*\)\s*return\s+false\s*;",
            parser_fn,
        ):
            errs.append("X_PARSER_DEFAULT_OFF: unset, empty, or 0 must keep DF2_DUAL off")
        if not _has(r"if\s*\(\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;", parser_fn):
            errs.append("X_PARSER_ON: only exact 1 may enable DF2_DUAL")
        if "std::abort();" not in parser_fn:
            errs.append("X_PARSER_FAIL_CLOSED: invalid DF2_DUAL values must abort")

    return errs


def load_live_clean() -> str:
    return strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))


class TestDf2IdentityBackupContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clean = load_live_clean()

    def test_live_identity_backup_contract(self) -> None:
        errs = audit_identity(self.clean)
        self.assertEqual(errs, [], "DF2 identity backup violations:\n" + "\n".join(errs))

    def test_memory_mutant_idx_route_killed(self) -> None:
        old = "if (cur.df2_slot == 0)"
        self.assertEqual(self.clean.count(old), 1)
        mutated = self.clean.replace(old, "if (idx == 0)", 1)
        errs = audit_identity(mutated)
        self.assertTrue(any(e.startswith("X_ROUTE_") for e in errs), errs)

    def test_memory_mutant_double_clear_killed(self) -> None:
        old = "q4_1->df2_pending_n_ = 0;"
        beat = extract_function(self.clean, BEAT_FN) or ""
        self.assertEqual(beat.count(old), 1)
        beat_start = self.clean.find(BEAT_FN)
        clear_pos = self.clean.find(old, beat_start)
        self.assertGreaterEqual(beat_start, 0)
        self.assertGreater(clear_pos, beat_start)
        mutated = (
            self.clean[:clear_pos]
            + old
            + "\n            "
            + old
            + self.clean[clear_pos + len(old) :]
        )
        errs = audit_identity(mutated)
        self.assertTrue(
            any(e.startswith("X_PENDING_CLEAR_COUNT") for e in errs), errs
        )

    def test_memory_mutant_deleted_n2_gate_killed(self) -> None:
        old = "if (N != 2) return false;"
        self.assertEqual(self.clean.count(old), 1)
        mutated = self.clean.replace(old, "", 1)
        errs = audit_identity(mutated)
        self.assertTrue(any(e.startswith("X_N2_GATE") for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
