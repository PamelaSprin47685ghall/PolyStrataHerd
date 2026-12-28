#!/usr/bin/env python3
"""Wave DF2 双流 beat loop 静态合同测试（RED 先行，B=2 DFlash-2 双槽接线）。

静态源码审计（只读源码，不编译、不连远端、不跑真机）。背景：FastDF2 双流
双槽 C3 接线已落盘（双实例 clone_shared_weights_from、销毁序、入口门要求
双实例在场），但 `musa_sym_pp_bgen_df2_tiktok` 在全部前置门通过后仍走
TODO decline（无条件 return false），双流 DF2 从未真正接通。本测试钉死
最小 beat loop 落地后应成立的合同；对当前实现预期 RED（断言 1/2/3 红，
4/5/6 结构门当前已成立），失败点必须指向合同缺失，禁止为求 GREEN 改实现。

Ordered Requirement List（N = 6，保留优先级顺序）:
  R1_DECLINE_GONE      : 全部门通过后不再无条件 decline（函数体顶层
                         `return false;` 不存在；门控未过时的条件
                         return false 保留合法）。
  R2_DUAL_SLOT_WIRED   : 双槽真接线——fast_df2 与 fast_df2_1 两实例各至少
                         一处 draft 发射（draft_launch/draft/draft_slot
                         家族）与一处 finish/consume（draft_finish 家族
                         或 draft_slot 同步消费）；或经槽 API 对 slot 0/1
                         各有一处发射与消费。只用 master 单槽判红。
  R3_PENDING_LIFECYCLE : 每槽 beat 入口在 draft 发射前对该槽 pending
                         （df2_pending_n_ 或槽内等价状态）清零或显式消费，
                         禁止带残留 pending 跨 beat（含 flush_df2_pending
                         误触发路径须在新 loop 内被显式处理）。锚点形态：
                         beat 入口处对 pending 的清零/消费语句（结构匹配）。
  R4_GATES_UNCHANGED   : HERD_MUSA_DF2_DUAL 默认 OFF + 非法 abort 语义
                         逐字不变（两处 parser 副本逻辑一致）；双实例门
                         与 wlen=2 前置门不得放宽。
  R5_GRAPH_BOUNDARY    : 若 loop 走 whole-graph 路径，必须把
                         musa_b2_top2_diag_graph_ok() 折进 whole_ok；
                         诊断同步路径不得进捕获（recording_ 守卫或图门
                         至少其一在场）。
  R6_HARMLESS_FALLBACK : 门未过时仍 return false 落回既有分派顺序
                         （df2 入口先于 MTP 入口不变）；OFF/门未过时
                         函数体内不得在门控 return 前新增 draft 发射。

最终真机口径（本测试不冒充已验证）：
  静态合同全绿 ≠ 双流已接通。beat loop 落地后必须在 2× MTT S80 真机以
  `HERD_MUSA_DF2_DUAL=1 --batch-mtp`（seams.cpp 门要求双实例在场、
  e1->block_guess_ 形状、window>=2、active_b>=2）跑 b2_288/b2_1280
  各 512 token，逐槽与 OFF 基线逐 token 比对，并确认 df2 入口命中
  （fast_df2/draft_finish_slot 计数或 acc_pct 变化），真机绿后才算交付。

源码锚点（立项时现场复核，后续行号漂移以结构模式为准）:
  - 入口 musa_sym_pp_bgen_df2_tiktok 约 seams.cpp:20497；门
    musa_df2_dual_tiktok_enabled 约 :20483；双实例门约 :20504；
    wlen=2 前置门约 :20508-20511；decline TODO 约 :20514-20518；
    分派调用点约 :20559 先于 MTP 入口。
  - 槽 API musa_fast_dflash2.hpp:67-94（clone_shared_weights_from:67、
    context_slot:87、draft_slot:89、draft_launch_slot:91、
    draft_finish_slot:93、stream_slot:94）。
  - 初始化 musa_dflash2_split_init 约 seams.cpp:14130 起，
    q4_1->draft_=false/block_guess_=true 写死约 :14376 一带，
    clone 失败 fail-closed 约 :14418 一带，df2_pending_n_ 清零约 :14368。
  - 图门 musa_b2_top2_diag_graph_ok() 约 seams.cpp:5982，whole_ok
    折入点约 :6924/:8648/:9687/:13774（另有 pocket 镜像点约 :16201）。
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
SEAMS_CPP = GM_SRC / "seams.cpp"
BATCH_SEAMS_CPP = REPO_ROOT / "features" / "batch-copy-draft" / "src" / "seams.cpp"

ENTRY_FN = "musa_sym_pp_bgen_df2_tiktok"
PARSER_GM = "musa_df2_dual_tiktok_enabled"
PARSER_BATCH = "musa_df2_dual_enabled"
GRAPH_GATE = "musa_b2_top2_diag_graph_ok"


# ---------------------------------------------------------------------------
# 源码工具（沿用本仓合同测试惯例：去注释 + 花括号配平提取函数体）
# ---------------------------------------------------------------------------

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


def _brace_depths(src: str) -> list[int]:
    """逐字符花括号深度（字符串内花括号不计数）；depths[i] 为字符 i 处深度。"""
    depths = [0] * (len(src) + 1)
    d = 0
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            depths[i] = d
            i += 1
            while i < n:
                depths[i] = d
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    depths[i] = d
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "{":
            d += 1
        depths[i] = d
        if c == "}":
            d -= 1
        i += 1
    depths[n] = d
    return depths


def _is_conditional_return(src: str, depths: list[int], pos: int, base: int) -> bool:
    """判断 pos 处 `return` 是否处于条件支配下：深度 > base（块内守卫），
    或回溯窗口内存在未被语句界吞没的 `if (...)`（无花括号守卫形）。"""
    if depths[pos] > base:
        return True
    # 窗口：回溯至上一个语句界（; { }，或行首续接的 if 条件行）。
    lb = max(src.rfind(";", 0, pos), src.rfind("{", 0, pos), src.rfind("}", 0, pos))
    window = src[lb + 1 : pos] if lb >= 0 else src[:pos]
    if re.search(r"\bif\s*\(", window):
        # if 条件括号须在窗口内配平闭合，且 if 之后不再出现语句界。
        return True
    if re.search(r"\b(?:else|for|while)\b[^{};]*$", window):
        return True
    return False


# draft 发射 / 消费家族（结构模式，不限定实现者命名细节）
_LAUNCH_RE = r"(?:draft_launch_slot|draft_launch|draft_slot|draft)\s*\("
_FINISH_RE = r"(?:draft_finish_slot|draft_finish)\s*\("
_RECEIVER_LAUNCH_RE = re.compile(rf"(\w+)\s*->\s*{_LAUNCH_RE}")
_RECEIVER_FINISH_RE = re.compile(rf"(\w+)\s*->\s*{_FINISH_RE}")


def _gate_return_positions(fn: str, depths: list[int], base: int) -> list[int]:
    """门控 return false 的位置集合：条件支配下的 return false。"""
    out: list[int] = []
    for m in re.finditer(r"\breturn\s+false\s*;", fn):
        if _is_conditional_return(fn, depths, m.start(), base):
            out.append(m.start())
    return out


def _slot_api_witness(fn: str, method_re: str) -> set[int]:
    """槽 API 等价接线证据：method(slot 字面量位置 map)，及循环索引形态。"""
    hits: set[int] = set()
    for m in re.finditer(method_re + r"\s*(\d+)\s*[,)]", fn):
        try:
            hits.add(int(m.group(1)))
        except ValueError:
            pass
    # 循环遍历槽形态：for(...< 2...)[{...method...} ...] 计为双槽齐备（0,1）。
    for m in re.finditer(r"\bfor\s*\([^()]*<\s*2[^()]*\)\s*\{", fn):
        lb = fn.find("{", m.start())
        rb = find_matching(fn, lb, "{", "}")
        if rb > 0 and re.search(method_re, fn[lb:rb]):
            hits.update({0, 1})
    return hits


# =============================================================================
# R1: decline 消失（门后顶层无条件 return false 不得存在）
# =============================================================================

def audit_r1(fn: str) -> list[str]:
    errs: list[str] = []
    if fn is None:
        return [f"R1_ENTRY_MISSING: {ENTRY_FN} 未定义"]
    depths = _brace_depths(fn)
    lb = fn.find("{")
    base = depths[lb] if lb >= 0 else 1  # 函数体大括号内层深度
    for m in re.finditer(r"\breturn\s+false\s*;", fn):
        if not _is_conditional_return(fn, depths, m.start(), base):
            errs.append(
                "R1_TODO_DECLINE_PRESENT: 全部前置门通过后仍有无条件 return false"
                f"（偏移 {m.start()}；门控条件 return 保留合法，顶层 decline 必须消失）"
            )
            break
    return errs


# =============================================================================
# R2: 双槽接线（两实例各有发射与消费，或槽 API 0/1 齐备）
# =============================================================================

def audit_r2(fn: str) -> list[str]:
    errs: list[str] = []
    if fn is None:
        return [f"R2_ENTRY_MISSING: {ENTRY_FN} 未定义"]
    launch_recv = {g for g in _RECEIVER_LAUNCH_RE.findall(fn)}
    # draft_slot 同步形态同时算发射与消费。
    finish_recv = {g for g in _RECEIVER_FINISH_RE.findall(fn)}
    finish_recv |= {g for g in _RECEIVER_LAUNCH_RE.findall(fn) if "draft_slot" in fn}
    dual_instance_ok = (
        "fast_df2" in launch_recv and "fast_df2_1" in launch_recv
        and "fast_df2" in finish_recv and "fast_df2_1" in finish_recv
    )
    slot_ok = (
        _slot_api_witness(fn, r"(?:draft_launch_slot|draft_slot)") >= {0, 1}
        and _slot_api_witness(fn, r"(?:draft_finish_slot|draft_slot)") >= {0, 1}
    )
    if not (dual_instance_ok or slot_ok):
        errs.append(
            "R2_SINGLE_SLOT_ONLY: beat loop 未双槽接线"
            f"（发射接收者={sorted(launch_recv)}，消费接收者={sorted(finish_recv)}；"
            "须两实例各一处发射与消费，或槽 API slot 0/1 齐备；只用 master 判红）"
        )
    return errs


# =============================================================================
# R3: pending 生命周期（beat 入口清零/消费，置于首次发射之前）
# =============================================================================

def audit_r3(fn: str) -> list[str]:
    errs: list[str] = []
    if fn is None:
        return [f"R3_ENTRY_MISSING: {ENTRY_FN} 未定义"]
    first_launch = None
    m = re.search(rf"\b(?:draft_launch_slot|draft_launch|draft_slot|draft)\s*\(", fn)
    if m:
        first_launch = m.start()
    clears: list[tuple[int, str]] = []
    # 形态 A：pending 计数字段清零（引擎侧 df2_pending_n_ 或槽内等价命名）。
    for mm in re.finditer(r"(\w*pending\w*)\s*=\s*0\s*;", fn):
        clears.append((mm.start(), mm.group(1)))
    # 形态 B：显式消费/清理调用（flush/clear/consume pending 命名）。
    for mm in re.finditer(r"\b(?:flush_df2_pending|clear_pending|consume_pending|reset_pending|pending_reset)\s*\(", fn):
        clears.append((mm.start(), mm.group(0)))
    if not clears:
        errs.append(
            "R3_PENDING_NOT_CLEARED: beat 入口未见 pending 清零/消费语句"
            "（df2_pending_n_\x3d0 或 flush/clear/consume pending 形态；"
            "禁止带残留 pending 跨 beat，含 flush_df2_pending 误触发路径须显式处理）"
        )
        return errs
    if first_launch is not None and min(p for p, _ in clears) > first_launch:
        errs.append(
            "R3_PENDING_CLEARED_TOO_LATE: pending 清零/消费出现在首次 draft 发射之后"
            "（须在 beat 入口、发射前完成）"
        )
    # 每槽覆盖：两处独立清零，或双槽循环内一处，或双实例各一处接收者引用。
    dual = len(clears) >= 2
    if not dual:
        # 循环形态：清零语句位于遍历两槽的 for 循环体内。
        for cpos, _name in clears:
            head = fn[:cpos]
            fm = None
            for mm in re.finditer(r"\bfor\s*\([^()]*<\s*2[^()]*\)\s*\{", head):
                lb = head.find("{", mm.start())
                rb = find_matching(head, lb, "{", "}")
                if rb < 0 or rb >= cpos:
                    fm = mm
                    break
            if fm is not None:
                dual = True
                break
    if not dual and "fast_df2_1" in fn:
        # 双实例形态退化计数：两实例 pending 清零各一处（以接收者名区分）。
        dual = len(re.findall(r"fast_df2\w*\s*->\s*\w*pending\w*\s*=\s*0", fn)) >= 2 or len(
            re.findall(r"fast_df2_1", fn)
        ) >= 1 and len(clears) >= 1 and len(re.findall(r"\w*pending\w*\s*=\s*0\s*;", fn)) >= 2
    if not dual:
        errs.append(
            "R3_PENDING_NOT_PER_SLOT: 仅单处 pending 清零，未见每槽覆盖"
            "（须双实例各一处、或遍历双槽循环内一处）"
        )
    return errs


# =============================================================================
# R4: 门控不变（两 parser 副本逻辑一致 + 双实例门 + wlen 门不放宽）
# =============================================================================

_PARSER_LOGIC_PROBES = [
    ("getenv HERD_MUSA_DF2_DUAL", re.compile(r"getenv\(\s*\"HERD_MUSA_DF2_DUAL\"\s*\)")),
    ("unset/empty/'0' -> false", re.compile(r"!v\s*\|\|\s*![*]v\s*\|\|\s*\(v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\)\s*\)\s*return\s+false")),
    ("'1' -> true", re.compile(r"v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\)\s*return\s+true")),
    ("invalid abort", re.compile(r"std::abort\(\)")),
    ("invalid fprintf FATAL", re.compile(r"fprintf\(stderr,\s*\"\[herd-[a-z-]+\] FATAL: invalid HERD_MUSA_DF2_DUAL=")),
]


def audit_r4(gm_fn: str | None, batch_fn: str | None, entry_fn: str | None) -> list[str]:
    errs: list[str] = []
    for label, fn, expect_prefix in (
        ("grouped-moe", gm_fn, "herd-musa"),
        ("batch-copy-draft", batch_fn, "herd-batch-copy"),
    ):
        if fn is None:
            errs.append(f"R4_PARSER_MISSING[{label}]: parser 函数未找到")
            continue
        for pname, probe in _PARSER_LOGIC_PROBES:
            if not probe.search(fn):
                errs.append(f"R4_PARSER_LOGIC_DRIFT[{label}]: 缺 {pname}（默认 OFF/非法 abort 语义须逐字不变）")
        if expect_prefix not in fn:
            errs.append(f"R4_PARSER_PREFIX_DRIFT[{label}]: FATAL 前缀期望 {expect_prefix}")
    if entry_fn is None:
        errs.append(f"R4_ENTRY_MISSING: {ENTRY_FN} 未定义")
        return errs
    # 双实例门：!fast_df2 与 !fast_df2_1 同处一个 if 条件内（不可放宽为单实例）。
    if not re.search(
        r"if\s*\([^)]*!df2_st->fast_df2\b[^)]*![^)]*fast_df2_1[^)]*\)\s*return\s+false"
        r"|if\s*\([^)]*!df2_st->fast_df2_1\b[^)]*![^)]*fast_df2\b[^)]*\)\s*return\s+false",
        entry_fn,
    ):
        # 退化形态允许双实例否定条件分居两门，但每实例在发射前须各有一道
        # 否定门（覆盖到首处 draft 发射为止）；GOOD 中 fast_df2_1 仅在门行
        # 与发射行出现，放宽门后发射行仍在，须以门行本体为准：双否定须同行。
        if not re.search(r"if\s*\([^)]*!df2_st->fast_df2\b[^)]*fast_df2_1", entry_fn):
            errs.append("R4_DUAL_INSTANCE_GATE_RELAXED: 双实例门须同时拒绝 !fast_df2 与 !fast_df2_1 不得放宽")
    # wlen=2 前置门四条件。
    for cname, probe in (
        ("e1->block_guess_", r"e1->block_guess_"),
        ("e1->hn_", r"e1->hn_"),
        ("window>=2 (e0 与 e1)", r"e0\.opt_\.window\s*<\s*2"),
        ("window>=2 (e1)", r"e1->opt_\.window\s*<\s*2"),
        ("active_b>=2", r"active_b\.size\(\)\s*<\s*2"),
    ):
        if not re.search(probe, entry_fn):
            errs.append(f"R4_WLEN_GATE_RELAXED: wlen 前置门缺条件 {cname}")
    if not re.search(r"!\s*musa_df2_dual_tiktok_enabled\(\)\s*\)\s*return\s+false", entry_fn):
        errs.append("R4_DF2_DUAL_GATE_MISSING: 入口首门须为 !musa_df2_dual_tiktok_enabled() return false")
    return errs


# =============================================================================
# R5: 图边界（whole-graph 路径须折入 top2 diag 门；诊断同步不得进捕获）
# =============================================================================

def audit_r5(fn: str | None) -> list[str]:
    errs: list[str] = []
    if fn is None:
        return [f"R5_ENTRY_MISSING: {ENTRY_FN} 未定义"]
    has_graph_path = bool(
        re.search(r"\bwhole_ok\b", fn)
        or re.search(r"\.graphs\b", fn)
        or re.search(r"cudaGraph|GraphExec|begin_capture|end_capture|capture_", fn)
        or re.search(rf"\b{GRAPH_GATE}\s*\(", fn)
    )
    if has_graph_path:
        if not re.search(rf"\b{GRAPH_GATE}\s*\(", fn):
            errs.append(
                f"R5_GRAPH_GATE_NOT_FOLDED: loop 走 whole-graph 路径但未折入 {GRAPH_GATE}()"
                "（须与既有 whole_ok 折入点同形态，诊断 ON 时绕过捕获）"
            )
        elif not re.search(
            rf"whole_ok[^;]*{GRAPH_GATE}\s*\(\)|&&\s*{GRAPH_GATE}\s*\(\)", fn
        ):
            errs.append(
                "R5_GRAPH_GATE_NOT_IN_WHOLE_OK: 图门须折入 whole_ok 同一表达式"
                "（或以 && 守卫 whole-graph 条件），不得仅孤立调用"
            )
    # 诊断同步守卫：recording_ 在场 或 图门在场，二者至少其一（loop 内）。
    if has_graph_path and "recording_" not in fn and not re.search(rf"\b{GRAPH_GATE}\s*\(", fn):
        errs.append("R5_DIAG_GUARD_MISSING: 诊断同步路径守卫缺失（recording_ 或图门至少其一须在场）")
    return errs


# =============================================================================
# R6: 无害回退（分派顺序不变 + 门控 return 在发射之前）
# =============================================================================

def audit_r6(entry_fn: str | None, dispatch_fn: str | None) -> list[str]:
    errs: list[str] = []
    if entry_fn is None:
        return [f"R6_ENTRY_MISSING: {ENTRY_FN} 未定义"]
    if dispatch_fn is None:
        return ["R6_DISPATCH_FN_MISSING: musa_sym_pp_bgen_step 未找到"]
    df2_call = re.search(r"\bmusa_sym_pp_bgen_df2_tiktok\s*\(", dispatch_fn)
    mtp_call = re.search(r"\bmusa_sym_pp_bgen_mtp_tiktok\s*\(", dispatch_fn)
    if df2_call is None:
        errs.append("R6_DF2_DISPATCH_MISSING: 分派点未调用 DF2 入口（须保留先行回退）")
    elif mtp_call is not None and df2_call.start() > mtp_call.start():
        errs.append(
            "R6_DISPATCH_ORDER_CHANGED: DF2 入口须先于 MTP 入口被调用"
            "（门未过时落回既有顺序，OFF 不改变既有路径）"
        )
    depths = _brace_depths(entry_fn)
    lb = entry_fn.find("{")
    base = depths[lb] if lb >= 0 else 1
    gates = _gate_return_positions(entry_fn, depths, base)
    m_launch = re.search(rf"\b(?:draft_launch_slot|draft_launch|draft_slot|draft)\s*\(", entry_fn)
    if m_launch is not None:
        # 前置门 = 首处发射之前的门控 return；发射后 if(!draft) return false
        # 属错误处理而非前置门，不计入。须至少两道前置门在发射之前
        # （enable 门 + 双实例/wlen 门），发射不得插在门段中间。
        leading = [p for p in gates if p < m_launch.start()]
        if len(leading) < 2:
            errs.append(
                "R6_LAUNCH_BEFORE_GATE: draft 发射出现在全部前置门控 return 之前"
                f"（发射前前置门 {len(leading)} 道，须 enable 门与双实例/wlen 门齐备后才许发射；"
                "OFF/门未过时不得新增发射）"
            )
    elif not gates:
        errs.append("R6_NO_GATE_RETURNS: 函数体内未见门控 return false（无害回退门被删）")
    return errs


# ---------------------------------------------------------------------------
# 合成夹具（正例形态 + 变异体；结构模式取自预期最小 beat loop 语义）
# ---------------------------------------------------------------------------

GOOD_ENTRY = r"""
bool musa_sym_pp_bgen_df2_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                 const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (!musa_df2_dual_tiktok_enabled()) return false;
    const MusaDflash2SplitState* df2_st = musa_dflash2_split_lookup(&e0);
    if (!df2_st || !df2_st->fast_df2 || !df2_st->fast_df2_1) return false;
    Engine* e1 = e0.next_.get();
    if (!e1 || e0.draft_ || e0.block_guess_ || !e1->block_guess_ || !e1->hn_ ||
        active_b.size() < 2 || e0.opt_.window < 2 || e1->opt_.window < 2) {
        return false;
    }
    bool whole_ok = e1->opt_.graphs && musa_b2_top2_diag_graph_ok();
    if (e1->recording_) whole_ok = false;
    q4_a->df2_pending_n_ = 0;
    q4_b->df2_pending_n_ = 0;
    std::string err;
    if (!df2_st->fast_df2->draft_launch(taps_a, n_a, pos_a, tok_a, nd, st0_, err)) return false;
    if (!df2_st->fast_df2_1->draft_launch(taps_b, n_b, pos_b, tok_b, nd, st1_, err)) return false;
    if (!df2_st->fast_df2->draft_finish(nd, toks_a, probs_a, err)) return false;
    if (!df2_st->fast_df2_1->draft_finish(nd, toks_b, probs_b, err)) return false;
    (void)whole_ok;
    (void)session;
    return true;
}
"""

GOOD_PARSER_GM = r"""
static bool musa_df2_dual_tiktok_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_DUAL");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_DF2_DUAL='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n", v);
        std::abort();
    }();
    return on;
}
"""

GOOD_PARSER_BATCH = GOOD_PARSER_GM.replace(
    "musa_df2_dual_tiktok_enabled", "musa_df2_dual_enabled"
).replace("[herd-musa]", "[herd-batch-copy]")

GOOD_DISPATCH = r"""
bool musa_sym_pp_bgen_step(Engine& e0, void* session, const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (musa_sym_pp_bgen_df2_tiktok(e0, session, slots, active_b, is_eos_fn)) return true;
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);
    }
    return false;
}
"""

GOOD_SLOT_API_ENTRY = r"""
bool musa_sym_pp_bgen_df2_tiktok(Engine& e0, void* session, SymSlotLayout* slots,
                                 const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (!musa_df2_dual_tiktok_enabled()) return false;
    const MusaDflash2SplitState* df2_st = musa_dflash2_split_lookup(&e0);
    if (!df2_st || !df2_st->fast_df2 || !df2_st->fast_df2_1) return false;
    Engine* e1 = e0.next_.get();
    if (!e1 || !e1->block_guess_ || !e1->hn_ || active_b.size() < 2 ||
        e0.opt_.window < 2 || e1->opt_.window < 2) return false;
    for (int slot = 0; slot < 2; ++slot) {
        slot_eng[slot]->df2_pending_n_ = 0;
        if (!fast->draft_launch_slot(slot, taps, n, pos, tok, nd, st, err)) return false;
        if (!fast->draft_finish_slot(slot, nd, toks, probs, err)) return false;
    }
    return true;
}
"""


class TestDf2BeatLoopContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        seams_src = _safe_read(SEAMS_CPP)
        batch_src = _safe_read(BATCH_SEAMS_CPP)
        cls.assertIsNotNone(cls, seams_src, f"missing {SEAMS_CPP}")
        cls.assertIsNotNone(cls, batch_src, f"missing {BATCH_SEAMS_CPP}")
        cls.seams = strip_comments(seams_src or "")
        cls.batch = strip_comments(batch_src or "")
        cls.entry = extract_function(cls.seams, ENTRY_FN)
        cls.parser_gm = extract_function(cls.seams, PARSER_GM)
        cls.parser_batch = extract_function(cls.batch, PARSER_BATCH)
        cls.dispatch = extract_function(cls.seams, "musa_sym_pp_bgen_step")

    # ---- 真实源码合同（当前预期 RED：R1/R2/R3；R4/R5/R6 为守卫项） ----

    def test_r1_decline_gone(self) -> None:
        errs = audit_r1(self.entry)
        self.assertEqual(errs, [], "R1 failures:\n" + "\n".join(errs))

    def test_r2_dual_slot_wired(self) -> None:
        errs = audit_r2(self.entry)
        self.assertEqual(errs, [], "R2 failures:\n" + "\n".join(errs))

    def test_r3_pending_lifecycle(self) -> None:
        errs = audit_r3(self.entry)
        self.assertEqual(errs, [], "R3 failures:\n" + "\n".join(errs))

    def test_r4_gates_unchanged(self) -> None:
        errs = audit_r4(self.parser_gm, self.parser_batch, self.entry)
        self.assertEqual(errs, [], "R4 failures:\n" + "\n".join(errs))

    def test_r5_graph_boundary(self) -> None:
        errs = audit_r5(self.entry)
        self.assertEqual(errs, [], "R5 failures:\n" + "\n".join(errs))

    def test_r6_harmless_fallback(self) -> None:
        errs = audit_r6(self.entry, self.dispatch)
        self.assertEqual(errs, [], "R6 failures:\n" + "\n".join(errs))

    # ---- 合成正例（证明合同非恒红；含槽 API 等价形态） ----

    def test_synthetic_good_passes_all(self) -> None:
        g = strip_comments(GOOD_ENTRY)
        gm = strip_comments(GOOD_PARSER_GM)
        gb = strip_comments(GOOD_PARSER_BATCH)
        gd = strip_comments(GOOD_DISPATCH)
        self.assertEqual(audit_r1(g), [], "GOOD R1")
        self.assertEqual(audit_r2(g), [], "GOOD R2")
        self.assertEqual(audit_r3(g), [], "GOOD R3")
        self.assertEqual(audit_r4(gm, gb, g), [], "GOOD R4")
        self.assertEqual(audit_r5(g), [], "GOOD R5")
        self.assertEqual(audit_r6(g, gd), [], "GOOD R6")

    def test_synthetic_slot_api_alternative_passes(self) -> None:
        g = strip_comments(GOOD_SLOT_API_ENTRY)
        gm = strip_comments(GOOD_PARSER_GM)
        gb = strip_comments(GOOD_PARSER_BATCH)
        gd = strip_comments(GOOD_DISPATCH)
        self.assertEqual(audit_r1(g), [], "SLOT R1")
        self.assertEqual(audit_r2(g), [], "SLOT R2（槽 API 循环形态须被认作双槽）")
        self.assertEqual(audit_r3(g), [], "SLOT R3")
        self.assertEqual(audit_r4(gm, gb, g), [], "SLOT R4")

    def test_synthetic_no_graph_path_is_vacuously_ok(self) -> None:
        # 剥离负例：GOOD 去掉 whole-graph 路径后 R5 不应误红（条件式断言）。
        g = strip_comments(GOOD_ENTRY)
        stripped = g.replace("    bool whole_ok = e1->opt_.graphs && musa_b2_top2_diag_graph_ok();\n", "")
        stripped = stripped.replace("    if (e1->recording_) whole_ok = false;\n", "")
        stripped = stripped.replace("    (void)whole_ok;\n", "")
        self.assertNotEqual(stripped, g)
        self.assertEqual(audit_r5(stripped), [], "无图路径时 R5 须真空通过")

    # ---- 变异体（≥5，内存字符串替换，逐个须被杀；含剥离负例） ----

    def test_mutants_killed(self) -> None:
        g = strip_comments(GOOD_ENTRY)
        gm = strip_comments(GOOD_PARSER_GM)
        gb = strip_comments(GOOD_PARSER_BATCH)
        gd = strip_comments(GOOD_DISPATCH)
        killed: list[str] = []

        # M1：恢复 TODO decline（尾部顶层无条件 return false）。
        m1 = g.replace("    (void)session;\n    return true;\n", "    (void)session;\n    return false;\n")
        self.assertNotEqual(m1, g, "M1 未生效")
        self.assertTrue(any(c.startswith("R1_") for c in audit_r1(m1)), "M1 恢复 decline 存活")
        killed.append("M1")

        # M2：只接 master 单槽（删 fast_df2_1 发射与消费）。
        m2 = g.replace("    if (!df2_st->fast_df2_1->draft_launch(taps_b, n_b, pos_b, tok_b, nd, st1_, err)) return false;\n", "")
        m2 = m2.replace("    if (!df2_st->fast_df2_1->draft_finish(nd, toks_b, probs_b, err)) return false;\n", "")
        self.assertNotEqual(m2, g, "M2 未生效")
        self.assertTrue(any(c.startswith("R2_") for c in audit_r2(m2)), "M2 单槽存活")
        killed.append("M2")

        # M3：删 pending 清零（两处）。
        m3 = g.replace("    q4_a->df2_pending_n_ = 0;\n", "").replace("    q4_b->df2_pending_n_ = 0;\n", "")
        self.assertNotEqual(m3, g, "M3 未生效")
        self.assertTrue(any(c.startswith("R3_") for c in audit_r3(m3)), "M3 删 pending 清零存活")
        killed.append("M3")

        # M4：放宽双实例门（删 !fast_df2_1）。
        m4 = g.replace("if (!df2_st || !df2_st->fast_df2 || !df2_st->fast_df2_1) return false;",
                       "if (!df2_st || !df2_st->fast_df2) return false;")
        self.assertNotEqual(m4, g, "M4 未生效")
        self.assertTrue(any(c.startswith("R4_") for c in audit_r4(gm, gb, m4)), "M4 放宽双实例门存活")
        killed.append("M4")

        # M5：删图门折入（whole_ok 去掉 diag 门）。
        m5 = g.replace("bool whole_ok = e1->opt_.graphs && musa_b2_top2_diag_graph_ok();",
                       "bool whole_ok = e1->opt_.graphs;")
        self.assertNotEqual(m5, g, "M5 未生效")
        self.assertTrue(any(c.startswith("R5_") for c in audit_r5(m5)), "M5 删图门折入存活")
        killed.append("M5")

        # M6（剥离负例）：交换分派顺序（MTP 先于 DF2）。
        m6 = strip_comments(r"""
bool musa_sym_pp_bgen_step(Engine& e0, void* session, const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (e0.steps_guesses()) {
        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);
    }
    if (musa_sym_pp_bgen_df2_tiktok(e0, session, slots, active_b, is_eos_fn)) return true;
    return false;
}
""")
        self.assertTrue(any(c.startswith("R6_") for c in audit_r6(g, m6)), "M6 交换分派顺序存活")
        killed.append("M6")

        # M7：parser 非法值改放行（abort → return true，两副本同步变异）。
        bad_gm = gm.replace("std::abort();", "return true;")
        bad_gb = gb.replace("std::abort();", "return true;")
        self.assertNotEqual(bad_gm, gm, "M7 未生效")
        self.assertTrue(any(c.startswith("R4_") for c in audit_r4(bad_gm, bad_gb, g)), "M7 非法放行存活")
        killed.append("M7")

        self.assertGreaterEqual(len(killed), 5, f"被杀变异体不足 5: {killed}")


if __name__ == "__main__":
    unittest.main()
