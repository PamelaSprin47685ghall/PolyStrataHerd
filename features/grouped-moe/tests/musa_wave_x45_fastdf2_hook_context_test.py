#!/usr/bin/env python3
"""Wave X45 FastDF2 context / pending hook 静态合同（RED 先行，防回归）。

只读审计 `features/grouped-moe/src/seams.cpp`（及只在 U3 前缀切片证据上读取
`musa_fast_dflash2.hip`），不编译、不连远端、不跑 GPU。本合同钉死 FastDF2 在
2-GPU split 路径上补齐 context/pending 生命周期必须满足的 9 条不变量：

  1. original_q4_on_eval_done / original_q4_begin_step 函数指针存在。
  2. Qwen4::on_eval_done / begin_step 的 MUSA hook 符号精确各注册一次，且为
     Pad::compiler。
  3. musa_q4_on_eval_done 有 Fast 路径时走 per-slot route；ring dirty 时走
     route->context；非 ring dirty 才 record ev_df2_tap_ 并设置 pending；
     fast 分支绝不调用 original（禁止 double dispatch）。
  4. musa_q4_begin_step 在 df2_in_replay_ 时不 Fast flush；普通路径在
     original_q4_begin_step 之前按 pending_end <= self->pos_ 连续边界 flush
     Fast 并清 pending。
  5. pending 路径先等待 ev_df2_tap_（cudaStreamWaitEvent）再 context/draft。
  6. musa_q4_guess_block 使用 slot route（不能只固定 st->fast_df2）；
     pending_n > 8 先 route->context 再 draft(n_new=0, pos=self->pos_)；
     pending_n <= 8 才允许把 pending taps 直接交给 draft。
  7. split init 中 shell 与 Fast 两处 bind_head 使用同一计算出的 head_rows，
     严格复刻 STRATA_POLY_DF2_VOCAB > opt_.draft_vocab > 0 > draft_vocab<0
     的 Engine::draft_rows() 优先级；U3 路径不得静默 full/raw 混绑。
  8. split init 的 ev_df2_tap_ 创建失败 fail-closed（返回 false/abort）。
  9. stale pending_end > boundary 不得调用 Fast context（<= / == 连续守卫）。

测试自带 GOOD 夹具与变异自检：至少杀死“只注册不实现”“fast 分支仍调用
original 双投”“guess_block 仍固定 master”“pending_n>8 直接 draft”“两处
bind_head 仍 hardcode n_vocab”等变异体。当前源码未修时应为 RED。
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"
FAST_HIP = REPO_ROOT / "features/grouped-moe/src/musa_fast_dflash2.hip"

# =============================================================================
# C++ 源码工具（去注释、括号配平、函数提取、参数拆分、if/else 块解析）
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


def split_top_level_args(argstr: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    i, n = 0, len(argstr)
    while i < n:
        c = argstr[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = argstr[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(argstr[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if cur or argstr.strip():
        parts.append("".join(cur).strip())
    return parts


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
                "then_start": tstart,
                "then_end": tend,
                "else_start": estart,
                "else_end": eend,
                "then": code[tstart : tend + 1],
                "else": code[estart : eend + 1] if estart >= 0 else "",
            }
        )
    return out


class SourceIndex:
    def __init__(self, src: str) -> None:
        self.src = src
        self._fn_cache: Dict[str, Optional[str]] = {}

    def fn(self, name: str) -> Optional[str]:
        if name not in self._fn_cache:
            self._fn_cache[name] = extract_function(self.src, name)
        return self._fn_cache[name]

    def helpers_for(self, entry_body: str, max_depth: int = 2) -> List[Tuple[str, str]]:
        """收集入口函数直接/间接调用的 musa/df2 相关 helper 函数体。"""
        keywords = {
            "if", "for", "while", "switch", "return", "sizeof", "static_cast", "reinterpret_cast",
            "const_cast", "dynamic_cast", "catch", "throw", "new", "delete", "decltype", "alignof",
        }
        collected: List[Tuple[str, str]] = []
        seen: set[str] = set()
        frontier = [entry_body]
        for _ in range(max_depth):
            nxt: List[str] = []
            for body in frontier:
                for m in re.finditer(r"(?<![.>:\w])([A-Za-z_]\w*)\s*\(", body):
                    name = m.group(1)
                    if name in keywords or name in seen:
                        continue
                    if not re.search(
                        r"musa|df2|fast_df2|route|slot|flush|ring|head_rows|pending|adopt|upload",
                        name,
                        re.I,
                    ):
                        continue
                    hb = self.fn(name)
                    if hb and hb != entry_body and name not in seen:
                        seen.add(name)
                        collected.append((name, hb))
                        nxt.append(hb)
            frontier = nxt
            if not frontier:
                break
        return collected


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.S) is not None


def _context_call_args(code: str, m: re.Match[str]) -> Optional[str]:
    """m 匹配到 context 的 `(` 前，返回配平的参数文本。"""
    lp = m.end() - 1
    rp = find_matching(code, lp, "(", ")")
    if rp < 0:
        return None
    return code[lp + 1 : rp]


def _context_helper_names(helpers: List[Tuple[str, str]]) -> set[str]:
    names: set[str] = set()
    for name, body in helpers:
        if re.search(r"(?:->|\.)\s*context\s*\(", body):
            names.add(name)
    return names


def _block_has_context(block: str, helper_ctx: set[str]) -> bool:
    if re.search(r"(?:->|\.)\s*context\s*\(", block):
        return True
    for name in helper_ctx:
        if re.search(rf"\b{re.escape(name)}\s*\(", block):
            return True
    return False


def _cond_has_continuity(cond: str, body: str, op: str) -> bool:
    op_pat = r"<=" if op == "<=" else r"=="
    # 直接比较：pending_end <= pos / df2_pending_pos0_ + df2_pending_n_ <= pos
    direct = re.search(
        rf"(?:\b\w*pending_end\w*\b|(?:self\s*->\s*)?df2_pending_pos0_\s*\+\s*(?:self\s*->\s*)?df2_pending_n_)\s*{op_pat}\s*[\w.>()-]+",
        cond,
    )
    if direct:
        return True
    # 先赋给局部变量（如 const bool pending_continuity_ok = (pending_end <= pos0);）
    var_names: set[str] = set()
    for m in re.finditer(
        rf"(?:const\s+)?(?:bool|int|int64_t|auto)\s+(\w+)\s*=\s*[^;]*?(?:\b\w*pending_end\w*\b|(?:self\s*->\s*)?df2_pending_pos0_\s*\+\s*(?:self\s*->\s*)?df2_pending_n_)\s*{op_pat}\s*[^;]+;",
        body,
    ):
        var_names.add(m.group(1))
    for m in re.finditer(
        rf"\b(\w+)\s*=\s*\(?\s*\w*pending_end\w*\s*{op_pat}\s*[^;]+;", body
    ):
        var_names.add(m.group(1))
    return any(re.search(rf"\b{re.escape(v)}\b", cond) for v in var_names)


def _has_guarded_context(
    bodies: List[str], helper_ctx: set[str], op: str = "<="
) -> bool:
    for body in bodies:
        for br in find_branches(body):
            if _cond_has_continuity(br["cond"], body, op) and _block_has_context(br["then"], helper_ctx):
                return True
    return False


def _pending_context_sites(body: str, func_name: str = "") -> List[Tuple[int, str]]:
    """返回 body 中消费 pending 的 route->context 调用 (pos, args)。"""
    out: List[Tuple[int, str]] = []
    body_l = body.lower()
    conflush = ("pending" in func_name.lower()) or ("flush" in func_name.lower())
    for m in re.finditer(r"(?:->|\.)\s*context\s*\(", body):
        args = _context_call_args(body, m)
        if args is None:
            continue
        if "d_df2_stage_" in args:
            continue
        is_pending = ("pending" in args) or ("landing" in args) or conflush or ("df2_pending_n_" in body_l)
        if is_pending:
            out.append((m.start(), args))
    return out


def audit_wait_events(entry_name: str, entry_fn: Optional[str], helpers: List[Tuple[str, str]]) -> List[str]:
    errs: List[str] = []
    if entry_fn is None:
        return [f"WAIT_FN_MISSING: {entry_name} 未定义"]
    bodies: List[Tuple[str, str]] = [(entry_name, entry_fn)] + list(helpers)
    scope = "\n".join(b for _, b in bodies)
    if not re.search(r"\bcudaStreamWaitEvent\s*\(", scope):
        errs.append(f"WAIT_MISSING[{entry_name}]: 未见 cudaStreamWaitEvent（pending 必须先等 ev_df2_tap_）")
    if "ev_df2_tap_" not in scope:
        errs.append(f"WAIT_EVENT_VAR_MISSING[{entry_name}]: 未见 ev_df2_tap_ 事件变量")
    helper_ctx = _context_helper_names(helpers)
    wait_re = re.compile(r"\bcudaStreamWaitEvent\s*\(")
    for bname, body in bodies:
        waits = [m.start() for m in wait_re.finditer(body)]
        for cpos, args in _pending_context_sites(body, bname):
            if not any(w < cpos for w in waits):
                # 若 entry_fn 在调用该 helper 前已有 wait，允许。
                bw = body
                helped = bname != entry_name and re.search(
                    rf"\b{re.escape(bname)}\s*\(", entry_fn
                )
                entry_waits = [m.start() for m in wait_re.finditer(entry_fn)]
                entry_call = re.search(rf"\b{re.escape(bname)}\s*\(", entry_fn) if helped else None
                if not (entry_call and any(w < entry_call.start() for w in entry_waits)):
                    errs.append(
                        f"WAIT_NOT_BEFORE_CONTEXT[{entry_name}/{bname}]: "
                        f"pending context 前缺少 cudaStreamWaitEvent（偏移 {cpos}）"
                    )
    # guess_block 直接把 landing taps 交给 draft，wait 必须在 draft 之前。
    if entry_name == "musa_q4_guess_block":
        dm = re.search(r"(?:->|\.)\s*draft\s*\(", entry_fn)
        if dm is not None:
            waits = [m.start() for m in wait_re.finditer(entry_fn)]
            if not any(w < dm.start() for w in waits):
                errs.append("WAIT_NOT_BEFORE_DRAFT[musa_q4_guess_block]: draft 前缺少 cudaStreamWaitEvent")
    return errs


def audit_stale_guard(entry_name: str, entry_fn: Optional[str], helpers: List[Tuple[str, str]], op: str) -> List[str]:
    errs: List[str] = []
    if entry_fn is None:
        return [f"STALE_FN_MISSING: {entry_name} 未定义"]
    bodies = [entry_fn] + [b for _, b in helpers]
    helper_ctx = _context_helper_names(helpers)
    has_pending_ctx = any(_pending_context_sites(b, n) for n, b in [(entry_name, entry_fn)] + list(helpers))
    if not has_pending_ctx:
        return errs
    if not _has_guarded_context(bodies, helper_ctx, op=op):
        errs.append(
            f"STALE_GUARD_MISSING[{entry_name}]: pending context 未见 {op} 连续守卫"
            "（stale pending_end > boundary 不得调用 Fast context）"
        )
    return errs


# =============================================================================
# 1) 指针与 hook 注册
# =============================================================================

def audit_registration(src: str) -> List[str]:
    errs: List[str] = []
    specs = [
        (
            "on_eval_done",
            "original_q4_on_eval_done",
            "_ZN6strata4poly5Qwen412on_eval_doneEli",
            "musa_q4_on_eval_done",
            r"Qwen4\s*\*\s*,\s*(?:int64_t|long(?:\s+long)?(?:\s+int)?)\s*,\s*int",
        ),
        (
            "begin_step",
            "original_q4_begin_step",
            "_ZN6strata4poly5Qwen410begin_stepEPKii",
            "musa_q4_begin_step",
            r"Qwen4\s*\*\s*,\s*const\s+int(?:32_t)?\s*\*\s*,\s*int",
        ),
    ]
    for label, ptr, sym, repl, arg_pat in specs:
        if not re.search(rf"\bvoid\s*\(\s*\*\s*{re.escape(ptr)}\s*\)\s*\(\s*{arg_pat}\s*\)", src):
            errs.append(f"REG_PTR_MISSING: {ptr} 声明未找到")
        cnt = len(re.findall(re.escape(sym), src))
        if cnt != 1:
            errs.append(f"REG_SYMBOL_COUNT[{label}]: {sym} 应精确出现 1 次，实际 {cnt}")
        entry_re = (
            rf'\{{\s*"{re.escape(sym)}"\s*,\s*"[^"]*"\s*,\s*'
            rf"herd::raw\(\s*&{re.escape(repl)}\s*\)\s*,\s*"
            rf"reinterpret_cast<void\*\*>\s*\(\s*&{re.escape(ptr)}\s*\)\s*,\s*"
            rf"Pad::compiler\s*(?:,\s*(?:true|false))?\s*\}}"
        )
        if len(re.findall(entry_re, src)) != 1:
            generic = re.findall(
                rf'\{{[^}}]*"{re.escape(sym)}"[^}}]*\}}', src, flags=re.S
            )
            if generic:
                errs.append(
                    f"REG_ENTRY_BAD[{label}]: {sym} 表项必须恰好一次且 Pad::compiler"
                    f"（实际 {generic!r}）"
                )
            else:
                errs.append(
                    f"REG_ENTRY_MISSING[{label}]: {sym} 未在 hook 表注册为 "
                    f"herd::raw(&{repl}) / &{ptr} / Pad::compiler"
                )
    return errs


# =============================================================================
# 2) musa_q4_on_eval_done
# =============================================================================

def _fallback_original_ok(fn: str, orig: str, guard_markers: Tuple[str, ...]) -> List[str]:
    errs: List[str] = []
    calls = list(re.finditer(rf"\b{re.escape(orig)}\s*\(", fn))
    if len(calls) != 1:
        return [
            f"EVAL_FAST_DOUBLE_ORIGINAL: {orig} 调用次数={len(calls)}（应为 1，fast 分支禁止双投）"
        ]
    pos = calls[0].start()
    branches = find_branches(fn)
    guard_ok = False
    for br in branches:
        if br["then_start"] <= pos <= br["then_end"]:
            cond = br["cond"]
            neg = all(re.search(rf"!\s*(?:[A-Za-z_]\w*\s*->\s*)?{re.escape(m)}\b", cond) or m in cond for m in guard_markers)
            has_st = re.search(r"!\s*st\b|!\s*self\b", cond) is not None
            has_df2 = ("fast_df2" in cond) or ("df2_" in cond)
            returns = re.search(r"\breturn\s*;", br["then"]) is not None
            if has_st and has_df2 and returns:
                guard_ok = True
                break
    if not guard_ok:
        # 也允许 fast 分支提前 return，original 在 fast 块之后：
        for br in branches:
            if (
                "fast_df2" in br["cond"]
                and re.search(r"\breturn\s*;", br["then"])
                and br["then_end"] < pos
            ):
                guard_ok = True
                break
    if not guard_ok:
        errs.append(
            f"EVAL_FAST_DOUBLE_ORIGINAL: {orig} 必须在 non-Fast fallback 守卫内调用并 return"
            "（或 fast 分支提前 return），禁止 fast 路径与 original 双投"
        )
    return errs


def _route_witness(entry_fn: str, helpers: List[Tuple[str, str]]) -> bool:
    scope = entry_fn + "\n" + "\n".join(b for _, b in helpers)
    if "musa_df2_slot_for_seq" not in scope or "fast_df2_1" not in scope:
        return False
    # 若入口本身未写 slot 逻辑，则至少有一条被调用的 helper 含 slot 选择。
    if "musa_df2_slot_for_seq" in entry_fn and "fast_df2_1" in entry_fn:
        return True
    for name, hb in helpers:
        if ("musa_df2_slot_for_seq" in hb and "fast_df2_1" in hb) and re.search(
            rf"\b{re.escape(name)}\s*\(", entry_fn
        ):
            return True
    return False


def audit_on_eval_done(fn: Optional[str], helpers: List[Tuple[str, str]]) -> List[str]:
    if fn is None:
        return ["EVAL_FN_MISSING: musa_q4_on_eval_done 未定义（只注册不实现）"]
    errs: List[str] = []
    scope = fn + "\n" + "\n".join(b for _, b in helpers)
    helper_ctx = _context_helper_names(helpers)
    errs.extend(_fallback_original_ok(fn, "original_q4_on_eval_done", ("st", "self", "fast_df2")))
    if re.search(r"\bst\s*->\s*fast_df2\s*->\s*(?:context|draft|stream)\s*\(", fn):
        errs.append("EVAL_FIXED_MASTER: on_eval_done 直接调用 st->fast_df2->...，未走 per-slot route")
    if not _route_witness(fn, helpers):
        errs.append("EVAL_ROUTE_MISSING: on_eval_done 未见 per-slot route（musa_df2_slot_for_seq + fast_df2_1）")
    if not re.search(r"(?:->|\.)\s*context\s*\(", scope):
        errs.append("EVAL_CONTEXT_MISSING: on_eval_done 未见 route->context 调用")
    # ring dirty 分支必须走 context；非 ring dirty 才 record event + pending。
    branches = find_branches(fn)
    dirty_block = ""
    clean_block = ""
    for br in branches:
        if "df2_ring_dirty_" not in br["cond"]:
            continue
        negated = re.search(r"!\s*(?:self\s*->\s*)?df2_ring_dirty_\b", br["cond"]) is not None
        if negated:
            clean_block = clean_block or br["then"]
            if br["else"]:
                dirty_block = dirty_block or br["else"]
        else:
            dirty_block = dirty_block or br["then"]
            if br["else"]:
                clean_block = clean_block or br["else"]
    if not dirty_block:
        errs.append("EVAL_RING_DIRTY_BRANCH_MISSING: on_eval_done 未见 if (self->df2_ring_dirty_) 分支")
    elif not _block_has_context(dirty_block, helper_ctx):
        errs.append("EVAL_RING_DIRTY_NO_CONTEXT: ring dirty 分支未走 route->context")
    elif re.search(r"\bcudaEventRecord\s*\(", dirty_block):
        errs.append("EVAL_RING_DIRTY_RECORDS_EVENT: ring dirty 分支不应 record ev_df2_tap_",
                    )
    if not clean_block:
        errs.append("EVAL_CLEAN_BRANCH_MISSING: on_eval_done 缺非 ring dirty 分支")
    else:
        for what, pat in (
            ("cudaEventRecord", r"\bcudaEventRecord\s*\("),
            ("df2_pending_pos0_ 赋值", r"df2_pending_pos0_\s*=\s*pos0\b"),
            ("df2_pending_n_ 赋值", r"df2_pending_n_\s*=\s*n\b"),
        ):
            if not re.search(pat, clean_block):
                errs.append(f"EVAL_CLEAN_BRANCH_MISSING_{what}: 非 ring dirty 分支缺少 {what}")
    return errs


# =============================================================================
# 3) musa_q4_begin_step
# =============================================================================

def audit_begin_step(fn: Optional[str], helpers: List[Tuple[str, str]]) -> List[str]:
    if fn is None:
        return ["BEGIN_FN_MISSING: musa_q4_begin_step 未定义"]
    errs: List[str] = []
    orig_re = re.compile(r"\boriginal_q4_begin_step\s*\(")
    orig_calls = list(orig_re.finditer(fn))
    if len(orig_calls) != 1:
        errs.append(f"BEGIN_ORIGINAL_COUNT: original_q4_begin_step 调用次数={len(orig_calls)}（应为 1）")
    orig_pos = orig_calls[0].start() if orig_calls else -1
    helper_ctx = _context_helper_names(helpers)
    helper_map = {n: b for n, b in helpers}
    # 在 original 之前的 fast flush：直接 context 或调用含 context 的 helper。
    flush_positions: List[int] = []
    for m in re.finditer(r"(?:->|\.)\s*context\s*\(", fn):
        flush_positions.append(m.start())
    for name in helper_ctx:
        for m in re.finditer(rf"\b{re.escape(name)}\s*\(", fn):
            flush_positions.append(m.start())
    if not flush_positions:
        errs.append("BEGIN_FAST_FLUSH_MISSING: begin_step 未见 Fast context flush（route->context 或 flush helper）")
    elif orig_pos >= 0 and not any(p < orig_pos for p in flush_positions):
        errs.append("BEGIN_FLUSH_AFTER_ORIGINAL: Fast flush 必须发生在 original_q4_begin_step 之前")
    # replay 守卫：!self->df2_in_replay_（或 == false）包住 Fast flush。
    replay_guard_ok = False
    replay_re = re.compile(r"!\s*(?:self\s*->\s*)?df2_in_replay_\b|df2_in_replay_\s*==\s*(?:false|0)\b")
    for br in find_branches(fn):
        if not replay_re.search(br["cond"]):
            continue
        if _block_has_context(br["then"], helper_ctx):
            replay_guard_ok = True
            break
    if not replay_guard_ok:
        errs.append(
            "BEGIN_REPLAY_GUARD_MISSING: Fast flush 必须置于 df2_in_replay_==false 的守卫内"
            "（replay 时不得 Fast flush）"
        )
    bodies = [fn] + [b for _, b in helpers]
    if not _has_guarded_context(bodies, helper_ctx, op="<="):
        errs.append(
            "BEGIN_CONTINUITY_GUARD_MISSING: Fast pending flush 缺少 pending_end <= self->pos_ 连续守卫"
            "（stale pending_end > boundary 禁止 context）"
        )
    scope = fn + "\n" + "\n".join(b for _, b in helpers)
    if not re.search(r"df2_pending_n_\s*=\s*0\s*;", scope):
        errs.append("BEGIN_PENDING_NOT_CLEARED: Fast flush 后未见 df2_pending_n_ = 0")
    if "self->pos_" not in fn and not re.search(r"self\s*->\s*pos_\b", scope):
        errs.append("BEGIN_BOUNDARY_POS_MISSING: begin_step 未见 self->pos_ 作为连续边界")
    # 若通过 helper flush，检查 helper 调用参数中有 pos_ 边界（典型形态）。
    if not re.search(r"self\s*->\s*pos_", fn):
        if not any(
            re.search(rf"\b{re.escape(n)}\s*\([^;]*pos", fn) for n in helper_ctx
        ):
            errs.append("BEGIN_BOUNDARY_ARG_MISSING: begin_step 调 Fast flush helper 未传 pos_ 边界")
    return errs


# =============================================================================
# 4) musa_q4_guess_block
# =============================================================================

def audit_guess_block(fn: Optional[str], helpers: List[Tuple[str, str]]) -> List[str]:
    if fn is None:
        return ["GUESS_FN_MISSING: musa_q4_guess_block 未定义"]
    errs: List[str] = []
    scope = fn + "\n" + "\n".join(b for _, b in helpers)
    helper_ctx = _context_helper_names(helpers)
    if re.search(r"\bst\s*->\s*fast_df2\s*->\s*draft\s*\(", fn):
        errs.append("GUESS_FIXED_MASTER: guess_block 仍直接 st->fast_df2->draft（必须 per-slot route）")
    if not _route_witness(fn, helpers):
        errs.append("GUESS_ROUTE_MISSING: guess_block 未见 per-slot route（musa_df2_slot_for_seq + fast_df2_1）")
    dm = re.search(r"(?:->|\.)\s*draft\s*\(", fn)
    if dm is None:
        errs.append("GUESS_DRAFT_MISSING: guess_block 未见 route->draft 调用")
        draft_pos = 10**9
    else:
        draft_pos = dm.start()
    # pending_n>8：先 route->context 再 draft；context 必须在 draft 之前。
    pre_context = False
    for m in re.finditer(r"(?:->|\.)\s*context\s*\(", fn):
        if m.start() < draft_pos:
            pre_context = True
            break
    if not pre_context:
        for name in helper_ctx:
            for m in re.finditer(rf"\b{re.escape(name)}\s*\(", fn):
                if m.start() < draft_pos:
                    pre_context = True
                    break
            if pre_context:
                break
    if not pre_context:
        errs.append("GUESS_CHUNK_DIRECT_DRAFT: pending_n>8 分支缺少 route->context（不得直接 draft pending taps）")
    if not re.search(
        r"(?:\b\w*pending_n\w*\b|df2_pending_n_)\s*(?:<=|<|>|>=)\s*(?:gm\s*::\s*)?(?:MusaFastDflash2\s*::\s*)?(?:kMaxRows|8)\b",
        scope,
    ):
        errs.append("GUESS_MAXROWS_SPLIT_MISSING: guess_block 未见 pending_n 与 kMaxRows/8 的比较分支")
    if not re.search(r"\bn_new\s*=\s*0\s*;", fn) or not re.search(
        r"\bpos0\s*=\s*self\s*->\s*pos_\s*;", fn
    ):
        errs.append(
            "GUESS_CHUNK_DRAFT_ARGS_MISSING: pending_n>8 分块后须 draft(n_new=0, pos=self->pos_)"
        )
    if not _has_guarded_context([fn] + [b for _, b in helpers], helper_ctx, op="=="):
        errs.append(
            "GUESS_STALE_GUARD_MISSING: guess_block 缺少 pending_end == self->pos_ 连续守卫"
            "（stale pending_end > boundary 不得 context/draft）"
        )
    if not re.search(r"df2_pending_n_\s*=\s*0\s*;", scope):
        errs.append("GUESS_PENDING_NOT_CLEARED: guess_block 未见 df2_pending_n_ = 0")
    return errs


# =============================================================================
# 5) split init：head_rows / bind_head / U3 / event fail-closed
# =============================================================================

def audit_split_init(
    fn: Optional[str], helpers: List[Tuple[str, str]], extra_src: str = ""
) -> List[str]:
    if fn is None:
        return ["INIT_FN_MISSING: musa_dflash2_split_init 未定义"]
    errs: List[str] = []
    scope = fn + "\n" + "\n".join(b for _, b in helpers)
    combined = scope + "\n" + extra_src
    # ---- head_rows 规则（严格优先级） ----
    if '"STRATA_POLY_DF2_VOCAB"' not in scope:
        errs.append("HEAD_ENV_MISSING: split init 未读 STRATA_POLY_DF2_VOCAB")
    if not re.search(r'getenv\s*\(\s*"STRATA_POLY_DF2_VOCAB"\s*\)', scope):
        errs.append("HEAD_ENV_GETENV_MISSING: 缺 getenv(\"STRATA_POLY_DF2_VOCAB\")")
    if not re.search(r"\batoi\s*\(", scope):
        errs.append("HEAD_ENV_ATOI_MISSING: 缺 atoi 解析 STRATA_POLY_DF2_VOCAB")
    if not re.search(
        r'getenv\s*\(\s*"STRATA_POLY_DF2_VOCAB"\s*\)\s*;\s*dv\s*&&\s*(?:\*\s*dv|dv\s*\[\s*0\s*\])',
        scope,
    ):
        errs.append("HEAD_ENV_EMPTY_GUARD_MISSING: env 分支须以 dv && *dv 守卫非空值")
    m_env = re.search(r'if\s*\([^;{]*getenv\s*\(\s*"STRATA_POLY_DF2_VOCAB"\s*\)', scope)
    m_gt0 = re.search(r"else\s+if\s*\([^)]*draft_vocab\s*>\s*0", scope)
    m_lt0 = re.search(r"else\s+if\s*\([^)]*draft_vocab\s*<\s*0", scope)
    if m_gt0 is None:
        errs.append("HEAD_DRAFT_VOCAB_POS_MISSING: 缺 else if (draft_vocab > 0)")
    if m_lt0 is None:
        errs.append("HEAD_DRAFT_VOCAB_NEG_MISSING: 缺 else if (draft_vocab < 0)")
    if not re.search(r"draft_rows\s*\(", scope):
        errs.append("HEAD_DRAFT_ROWS_MISSING: draft_vocab<0 分支须调用 Engine::draft_rows()")
    if m_env and m_gt0 and m_env.start() < m_gt0.start():
        between = scope[m_env.start() : m_gt0.start()]
        if "draft_vocab" in between:
            errs.append("HEAD_ENV_FALLBACK_BUG: env 非空分支内不得回落 draft_vocab")
        if "atoi" not in between:
            errs.append("HEAD_ENV_BRANCH_NO_ATOI: env 分支内缺 atoi")
        if not re.search(r"\bv\s*>\s*0\b", between) or not re.search(r"\bv\s*<", between):
            errs.append("HEAD_ENV_RANGE_GUARD_MISSING: env 分支须校验 0 < v < n_vocab_")
        if not re.search(r"\b(?:head_rows|\w+)\s*=\s*v\s*;", between):
            errs.append("HEAD_ENV_ASSIGN_MISSING: env 分支未见 head_rows = v 赋值")
    if m_gt0 and m_lt0 and m_gt0.start() < m_lt0.start():
        between2 = scope[m_gt0.start() : m_lt0.start()]
        if not re.search(r"=\s*[^;]*draft_vocab", between2):
            errs.append("HEAD_DRAFT_VOCAB_POS_ASSIGN_MISSING: draft_vocab>0 分支须赋 head_rows = draft_vocab")
    if m_lt0:
        tail = scope[m_lt0.start() :]
        if not re.search(r"draft_rows\s*\(", tail[:500]):
            errs.append("HEAD_DRAFT_VOCAB_NEG_ASSIGN_MISSING: draft_vocab<0 分支须赋 head_rows = draft_rows()")
    if not re.search(
        r"(?:int64_t|long(?:\s+long)?(?:\s+int)?|int|auto)\s+\w+\s*=\s*[^;]*(?:n_vocab_|draft_rows\s*\()",
        scope,
    ):
        errs.append("HEAD_INIT_MISSING: 缺少以 n_vocab_/draft_rows() 初始化的 head_rows 计算")
    # ---- 两处 bind_head 使用同一 computed head_rows，禁止 hardcode n_vocab ----
    bind_calls: List[Tuple[int, List[str], str]] = []
    for m in re.finditer(r"(?:->|\.)\s*bind_head\s*\(", scope):
        lp = m.end() - 1
        rp = find_matching(scope, lp, "(", ")")
        if rp > lp:
            args = split_top_level_args(scope[lp + 1 : rp])
            bind_calls.append((m.start(), args, scope[m.start() : rp + 1]))
    if len(bind_calls) < 2:
        errs.append(f"BIND_HEAD_CALLS_MISSING: 期望 shell+Fast 两处 bind_head，实际 {len(bind_calls)}")
    # 允许用局部别名 int head_rows_i = int(head_rows);
    aliases = set(re.findall(r"\b(\w+)\s*=\s*[^;]*\bhead_rows\b", scope))
    for _pos, args, full in bind_calls:
        if len(args) < 3:
            errs.append(f"BIND_HEAD_ARGC: bind_head 参数不足: {full[:80]}")
            continue
        a2 = args[2].strip()
        if "n_vocab_" in a2:
            errs.append(f"BIND_HEAD_HARDCODED_NVOCAB: 第三参数仍 hardcode n_vocab_: {a2}")
        elif "head_rows" not in a2 and not any(re.search(rf"\b{re.escape(al)}\b", a2) for al in aliases):
            errs.append(f"BIND_HEAD_NOT_HEAD_ROWS: 第三参数未使用 computed head_rows: {a2}")
    # ---- U3 路径不得静默 full/raw 混绑 ----
    u3_m = re.search(r"(?:const\s+)?bool\s+use_u3_head\s*=\s*(?P<expr>[^;]+);", scope, flags=re.S)
    if u3_m is None:
        errs.append("U3_SELECTION_MISSING: 未见 use_u3_head 判定")
    else:
        u3_expr = u3_m.group("expr")
        if "head_rows" not in u3_expr and not re.search(
            r"use_u3_head\s*=\s*false\s*;[^;]{0,200}head_rows|head_rows[^;]{0,200}use_u3_head\s*=\s*false",
            scope,
            flags=re.S,
        ):
            errs.append(
                "U3_SELECTION_IGNORES_HEAD_ROWS: use_u3_head 判定未考虑 head_rows（默认 draft_vocab=-1 -> 131072，"
                "不得硬绑 full vocab U3）"
            )
        full_only = re.search(
            r"head_rows\s*==\s*[^&|;)]*n_vocab_|head_rows\s*>=\s*[^&|;)]*n_vocab_|n_vocab_\s*==\s*head_rows",
            u3_expr,
        )
        if "head_rows" in u3_expr and not full_only:
            # 若允许 head_rows 截断 U3，必须有显式 64-row 对齐 + prefix slice meta 证明。
            align_ok = bool(
                re.search(
                    r"head_rows\s*%\s*64\s*==\s*0|\(\s*head_rows\s*&\s*63\s*\)\s*==\s*0|head_rows\s*&\s*63\s*==\s*0",
                    combined,
                )
            )
            slice_ok = bool(
                re.search(
                    r"\.n_out\s*=\s*[^;]*head_rows|\.n_out_padded\s*=\s*[^;]*head_rows|n_out\s*=\s*(?:int\s*\(\s*head_rows\s*\)|head_rows)",
                    combined,
                )
            )
            if not align_ok or not slice_ok:
                errs.append(
                    "U3_PREFIX_SLICE_UNPROVEN: 允许 head_rows<full 的 U3 路径缺 64-row 对齐或显式 slice "
                    "(n_out=head_rows) 证明，禁止静默 full/raw 混绑"
                )
    # ---- ev_df2_tap_ 创建失败 fail-closed ----
    ev_m = re.search(r"cudaEventCreateWithFlags\s*\(", fn)
    if ev_m is None:
        errs.append("INIT_EVENT_CREATE_MISSING: split init 未见 cudaEventCreateWithFlags")
    else:
        assign_pos = fn.find("ev_df2_tap_", ev_m.end())
        seg_end = assign_pos if assign_pos >= 0 else min(len(fn), ev_m.start() + 500)
        segment = fn[ev_m.start() : seg_end]
        if not re.search(r"\breturn\s+false\b|\bstd::abort\s*\(|\bthrow\b", segment):
            errs.append(
                "INIT_EVENT_FAIL_OPEN: ev_df2_tap_ 创建失败未 fail-closed（须 return false/abort 后再赋 ev）"
            )
    return errs


# =============================================================================
# 合成 GOOD 夹具与变异自检（证明合同审计非恒真/恒假）
# =============================================================================

GOOD_SOURCE = r'''
void (*original_q4_on_eval_done)(Qwen4*, int64_t, int) = nullptr;
void (*original_q4_begin_step)(Qwen4*, const int32_t*, int) = nullptr;
struct SeamTable {
    static constexpr int unused = 0;
    // 模拟 seams[] 表项
};
static const struct {
    const char* symbol; const char* name; void* replacement; void** original; int pad;
} seams[] = {
    {"_ZN6strata4poly5Qwen412on_eval_doneEli", "grouped-moe.musa-q4-on-eval-done", herd::raw(&musa_q4_on_eval_done), reinterpret_cast<void**>(&original_q4_on_eval_done), Pad::compiler},
    {"_ZN6strata4poly5Qwen410begin_stepEPKii", "grouped-moe.musa-q4-begin-step", herd::raw(&musa_q4_begin_step), reinterpret_cast<void**>(&original_q4_begin_step), Pad::compiler},
};
static gm::MusaFastDflash2* musa_df2_route_for(Qwen4* self, MusaDflash2SplitState* st) {
    gm::MusaFastDflash2* route = st->fast_df2.get();
    const char* dual = std::getenv("HERD_MUSA_DF2_DUAL");
    const bool dual_on = dual && dual[0] == '1' && dual[1] == '\0';
    if (dual_on && st->fast_df2_1) {
        const int slot = musa_df2_slot_for_seq(st, self->bound_, true);
        if (slot < 0) throw std::runtime_error("MusaFastDflash2 dual binding exhausted");
        if (slot == 1) route = st->fast_df2_1.get();
    }
    return route;
}
static void musa_df2_flush_pending_fast(Qwen4* self, MusaDflash2SplitState* st,
                                        gm::MusaFastDflash2* route, int64_t boundary_pos,
                                        const char* err_prefix) {
    if (!self || !route || !self->df2_ || self->df2_pending_n_ <= 0) return;
    const int64_t pending_end = self->df2_pending_pos0_ + self->df2_pending_n_;
    if (pending_end <= boundary_pos) {
        std::string err;
        (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),
                                  static_cast<cudaEvent_t>(self->ev_df2_tap_), 0);
        if (!route->context(self->df2_->landing(), self->df2_pending_n_,
                            self->df2_pending_pos0_, route->stream(), err)) {
            throw std::runtime_error(std::string(err_prefix) + err);
        }
    }
    self->df2_pending_n_ = 0;
}
static void musa_df2_upload_ring_fast(Qwen4* self, gm::MusaFastDflash2* route,
                                      int64_t pos0, int64_t n) {
    if (!self || !route || !self->df2_ || n <= 0 || !self->df2_ring_dirty_) return;
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
    std::string err;
    const int64_t end = pos0 + n;
    int64_t cur = pos0;
    while (cur < end) {
        const int m = int(std::min<int64_t>(64, end - cur));
        (void)cudaMemcpy(self->d_df2_stage_, self->h_df2_ring_, size_t(m) * 8, cudaMemcpyHostToDevice);
        if (!route->context(self->d_df2_stage_, m, cur, route->stream(), err)) {
            throw std::runtime_error("MusaFastDflash2 prefill context failed: " + err);
        }
        cur += m;
    }
    self->df2_ring_dirty_ = false;
}
void musa_q4_on_eval_done(Qwen4* self, int64_t pos0, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_eval_done(self, pos0, n);
        return;
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
    gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
    if (self->df2_pending_n_ > 0) {
        musa_df2_flush_pending_fast(self, st, route, pos0, "on_eval pending: ");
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
void musa_q4_begin_step(Qwen4* self, const int32_t* tokens, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (st && st->fast_df2 && self && self->df2_ && !self->df2_in_replay_ && self->df2_pending_n_ > 0) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(1);
        struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
        gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
        musa_df2_flush_pending_fast(self, st, route, self->pos_, "begin_step pending: ");
    }
    original_q4_begin_step(self, tokens, n);
}
void musa_q4_guess_block(Qwen4* self, int32_t token) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (!st || !st->fast_df2 || !self || !self->df2_) {
        original_q4_guess_block(self, token);
        return;
    }
    self->block_n_ = 0;
    const int room = int(std::min<int64_t>(int64_t(self->opt_.window - 1),
                                           self->opt_.max_context - self->pos_ - 1));
    gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
    const int nd = std::min(room, route->config().block_size - 1);
    if (nd < 1) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore { int dev; ~DevRestore() { (void)cudaSetDevice(dev); } } dr{prev_dev};
    int n_new = 0;
    int64_t pos0 = self->pos_;
    const float* taps = nullptr;
    if (self->df2_pending_n_ > 0) {
        const int64_t pending_end = self->df2_pending_pos0_ + self->df2_pending_n_;
        if (pending_end == self->pos_) {
            (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),
                                      static_cast<cudaEvent_t>(self->ev_df2_tap_), 0);
            if (self->df2_pending_n_ <= gm::MusaFastDflash2::kMaxRows) {
                n_new = self->df2_pending_n_;
                pos0 = self->df2_pending_pos0_;
                taps = self->df2_->landing();
            } else {
                std::string err;
                if (!route->context(self->df2_->landing(), self->df2_pending_n_,
                                    self->df2_pending_pos0_, route->stream(), err)) {
                    throw std::runtime_error("MusaFastDflash2: chunked pending context failed: " + err);
                }
                n_new = 0;
                pos0 = self->pos_;
                taps = nullptr;
            }
        }
        self->df2_pending_n_ = 0;
    }
    int32_t toks[gm::MusaFastDflash2::kMaxDrafts] = {};
    float probs[gm::MusaFastDflash2::kMaxDrafts] = {};
    std::string err;
    if (!route->draft(taps, n_new, pos0, token, nd, toks, probs, route->stream(), err)) {
        throw std::runtime_error("MusaFastDflash2 draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        self->h_block_[i].token = toks[i];
        self->h_block_[i].prob = probs[i];
    }
    self->block_n_ = nd;
}
void musa_q4_on_reset(Qwen4* self) {
    original_q4_on_reset(self);
}
bool musa_dflash2_split_init(Engine* eng, const Options& o) noexcept {
    auto* q4_0 = dynamic_cast<Qwen4*>(eng);
    auto* q4_1 = dynamic_cast<Qwen4*>(eng->next_.get());
    if (!q4_0 || !q4_1) return false;
    int64_t head_rows = q4_1->n_vocab_;
    if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < q4_1->n_vocab_) head_rows = v;
    } else if (q4_1->opt_.draft_vocab > 0 && q4_1->opt_.draft_vocab < q4_1->n_vocab_) {
        head_rows = q4_1->opt_.draft_vocab;
    } else if (q4_1->opt_.draft_vocab < 0) {
        head_rows = q4_1->draft_rows();
    }
    const auto* out_u4 = gm::imma_lookup_u4_dense(q4_1->output_.p);
    const char* raw_head_env = std::getenv("HERD_MUSA_DF2_RAW_HEAD");
    const bool use_u3_head = out_u4 != nullptr && out_u4->is_u3 && out_u4->n_in == q4_1->n_embd_ &&
        out_u4->n_out == q4_1->n_vocab_ && head_rows == q4_1->n_vocab_ &&
        !(raw_head_env && raw_head_env[0] == '1');
    const void* bind_head_ptr = nullptr;
    uint32_t bind_head_type = 14u;
    if (use_u3_head) {
        bind_head_ptr = q4_1->output_.p;
        bind_head_type = 14u;
    } else {
        bind_head_ptr = nullptr;
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    q4_1->ev_df2_tap_ = ev;
    auto* q4_cap = q4_1;
    for (int s = 0; s < 2; ++s) {
        auto d = std::make_unique<DFlash2Drafter>();
        std::string err;
        if (!d->bind_head(bind_head_ptr, bind_head_type, int(head_rows), {}, err, q4_1->output_.scale)) {
            return false;
        }
    }
    if (true) {
        auto fdf2 = std::make_unique<gm::MusaFastDflash2>();
        std::string ferr;
        if (fdf2->bind_head(bind_head_ptr, bind_head_type, int64_t(head_rows), q4_1->output_.scale, ferr)) {
            return true;
        }
    }
    return false;
}
'''


class TestFastDf2HookContext(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        hip_path = FAST_HIP
        hip_src = hip_path.read_text(encoding="utf-8") if hip_path.exists() else ""
        cls.seams = strip_cpp_comments(seams_src)
        cls.hip = strip_cpp_comments(hip_src)
        cls.idx = SourceIndex(cls.seams)
        cls.on_eval = cls.idx.fn("musa_q4_on_eval_done")
        cls.on_eval_helpers = cls.idx.helpers_for(cls.on_eval) if cls.on_eval else []
        cls.begin = cls.idx.fn("musa_q4_begin_step")
        cls.begin_helpers = cls.idx.helpers_for(cls.begin) if cls.begin else []
        cls.guess = cls.idx.fn("musa_q4_guess_block")
        cls.guess_helpers = cls.idx.helpers_for(cls.guess) if cls.guess else []
        cls.read = cls.idx.fn("musa_q4_on_read_done")
        cls.read_helpers = cls.idx.helpers_for(cls.read) if cls.read else []
        cls.init = cls.idx.fn("musa_dflash2_split_init")
        cls.init_helpers = cls.idx.helpers_for(cls.init) if cls.init else []

    # ---- 实时源码合同（当前未修：预期 RED） ----

    def test_live_00_original_pointers_and_registration(self) -> None:
        errs = audit_registration(self.seams)
        self.assertEqual(errs, [], "REG failures:\n" + "\n".join(errs))

    def test_live_01_on_eval_done_contract(self) -> None:
        errs = audit_on_eval_done(self.on_eval, self.on_eval_helpers)
        self.assertEqual(errs, [], "ON_EVAL failures:\n" + "\n".join(errs))

    def test_live_02_begin_step_contract(self) -> None:
        errs = audit_begin_step(self.begin, self.begin_helpers)
        self.assertEqual(errs, [], "BEGIN_STEP failures:\n" + "\n".join(errs))

    def test_live_03_wait_events_for_pending(self) -> None:
        errs: List[str] = []
        errors: List[str] = []
        for name, fn, helpers in (
            ("musa_q4_on_eval_done", self.on_eval, self.on_eval_helpers),
            ("musa_q4_on_read_done", self.read, self.read_helpers),
            ("musa_q4_begin_step", self.begin, self.begin_helpers),
            ("musa_q4_guess_block", self.guess, self.guess_helpers),
        ):
            errs.extend(audit_wait_events(name, fn, helpers))
        self.assertEqual(errs, [], "WAIT failures:\n" + "\n".join(errs))

    def test_live_04_guess_block_contract(self) -> None:
        errs = audit_guess_block(self.guess, self.guess_helpers)
        self.assertEqual(errs, [], "GUESS_BLOCK failures:\n" + "\n".join(errs))

    def test_live_05_split_init_head_rows_u3_event(self) -> None:
        errs = audit_split_init(self.init, self.init_helpers, extra_src=self.hip)
        self.assertEqual(errs, [], "SPLIT_INIT failures:\n" + "\n".join(errs))

    def test_live_06_stale_pending_guards(self) -> None:
        errs: List[str] = []
        errs.extend(audit_stale_guard("musa_q4_on_eval_done", self.on_eval, self.on_eval_helpers, "<="))
        errs.extend(audit_stale_guard("musa_q4_on_read_done", self.read, self.read_helpers, "<="))
        errs.extend(audit_stale_guard("musa_q4_begin_step", self.begin, self.begin_helpers, "<="))
        errs.extend(audit_stale_guard("musa_q4_guess_block", self.guess, self.guess_helpers, "=="))
        self.assertEqual(errs, [], "STALE_GUARD failures:\n" + "\n".join(errs))

    # ---- 变异自检：GOOD 夹具全绿 + 指定变异体必须被杀 ----

    def _assert_good(self, src: str) -> None:
        idx = SourceIndex(src)
        errs: List[str] = []
        errs.extend(audit_registration(src))
        on_eval = idx.fn("musa_q4_on_eval_done")
        errs.extend(audit_on_eval_done(on_eval, idx.helpers_for(on_eval) if on_eval else []))
        begin = idx.fn("musa_q4_begin_step")
        errs.extend(audit_begin_step(begin, idx.helpers_for(begin) if begin else []))
        guess = idx.fn("musa_q4_guess_block")
        guess_helpers = idx.helpers_for(guess) if guess else []
        errs.extend(audit_guess_block(guess, guess_helpers))
        errs.extend(audit_wait_events("musa_q4_guess_block", guess, guess_helpers))
        init = idx.fn("musa_dflash2_split_init")
        errs.extend(audit_split_init(init, idx.helpers_for(init) if init else []))
        if on_eval:
            errs.extend(audit_wait_events("musa_q4_on_eval_done", on_eval, idx.helpers_for(on_eval)))
        if begin:
            errs.extend(audit_wait_events("musa_q4_begin_step", begin, idx.helpers_for(begin)))
        self.assertEqual(errs, [], "GOOD fixture should be green:\n" + "\n".join(errs))

    def test_mutations_kill_required_defects(self) -> None:
        self._assert_good(GOOD_SOURCE)
        idx = SourceIndex(GOOD_SOURCE)
        on_eval = idx.fn("musa_q4_on_eval_done") or ""
        guess = idx.fn("musa_q4_guess_block") or ""
        init = idx.fn("musa_dflash2_split_init") or ""

        # M1: 只注册不实现（函数缺失）
        mut = GOOD_SOURCE.replace("void musa_q4_on_eval_done(", "void musa_q4_on_eval_done_disabled(")
        midx = SourceIndex(mut)
        self.assertTrue(
            audit_on_eval_done(midx.fn("musa_q4_on_eval_done"), []) ,
            "M1 register-only mutant must be killed",
        )

        # M2: fast 分支仍调用 original 导致双投
        mut = GOOD_SOURCE.replace(
            "gm::MusaFastDflash2* route = musa_df2_route_for(self, st);\n    if (self->df2_pending_n_ > 0) {",
            "gm::MusaFastDflash2* route = musa_df2_route_for(self, st);\n    original_q4_on_eval_done(self, pos0, n);\n    if (self->df2_pending_n_ > 0) {",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        self.assertTrue(
            any("DOUBLE_ORIGINAL" in e for e in audit_on_eval_done(midx.fn("musa_q4_on_eval_done"), [])),
            "M2 double-dispatch mutant must be killed",
        )

        # M3: guess_block 仍固定 master（替换 route->draft 为 st->fast_df2->draft）
        mut = GOOD_SOURCE.replace(
            "if (!route->draft(taps, n_new, pos0, token, nd, toks, probs, route->stream(), err)) {",
            "if (!st->fast_df2->draft(taps, n_new, pos0, token, nd, toks, probs, st->fast_df2->stream(), err)) {",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        self.assertTrue(
            any("FIXED_MASTER" in e or "ROUTE_MISSING" in e for e in audit_guess_block(midx.fn("musa_q4_guess_block"), midx.helpers_for(midx.fn("musa_q4_guess_block") or ""))),
            "M3 fixed-master mutant must be killed",
        )

        # M4: pending_n>8 不先 context，直接 draft pending taps
        mut = GOOD_SOURCE.replace(
            "if (self->df2_pending_n_ <= gm::MusaFastDflash2::kMaxRows) {\n"
            "                n_new = self->df2_pending_n_;\n"
            "                pos0 = self->df2_pending_pos0_;\n"
            "                taps = self->df2_->landing();\n"
            "            } else {\n"
            "                std::string err;\n"
            "                if (!route->context(self->df2_->landing(), self->df2_pending_n_,\n"
            "                                    self->df2_pending_pos0_, route->stream(), err)) {\n"
            "                    throw std::runtime_error(\"MusaFastDflash2: chunked pending context failed: \" + err);\n"
            "                }\n"
            "                n_new = 0;\n"
            "                pos0 = self->pos_;\n"
            "                taps = nullptr;\n"
            "            }",
            "n_new = self->df2_pending_n_;\n"
            "            pos0 = self->df2_pending_pos0_;\n"
            "            taps = self->df2_->landing();",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE, "M4 replacement pattern not found in GOOD fixture")
        midx = SourceIndex(mut)
        gfn = midx.fn("musa_q4_guess_block") or ""
        gerrs = audit_guess_block(gfn, midx.helpers_for(gfn))
        self.assertTrue(
            any("CHUNK_DIRECT_DRAFT" in e or "CHUNK_DRAFT_ARGS" in e for e in gerrs),
            "M4 direct-draft mutant must be killed: " + repr(gerrs),
        )

        # M5: 两处 bind_head 仍 hardcode n_vocab
        mut = GOOD_SOURCE.replace(
            "d->bind_head(bind_head_ptr, bind_head_type, int(head_rows), {}, err, q4_1->output_.scale)",
            "d->bind_head(bind_head_ptr, bind_head_type, int(q4_1->n_vocab_), {}, err, q4_1->output_.scale)",
            1,
        ).replace(
            "fdf2->bind_head(bind_head_ptr, bind_head_type, int64_t(head_rows), q4_1->output_.scale, ferr)",
            "fdf2->bind_head(bind_head_ptr, bind_head_type, int64_t(q4_1->n_vocab_), q4_1->output_.scale, ferr)",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        ifn = midx.fn("musa_dflash2_split_init") or ""
        ierrs = audit_split_init(ifn, midx.helpers_for(ifn))
        self.assertTrue(
            any("HARDCODED_NVOCAB" in e for e in ierrs),
            "M5 hardcoded n_vocab bind_head mutant must be killed: " + repr(ierrs),
        )

        # 额外变异 A: replay 守卫删除
        mut = GOOD_SOURCE.replace("!self->df2_in_replay_ && ", "", 1)
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        bfn = midx.fn("musa_q4_begin_step") or ""
        self.assertTrue(
            any("REPLAY_GUARD" in e for e in audit_begin_step(bfn, midx.helpers_for(bfn))),
            "replay-guard mutant must be killed",
        )

        # 额外变异 B: stale 连续守卫删除（helper 中 pending_end <= boundary 改无条件）
        mut = GOOD_SOURCE.replace("if (pending_end <= boundary_pos) {", "{", 1)
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        bfn = midx.fn("musa_q4_begin_step") or ""
        self.assertTrue(
            any("CONTINUITY_GUARD" in e for e in audit_begin_step(bfn, midx.helpers_for(bfn))),
            "stale-guard mutant must be killed",
        )

        # 额外变异 C: ev create 失败继续（fail-open）
        mut = GOOD_SOURCE.replace(
            "if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {\n"
            "        (void)cudaGetLastError();\n"
            "        return false;\n"
            "    }",
            "if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {\n"
            "        (void)cudaGetLastError();\n"
            "        ev = nullptr;\n"
            "    }",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        ifn = midx.fn("musa_dflash2_split_init") or ""
        self.assertTrue(
            any("EVENT_FAIL_OPEN" in e for e in audit_split_init(ifn, midx.helpers_for(ifn))),
            "event fail-open mutant must be killed",
        )

        # 额外变异 D: 删除 pending wait event
        mut = GOOD_SOURCE.replace(
            "(void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),\n"
            "                                  static_cast<cudaEvent_t>(self->ev_df2_tap_), 0);",
            "",
            1,
        )
        self.assertNotEqual(mut, GOOD_SOURCE)
        midx = SourceIndex(mut)
        ifn = midx.fn("musa_q4_on_eval_done") or ""
        # helper 里还有 wait 时，on_eval 仍绿；再删 helper 内 wait 必须红
        mut2 = GOOD_SOURCE.replace(
            "(void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),\n"
            "                                  static_cast<cudaEvent_t>(self->ev_df2_tap_), 0);",
            "",
        )
        self.assertNotEqual(mut2, GOOD_SOURCE)
        midx2 = SourceIndex(mut2)
        bfn2 = midx2.fn("musa_q4_begin_step") or ""
        self.assertTrue(
            any("WAIT_MISSING" in e or "WAIT_NOT_BEFORE" in e for e in audit_wait_events("musa_q4_begin_step", bfn2, midx2.helpers_for(bfn2))),
            "wait-event mutant must be killed",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
