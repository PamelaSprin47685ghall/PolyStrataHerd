#!/usr/bin/env python3
"""Adversarial contract tests for Wave A: MUSA Graph cleanliness and capture safety."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def preprocess_conditional(text: str, defines: set[str]) -> str:
    """Evaluate #if/#elif/#else/#endif blocks for __CUDACC__/__HIPCC__/__MUSA_BUILD__/STRATA_USE_HIP."""
    out: list[str] = []
    stack: list[tuple[bool, bool, bool]] = []

    def eval_expr(expr: str) -> bool:
        e = expr.strip()
        e = re.sub(r"//.*", "", e)
        e = re.sub(r"/\*.*?\*/", "", e)
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if (m.group(1) or m.group(2)) in defines else "False",
            e,
        )
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"):
            e = re.sub(rf"\b{sym}\b", "True" if sym in defines else "False", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return True

    for line in text.splitlines():
        s = line.strip()
        parent_active = all(a for _, a, _ in stack)
        if s.startswith("#ifdef "):
            sym = s.split()[1]
            cond = sym in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#ifndef "):
            sym = s.split()[1]
            cond = sym not in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#if "):
            cond = eval_expr(s[4:])
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#elif "):
            p_act, _, taken = stack.pop()
            cond = (not taken) and eval_expr(s[6:])
            stack.append((p_act, p_act and cond, taken or cond))
        elif s.startswith("#else"):
            p_act, _, taken = stack.pop()
            cond = not taken
            stack.append((p_act, p_act and cond, True))
        elif s.startswith("#endif"):
            if stack:
                stack.pop()
        else:
            if parent_active:
                out.append(line)
    return "\n".join(out)


def extract_function_body(text: str, sig_prefix: str) -> str:
    idx = text.find(sig_prefix)
    require(idx != -1, f"function signature not found: {sig_prefix}")
    brace = text.find("{", idx)
    require(brace != -1, f"opening brace not found for: {sig_prefix}")
    depth = 0
    for pos in range(brace, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace : pos + 1]
    raise AssertionError(f"unbalanced braces in {sig_prefix}")


def check_musa_reset_guards_drop(reset_body: str) -> None:
    """Contract A: MUSA reset() must NOT unconditionally call e->drop_recordings()."""
    code = re.sub(r"//.*", "", reset_body)
    require("e->drop_recordings()" in code,
            "MUSA reset() must still drop recordings when VMM or sealed/live banks exist")
    require("e->trim_step_graphs(0,true)" in code or "e->trim_step_graphs(0, true)" in code,
            "MUSA reset() must still trim step graphs when retiring VMM/sealed graphs")
    # Find the exact statement calling e->drop_recordings() and verify it is guarded by a condition
    # (not executed unconditionally at top-level of reset()).
    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    drop_idx = None
    for i, ln in enumerate(lines):
        if "e->drop_recordings()" in ln:
            drop_idx = i
            break
    require(drop_idx is not None, "e->drop_recordings() missing")
    # Track brace depth before drop_idx inside reset() body (excluding outer function '{')
    depth = 0
    for ln in lines[:drop_idx]:
        depth += ln.count("{") - ln.count("}")
    inline_guard = lines[drop_idx].startswith("if ") or lines[drop_idx].startswith("if(")
    prev_guard = drop_idx > 0 and (lines[drop_idx - 1].startswith("if ") or lines[drop_idx - 1].startswith("if("))
    require(depth >= 2 or inline_guard or prev_guard,
            "MUSA reset() calls e->drop_recordings() unconditionally at top level! "
            "Pure saw4k4v without VMM or sealed banks must keep its recorded graphs across requests.")
    # Guard must inspect sealed / VMM / Inkling2 / graph_live state
    guard_window = "\n".join(lines[max(0, drop_idx - 15) : drop_idx + 1])
    require(
        any(tok in guard_window for tok in ("q4_vmm", "q35_vmm", "sealed", "graph_live", "need_drop")),
        "MUSA reset() drop_recordings() guard must check VMM / sealed bank / graph_live state",
    )


def split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in expr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def check_musa_selected_launch_warp128(attend_selected_body: str) -> None:
    """Contract C: MUSA attend_selected_turbo3 must never launch < 128 threads on warpSize=128."""
    code = re.sub(r"//.*", "", attend_selected_body)
    found_any = False
    for m in re.finditer(r"<<<(.*?)>>>", code, flags=re.DOTALL):
        args = split_top_level_commas(m.group(1))
        require(len(args) >= 2, f"malformed kernel launch config: {m.group(0)}")
        found_any = True
        block_expr = args[1]
        if block_expr.isdigit():
            threads = int(block_expr)
            require(
                threads >= 128,
                f"MUSA attend_selected_turbo3 launches only {threads} threads ({m.group(0)}); "
                f"MTT S80 warpSize=128 requires >= 128 threads for warp/shuffle safety and graph capture!",
            )
    require(found_any, "no kernel launches found in attend_selected_turbo3")


def test_self_adversarial_negatives() -> None:
    """Contract D: prove the contract checkers catch broken DevOps shortcuts."""
    bad_reset = """
    {
        if (!extensions_active()) return original_reset(e);
        e->drop_recordings();
        e->trim_step_graphs(0,true);
    }
    """
    caught = False
    try:
        check_musa_reset_guards_drop(bad_reset)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: unconditional e->drop_recordings() was NOT caught!")

    bad_launch = """
    {
        ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>(score, output, heads, stride, first, splits);
    }
    """
    caught = False
    try:
        check_musa_selected_launch_warp128(bad_launch)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: 64-thread MUSA launch was NOT caught!")
    print("PASS: self-test adversarial negative checks")


def test_seams_cuda_musa_reset_and_cuda_isolation() -> None:
    raw = (ROOT / "features/turboquant-kv/src/seams_cuda.cpp").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})
    musa_reset = extract_function_body(musa, "void reset(Engine* e)")
    check_musa_reset_guards_drop(musa_reset)

    # Pure CUDA build must keep original unconditional drop behavior unchanged
    cuda = preprocess_conditional(raw, {"__CUDACC__"})
    cuda_reset = extract_function_body(cuda, "void reset(Engine* e)")
    require("e->drop_recordings();" in cuda_reset, "pure CUDA reset() must preserve drop_recordings()")
    require("e->trim_step_graphs(0,true);" in cuda_reset, "pure CUDA reset() must preserve trim_step_graphs()")
    print("PASS: seams_cuda.cpp MUSA reset graph retention + pure CUDA isolation")


def test_attention_overhaul_musa_selected_launch() -> None:
    raw = (ROOT / "features/turboquant-kv/src/attention_overhaul.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})
    body = extract_function_body(musa, "void attend_selected_turbo3(")
    check_musa_selected_launch_warp128(body)

    # Pure CUDA & HIP keep original launch unchanged
    for label, defs in (("CUDA", {"__CUDACC__"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"})):
        other = preprocess_conditional(raw, defs)
        other_body = extract_function_body(other, "void attend_selected_turbo3(")
        require("ov_saw_selected_merge<1><<<dim3(heads, n), 64, 0, st>>>" in other_body,
                f"{label} attend_selected_turbo3 launch unexpectedly modified")
    print("PASS: attention_overhaul.hip MUSA warpSize=128 selected launch + CUDA/HIP isolation")


if __name__ == "__main__":
    test_self_adversarial_negatives()
    test_seams_cuda_musa_reset_and_cuda_isolation()
    test_attention_overhaul_musa_selected_launch()
    print("ALL WAVE A MUSA GRAPH CONTRACT TESTS PASSED")
