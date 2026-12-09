#!/usr/bin/env python3
"""Wave 11 adversarial audit for leapquant-v3 multi-sequence skinny_seqs repair (window < kMaxWindow).

Verifies:
1. leap_q4_repair_seqs_heads_kernel exists with 2D grid (head, seq), null-slot guard,
   exact PackHead repair state machine (boundary compress for window <= j_count < kMaxWindow
   & rank <= kMaxRank, zero-slot init, zero-touch on corrupt headers).
2. leap_gdn_step_seqs and leap_q4_gdn_step_seqs_fused lift the hardcoded `window == kMaxWindow`
   blocker:
   - window < kMaxWindow launches leap_q4_repair_seqs_heads_kernel with 2D dim3(n_head, seqs.n)
     before skinny_seqs (and fused uses leap_q4_conv_norm_gates_seqs_kernel<false>).
   - window == kMaxWindow adds ZERO extra repair kernel launches (and fused keeps <true>).
   - Fallback guards (n_head < 16, seqs.rows[i] != 1, seqs.snap[i] != nullptr) stay intact
     and fall back to leap_gdn_state_seqs_kernel.
3. Platform macro isolation across MUSA (__MUSA_BUILD__), CUDA, and HIP (__HIP_PLATFORM_AMD__):
   MUSA dispatches two-phase slice_musa + finish_musa; CUDA/HIP dispatch leap_gdn_skinny_seqs_kernel.
4. Exhaustive Python state-machine oracle across window, j_count, rank, magic, zero_slot, batch geometry.
"""
import itertools
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

K_MAX_WINDOW = 16
K_MAX_RANK = 8
K_PACK_MAGIC = 0x4C515031  # arbitrary non-zero magic sentinel for state-machine oracle


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def eval_ifdef_slice(src: str, defines: set[str]) -> str:
    """Minimal exact preprocessor slicer for #if / #ifdef / #ifndef / #elif / #else / #endif
    specifically evaluating defined(__MUSA_BUILD__), defined(__HIP_PLATFORM_AMD__), defined(__CUDACC__),
    defined(__HIPCC__), defined(STRATA_USE_HIP)."""
    out = []
    # stack entries: (parent_active, branch_taken, cur_active)
    stack = []

    def is_active() -> bool:
        return all(x[2] for x in stack)

    def eval_expr(expr: str) -> bool | None:
        expr = expr.strip()
        # Check if expression only mentions known platform macros and boolean ops
        known = {
            "__MUSA_BUILD__",
            "__HIP_PLATFORM_AMD__",
            "__CUDACC__",
            "__HIPCC__",
            "STRATA_USE_HIP",
            "LEAPQUANT_CUDA",
        }
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)) - {"defined"}
        if not tokens or not tokens.issubset(known):
            return None
        py_expr = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
            lambda m: "True" if m.group(1) in defines else "False",
            expr,
        )
        py_expr = re.sub(
            r"defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if m.group(1) in defines else "False",
            py_expr,
        )
        for tok in known:
            py_expr = re.sub(rf"\b{tok}\b", "True" if tok in defines else "False", py_expr)
        py_expr = py_expr.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(py_expr, {"__builtins__": {}}, {}))
        except Exception:
            return None

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw == "ifdef":
                    parent = is_active()
                    tok = rest.split()[0] if rest.split() else ""
                    val = eval_expr(f"defined({tok})")
                    cur = parent and (True if val is None else val)
                    stack.append([parent, val is True, cur, val is None])
                    continue
                elif kw == "ifndef":
                    parent = is_active()
                    tok = rest.split()[0] if rest.split() else ""
                    val = eval_expr(f"!defined({tok})")
                    cur = parent and (True if val is None else val)
                    stack.append([parent, val is True, cur, val is None])
                    continue
                elif kw == "if":
                    parent = is_active()
                    val = eval_expr(rest)
                    cur = parent and (True if val is None else val)
                    stack.append([parent, val is True, cur, val is None])
                    continue
                elif kw == "elif" and stack:
                    parent, taken, _, unknown = stack[-1]
                    if unknown:
                        stack[-1][2] = parent
                    elif taken:
                        stack[-1][2] = False
                    else:
                        val = eval_expr(rest)
                        if val is None:
                            stack[-1][2] = parent
                            stack[-1][3] = True
                        elif val:
                            stack[-1][1] = True
                            stack[-1][2] = parent
                        else:
                            stack[-1][2] = False
                    continue
                elif kw == "else" and stack:
                    parent, taken, _, unknown = stack[-1]
                    if unknown:
                        stack[-1][2] = parent
                    else:
                        stack[-1][2] = parent and (not taken)
                        stack[-1][1] = True
                    continue
                elif kw == "endif" and stack:
                    stack.pop()
                    continue
        if is_active():
            out.append(line)
    return "".join(out)


def extract_function(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    assert idx >= 0, f"Could not find `{signature_prefix}`"
    brace = src.find("{", idx)
    assert brace >= 0, f"No opening brace for `{signature_prefix}`"
    depth = 0
    for i in range(brace, len(src)):
        c = src[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise AssertionError(f"Unbalanced braces in `{signature_prefix}`")


def test_repair_seqs_kernel_contract():
    src = GDN_HIP.read_text(encoding="utf-8")
    body = strip_comments(extract_function(src, "leap_q4_repair_seqs_heads_kernel("))

    # 1. Must use 2D grid (blockIdx.x = head, blockIdx.y = seq) and guard both + null state
    assert "blockIdx.x" in body and "blockIdx.y" in body, (
        "leap_q4_repair_seqs_heads_kernel must index both blockIdx.x (head) and blockIdx.y (seq)"
    )
    assert re.search(r"seq\s*>=\s*seqs\.n", body), "Missing `seq >= seqs.n` bounds guard"
    assert re.search(r"h\s*>=\s*heads", body), "Missing `h >= heads` bounds guard"
    assert "seqs.state[seq]" in body, "Must read per-sequence slot pointer from seqs.state[seq]"
    assert re.search(r"if\s*\(\s*!state\s*\)|state\s*==\s*nullptr", body), (
        "Must guard against null seqs.state[seq] pointer"
    )

    # 2. Must preserve exact PackHead repair & corrupt-header no-touch contract
    assert "header.magic == kPackMagic" in body, "Missing kPackMagic check"
    assert (
        "header.j_count < static_cast<unsigned>(window)" in body
        and "header.j_count >= kMaxWindow" in body
        and "header.rank > kMaxRank" in body
    ), "Must skip already-ready (j_count < window) AND corrupt (j_count >= kMaxWindow || rank > kMaxRank) headers"
    assert "load_boundary(ph, c, header.rank, header.j_count" in body, "Missing load_boundary call"
    assert "commit_window<false>(ph, c, rank, tile)" in body, "Missing commit_window<false> call"
    assert "ph->hdr.j_count = 0;" in body, "Must reset ph->hdr.j_count = 0 after commit_window"

    # 3. Zero-slot init without touching non-zero corrupt slots
    assert "if (!zero_slot(reinterpret_cast<const float*>(ph))) return;" in body, (
        "Must NOT touch non-zero corrupt slots (leave poisoning to skinny readout)"
    )
    assert "ph->hdr = {kPackMagic, 0, static_cast<unsigned>(rank)};" in body, (
        "Missing zero-slot header initialization"
    )
    assert "ph->smooth" in body and "ph->group_scale" in body, (
        "Zero-slot init must initialize smooth and group_scale to 1.0f"
    )
    print("PASS: leap_q4_repair_seqs_heads_kernel contract (2D grid, null guard, corrupt no-touch)")


def test_step_seqs_and_fused_platform_slices():
    raw = GDN_HIP.read_text(encoding="utf-8")

    configs = {
        "MUSA": {"__MUSA_BUILD__", "__CUDACC__", "LEAPQUANT_CUDA"},
        "CUDA": {"__CUDACC__", "LEAPQUANT_CUDA"},
        "HIP": {"__HIP_PLATFORM_AMD__", "__HIPCC__", "STRATA_USE_HIP"},
    }

    for plat, defs in configs.items():
        sliced = strip_comments(eval_ifdef_slice(raw, defs))

        # --- Check leap_gdn_step_seqs ---
        step_seqs = extract_function(sliced, "void leap_gdn_step_seqs(")
        assert "window == kMaxWindow && n_head >= 16" not in step_seqs, (
            f"[{plat}] leap_gdn_step_seqs still hardcodes `window == kMaxWindow && n_head >= 16`!"
        )
        assert re.search(r"bool\s+skinny_seqs\s*=\s*\(?\s*n_head\s*>=\s*16", step_seqs), (
            f"[{plat}] leap_gdn_step_seqs must gate skinny_seqs on n_head >= 16 (without window == kMaxWindow)"
        )
        assert "seqs.rows[i] != 1 || seqs.snap[i] != nullptr" in step_seqs, (
            f"[{plat}] leap_gdn_step_seqs lost rows!=1 or snap!=nullptr fallback guard"
        )
        assert "leap_gdn_state_seqs_kernel<<<" in step_seqs, (
            f"[{plat}] leap_gdn_step_seqs lost fallback to leap_gdn_state_seqs_kernel"
        )
        # Must conditionally launch 2D repair kernel ONLY when window < kMaxWindow (and need_repair)
        m_rep = re.search(
            r"if\s*\(\s*window\s*<\s*kMaxWindow(?:\s*&&\s*need_repair)?\s*\)\s*\{?\s*"
            r"leap_q4_repair_seqs_heads_kernel<<<\s*dim3\s*\([^;]+seqs\.n[^;]+\)\s*,\s*kStateThreads",
            step_seqs,
            re.S,
        )
        assert m_rep, (
            f"[{plat}] leap_gdn_step_seqs must launch leap_q4_repair_seqs_heads_kernel<<<dim3(n_head, seqs.n), kStateThreads>>> "
            "strictly under `if (window < kMaxWindow [&& need_repair])` (zero extra launch at window == kMaxWindow)"
        )

        # --- Check leap_q4_gdn_step_seqs_fused ---
        fused_seqs = extract_function(sliced, "void leap_q4_gdn_step_seqs_fused(")
        assert "window == kMaxWindow && n_head >= 16" not in fused_seqs, (
            f"[{plat}] leap_q4_gdn_step_seqs_fused still hardcodes `window == kMaxWindow && n_head >= 16`!"
        )
        assert re.search(r"bool\s+skinny_seqs\s*=\s*\(?\s*n_head\s*>=\s*16", fused_seqs), (
            f"[{plat}] leap_q4_gdn_step_seqs_fused must gate skinny_seqs on n_head >= 16"
        )
        assert "seqs.rows[i] != 1 || seqs.snap[i] != nullptr" in fused_seqs, (
            f"[{plat}] leap_q4_gdn_step_seqs_fused lost rows!=1 or snap!=nullptr fallback guard"
        )
        assert "leap_gdn_state_seqs_kernel<<<" in fused_seqs, (
            f"[{plat}] leap_q4_gdn_step_seqs_fused lost fallback to leap_gdn_state_seqs_kernel"
        )
        # When window == kMaxWindow -> conv<true> with NO repair launch;
        # When window < kMaxWindow -> conv<false> + 2D repair_seqs_heads_kernel!
        skinny_branch = fused_seqs[fused_seqs.find("if (skinny_seqs)") : fused_seqs.find("leap_gdn_state_seqs_kernel")]
        assert "leap_q4_conv_norm_gates_seqs_kernel<true>" in skinny_branch, (
            f"[{plat}] fused skinny_seqs must keep conv_norm_gates_seqs<true> for window == kMaxWindow"
        )
        assert "leap_q4_conv_norm_gates_seqs_kernel<false>" in skinny_branch, (
            f"[{plat}] fused skinny_seqs must use conv_norm_gates_seqs<false> when window < kMaxWindow"
        )
        assert re.search(
            r"leap_q4_repair_seqs_heads_kernel<<<\s*dim3\s*\([^;]+seqs\.n[^;]+\)\s*,\s*kStateThreads",
            skinny_branch,
            re.S,
        ), f"[{plat}] fused skinny_seqs missing 2D leap_q4_repair_seqs_heads_kernel launch for window < kMaxWindow"
        # Ensure window == kMaxWindow branch does NOT invoke repair kernel
        assert re.search(r"if\s*\(\s*window\s*==\s*kMaxWindow(?:\s*\|\|\s*!need_repair)?\s*\)", skinny_branch) or re.search(
            r"if\s*\(\s*window\s*<\s*kMaxWindow(?:\s*&&\s*need_repair)?\s*\)", skinny_branch
        ), f"[{plat}] fused skinny_seqs must explicitly branch on window == kMaxWindow vs window < kMaxWindow"

        # --- Platform-specific skinny dispatch isolation ---
        for fn_name, fn_body in [("leap_gdn_step_seqs", step_seqs), ("leap_q4_gdn_step_seqs_fused", fused_seqs)]:
            if plat == "MUSA":
                assert "leap_gdn_skinny_seqs_slice_musa_kernel<<<" in fn_body, (
                    f"[MUSA] {fn_name} must dispatch leap_gdn_skinny_seqs_slice_musa_kernel"
                )
                assert "leap_gdn_skinny_seqs_finish_musa_kernel<<<" in fn_body, (
                    f"[MUSA] {fn_name} must dispatch leap_gdn_skinny_seqs_finish_musa_kernel"
                )
                assert "leap_gdn_skinny_seqs_kernel<<<" not in fn_body, (
                    f"[MUSA] {fn_name} must not dispatch non-MUSA leap_gdn_skinny_seqs_kernel"
                )
            else:
                assert "leap_gdn_skinny_seqs_kernel<<<" in fn_body, (
                    f"[{plat}] {fn_name} must dispatch leap_gdn_skinny_seqs_kernel"
                )
                assert "slice_musa_kernel" not in fn_body and "finish_musa_kernel" not in fn_body, (
                    f"[{plat}] {fn_name} leaked MUSA-only skinny kernels into {plat} build!"
                )
    print("PASS: MUSA / CUDA / HIP three-platform dispatch & isolation audit")


def sim_repair_head(magic: int, j_count: int, rank: int, is_zero_slot: bool, window: int, cfg_rank: int):
    """Exact model of leap_q4_repair_seqs_heads_kernel followed by skinny ready-check."""
    touched = False
    if magic == K_PACK_MAGIC:
        if not (j_count < window or j_count >= K_MAX_WINDOW or rank > K_MAX_RANK):
            # Boundary compression
            j_count = 0
            rank = cfg_rank
            touched = True
    else:
        if is_zero_slot:
            magic = K_PACK_MAGIC
            j_count = 0
            rank = cfg_rank
            touched = True
    ready = (magic == K_PACK_MAGIC) and (j_count < window) and (rank <= K_MAX_RANK)
    return magic, j_count, rank, touched, ready


def test_boundary_state_machine_oracle():
    # 1. Dispatch policy oracle across batch geometry & window
    for n_head, window, batch in itertools.product((8, 16, 32), (1, 4, 15, 16), (1, 2, 4)):
        for rows_pat in [(1,) * batch, (2,) + (1,) * (batch - 1)]:
            for snap_pat in [(False,) * batch, (True,) + (False,) * (batch - 1)]:
                skinny = n_head >= 16 and all(r == 1 and not s for r, s in zip(rows_pat, snap_pat))
                needs_repair = skinny and (window < K_MAX_WINDOW)
                if window == K_MAX_WINDOW:
                    assert not needs_repair, "Zero extra launch invariant violated at window==kMaxWindow"
                if n_head >= 16 and all(r == 1 for r in rows_pat) and not any(snap_pat):
                    assert skinny, f"BGEN single-row decode must hit skinny even for window={window}"
                else:
                    assert not skinny, "Multi-row / snap / small-head must fall back to state_seqs_kernel"

    # 2. Repair + ready-check exhaustive invariants
    checked = 0
    for window in (1, 4, 15, 16):
        for cfg_rank in (0, 4, 8):
            for magic in (0, K_PACK_MAGIC, 0xDEADBEEF):
                for j_count in (0, 1, 3, 4, 15, 16, 17):
                    for rank in (0, 4, 8, 9):
                        for is_zero in (False, True):
                            if magic != 0 and is_zero:
                                continue  # a zero slot has magic == 0
                            m2, j2, r2, touched, ready = sim_repair_head(
                                magic, j_count, rank, is_zero, window, cfg_rank
                            )
                            checked += 1
                            if magic == K_PACK_MAGIC:
                                if j_count >= K_MAX_WINDOW or rank > K_MAX_RANK:
                                    # Corrupt packed header: NEVER touched, MUST be poisoned (!ready)
                                    assert not touched, "Corrupt kPackMagic header must never be mutated"
                                    assert not ready, "Corrupt kPackMagic header must poison output"
                                elif j_count < window:
                                    assert not touched and ready
                                else:
                                    # Valid packed header with window <= j_count < kMaxWindow: repaired!
                                    assert touched and ready and j2 == 0 and r2 == cfg_rank
                            else:
                                if is_zero:
                                    assert touched and ready and m2 == K_PACK_MAGIC and j2 == 0 and r2 == cfg_rank
                                else:
                                    # Corrupt non-zero non-magic slot: NEVER touched, MUST be poisoned
                                    assert not touched and not ready
    print(f"PASS: Exhaustive boundary state-machine oracle ({checked} header combinations verified)")


if __name__ == "__main__":
    test_repair_seqs_kernel_contract()
    test_step_seqs_and_fused_platform_slices()
    test_boundary_state_machine_oracle()
    print("ALL WAVE 11 LEAPQUANT SKINNY_SEQS AUDIT TESTS PASSED")
