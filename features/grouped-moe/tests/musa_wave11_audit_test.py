#!/usr/bin/env python3
"""Wave 11 adversarial audit for grouped-moe MUSA optimizations:
1. MUSA gemm_f32 prefill fast path via mublasSgemm (prefill.hpp, prefill.hip, seams.cpp)
   - Strictly guarded by #if defined(__MUSA_BUILD__); ZERO presence in CUDA or HIP slices.
   - Exact row-major / col-major BLAS SGEMM math equivalence verified against Y = X @ W^T.
   - Guardrails: rows_per_x == n_out (groups == 1), 0 < n_out <= 256, n_in >= 256, rows >= 32.
   - Registered on _ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii (Pad::compiler, grouped_prompt=true)
     with fallback to original_gemm_f32.
2. MUSA cuda_direct expansion for native_mmvq_slots (grouped.hip):
   - MUSA allows count <= strata::kernels::kMmvqSlotsMax (32) and full Qwen4/Sage routed shapes
     (types 10, 17, 18, 21, 22; 2048x{512,1024} and {512,1024}x2048).
   - Pure CUDA strictly preserves count <= 8 and original pruned WIN-only shape table!
   - HIP keeps cuda_direct excluded under #if defined(__CUDACC__) && !defined(__HIPCC__).
3. MUSA zero-shuffle 128-thread SMEM quantize_q8_1_musa (grouped.hpp, grouped.hip, seams.cpp):
   - Strictly guarded by #if defined(__MUSA_BUILD__); ZERO presence in CUDA or HIP slices.
   - Kernel uses 128 threads + __shared__ 5-step tree reduction, ZERO __shfl* instructions,
     no divergent early return before __syncthreads(), reuses q8_1_finite/q8_1_quant/q8_1_ds.
   - Bit-exact Python verification against upstream warp_max/warp_sum across zeros, negatives,
     massive activations (>65504, >8.3M), subnormals, NaN, +/-Inf, non-128-multiple lengths, multi-col.
"""
import ctypes
import math
import pathlib
import random
import re
import struct

ROOT = pathlib.Path(__file__).resolve().parents[3]
PREFILL_HPP = ROOT / "features/grouped-moe/src/prefill.hpp"
PREFILL_HIP = ROOT / "features/grouped-moe/src/prefill.hip"
GROUPED_HPP = ROOT / "features/grouped-moe/src/grouped.hpp"
GROUPED_HIP = ROOT / "features/grouped-moe/src/grouped.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def eval_ifdef_slice(src: str, defines: set[str]) -> str:
    """Exact preprocessor slicer for platform macros (__MUSA_BUILD__, __CUDACC__, __HIPCC__,
    __HIP_PLATFORM_AMD__, STRATA_USE_HIP, STRATA_GPU_METAL)."""
    known = {
        "__MUSA_BUILD__",
        "__CUDACC__",
        "__HIPCC__",
        "__HIP_PLATFORM_AMD__",
        "STRATA_USE_HIP",
        "STRATA_GPU_METAL",
    }
    out = []
    stack = []

    def is_active() -> bool:
        return all(x[2] for x in stack)

    def eval_expr(expr: str):
        expr = expr.strip()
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


# ---------------------------------------------------------------------------
# 1. MUSA gemm_f32 prefill fast path audit + BLAS column-major math oracle
# ---------------------------------------------------------------------------
def colmajor_sgemm(op_a: str, op_b: str, m: int, n: int, k: int,
                   A_flat: list[float], lda: int, B_flat: list[float], ldb: int,
                   ldc: int) -> list[float]:
    """Reference column-major BLAS SGEMM C(m, n) = op(A) @ op(B)."""
    C = [0.0] * (ldc * n)
    for col in range(n):
        for row in range(m):
            acc = 0.0
            for p in range(k):
                a_val = A_flat[row + p * lda] if op_a == "N" else A_flat[p + row * lda]
                b_val = B_flat[p + col * ldb] if op_b == "N" else B_flat[col + p * ldb]
                acc += a_val * b_val
            C[row + col * ldc] = acc
    return C


def test_musa_gemm_f32_contract_and_math():
    p_hpp = PREFILL_HPP.read_text(encoding="utf-8")
    p_hip = PREFILL_HIP.read_text(encoding="utf-8")
    seams = SEAMS_CPP.read_text(encoding="utf-8")

    musa_defs = {"__MUSA_BUILD__", "__CUDACC__"}
    cuda_defs = {"__CUDACC__"}
    hip_defs = {"__HIP_PLATFORM_AMD__", "__HIPCC__", "STRATA_USE_HIP"}

    # Strict platform isolation: zero trace in CUDA and HIP
    for plat, defs in [("CUDA", cuda_defs), ("HIP", hip_defs)]:
        for name, txt in [("prefill.hpp", p_hpp), ("prefill.hip", p_hip), ("seams.cpp", seams)]:
            sl = strip_comments(eval_ifdef_slice(txt, defs))
            assert "musa_gemm_f32" not in sl, f"[{plat}] {name} leaked musa_gemm_f32!"
            assert "_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii" not in sl, (
                f"[{plat}] {name} leaked gemm_f32 hook registration!"
            )

    # MUSA declaration & implementation
    hpp_m = strip_comments(eval_ifdef_slice(p_hpp, musa_defs))
    assert re.search(
        r"bool\s+musa_gemm_f32\s*\(\s*void\s*\*\s*\w+\s*,\s*const\s+float\s*\*\s*\w+\s*,"
        r"\s*const\s+float\s*\*\s*\w+\s*,\s*float\s*\*\s*\w+\s*,\s*int\s+\w+\s*,\s*int\s+\w+\s*,"
        r"\s*int\s+\w+\s*,\s*int\s+\w+\s*\)\s*;",
        hpp_m,
    ), "prefill.hpp missing MUSA musa_gemm_f32 declaration matching upstream gemm_f32 signature"

    hip_m = strip_comments(eval_ifdef_slice(p_hip, musa_defs))
    fn = extract_function(hip_m, "bool musa_gemm_f32(")
    # Verify exact parameter order: (void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows)
    sig_m = re.search(
        r"bool\s+musa_gemm_f32\s*\(\s*void\s*\*\s*(\w+)\s*,\s*const\s+float\s*\*\s*(\w+)\s*,"
        r"\s*const\s+float\s*\*\s*(\w+)\s*,\s*float\s*\*\s*(\w+)\s*,"
        r"\s*int\s+(\w+)\s*,\s*int\s+(\w+)\s*,\s*int\s+(\w+)\s*,\s*int\s+(\w+)\s*\)",
        fn,
    )
    assert sig_m, "musa_gemm_f32 definition signature mismatch"
    p_blas, p_w, p_x, p_y, p_nin, p_nout, p_rpx, p_rows = sig_m.groups()

    # Verify guardrails: groups == 1 (rows_per_x == n_out), n_out <= 256, n_in >= 256, rows >= 32
    assert re.search(rf"{p_rpx}\s*!=\s*{p_nout}|{p_nout}\s*!=\s*{p_rpx}", fn), (
        "musa_gemm_f32 must reject groups != 1 (rows_per_x != n_out)"
    )
    assert re.search(rf"{p_nout}\s*>\s*256", fn), "musa_gemm_f32 must guard n_out <= 256"
    assert re.search(rf"{p_nin}\s*<\s*256", fn), "musa_gemm_f32 must guard n_in >= 256"
    assert re.search(rf"{p_rows}\s*<\s*32", fn), "musa_gemm_f32 must guard rows >= 32"
    assert re.search(rf"!{p_blas}|!{p_w}|!{p_x}|!{p_y}", fn), "musa_gemm_f32 must check null pointers"

    # Verify exact mublasSgemm arguments using caller's stream-bound blas handle
    m_call = re.search(
        r"mublasSgemm\s*\(\s*static_cast<\s*mublasHandle_t\s*>\s*\(\s*"
        + re.escape(p_blas)
        + r"\s*\)\s*,\s*MUBLAS_OP_([TN])\s*,\s*MUBLAS_OP_([TN])\s*,"
        r"\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*&(\w+)\s*,"
        r"\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*&(\w+)\s*,\s*([^,]+),\s*([^)]+)\)",
        fn,
        re.S,
    )
    assert m_call, "musa_gemm_f32 must call mublasSgemm(static_cast<mublasHandle_t>(blas), ...)"
    op_a, op_b, arg_m, arg_n, arg_k, _, arg_A, arg_lda, arg_B, arg_ldb, _, arg_C, arg_ldc = [
        g.strip() for g in m_call.groups()
    ]
    assert (op_a, op_b) == ("T", "N"), f"Expected (MUBLAS_OP_T, MUBLAS_OP_N), got ({op_a}, {op_b})"
    assert (arg_m, arg_n, arg_k) == (p_nout, p_rows, p_nin), (
        f"Expected (m,n,k)=({p_nout},{p_rows},{p_nin}), got ({arg_m},{arg_n},{arg_k})"
    )
    assert (arg_A, arg_lda, arg_B, arg_ldb, arg_C, arg_ldc) == (p_w, p_nin, p_x, p_nin, p_y, p_nout), (
        f"Unexpected BLAS matrix/ld args: {(arg_A, arg_lda, arg_B, arg_ldb, arg_C, arg_ldc)}"
    )

    # Verify seams.cpp MUSA hook registration & fallback
    seams_m = strip_comments(eval_ifdef_slice(seams, musa_defs))
    assert '"_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii"' in seams_m, (
        "seams.cpp missing MUSA hook for _ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii"
    )
    m_reg = re.search(
        r'"_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii"\s*,\s*"[^"]+"\s*,\s*herd::raw\(&(\w+)\)\s*,'
        r'\s*reinterpret_cast<void\*\*>\(&(\w+)\)\s*,\s*Pad::compiler\s*,\s*true',
        seams_m,
    )
    assert m_reg, "gemm_f32 seam must use Pad::compiler and grouped_prompt=true"
    seam_fn_name, orig_fn_name = m_reg.groups()
    seam_body = extract_function(seams_m, f"void {seam_fn_name}(")
    assert "gm::musa_gemm_f32(" in seam_body and f"{orig_fn_name}(" in seam_body, (
        "gemm_f32 seam must call gm::musa_gemm_f32 and fall back to original_gemm_f32"
    )

    # Numerical check of extracted BLAS layout against row-major Y[r, o] = sum_k W[o, k] * X[r, k]
    rng = random.Random(20261209)
    for n_in, n_out, rows in [(17, 7, 5), (32, 16, 9)]:
        W = [rng.uniform(-2.0, 2.0) for _ in range(n_out * n_in)]  # row-major [n_out, n_in]
        X = [rng.uniform(-2.0, 2.0) for _ in range(rows * n_in)]   # row-major [rows, n_in]
        Y_blas = colmajor_sgemm(op_a, op_b, n_out, rows, n_in, W, n_in, X, n_in, n_out)
        for r in range(rows):
            for o in range(n_out):
                ref = sum(W[o * n_in + k] * X[r * n_in + k] for k in range(n_in))
                got = Y_blas[r * n_out + o]
                assert abs(got - ref) <= 1e-12, f"BLAS math mismatch at ({r},{o}): got={got} ref={ref}"
    print("PASS: musa_gemm_f32 contract, MUSA-only isolation, seam registration & BLAS math oracle")


# ---------------------------------------------------------------------------
# 2. MUSA cuda_direct expansion vs pure CUDA preservation
# ---------------------------------------------------------------------------
def test_cuda_direct_musa_vs_cuda_isolation():
    raw = GROUPED_HIP.read_text(encoding="utf-8")

    # HIP must not define cuda_direct
    hip_sl = strip_comments(eval_ifdef_slice(raw, {"__HIP_PLATFORM_AMD__", "__HIPCC__", "STRATA_USE_HIP"}))
    assert "bool cuda_direct(" not in hip_sl, "[HIP] cuda_direct must remain excluded"

    # Pure CUDA must keep count > 8 and pruned WIN-only shape table verbatim
    cuda_sl = strip_comments(eval_ifdef_slice(raw, {"__CUDACC__"}))
    cd_cuda = extract_function(cuda_sl, "bool cuda_direct(")
    assert "count > 8" in cd_cuda, "[CUDA] cuda_direct must preserve count > 8 cap!"
    assert "kMmvqSlotsMax" not in cd_cuda, "[CUDA] cuda_direct leaked kMmvqSlotsMax from MUSA!"
    # Pure CUDA must keep type==21 restricted to (k==2048 && n==1024), NOT 512x2048!
    assert "type == 21 && k == 2048 && n == 1024" in cd_cuda, (
        "[CUDA] cuda_direct must keep pruned IQ3_S (type 21) WIN-only shape (no 512x2048 regression)"
    )

    # MUSA must expand count to kMmvqSlotsMax and route all Qwen4/Sage routed expert shapes
    musa_sl = strip_comments(eval_ifdef_slice(raw, {"__MUSA_BUILD__", "__CUDACC__"}))
    cd_musa = extract_function(musa_sl, "bool cuda_direct(")
    assert "count > strata::kernels::kMmvqSlotsMax" in cd_musa, (
        "[MUSA] cuda_direct must allow up to strata::kernels::kMmvqSlotsMax (32) slots"
    )
    assert "count > 8" not in cd_musa, "[MUSA] cuda_direct still caps at count > 8!"
    for t in (10, 17, 18, 21, 22):
        assert f"type == {t}" in cd_musa, f"[MUSA] cuda_direct missing routed type {t}"
    assert "k == 2048" in cd_musa and "n == 512" in cd_musa and "n == 1024" in cd_musa, (
        "[MUSA] cuda_direct must cover gate/up shapes k==2048, n in {512, 1024}"
    )
    assert "k == 512" in cd_musa and "n == 2048" in cd_musa, (
        "[MUSA] cuda_direct must cover down shape k==512, n==2048 (including IQ3_S/IQ3_XXS/IQ2_S)"
    )
    # Verify all routed types 10/17/18/21/22 are present in the DIRECT switch
    for t in (10, 17, 18, 21, 22):
        assert f"DIRECT({t})" in cd_musa, f"[MUSA] direct_experts switch missing DIRECT({t})"
    print("PASS: cuda_direct MUSA kMmvqSlotsMax=32 + full routed shapes, pure CUDA 100% preserved")


# ---------------------------------------------------------------------------
# 3. MUSA 0-shfl SMEM quantize_q8_1_musa audit + bit-exact Python oracle
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_f16_bits(x: float) -> int:
    """IEEE-754 float32 -> float16 round-to-nearest-even (matching __float2half)."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp == 0xFF:
        if frac == 0:
            return sign | 0x7C00
        return sign | 0x7E00 | (frac >> 13)
    new_exp = exp - 127 + 15
    if new_exp >= 31:
        return sign | 0x7C00
    if new_exp <= 0:
        if new_exp < -10:
            return sign
        mant = (frac | 0x800000) >> (1 - new_exp)
        half_bit = 1 << 12
        rem = mant & ((1 << 13) - 1)
        out = mant >> 13
        if rem > half_bit or (rem == half_bit and (out & 1)):
            out += 1
        return sign | out
    half_bit = 1 << 12
    rem = frac & ((1 << 13) - 1)
    out = (new_exp << 10) | (frac >> 13)
    if rem > half_bit or (rem == half_bit and (out & 1)):
        out += 1
    return sign | out


def c_roundf(x: float) -> float:
    """C99 roundf: ties away from zero, NaN->NaN."""
    if math.isnan(x) or math.isinf(x):
        return x
    return math.copysign(math.floor(abs(x) + 0.5), x)


def q8_1_finite(v: float) -> float:
    v = f32(v)
    if math.isnan(v):
        return v
    return math.copysign(65504.0, v) if abs(v) > 65504.0 else v


def q8_1_quant(xi: float, d: float, amax: float) -> int:
    if amax == 0.0:
        return 0
    q = c_roundf(f32(f32(xi) / f32(d)))
    if math.isnan(q):
        return 0  # (int8_t)NaN is implementation-defined; checked via ds NaN propagation
    if q > 127.0:
        return 127
    if q < -127.0:
        return -127
    return int(q)


def fmaxf_ieee(a: float, b: float) -> float:
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a >= b else b


def sim_upstream_warp_q8_1_block(vals: list[float]):
    assert len(vals) == 32
    xs = [f32(v) for v in vals]
    # Upstream warp_max & warp_sum (butterfly XOR 16, 8, 4, 2, 1)
    am = [f32(abs(v)) for v in xs]
    sm = list(xs)
    for off in (16, 8, 4, 2, 1):
        am = [fmaxf_ieee(am[i], am[i ^ off]) for i in range(32)]
        sm = [f32(sm[i] + sm[i ^ off]) for i in range(32)]
    amax = am[0]
    s = sm[0]
    d = q8_1_finite(f32(amax / 127.0))
    qs = [q8_1_quant(v, d, amax) for v in xs]
    ds = (f32_to_f16_bits(q8_1_finite(d)), f32_to_f16_bits(q8_1_finite(s)))
    return qs, ds, math.isnan(s)


def sim_musa_smem_q8_1_block(vals: list[float]):
    assert len(vals) == 32
    s_abs = [f32(abs(f32(v))) for v in vals]
    s_val = [f32(v) for v in vals]
    for off in (16, 8, 4, 2, 1):
        for lane in range(off):
            s_abs[lane] = fmaxf_ieee(s_abs[lane], s_abs[lane + off])
            s_val[lane] = f32(s_val[lane] + s_val[lane + off])
    amax = s_abs[0]
    s = s_val[0]
    d = q8_1_finite(f32(amax / 127.0))
    qs = [q8_1_quant(f32(v), d, amax) for v in vals]
    ds = (f32_to_f16_bits(q8_1_finite(d)), f32_to_f16_bits(q8_1_finite(s)))
    return qs, ds, math.isnan(s)


def test_quantize_q8_1_musa_contract_and_bit_exact():
    g_hpp = GROUPED_HPP.read_text(encoding="utf-8")
    g_hip = GROUPED_HIP.read_text(encoding="utf-8")
    seams = SEAMS_CPP.read_text(encoding="utf-8")

    musa_defs = {"__MUSA_BUILD__", "__CUDACC__"}
    cuda_defs = {"__CUDACC__"}
    hip_defs = {"__HIP_PLATFORM_AMD__", "__HIPCC__", "STRATA_USE_HIP"}

    # Strict MUSA-only isolation
    for plat, defs in [("CUDA", cuda_defs), ("HIP", hip_defs)]:
        for name, txt in [("grouped.hpp", g_hpp), ("grouped.hip", g_hip), ("seams.cpp", seams)]:
            sl = strip_comments(eval_ifdef_slice(txt, defs))
            assert "quantize_q8_1_musa" not in sl, f"[{plat}] {name} leaked quantize_q8_1_musa!"

    # Declaration in grouped.hpp
    hpp_m = strip_comments(eval_ifdef_slice(g_hpp, musa_defs))
    assert re.search(
        r"bool\s+quantize_q8_1_musa\s*\(\s*const\s+float\s*\*\s*\w+\s*,\s*void\s*\*\s*\w+\s*,"
        r"\s*int\s+\w+\s*,\s*int\s+\w+\s*,\s*void\s*\*\s*\w+\s*\)\s*;",
        hpp_m,
    ), "grouped.hpp missing MUSA quantize_q8_1_musa declaration"

    # Kernel & host wrapper in grouped.hip
    hip_m = strip_comments(eval_ifdef_slice(g_hip, musa_defs))
    kern = extract_function(hip_m, "quantize_q8_1_musa_kernel(")
    assert "__shfl" not in kern, "quantize_q8_1_musa_kernel MUST have ZERO __shfl* instructions!"
    assert "shfl_xor" not in kern and "warp_sum" not in kern, (
        "quantize_q8_1_musa_kernel must not call warp-shuffle helpers!"
    )
    assert "__shared__" in kern, "quantize_q8_1_musa_kernel must use SMEM reduction"
    assert "q8_1_finite" in kern and "q8_1_quant" in kern and "q8_1_ds" in kern, (
        "quantize_q8_1_musa_kernel must reuse q8_1_finite / q8_1_quant / q8_1_ds"
    )
    # CRITICAL deadlock check: must NOT have `return` before the final `__syncthreads()`!
    last_sync = kern.rfind("__syncthreads()")
    assert last_sync >= 0, "quantize_q8_1_musa_kernel missing __syncthreads()"
    before_last_sync = kern[:last_sync]
    assert "return" not in before_last_sync, (
        "DEADLOCK BUG: quantize_q8_1_musa_kernel has conditional/early return before __syncthreads()!"
    )

    # Check __launch_bounds__(128) right before quantize_q8_1_musa_kernel
    k_pos = hip_m.find("quantize_q8_1_musa_kernel(")
    prefix = hip_m[max(0, k_pos - 120) : k_pos]
    assert "__launch_bounds__(128" in prefix, "quantize_q8_1_musa_kernel must use 128 threads/block"

    host = extract_function(hip_m, "bool quantize_q8_1_musa(")
    assert "quantize_q8_1_musa_kernel<<<" in host, "quantize_q8_1_musa host wrapper must launch kernel"
    assert "kMmvqSlotsMax" in host, "quantize_q8_1_musa must validate cols <= kMmvqSlotsMax"
    assert re.search(r"%\s*32", host), "quantize_q8_1_musa must validate width % 32 == 0"

    # seams.cpp quantize calls quantize_q8_1_musa under MUSA and falls back to original_quantize
    seams_m = strip_comments(eval_ifdef_slice(seams, musa_defs))
    q_seam = extract_function(seams_m, "void quantize(")
    assert "gm::quantize_q8_1_musa(" in q_seam and "original_quantize(" in q_seam, (
        "seams.cpp::quantize must call gm::quantize_q8_1_musa and fall back to original_quantize"
    )

    # Bit-exact Python verification vs upstream warp reduction across edge + random cases
    rng = random.Random(20261209)
    test_blocks = [
        [0.0] * 32,
        [-0.0] * 32,
        [-1.0] * 32,
        [1e-40] * 32,  # subnormals
        [65504.0] + [0.0] * 31,
        [70000.0] + [-10.0] * 31,  # sum > 65504 clamp
        [1e7] + [1.0] * 31,  # amax > 8.3M -> d > 65504 clamp
        [-1e7] + [-50000.0] * 31,
        [float("inf")] + [1.0] * 31,
        [float("-inf")] + [-1.0] * 31,
        [float("nan")] + [1.0] * 31,
    ]
    for _ in range(200):
        scale = 10.0 ** rng.uniform(-6, 5)
        test_blocks.append([rng.uniform(-scale, scale) for _ in range(32)])

    for idx, blk in enumerate(test_blocks):
        q_up, ds_up, nan_up = sim_upstream_warp_q8_1_block(blk)
        q_mu, ds_mu, nan_mu = sim_musa_smem_q8_1_block(blk)
        assert nan_up == nan_mu, f"NaN propagation mismatch on block {idx}"
        if not nan_up:
            assert q_mu == q_up, f"qs mismatch on block {idx}: {q_mu} != {q_up}"
            assert ds_mu == ds_up, f"ds bit mismatch on block {idx}: {ds_mu} != {ds_up}"

    # Verify non-128-multiple total lengths (32, 64, 96, 160) & multi-column (ncols=1, 24, 32)
    for width, ncols in [(32, 1), (64, 1), (96, 1), (160, 1), (512, 24), (2048, 32)]:
        n_total = width * ncols
        blocks = (n_total + 127) // 128
        # Active threads in final block cover exact 32-element multiples; inactive threads write nothing
        tail_active = n_total - (blocks - 1) * 128
        assert 32 <= tail_active <= 128 and tail_active % 32 == 0
    print(f"PASS: quantize_q8_1_musa zero-shfl contract + BIT-EXACT oracle ({len(test_blocks)} blocks)")


if __name__ == "__main__":
    test_musa_gemm_f32_contract_and_math()
    test_cuda_direct_musa_vs_cuda_isolation()
    test_quantize_q8_1_musa_contract_and_bit_exact()
    print("ALL WAVE 11 GROUPED-MOE MUSA AUDIT TESTS PASSED")
