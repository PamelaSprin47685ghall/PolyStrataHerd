#!/usr/bin/env python3
"""Adversarial seam-isolation & zero-duplicate-weight audit for Wave B (Engine::upload_as IMMA repack)."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
UPLOAD_AS_SYM = (
    '"_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE"'
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def preprocess_conditional(text: str, defines: set[str]) -> str:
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


def check_seams_imma_contracts(raw: str) -> None:
    # 1. MUSA build contracts
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    musa_code = re.sub(r"//.*", "", musa)

    require(UPLOAD_AS_SYM in musa_code, "MUSA seams.cpp must register Engine::upload_as Dobby seam")
    require("Pad::compiler" in musa_code[musa_code.find(UPLOAD_AS_SYM) : musa_code.find(UPLOAD_AS_SYM) + 360],
            "MUSA Engine::upload_as seam must use Pad::compiler")

    # Zero-duplicate-weight iron law inside upload_as seam
    upload_body = re.sub(r"//.*", "", extract_function_body(musa, "Dev musa_upload_as("))
    require("dense_at_" in upload_body and "imma_u8_bytes(" in upload_body,
            "musa_upload_as must size Pass 0 via e->dense_at_ += pad(imma_u8_bytes(...))")
    require("imma_register_u8(" in upload_body,
            "musa_upload_as must register repacked weight pointer in Pass 1")
    require("cudaMalloc(" not in upload_body and "musaMalloc(" not in upload_body and "dmalloc(" not in upload_body,
            "ZERO-DUPLICATE-WEIGHT VIOLATION: musa_upload_as must write in-place to e->dense_, NEVER allocate a second copy!")

    # Runtime dispatch: lin_raw / lin_pair / q4_lin_mixed / q4_shared / q4_gr_finish must check imma_lookup_u8
    lin_raw = re.sub(r"//.*", "", extract_function_body(musa, "void lin_raw("))
    require("imma_lookup_u8(" in lin_raw, "MUSA lin_raw must dispatch repacked weights via imma_lookup_u8")
    require("rows <= 8" not in lin_raw, "Wave7 audit regression: MUSA lin_raw must not contain rows <= 8")

    lin_pair = re.sub(r"//.*", "", extract_function_body(musa, "void lin_pair("))
    require("imma_lookup_u8(" in lin_pair, "MUSA lin_pair must guard/dispatch repacked IMMA weights")
    require("rows > 8" not in lin_pair, "Wave7 audit regression: MUSA lin_pair must not contain rows > 8")

    q4_mixed = re.sub(r"//.*", "", extract_function_body(musa, "bool q4_lin_mixed("))
    require("imma_lookup_u8(" in q4_mixed,
            "MUSA q4_lin_mixed must guard against feeding IMMA-repacked weights to raw K-quant/Q8_0 kernels")

    shared_fn = re.sub(r"//.*", "", extract_function_body(musa, "void shared_impl("))
    require("imma_lookup_u8(" in shared_fn,
            "MUSA shared_impl must guard against feeding IMMA-repacked weights to raw Q5_K/Q8_0 shared kernels")

    gr_finish = re.sub(r"//.*", "", extract_function_body(musa, "void q4_gr_finish("))
    require("imma_lookup_u8(" in gr_finish,
            "MUSA q4_gr_finish must handle IMMA-repacked GR weights cleanly without feeding them to Q6_K/Q8_0 kernels")
    require("gm::q4_gr_down_nofence(" in gr_finish and "gm::q4_gr_up_nofence(" in gr_finish,
            "Wave7/i8 audit regression: MUSA q4_gr_finish must retain nofence kernels for non-repacked weights")
    require("gr_q8_cnt_" not in gr_finish, "MUSA q4_gr_finish must NEVER touch gr_q8_cnt_")

    # 2. Pure CUDA and HIP strict isolation
    for label, defs in (("CUDA", {"__CUDACC__"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP", "__HIP_PLATFORM_AMD__"})):
        other = preprocess_conditional(raw, defs)
        other_code = re.sub(r"//.*", "", other)
        require(UPLOAD_AS_SYM not in other_code, f"{label} build must NOT register Engine::upload_as seam")
        require("imma_register_u8" not in other_code,
                f"{label} build leaked MUSA IMMA weight table registration!")
        if label == "CUDA":
            require("imma_lookup_u8" not in other_code,
                    f"{label} build leaked MUSA IMMA weight table calls!")


def test_self_adversarial_negatives() -> None:
    bad_dup = f"""
#if defined(__MUSA_BUILD__)
Dev musa_upload_as(Engine* e) {{
    void* p = nullptr;
    cudaMalloc(&p, imma_u8_bytes(2048, 2048));
    e->dense_at_ += 16;
    imma_register_u8(p);
    return {{}};
}}
void lin_raw() {{ imma_lookup_u8(w.p); }}
void lin_pair() {{ imma_lookup_u8(a.p); }}
bool q4_lin_mixed() {{ imma_lookup_u8(w->p); }}
void shared_impl() {{ imma_lookup_u8(down.p); }}
void q4_gr_finish() {{ imma_lookup_u8(w.up.p); gm::q4_gr_down_nofence(); gm::q4_gr_up_nofence(); }}
const char* s = {UPLOAD_AS_SYM}; // Pad::compiler
#endif
"""
    caught = False
    try:
        check_seams_imma_contracts(bad_dup)
    except AssertionError:
        caught = True
    require(caught, "Self-test failed: duplicate cudaMalloc inside musa_upload_as was NOT caught!")
    print("PASS: self-test adversarial negative checks")


def test_grouped_moe_seams_wave_b() -> None:
    from seams_loader import load_grouped_moe_seams_sources
    raw = load_grouped_moe_seams_sources(ROOT / "features/grouped-moe/src/seams.cpp")
    check_seams_imma_contracts(raw)
    print("PASS: grouped-moe seams.cpp Wave B upload_as zero-duplicate IMMA audit + CUDA/HIP isolation")


if __name__ == "__main__":
    test_self_adversarial_negatives()
    test_grouped_moe_seams_wave_b()
    print("ALL WAVE B SEAM ISOLATION & ZERO-DUPLICATE AUDITS PASSED")
