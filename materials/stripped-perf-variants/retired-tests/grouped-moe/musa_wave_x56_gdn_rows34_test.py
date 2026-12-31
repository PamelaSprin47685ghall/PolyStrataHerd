#!/usr/bin/env python3
"""Wave X56 Independent Adversarial QA Suite (RED Contract):
Main-model GDN FP16 FIXED_ROWS in {0, 2, 3, 4} for rows=3/4 paths.
"""

from __future__ import annotations

import os
import re
import unittest
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
GDN_HIP_PATH = os.path.join(REPO_ROOT, "features", "leapquant-v3", "src", "gdn_leap.hip")

K_SPLITV = "leap_q4_gdn_fp16_splitv_scaled_musa_kernel"
K_SEQS4 = "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel"
K_DPARITY = "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel"

FN_SPLITV = "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN"
FN_SEQS4 = "leap_q4_gdn_raw_fp16_state_only_seqs4"
FN_DPARITY = "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity"

ALLOWED_FIXED_ROWS: Set[int] = {0, 2, 3, 4}
PROBE_FIXED_ROWS: List[int] = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 8]


def strip_comments_layout(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    quote: Optional[str] = None
    while i < n:
        ch = src[i]
        if quote:
            out.append(ch)
            if ch == chr(92) and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in (chr(34), chr(39)):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == '/' and i + 1 < n and src[i + 1] == '/':
            while i < n and src[i] != chr(10):
                out.append(' ')
                i += 1
            continue
        if ch == '/' and i + 1 < n and src[i + 1] == '*':
            out.append('  ')
            i += 2
            while i < n and not (src[i] == '*' and i + 1 < n and src[i + 1] == '/'):
                out.append(chr(10) if src[i] == chr(10) else ' ')
                i += 1
            if i < n:
                out.append('  ')
                i += 2
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_pos, len(s)
    quote: Optional[str] = None
    while i < n:
        ch = s[i]
        if quote:
            if ch == chr(92):
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in (chr(34), chr(39)):
            quote = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f'Unmatched {open_ch} at offset {open_pos}')


def extract_function_body(src_clean: str, fn_name: str) -> str:
    pattern = re.compile(r'\b' + re.escape(fn_name) + r'\s*\(')
    for m in pattern.finditer(src_clean):
        paren_open = m.end() - 1
        paren_close = find_matching(src_clean, paren_open, '(', ')')
        brace_open = src_clean.find('{', paren_close)
        semi = src_clean.find(';', paren_close)
        if brace_open == -1 or (semi != -1 and semi < brace_open):
            continue
        brace_close = find_matching(src_clean, brace_open, '{', '}')
        return src_clean[brace_open : brace_close + 1]
    raise AssertionError(f'Function/kernel definition not found: {fn_name}')


def extract_fixed_rows_assert_expr(body: str, kernel_name: str) -> str:
    for m in re.finditer(r'\bstatic_assert\s*\(', body):
        open_p = m.end() - 1
        close_p = find_matching(body, open_p, '(', ')')
        inner = body[open_p + 1 : close_p]
        if 'FIXED_ROWS' not in inner:
            continue
        depth = 0
        split_idx = -1
        for i, ch in enumerate(inner):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif ch == ',' and depth == 0:
                split_idx = i
                break
        expr = inner[:split_idx] if split_idx != -1 else inner
        return ' '.join(expr.split())
    raise AssertionError(f'FIXED_ROWS static_assert not found in {kernel_name}')


def eval_fixed_rows_set(cpp_expr: str) -> Set[int]:
    py_expr = cpp_expr.replace('&&', ' and ').replace('||', ' or ')
    if re.search(r'[^\w\s()=!<>&|+-]', py_expr):
        raise AssertionError(f'Unsupported token in FIXED_ROWS static_assert: {cpp_expr!r}')
    allowed: Set[int] = set()
    for val in PROBE_FIXED_ROWS:
        if bool(eval(py_expr, {'__builtins__': {}}, {'FIXED_ROWS': val})):
            allowed.add(val)
    return allowed


def check_r1_static_asserts(src_clean: str) -> List[str]:
    errors: List[str] = []
    for kname in (K_SPLITV, K_SEQS4, K_DPARITY):
        try:
            body = extract_function_body(src_clean, kname)
            expr = extract_fixed_rows_assert_expr(body, kname)
            accepted = eval_fixed_rows_set(expr)
        except AssertionError as exc:
            errors.append(str(exc))
            continue
        if accepted != ALLOWED_FIXED_ROWS:
            errors.append(f'{kname}: FIXED_ROWS static_assert `{expr}` accepts {sorted(accepted)}, expected {sorted(ALLOWED_FIXED_ROWS)}')
    return errors


def check_r2_splitv_dispatch(src_clean: str) -> List[str]:
    errors: List[str] = []
    try:
        body = extract_function_body(src_clean, FN_SPLITV)
    except AssertionError as exc:
        return [str(exc)]
    combos = [(4, 256, 'true'), (4, 256, 'false'), (2, 512, 'true'), (2, 512, 'false')]
    for v_splits, block_t, apply_gate in combos:
        for fr in (0, 2, 3, 4):
            pat = re.compile(re.escape(K_SPLITV) + rf'\s*<\s*{v_splits}\s*,\s*{block_t}\s*,\s*{apply_gate}\s*,\s*{fr}\s*>\s*<<<')
            if not pat.search(body):
                errors.append(f'{FN_SPLITV}: missing instantiation <{v_splits}, {block_t}, {apply_gate}, {fr}>')
    branch_pat = re.compile(r'\bif\s*\(\s*rows\s*==\s*([234])\s*\)\s*\{([^}]*)\}')
    seen_routed: Dict[int, List[int]] = {2: [], 3: [], 4: []}
    for m in branch_pat.finditer(body):
        cond_r = int(m.group(1))
        block = m.group(2)
        launches = re.findall(re.escape(K_SPLITV) + r'\s*<\s*[24]\s*,\s*(?:256|512)\s*,\s*(?:true|false)\s*,\s*(\d+)\s*>\s*<<<', block)
        for l_fr in launches:
            l_fr_i = int(l_fr)
            seen_routed[cond_r].append(l_fr_i)
            if l_fr_i != cond_r:
                errors.append(f'{FN_SPLITV}: `if (rows == {cond_r})` misroutes to FIXED_ROWS={l_fr_i}')
    for cond_r in (2, 3, 4):
        if len(seen_routed[cond_r]) < 4:
            errors.append(f'{FN_SPLITV}: expected >= 4 `if (rows == {cond_r})` branches, found {len(seen_routed[cond_r])}')
    return errors


def _check_seqs4_family_dispatch(src_clean: str, fn_name: str, kernel_name: str) -> List[str]:
    errors: List[str] = []
    try:
        body = extract_function_body(src_clean, fn_name)
    except AssertionError as exc:
        return [str(exc)]
    modes = [('write_ph128', 'false', 'true', 'true'), ('write_q8', 'true', 'true', 'false'), ('plain_out', 'false', 'true', 'false')]
    for mode_label, w_q8, inl_l2, w_ph in modes:
        for fr in (2, 3, 4):
            pat = re.compile(re.escape(kernel_name) + rf'\s*<\s*{w_q8}\s*,\s*{inl_l2}\s*,\s*{w_ph}\s*,\s*{fr}\s*,\s*(?:true|false)\s*>\s*<<<')
            if not pat.search(body):
                errors.append(f'{fn_name} [{mode_label}]: missing instantiation <{w_q8}, {inl_l2}, {w_ph}, {fr}, ...>')
        pat_zero = re.compile(re.escape(kernel_name) + rf'\s*<\s*{w_q8}\s*,\s*{inl_l2}(?:\s*,\s*{w_ph}(?:\s*,\s*0(?:\s*,\s*(?:true|false))?)?)?\s*>\s*<<<')
        if not pat_zero.search(body):
            errors.append(f'{fn_name} [{mode_label}]: missing FIXED_ROWS=0 fallback instantiation')
    return errors


def check_r3_seqs4_dispatch(src_clean: str) -> List[str]:
    return _check_seqs4_family_dispatch(src_clean, FN_SEQS4, K_SEQS4)


def check_r4_dparity_dispatch(src_clean: str) -> List[str]:
    errors = _check_seqs4_family_dispatch(src_clean, FN_DPARITY, K_DPARITY)
    try:
        body = extract_function_body(src_clean, FN_DPARITY)
        if 'd_parity' not in body:
            errors.append(f'{FN_DPARITY}: missing d_parity forwarding')
    except AssertionError as exc:
        errors.append(str(exc))
    return errors


def check_r5_safety_invariants(src_clean: str) -> List[str]:
    errors: List[str] = []
    try:
        splitv_body = extract_function_body(src_clean, K_SPLITV)
        for needle, desc in [
            ('__shared__ float s_red[128]', 'splitv 0-shfl SMEM s_red[128]'),
            ('const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;', 'splitv n_rows guard'),
            ('leap_snap_of(', 'splitv snapshot helper'),
            ('__syncthreads();', 'splitv barrier'),
        ]:
            if needle not in splitv_body:
                errors.append(f'{K_SPLITV}: missing safety invariant ({desc})')
        if '(V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256)' not in splitv_body:
            errors.append(f'{K_SPLITV}: missing (V_SPLITS, BLOCK_T) static_assert')
    except AssertionError as exc:
        errors.append(str(exc))
    for kname in (K_SEQS4, K_DPARITY):
        try:
            body = extract_function_body(src_clean, kname)
            if '!(WRITE_Q8 && WRITE_PH128)' not in body:
                errors.append(f'{kname}: missing WRITE_Q8/WRITE_PH128 mutual-exclusion static_assert')
            if 'FIXED_ROWS, WRITE_PH128' not in body:
                errors.append(f'{kname}: no longer forwards FIXED_ROWS to musa_body')
        except AssertionError as exc:
            errors.append(str(exc))
    return errors


def run_all_checks(src: str) -> List[str]:
    clean = strip_comments_layout(src)
    errs: List[str] = []
    errs.extend(check_r1_static_asserts(clean))
    errs.extend(check_r2_splitv_dispatch(clean))
    errs.extend(check_r3_seqs4_dispatch(clean))
    errs.extend(check_r4_dparity_dispatch(clean))
    errs.extend(check_r5_safety_invariants(clean))
    return errs


def build_good_synthetic_source() -> str:
    def _splitv_block(vs: int, bt: int, ag: str) -> str:
        return (
            f'if (rows == 2) {{ {K_SPLITV}<{vs}, {bt}, {ag}, 2><<<g, {bt}, 0, st>>>(x); }}\n'
            f'else if (rows == 3) {{ {K_SPLITV}<{vs}, {bt}, {ag}, 3><<<g, {bt}, 0, st>>>(x); }}\n'
            f'else if (rows == 4) {{ {K_SPLITV}<{vs}, {bt}, {ag}, 4><<<g, {bt}, 0, st>>>(x); }}\n'
            f'else {{ {K_SPLITV}<{vs}, {bt}, {ag}, 0><<<g, {bt}, 0, st>>>(x); }}\n'
        )
    def _seqs4_block(kname: str, wq: str, il: str, wp: str, extra: str) -> str:
        return (
            f'if (fixed_r == 2) {{ {kname}<{wq}, {il}, {wp}, 2, true><<<g, 512, 0, st>>>({extra}); }}\n'
            f'else if (fixed_r == 3) {{ {kname}<{wq}, {il}, {wp}, 3, true><<<g, 512, 0, st>>>({extra}); }}\n'
            f'else if (fixed_r == 4) {{ {kname}<{wq}, {il}, {wp}, 4, true><<<g, 512, 0, st>>>({extra}); }}\n'
            f'else {{ {kname}<{wq}, {il}, {wp}><<<g, 512, 0, st>>>({extra}); }}\n'
        )
    lines = [
        f'template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>',
        f'__global__ void {K_SPLITV}(int rows) {{',
        '  static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256), "vp");',
        '  static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4, "fr");',
        '  __shared__ float s_red[128];',
        '  const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;',
        '  float* dst_snap = leap_snap_of(nullptr, 0, 0, 0);',
        '  __syncthreads();',
        '}',
        f'template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false, int FIXED_ROWS = 0, bool PARK_ARGS = false>',
        f'__global__ void {K_SEQS4}() {{',
        '  static_assert(!(WRITE_Q8 && WRITE_PH128), "mx");',
        '  static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4, "fr");',
        '  leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS>();',
        '}',
        f'template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false, bool WRITE_PH128 = false, int FIXED_ROWS = 0, bool PARK_ARGS = false>',
        f'__global__ void {K_DPARITY}() {{',
        '  static_assert(!(WRITE_Q8 && WRITE_PH128), "mx");',
        '  static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4, "fr");',
        '  leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, INLINE_L2_QK, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS>();',
        '}',
        f'void {FN_SPLITV}(int rows) {{',
        _splitv_block(4, 256, 'true'),
        _splitv_block(4, 256, 'false'),
        _splitv_block(2, 512, 'true'),
        _splitv_block(2, 512, 'false'),
        '}',
        f'void {FN_SEQS4}(int fixed_r) {{',
        _seqs4_block(K_SEQS4, 'false', 'true', 'true', 'x'),
        _seqs4_block(K_SEQS4, 'true', 'true', 'false', 'x'),
        _seqs4_block(K_SEQS4, 'false', 'true', 'false', 'x'),
        '}',
        f'void {FN_DPARITY}(int fixed_r, const void* d_parity) {{',
        _seqs4_block(K_DPARITY, 'false', 'true', 'true', 'd_parity'),
        _seqs4_block(K_DPARITY, 'true', 'true', 'false', 'd_parity'),
        _seqs4_block(K_DPARITY, 'false', 'true', 'false', 'd_parity'),
        '}',
    ]
    return '\n'.join(lines)


class TestWaveX56GdnRows34Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(GDN_HIP_PATH, 'r', encoding='utf-8') as f:
            cls.raw_src = f.read()
        cls.clean_src = strip_comments_layout(cls.raw_src)

    def test_r1_static_asserts_allow_0_2_3_4(self) -> None:
        errs = check_r1_static_asserts(self.clean_src)
        self.assertEqual(errs, [], '\n'.join(errs))

    def test_r2_splitv_scaled_dispatch_rows_2_3_4_and_0(self) -> None:
        errs = check_r2_splitv_dispatch(self.clean_src)
        self.assertEqual(errs, [], '\n'.join(errs))

    def test_r3_seqs4_dispatch_rows_2_3_4_and_0(self) -> None:
        errs = check_r3_seqs4_dispatch(self.clean_src)
        self.assertEqual(errs, [], '\n'.join(errs))

    def test_r4_seqs4_dparity_dispatch_rows_2_3_4_and_0(self) -> None:
        errs = check_r4_dparity_dispatch(self.clean_src)
        self.assertEqual(errs, [], '\n'.join(errs))

    def test_r5_safety_invariants_preserved(self) -> None:
        errs = check_r5_safety_invariants(self.clean_src)
        self.assertEqual(errs, [], '\n'.join(errs))

    def test_r6_adversarial_mutants_killed(self) -> None:
        good = build_good_synthetic_source()
        self.assertEqual(run_all_checks(good), [], 'Positive control must pass R1-R5')
        expr_ok = 'FIXED_ROWS == 0 || FIXED_ROWS == 2 || FIXED_ROWS == 3 || FIXED_ROWS == 4'
        mutants: List[Tuple[str, str]] = [
            ('M1_splitv_assert_revert_02', good.replace(expr_ok, 'FIXED_ROWS == 0 || FIXED_ROWS == 2', 1)),
            ('M2_seqs4_assert_revert_02', re.sub(rf'(__global__ void {re.escape(K_SEQS4)}.*?FIXED_ROWS == 0 \|\| FIXED_ROWS == 2) \|\| FIXED_ROWS == 3 \|\| FIXED_ROWS == 4', r'\1', good, count=1, flags=re.S)),
            ('M3_dparity_assert_revert_02', re.sub(rf'(__global__ void {re.escape(K_DPARITY)}.*?FIXED_ROWS == 0 \|\| FIXED_ROWS == 2) \|\| FIXED_ROWS == 3 \|\| FIXED_ROWS == 4', r'\1', good, count=1, flags=re.S)),
            ('M4_splitv_assert_too_wide', good.replace(expr_ok, 'FIXED_ROWS >= 0 && FIXED_ROWS <= 5', 1)),
            ('M5_splitv_drop_rows3_dispatch', good.replace(f'else if (rows == 3) {{ {K_SPLITV}<4, 256, true, 3><<<g, 256, 0, st>>>(x); }}', '', 1)),
            ('M6_splitv_swap_rows3_to_rows4', good.replace(f'if (rows == 3) {{ {K_SPLITV}<4, 256, true, 3><<<g, 256, 0, st>>>(x); }}', f'if (rows == 3) {{ {K_SPLITV}<4, 256, true, 4><<<g, 256, 0, st>>>(x); }}', 1)),
            ('M7_seqs4_drop_rows4_ph128', good.replace(f'else if (fixed_r == 4) {{ {K_SEQS4}<false, true, true, 4, true><<<g, 512, 0, st>>>(x); }}', '', 1)),
            ('M8_dparity_drop_rows3_q8', good.replace(f'else if (fixed_r == 3) {{ {K_DPARITY}<true, true, false, 3, true><<<g, 512, 0, st>>>(d_parity); }}', '', 1)),
        ]
        survived: List[str] = []
        for m_name, m_src in mutants:
            self.assertNotEqual(m_src, good, f'Mutant {m_name} failed to mutate fixture')
            if not run_all_checks(m_src):
                survived.append(m_name)
        self.assertEqual(survived, [], f'Mutants survived: {survived}')


if __name__ == '__main__':
    unittest.main()
