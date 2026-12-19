#!/usr/bin/env python3
"""Wave GR-asym R2 contract: dedicated <=48-VGPR path without the 68-CTA tail wave.

Target under audit (read-only here):
  features/grouped-moe/src/imma_gr_u4_asym.hip   (dispatch_gr_fused_g + down kernels)
  features/grouped-moe/src/seams.cpp             (HERD_MUSA_GR_U4_ASYM default)
  features/grouped-moe/src/imma_gr_u4_asym.hpp   (HERD_MUSA_GR_U4_ASYM_FUSED2 default)

Measured live shape this contract pins (hc_lr=256, fused_inj=True -> n_act=260):
  * shared `down_grid = ((n_act + 15) / 16, 4, 1)` = 17*4 = 68 CTAs;
  * the rows==2 Launch-2 branch launches the generic
    `imma_gr_down_u4_asym_rN_kernel<G, 2>` on that shared 68-CTA grid
    (second-wave tail once the <=48-VGPR/4-Cluster budget puts the single-wave
    ceiling at 64 CTAs), and the opt-in FUSED2 r2 kernels use the same grid.

Ordered requirements:
  R0  Defaults unchanged: HERD_MUSA_GR_U4_ASYM unset/empty/0/off -> 0 (invalid
      aborts); HERD_MUSA_GR_U4_ASYM_FUSED2 default OFF (only exact "1" enables).
  R1  Every rows==2 down launch in dispatch_gr_fused_g uses <= 64 CTAs at
      n_act=260 (no unconditional 68-CTA grid on any R2 down path).
  R2  A dedicated rows==2 down path exists on the default Launch-2 route
      (distinct kernel name OR its own capped/split grid variable) and the
      launched kernel carries the <=48 VGPR / __launch_bounds__(256, 4) target.
  R3  The new R2 path sections (Launch-2 rows==2 branch, kernel R==2 segment,
      any dedicated R2 kernel body) contain no __shfl_*, __ballot_* or atomicAdd.
  R4  Single-point mutants (shared 68-CTA grid restored, dedicated branch
      deleted, oversize grid, VGPR target raised, banned primitive injected)
      are killed by the corresponding evaluator.
"""

from __future__ import annotations

import os
import re
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_gr_u4_asym.hip")
SEAMS_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "seams.cpp")
HPP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_gr_u4_asym.hpp")

GENERIC_DOWN_KERNEL = "imma_gr_down_u4_asym_rN_kernel"
GRID_ENV = {"n_act": 260, "hc_lr": 256, "rows": 2}
BANNED_RE = re.compile(r"__shfl_|__ballot|atomicAdd")


# ---------------------------------------------------------------------------
# Layout-preserving comment stripper + brace matching (indices stay aligned)
# ---------------------------------------------------------------------------

def strip_comments_layout(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    quote: Optional[str] = None
    while i < n:
        ch = src[i]
        if quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_pos, len(s)
    quote: Optional[str] = None
    while i < n:
        ch = s[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top_commas(s: str) -> List[str]:
    parts: List[str] = []
    depth_p = depth_b = depth_a = depth_k = 0
    cur: List[str] = []
    i, n = 0, len(s)
    quote: Optional[str] = None
    while i < n:
        ch = s[i]
        if quote:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(s[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            cur.append(ch)
        elif ch == "(":
            depth_p += 1
            cur.append(ch)
        elif ch == ")":
            depth_p -= 1
            cur.append(ch)
        elif ch == "{":
            depth_b += 1
            cur.append(ch)
        elif ch == "}":
            depth_b -= 1
            cur.append(ch)
        elif ch == "[":
            depth_k += 1
            cur.append(ch)
        elif ch == "]":
            depth_k -= 1
            cur.append(ch)
        elif ch == "<":
            depth_a += 1
            cur.append(ch)
        elif ch == ">" and depth_a > 0:
            depth_a -= 1
            cur.append(ch)
        elif ch == "," and depth_p == depth_b == depth_a == depth_k == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_function(src: str, name: str) -> Optional[Tuple[int, str, str]]:
    """Return (def_start, params_raw, body) for the definition of `name`."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", src):
        lparen = src.find("(", m.start())
        rparen = find_matching(src, lparen, "(", ")")
        if rparen < 0:
            continue
        m_brace = re.match(r"^\s*(?:const\s*)?(?:noexcept\s*)?\{", src[rparen + 1:])
        if not m_brace:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching(src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        return m.start(), src[lparen + 1:rparen], src[lbrace + 1:rbrace]
    return None


# ---------------------------------------------------------------------------
# Grid-variable evaluation at the pinned production point (n_act = 260)
# ---------------------------------------------------------------------------

def parse_grid_vars(region: str) -> Dict[str, List[str]]:
    vars_: Dict[str, List[str]] = {}
    for m in re.finditer(r"\bdim3\s+(\w+)\s*\(", region):
        lparen = region.find("(", m.start())
        rparen = find_matching(region, lparen, "(", ")")
        if rparen < 0:
            continue
        vars_[m.group(1)] = split_top_commas(region[lparen + 1:rparen])
    return vars_


def _eval_dim(expr: str, env: Dict[str, int], grid_vars: Dict[str, List[str]], depth: int = 0) -> Optional[int]:
    if depth > 8:
        return None
    e = expr.strip()
    m_cast = re.match(r"^(?:unsigned|int|size_t|uint32_t)\s*\((.*)\)$", e, re.S)
    if m_cast:
        e = m_cast.group(1).strip()
    m_comp = re.fullmatch(r"(\w+)\.([xyz])", e)
    if m_comp:
        dims = _eval_grid(m_comp.group(1), env, grid_vars, depth + 1)
        if dims is None:
            return None
        return dims[{"x": 0, "y": 1, "z": 2}[m_comp.group(2)]]
    if e in grid_vars:
        dims = _eval_grid(e, env, grid_vars, depth + 1)
        return None if dims is None else dims[0]

    def _sub(mm: "re.Match[str]") -> str:
        name = mm.group(0)
        return str(env[name]) if name in env else name

    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = re.sub(r"[A-Za-z_]\w*", _sub, e)
    if re.search(r"[A-Za-z_]", e):
        return None
    e = e.replace("/", "//")
    try:
        return int(eval(e, {"__builtins__": {}}, {}))  # noqa: S307 - integer-only, sanitised above
    except Exception:
        return None


def _eval_grid(var: str, env: Dict[str, int], grid_vars: Dict[str, List[str]], depth: int = 0) -> Optional[List[int]]:
    exprs = grid_vars.get(var)
    if exprs is None or depth > 8:
        return None
    dims: List[int] = []
    for ex in exprs:
        v = _eval_dim(ex, env, grid_vars, depth + 1)
        if v is None:
            return None
        dims.append(v)
    while len(dims) < 3:
        dims.append(1)
    return dims


def grid_total(var: str, grid_vars: Dict[str, List[str]], env: Optional[Dict[str, int]] = None) -> Optional[int]:
    dims = _eval_grid(var, env or GRID_ENV, grid_vars)
    if dims is None:
        return None
    return dims[0] * dims[1] * dims[2]


LAUNCH_RE = re.compile(
    r"(imma_gr_down_u4_asym_rN_kernel|imma_gr_fused_norm_down_u4_asym_r2_kernel)"
    r"\s*<([^>]+)>\s*<<<\s*(\w+)\s*,"
)


def r2_down_launches(region: str) -> List[Tuple[str, str, str]]:
    """(kernel, template_params, grid_var) for every rows==2 down launch."""
    out: List[Tuple[str, str, str]] = []
    for m in LAUNCH_RE.finditer(region):
        kernel, params, grid_var = m.group(1), m.group(2), m.group(3)
        plist = [p.strip() for p in params.split(",")]
        if kernel == GENERIC_DOWN_KERNEL and not (len(plist) >= 2 and plist[1] == "2"):
            continue
        out.append((kernel, params, grid_var))
    return out


# ---------------------------------------------------------------------------
# R1: <= 64 CTAs on every rows==2 down launch
# ---------------------------------------------------------------------------

def r1_grid_ok(region: str) -> Tuple[bool, List[str]]:
    grid_vars = parse_grid_vars(region)
    launches = r2_down_launches(region)
    notes: List[str] = []
    ok = bool(launches)
    for kernel, params, grid_var in launches:
        total = grid_total(grid_var, grid_vars)
        notes.append(f"{kernel}<{params}> grid={grid_var} ctas={total}")
        if total is None or total > 64:
            ok = False
    return ok, notes


# ---------------------------------------------------------------------------
# R2: dedicated rows==2 path on the default Launch-2 route + <=48 VGPR target
# ---------------------------------------------------------------------------

def _launch2_segment(raw_region: str, clean_region: str) -> str:
    m = re.search(r"Launch\s*2\s*:\s*Asymmetric", raw_region)
    if not m:
        return clean_region
    return clean_region[m.start():]


def _rows2_branch(segment: str) -> Optional[str]:
    m = re.search(r"(?:else\s+)?if\s*\(\s*rows\s*==\s*2\s*\)", segment)
    if not m:
        return None
    rest = segment[m.end():]
    brace_rel = rest.find("{")
    semi_rel = rest.find(";")
    if brace_rel >= 0 and (semi_rel < 0 or brace_rel < semi_rel):
        end = find_matching(rest, brace_rel, "{", "}")
        if end >= 0:
            return rest[brace_rel + 1:end]
    return rest[: semi_rel + 1] if semi_rel >= 0 else rest


def _kernel_def(full_clean: str, raw_full: str, name: str) -> Optional[Tuple[int, str]]:
    found = extract_function(full_clean, name)
    if not found:
        return None
    def_start, _params, body = found
    return def_start, body


def _vgpr_target_present(full_clean: str, raw_full: str, kernel: str) -> bool:
    found = _kernel_def(full_clean, raw_full, kernel)
    if not found:
        return False
    def_start, _body = found
    window_clean = full_clean[max(0, def_start - 600): def_start + 200]
    window_raw = raw_full[max(0, def_start - 1600): def_start + 200]
    has_bounds = bool(re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", window_clean))
    has_48 = bool(re.search(r"<=\s*48\s*VGPR", window_raw))
    return has_bounds and has_48


def r2_dedicated_ok(region_raw: str, full_raw: str) -> Tuple[bool, List[str]]:
    region = strip_comments_layout(region_raw)
    full_clean = strip_comments_layout(full_raw)
    segment = _launch2_segment(region_raw, region)
    branch = _rows2_branch(segment)
    notes: List[str] = []
    if branch is None:
        return False, ["no rows==2 branch on Launch-2 route"]
    launches = r2_down_launches(branch)
    if not launches:
        return False, ["rows==2 Launch-2 branch launches no R2 down kernel"]
    kernel, _params, grid_var = launches[0]
    grid_vars = parse_grid_vars(region)
    grid_def = ""
    for mm in re.finditer(rf"\bdim3\s+{re.escape(grid_var)}\s*\(", region):
        lp = region.find("(", mm.start())
        rp = find_matching(region, lp, "(", ")")
        if rp >= 0:
            grid_def = region[lp + 1:rp]
        break
    cap_clue = bool(
        re.search(r"rows\s*==\s*2|\bmin\s*\(|<=?\s*64\b|>>\s*1|/\s*2\b|\bhalf\b|\bsplit\b|\bwave\b|\bchunk\b|\bcap\b", grid_def)
    )
    dedicated_kernel = kernel != GENERIC_DOWN_KERNEL
    dedicated_grid = grid_var not in ("down_grid", "down_grid_z2") or cap_clue
    target = _vgpr_target_present(full_clean, full_raw, kernel)
    notes.append(
        f"Launch2 rows==2 kernel={kernel} grid={grid_var} grid_def={grid_def!r} "
        f"dedicated_kernel={dedicated_kernel} dedicated_grid={dedicated_grid} vgpr_target={target}"
    )
    return bool((dedicated_kernel or dedicated_grid) and target), notes


# ---------------------------------------------------------------------------
# R3: banned primitives confined to the new R2 path sections
# ---------------------------------------------------------------------------

def r3_banned_ok(region_raw: str, full_raw: str) -> Tuple[bool, List[str]]:
    region = strip_comments_layout(region_raw)
    full_clean = strip_comments_layout(full_raw)
    segment = _launch2_segment(region_raw, region)
    branch = _rows2_branch(segment)
    notes: List[str] = []
    ok = True
    if branch is None:
        return False, ["no rows==2 Launch-2 branch to audit"]
    # Host dispatch segment contains launches only (no kernel bodies), so the
    # whole Launch-2 segment is in-bounds for the banned-primitive scan.
    if BANNED_RE.search(segment):
        ok = False
        notes.append("banned primitive in Launch-2 host segment")
    launches = r2_down_launches(branch)
    if not launches:
        return False, notes + ["no R2 down launch in Launch-2 branch"]
    kernel, _params, _grid = launches[0]
    found = _kernel_def(full_clean, full_raw, kernel)
    if not found:
        return False, notes + [f"kernel definition not found: {kernel}"]
    _def_start, body = found
    if kernel != GENERIC_DOWN_KERNEL:
        if BANNED_RE.search(body):
            ok = False
            notes.append(f"banned primitive in dedicated kernel body: {kernel}")
    else:
        m_r2 = re.search(r"R\s*==\s*2", body)
        if m_r2:
            seg = body[m_r2.start():]
            m_next = re.search(r"else\s+if\s+constexpr\s*\(R\s*==\s*4\)", seg)
            if m_next:
                seg = seg[: m_next.start()]
            if BANNED_RE.search(seg):
                ok = False
                notes.append("banned primitive in kernel R==2 segment")
    if ok:
        notes.append("no __shfl_*/__ballot/atomicAdd in audited R2 sections")
    return ok, notes


# ---------------------------------------------------------------------------
# R0: defaults unchanged (seams.cpp + hpp, read-only)
# ---------------------------------------------------------------------------

def r0_defaults_ok(seams_text: str, hpp_text: str) -> Tuple[bool, List[str]]:
    notes: List[str] = []
    ok = True
    i = seams_text.find("HERD_MUSA_GR_U4_ASYM")
    region = seams_text[i - 200: i + 1200] if i >= 0 else ""
    if not region:
        return False, ["HERD_MUSA_GR_U4_ASYM not found in seams.cpp"]
    i_unset = region.find("return 0")
    i_g64 = region.find("return 64")
    i_g128 = region.find("return 128")
    i_abort = region.find("std::abort()")
    if not (0 <= i_unset < i_g64 < i_g128 < i_abort):
        ok = False
        notes.append("asym default ordering changed (unset->0 must precede g64/g128/abort)")
    if not re.search(r"expected unset, 0, off, 1, g64, or g128", region):
        ok = False
        notes.append("asym invalid-value message changed")
    j = hpp_text.find("imma_gr_u4_asym_fused2_enabled")
    fused_region = hpp_text[j: j + 600] if j >= 0 else ""
    if not re.search(r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\)\s*return\s+false\s*;", fused_region):
        ok = False
        notes.append("FUSED2 unset must return false")
    if not re.search(r"v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'", fused_region):
        ok = False
        notes.append("FUSED2 must enable only on exact \"1\"")
    if ok:
        notes.append("GR_U4_ASYM default OFF (unset->0) and FUSED2 default OFF intact")
    return ok, notes


# ---------------------------------------------------------------------------
# Dispatch-region extraction from the live .hip
# ---------------------------------------------------------------------------

def live_dispatch_region(hip_text: str) -> str:
    clean = strip_comments_layout(hip_text)
    found = extract_function(clean, "dispatch_gr_fused_g")
    if not found:
        return ""
    _start, _params, body = found
    return body


# ---------------------------------------------------------------------------
# Synthetic controls / mutants (R4)
# ---------------------------------------------------------------------------

GOOD_KERNEL_DEF = r"""
// Shared per-word nibble unpack + sequential G=64 metadata reuse -> <= 48 VGPR (4-Cluster)!
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* w, int rows) {
    if constexpr (R == 2) {
        sx[tid] = seg_b[size_t(off)];
    } else if constexpr (R == 4) {
        sx[tid] = seg_b[size_t(off)];
    }
}
"""

GOOD_DISPATCH = r"""
bool dispatch_gr_fused_g(int n_act, int rows) {
    const dim3 down_grid(unsigned((n_act + 15) / 16), 4u, 1u);
    // Launch 2: Asymmetric Group-U4 Down
    if (rows >= 5) {
        imma_gr_down_u4_asym_rN_kernel<G, 8><<<down_grid, 256, 0, s>>>(wd, rows);
    } else if (rows == 2) {
        const dim3 down_grid_r2(16u, 4u, 1u);
        imma_gr_down_u4_asym_rN_kernel<G, 2><<<down_grid_r2, 256, 0, s>>>(wd, rows);
    } else {
        imma_gr_down_u4_asym_rN_kernel<G, 1><<<down_grid, 256, 0, s>>>(wd, rows);
    }
    return true;
}
"""

MUTANT_SHARED_GRID = GOOD_DISPATCH.replace("<<<down_grid_r2,", "<<<down_grid,")
MUTANT_NO_DEDICATED = GOOD_DISPATCH.replace(
    "        const dim3 down_grid_r2(16u, 4u, 1u);\n", ""
).replace("<<<down_grid_r2,", "<<<down_grid,")
MUTANT_OVERSIZE_GRID = GOOD_DISPATCH.replace("dim3 down_grid_r2(16u, 4u, 1u)", "dim3 down_grid_r2(32u, 4u, 1u)")
MUTANT_VGPR_RAISED = (GOOD_DISPATCH + GOOD_KERNEL_DEF).replace(
    "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"
).replace("<= 48 VGPR", "<= 88 VGPR")
MUTANT_BANNED = GOOD_DISPATCH.replace(
    "imma_gr_down_u4_asym_rN_kernel<G, 2><<<down_grid_r2, 256, 0, s>>>(wd, rows);",
    "v += __shfl_xor_sync(0xffffffffu, v, 1);\n        imma_gr_down_u4_asym_rN_kernel<G, 2><<<down_grid_r2, 256, 0, s>>>(wd, rows);",
)

GOOD_FULL = GOOD_DISPATCH + GOOD_KERNEL_DEF


class TestGrAsymR2LiveContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(HIP_PATH, "r", encoding="utf-8") as f:
            cls.hip = f.read()
        with open(SEAMS_PATH, "r", encoding="utf-8") as f:
            cls.seams = f.read()
        with open(HPP_PATH, "r", encoding="utf-8") as f:
            cls.hpp = f.read()
        cls.region = live_dispatch_region(cls.hip)

    def test_live_shape_diagnostics(self) -> None:
        grid_vars = parse_grid_vars(strip_comments_layout(self.region))
        launches = r2_down_launches(strip_comments_layout(self.region))
        diag = [
            f"{k}<{p}> grid={g} ctas={grid_total(g, grid_vars)}" for k, p, g in launches
        ]
        print("[GR_ASYM_R2 live] dispatch_gr_fused_g rows==2 down launches: " + "; ".join(diag), flush=True)
        self.assertTrue(launches, "no rows==2 down launch found in dispatch_gr_fused_g")

    def test_r0_defaults_unchanged(self) -> None:
        ok, notes = r0_defaults_ok(self.seams, self.hpp)
        print("[GR_ASYM_R2 R0] " + " | ".join(notes), flush=True)
        self.assertTrue(ok, "R0 RED: " + " | ".join(notes))

    def test_r1_grid_le_64(self) -> None:
        ok, notes = r1_grid_ok(strip_comments_layout(self.region))
        print("[GR_ASYM_R2 R1] " + " | ".join(notes), flush=True)
        self.assertTrue(
            ok,
            "R1 RED: a rows==2 down launch still uses >64 CTAs at n_act=260 "
            "(68-CTA tail wave): " + " | ".join(notes),
        )

    def test_r2_dedicated_path_and_vgpr_target(self) -> None:
        ok, notes = r2_dedicated_ok(self.region, self.hip)
        print("[GR_ASYM_R2 R2] " + " | ".join(notes), flush=True)
        self.assertTrue(
            ok,
            "R2 RED: no dedicated rows==2 down path (own capped grid or dedicated "
            "kernel) with <=48 VGPR target on the Launch-2 route: " + " | ".join(notes),
        )

    def test_r3_no_banned_primitives_in_r2_sections(self) -> None:
        ok, notes = r3_banned_ok(self.region, self.hip)
        print("[GR_ASYM_R2 R3] " + " | ".join(notes), flush=True)
        self.assertTrue(ok, "R3 RED: " + " | ".join(notes))


class TestGrAsymR2MutantKill(unittest.TestCase):
    def test_good_control_accepted(self) -> None:
        ok1, _ = r1_grid_ok(strip_comments_layout(GOOD_DISPATCH))
        ok2, _ = r2_dedicated_ok(GOOD_DISPATCH, GOOD_FULL)
        ok3, _ = r3_banned_ok(GOOD_DISPATCH, GOOD_FULL)
        self.assertTrue(ok1, "good control must pass R1")
        self.assertTrue(ok2, "good control must pass R2")
        self.assertTrue(ok3, "good control must pass R3")

    def test_mutants_killed(self) -> None:
        cases = [
            ("shared-68-grid", MUTANT_SHARED_GRID, GOOD_FULL, "r1"),
            ("no-dedicated-branch", MUTANT_NO_DEDICATED, GOOD_FULL + GOOD_KERNEL_DEF, "r2"),
            ("oversize-grid-128", MUTANT_OVERSIZE_GRID, GOOD_FULL, "r1"),
            ("vgpr-target-raised", GOOD_DISPATCH, MUTANT_VGPR_RAISED, "r2"),
            ("banned-shuffle-injected", MUTANT_BANNED, GOOD_FULL, "r3"),
        ]
        for mid, region, full, rule in cases:
            with self.subTest(mutant=mid, rule=rule):
                self.assertTrue(
                    region != GOOD_DISPATCH or full != GOOD_FULL,
                    f"mutant {mid} produced no mutation",
                )
                if rule == "r1":
                    ok, notes = r1_grid_ok(strip_comments_layout(region))
                elif rule == "r2":
                    ok, notes = r2_dedicated_ok(region, full)
                else:
                    ok, notes = r3_banned_ok(region, full)
                self.assertFalse(ok, f"mutant {mid} escaped {rule.upper()}: {notes}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
