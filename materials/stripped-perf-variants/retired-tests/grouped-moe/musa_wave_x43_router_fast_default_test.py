"""Wave X43: HERD_MUSA_ROUTER_FAST 默认 true + fail-closed 静态合同（只锁当前形状）。

被测对象（只读）：``features/grouped-moe/src/imma_repack.hip`` 中
``imma_u8_router_and_shgate`` 内的解析 lambda（变量名 ``router_fast``）。
2026-12-17 现场逐字快照（行号仅作记录锚，断言以原文锚为准）：
  - :16468 ``static const bool router_fast = []() noexcept -> bool {``
  - :16469 ``const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");``
  - :16470 未设/空串同行 ``if (!v || v[0] == '\\0') return true;``
  - :16471 ``"1"`` 分支 ``if (v[0] == '1' && v[1] == '\\0') return true;``
  - :16472 ``"0"`` 分支 ``if (v[0] == '0' && v[1] == '\\0') return false;``（单字符末尾校验）
  - :16473 具名 ``std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST=...``
  - :16474 ``std::abort();``
  - 消费点：:16561 ``rows == 2`` 分支 ``if (router_fast)``（fast_rN<...,2> /
    inline_rN<...,2>）、:16585 ``else if (router_fast && hip_r8_on && rows >= 5)``
    （fast_rN<...,8>）、:16604 通用 else ``if (router_fast)``（fast_rN<...,4> /
    inline_rN<...,4>）。全文件 ``router_fast`` 单词基线 4 次（声明 1 + 消费 3），
    精确 ``std::getenv("HERD_MUSA_ROUTER_FAST")`` 基线 1 次（范围限 imma_repack.hip）。

边界（不得越界解读）：
  - 本测试是静态合同：只锁「当前默认 true + 非法值具名 abort」形状，
    不声称已验真机吞吐/精度，不跑远端，不主张翻转默认。
  - 历史台账注记（AGENTS.md §7.14.4 第 9 项）：曾有同二进制单变量读数显示
    ``HERD_MUSA_ROUTER_FAST=0`` 的 inline 路径更快，但该读数未在本域复跑、
    未做 512 全口径终验；本测试不复跑、不裁决、更不得据此改默认。
  - 与 ``HERD_MUSA_ROUTER_PREQ_4C`` 无关：那是另一个环境变量
    （``musa_router_preq_4c_enabled``），由 x31c/x32b 另行锁定；本文件禁止混写。

去重结论（2026-12-17 现场检索 features/grouped-moe/tests/）：
  - x19a:251-254 仅查 host 函数内含 env 名串与 ``std::abort()`` 存在，
    不锁缺省 ``return true`` 行，无翻转缺省变异体（其 M01-M12 针对 MoE sum/perhead128）。
  - x31c:497-498、x32b:578-579 仅查 env 名子串存在；二者的
    ``ENV_DEFAULT_FALSE``/``ENV_ZERO`` 变异体（x31c M20、x32b M31/M32）经
    ``ENV_FN_NAME``/``ENV_VAR`` 限定作用于 ``musa_router_preq_4c_enabled`` /
    ``HERD_MUSA_ROUTER_PREQ_4C``，不是本 lambda。
  - x7a 的 ``imma_router_fast_enabled``（其 :2699-2711）是合成 golden fixture，
    M5 只把 fixture 内 abort 改 return true，不锁 live 源码缺省行。
  故无既有测试同时断言本变量缺省 true 且含翻转缺省变异体，本域新建成立。

变异体（内存副本、作用域限解析 lambda 切片，逐个须被精确规则杀）：
  M1 翻转缺省（:16470 return true -> false）、M2 ``"0"`` 分支改 return true、
  M3 删 abort 行、M4 ``"1"`` 分支改 ``'9'``、M5 整段剥离解析点（非空转负例）。
"""

import unittest
from pathlib import Path
from typing import List, Tuple

HIP_PATH = Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"

ENV_VAR = "HERD_MUSA_ROUTER_FAST"
GETENV_NEEDLE = 'std::getenv("HERD_MUSA_ROUTER_FAST")'
# 现场基线（2026-12-17，范围限 imma_repack.hip）：精确 getenv 恰 1 处，
# router_fast 单词恰 4 次。新增裸 getenv 直读须同步改基线并说明理由。
GETENV_BASELINE = 1
ROUTER_FAST_WORD_BASELINE = 4

DECL_ANCHOR = "static const bool router_fast = []() noexcept -> bool {"
SLICE_END = "}();"
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");'
DEFAULT_LINE = r"if (!v || v[0] == '\0') return true;"
ONE_LINE = r"if (v[0] == '1' && v[1] == '\0') return true;"
ZERO_LINE = r"if (v[0] == '0' && v[1] == '\0') return false;"
FPRINTF_LINE = (
    r'''std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST='%s' '''
    r"""(expected '0' or '1')\n", v);"""
)
ABORT_TOKEN = "std::abort();"

FAST_R2 = (
    "imma_u8_router_shgate_fast_rN_kernel<true, 2>",
    "imma_u8_router_shgate_fast_rN_kernel<false, 2>",
)
INLINE_R2 = (
    "imma_u8_router_shgate_inline_rN_kernel<true, 2>",
    "imma_u8_router_shgate_inline_rN_kernel<false, 2>",
)
FAST_R8 = (
    "imma_u8_router_shgate_fast_rN_kernel<true, 8>",
    "imma_u8_router_shgate_fast_rN_kernel<false, 8>",
)
FAST_R4 = (
    "imma_u8_router_shgate_fast_rN_kernel<true, 4>",
    "imma_u8_router_shgate_fast_rN_kernel<false, 4>",
)
INLINE_R4 = (
    "imma_u8_router_shgate_inline_rN_kernel<true, 4>",
    "imma_u8_router_shgate_inline_rN_kernel<false, 4>",
)


def find_slice_span(src: str) -> Tuple[int, int]:
    """返回 (start, end_exclusive) of parse lambda slice, or (-1, -1)."""
    start = src.find(DECL_ANCHOR)
    if start < 0:
        return -1, -1
    end = src.find(SLICE_END, start)
    if end < 0:
        return -1, -1
    return start, end + len(SLICE_END)


def _order_ok(haystack: str, needles: List[str]) -> bool:
    pos = -1
    for needle in needles:
        nxt = haystack.find(needle, pos + 1)
        if nxt < 0:
            return False
        pos = nxt
    return True


def audit(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rule: str, detail: str) -> None:
        errs.append((rule, detail))

    # ---- R1: parse slice verbatim anchors (slice-scoped; same-shaped lines
    # for other env toggles exist elsewhere in the file and must not be
    # counted by full-text replace/count) ----
    start, end = find_slice_span(src)
    if start < 0:
        add("R1_PARSE_SLICE_MISSING", f"parse lambda slice anchored by {DECL_ANCHOR!r} not found")
        add("R1_CONSUMPTION_MISSING", "router_fast declaration missing; consumption gate cannot be verified")
        return errs
    sl = src[start:end]

    if sl.count(GETENV_LINE) != 1:
        add("R1_GETENV_LINE_MISSING", f"slice must contain exactly one {GETENV_LINE!r}")
    if src.count(GETENV_NEEDLE) != GETENV_BASELINE:
        add(
            "R1_GETENV_COUNT_BAD",
            f"bare getenv({ENV_VAR!r}) count in imma_repack.hip must stay at baseline "
            f"{GETENV_BASELINE} (no bypass reads), got {src.count(GETENV_NEEDLE)}",
        )
    if DEFAULT_LINE not in sl:
        add("R1_DEFAULT_TRUE_MISSING", f"unset/empty must return true verbatim: {DEFAULT_LINE!r}")
    if ONE_LINE not in sl:
        add("R1_ONE_TRUE_MISSING", f"'1' branch must return true verbatim: {ONE_LINE!r}")
    if ZERO_LINE not in sl:
        add("R1_ZERO_FALSE_MISSING", f"'0' branch must return false verbatim: {ZERO_LINE!r}")
    if sl.count("return true;") != 2 or sl.count("return false;") != 1 or sl.count("return") != 3:
        add(
            "R1_RETURN_SHAPE_BAD",
            "slice must contain exactly return true x2 (unset/empty, '1') and return false x1 ('0')",
        )
    if FPRINTF_LINE not in sl or ENV_VAR not in FPRINTF_LINE:
        add("R1_INVALID_FPRINTF_MISSING", f"invalid-value branch must name {ENV_VAR} via stderr fprintf verbatim")
    if ABORT_TOKEN not in sl:
        add("R1_ABORT_MISSING", "invalid-value branch must call std::abort() (fail-closed)")
    order = [GETENV_LINE, DEFAULT_LINE, ONE_LINE, ZERO_LINE, FPRINTF_LINE, ABORT_TOKEN]
    if not _order_ok(sl, order):
        add("R1_BRANCH_ORDER_BAD", "slice order must be getenv < unset/empty < '1' < '0' < fprintf < abort")
    else:
        between = sl[sl.find(FPRINTF_LINE) + len(FPRINTF_LINE): sl.find(ABORT_TOKEN)]
        if "return" in between:
            add("R1_FALLTHROUGH_BAD", "no return allowed between invalid-value fprintf and abort")

    # ---- R2: consumption gate (parsed result selects fast, false -> inline) ----
    tail = src[start:]
    if src.count("router_fast") != ROUTER_FAST_WORD_BASELINE and "router_fast" in src:
        # word count via plain count is exact here: live occurrences are
        # declaration + 3 gates, no substring collisions in comments.
        add(
            "R2_ROUTER_FAST_WORD_COUNT_BAD",
            f"'router_fast' occurrences must stay at baseline {ROUTER_FAST_WORD_BASELINE} "
            f"(1 declaration + 3 gates), got {src.count('router_fast')}",
        )
    if tail.count("if (router_fast) {") != 2:
        add("R2_IF_ROUTER_FAST_COUNT_BAD", "tail must contain exactly two `if (router_fast) {` gates (rows==2, generic else)")
    hip_gate = "else if (router_fast && hip_r8_on && rows >= 5) {"
    if tail.count(hip_gate) != 1:
        add("R2_HIP_R8_GATE_MISSING", f"HIP r8 gate verbatim exactly once: {hip_gate!r}")

    rows2_at = tail.find("else if (rows == 2) {")
    hip_at = tail.find(hip_gate)
    # Generic else is the 12-space-indented `} else {` that rebuilds rgrid;
    # the HIP window's inner shgate else (16 spaces) must not be mistaken for it.
    generic_else = "} else {\n                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));"
    else_at = tail.find(generic_else, hip_at) if hip_at >= 0 else -1
    out_at = tail.find("if (out_cx)", else_at) if else_at >= 0 else -1
    if rows2_at < 0 or hip_at < 0 or else_at < 0 or out_at < 0:
        add("R2_DISPATCH_WINDOW_MISSING", "rows==2 / hip-r8 / generic-else dispatch windows not found after declaration")
    else:
        win2 = tail[rows2_at:hip_at]
        win_hip = tail[hip_at:else_at]
        win_else = tail[else_at:out_at]
        if not _order_ok(win2, ["if (router_fast) {", FAST_R2[0], FAST_R2[1], INLINE_R2[0], INLINE_R2[1]]):
            add("R2_ROWS2_GATE_BAD", "rows==2: if(router_fast) must select fast_rN<...,2> before inline_rN<...,2> fallback")
        if FAST_R8[0] not in win_hip or FAST_R8[1] not in win_hip:
            add("R2_HIP_R8_LAUNCH_MISSING", "hip r8 window must launch fast_rN<...,8> for both shgate_bf16 values")
        if not _order_ok(win_else, ["if (router_fast) {", FAST_R4[0], FAST_R4[1], INLINE_R4[0], INLINE_R4[1]]):
            add("R2_GENERIC_GATE_BAD", "generic else: if(router_fast) must select fast_rN<...,4> before inline_rN<...,4> fallback")

    return errs


def mutate_in_slice(src: str, old: str, new: str) -> str:
    start, end = find_slice_span(src)
    assert start >= 0, "parse slice not found for mutation"
    sl = src[start:end]
    assert sl.count(old) == 1, f"mutation anchor must occur once in slice: {old!r} (got {sl.count(old)})"
    return src[:start] + sl.replace(old, new, 1) + src[end:]


def build_mutants(src: str) -> List[Tuple[str, str, str]]:
    """(name, mutated_src, expected_rule) — slice-scoped single faults."""
    start, end = find_slice_span(src)
    assert start >= 0, "parse slice not found for mutants"
    return [
        (
            "M1_flip_default_true_to_false",
            mutate_in_slice(src, DEFAULT_LINE, DEFAULT_LINE.replace("return true;", "return false;")),
            "R1_DEFAULT_TRUE_MISSING",
        ),
        (
            "M2_zero_branch_returns_true",
            mutate_in_slice(src, ZERO_LINE, ZERO_LINE.replace("return false;", "return true;")),
            "R1_ZERO_FALSE_MISSING",
        ),
        (
            "M3_delete_abort",
            mutate_in_slice(src, ABORT_TOKEN + "\n", ""),
            "R1_ABORT_MISSING",
        ),
        (
            "M4_one_branch_char_changed",
            mutate_in_slice(src, ONE_LINE, ONE_LINE.replace("v[0] == '1'", "v[0] == '9'")),
            "R1_ONE_TRUE_MISSING",
        ),
        (
            "M5_strip_parse_slice",
            src[:start] + src[end:],
            "R1_PARSE_SLICE_MISSING",
        ),
    ]


class TestWaveX43RouterFastDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = HIP_PATH.read_text(encoding="utf-8", errors="ignore")

    def test_r1_live_parse_and_consumption_contract(self) -> None:
        errs = audit(self.src)
        self.assertEqual(errs, [], "live imma_repack.hip must satisfy ROUTER_FAST default-true contract: "
                         + "; ".join(f"{r}: {d}" for r, d in errs))

    def test_r2_clean_fixture_is_nonvacuous(self) -> None:
        # The live slice itself is the clean witness: audit must be silent on
        # it, and the strip mutant must be red (proves checks are not vacuous).
        self.assertEqual(audit(self.src), [])
        start, end = find_slice_span(self.src)
        self.assertGreaterEqual(start, 0)
        stripped = self.src[:start] + self.src[end:]
        self.assertTrue(audit(stripped), "stripping parse slice must turn auditor red")

    def test_r3_single_fault_mutants_killed(self) -> None:
        self.assertEqual(audit(self.src), [], "clean source must pass before mutation")
        muts = build_mutants(self.src)
        self.assertGreaterEqual(len(muts), 4)  # required 3 + strip negative control
        for name, mutated, expected in muts:
            with self.subTest(mutant=name):
                self.assertNotEqual(mutated, self.src, f"{name}: mutation must change the slice")
                ids = [r for r, _ in audit(mutated)]
                self.assertIn(expected, ids, f"{name} escaped; expected {expected}, got {ids}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
