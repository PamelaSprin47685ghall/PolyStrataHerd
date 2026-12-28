#!/usr/bin/env python3
"""QSA mixed-prep rows=3 放行合同测试（静态源码审计，RED 先行）。

目标（只读审计，禁止改实现）：
  - features/grouped-moe/src/seams.cpp
    herd_imma_qsa_mixed_prep_rN 的 rows 守卫 + HERD_MUSA_QSA_FUSE_MIXED4_PREP 开关
  - features/grouped-moe/src/imma_repack.hip
    imma_qsa_mixed_prep_rN 的 rows 守卫（仍只收 desc.rows∈{1,2}，为分解前提）
  - features/turboquant-kv/src/seams_cuda.cpp
    fused_qsa_prep_fn 调用点 gate 与 rows 透传

需求（保序）：
  R1 守卫合同（分解语义）
      C ABI 守卫须容纳 rows∈{1,2,3} 且继续拒绝 {0,4,5}。
      hip host 守卫须保持只收 desc.rows∈{1,2}（拒绝 3）：host 2+1 分解
      保证 desc.rows 永不为 3，这是设计前提而非缺口。
  R2 分解合同（host 2+1，无 <3> 核）
      rows==3 时 C ABI 依次跑 desc.rows=2 腿与 desc.rows=1 腿，第二腿
      偏移须齐全：x+size_t(2)*2048、qg_out+16384、q_out+8192、pos+2、turn0+2、
      at+4。kernel 模板仍只容纳 R∈{1,2}，hip host 不得实例化 <3>。
      turboquant 侧 fused 调用 gate 须放行 n∈[1,3]。
  R3 防回归 [PASS now]
      HERD_MUSA_QSA_FUSE_MIXED4_PREP 默认 OFF 的 opt-in 语义保持
      （return v && v[0]=='1' 形态，未设即关）；rows∈{1,2} 现行
      <1,...>/<2,...> 融合分派保持在位。
  R4 跨文件透传 [PASS now]
      seams_cuda.cpp 的 fused_qsa_prep_fn 调用仍以变量 n 透传 rows
      （实参序列含 `pos, first, n,`），不得写死 1/2。

每条均含正例控制（修复形态须通过）与变异体（删第二腿 / 删任一关键偏移 /
守卫改回拒 3 / 上限放宽到 4 / hip host 放宽收 3 / 调用门改回 {1,2} /
默认翻转 / 写死透传 须被杀）。合同只验证已落盘的 host 2+1 分解语义，
不得以删断言凑绿。
纯标准库静态审计：不编译、不连远端、不改源码。

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_qsa_prep_rows3_test.py
"""

from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"


# ---------------------------------------------------------------------------
# Lexical helpers (comment/string aware enough for these anchors)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise AssertionError(f"unbalanced {open_ch}{close_ch} at {open_idx}")


def function_body(src: str, fragment: str) -> str:
    idx = src.find(fragment)
    if idx < 0:
        raise AssertionError(f"function signature not found: {fragment!r}")
    paren = src.find("(", idx)
    paren_end = matching(src, paren, "(", ")")
    brace = src.find("{", paren_end)
    semi = src.find(";", paren_end)
    if brace < 0 or (0 <= semi < brace):
        raise AssertionError(f"no function body after: {fragment!r}")
    end = matching(src, brace, "{", "}")
    return src[idx:end]


def split_top_level(expr: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(expr):
        c = expr[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif depth == 0 and expr.startswith(sep, i):
            parts.append(expr[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def eval_bool_expr(expr: str, var_re: str, value: int):
    """Evaluate a pure rows/R boolean sub-expression. None = unsupported form."""
    e = re.sub(var_re, "VALUE", expr)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = e.replace("true", "True").replace("false", "False")
    residue = re.sub(r"\b(VALUE|and|or|not|True|False)\b", "", e)
    if re.search(r"[A-Za-z_]", residue):
        return None
    try:
        return bool(eval(e, {"__builtins__": {}}, {"VALUE": value}))  # noqa: S307 - audited residue only
    except Exception:
        return None


# ---------------------------------------------------------------------------
# R1: rows guard evaluator (shared by live source and synthetic controls)
# ---------------------------------------------------------------------------

def rows_guard_clauses(body: str) -> list[str]:
    # Restrict guard search to the function head, but match delimiters in the
    # full body (a sliced head can truncate a parenthesised condition).
    limit = 4000
    clauses: list[str] = []
    for m in re.finditer(r"\bif\s*\(", body[:limit]):
        open_idx = body.find("(", m.start())
        end = matching(body, open_idx, "(", ")")
        cond = body[open_idx + 1:end - 1]
        tail = body[end:end + 40]
        if not re.match(r"\s*(?:\{\s*)?return\s+false\s*;", tail):
            continue
        for clause in split_top_level(cond, "||"):
            clause = clause.strip().strip("()").strip()
            if re.search(r"\b(?:d\.)?rows\b", clause):
                clauses.append(clause)
    return clauses


def guard_accepts(body: str, rows: int):
    clauses = rows_guard_clauses(body)
    for clause in clauses:
        v = eval_bool_expr(clause, r"\bd\.rows\b|\brows\b", rows)
        if v is None:
            return None
        if v:
            return False
    return True


def guard_contract_ok(body: str) -> bool:
    return (
        all(guard_accepts(body, r) is True for r in (1, 2, 3))
        and all(guard_accepts(body, r) is False for r in (0, 4, 5))
    )


# ---------------------------------------------------------------------------
# R2: host 2+1 decomposition evaluator
# ---------------------------------------------------------------------------

SECOND_LEG_PATTERNS = (
    r"\bdesc\.x\s*=\s*x\s*\+\s*size_t\(2\)\s*\*\s*2048\b",
    r"\bdesc\.qg_out\s*=\s*qg_out\s*\+\s*16384\b",
    r"\bdesc\.q_out\s*=\s*q_out\s*\+\s*8192\b",
    r"\bdesc\.pos\s*=\s*pos\s*\+\s*2\b",
    r"\bdesc\.turn0\s*=\s*turn0\s*\+\s*2\b",
    r"\bdesc\.at\s*=\s*at\s*\?\s*at\s*\+\s*4\s*:\s*nullptr\b",
)


def static_assert_accepts(segment: str, r_value: int):
    m = re.search(r"static_assert\s*\((.*?)\);", segment, re.S)
    if not m:
        return None
    expr = m.group(1)
    # Strip a C++ string literal message if present: static_assert(cond, "...").
    if '",' in expr or ",\"" in expr:
        expr = expr.split(",\"", 1)[0]
    return eval_bool_expr(expr, r"\bR\b", r_value)


def rows3_branch_body(cabi_body: str):
    m = re.search(r"\bif\s*\(\s*rows\s*==\s*3\s*\)\s*\{", cabi_body)
    if not m:
        return None
    brace = cabi_body.find("{", m.start())
    end = matching(cabi_body, brace, "{", "}")
    return cabi_body[brace + 1:end - 1]


def decomposition_missing(cabi_body: str) -> list[str]:
    """Return missing pieces of the rows==3 host 2+1 decomposition ([] = complete)."""
    branch = rows3_branch_body(cabi_body)
    if branch is None:
        return ["rows==3 branch"]
    missing: list[str] = []
    if not re.search(r"\bdesc\.rows\s*=\s*2\s*;", branch):
        missing.append("leg1 desc.rows=2")
    if not re.search(r"\bdesc\.rows\s*=\s*1\s*;", branch):
        missing.append("leg2 desc.rows=1")
    calls = [mm.start() for mm in re.finditer(r"\bgm::imma_qsa_mixed_prep_rN\s*\(", branch)]
    i_leg2 = branch.find("desc.rows = 1")
    if len(calls) < 2 or i_leg2 < 0 or calls[1] < i_leg2:
        missing.append("second gm::imma_qsa_mixed_prep_rN(desc) call after desc.rows=1")
    for pat in SECOND_LEG_PATTERNS:
        if not re.search(pat, branch):
            missing.append(pat)
    return missing


def decomposition_ok(cabi_body: str) -> bool:
    return not decomposition_missing(cabi_body)


def host_guard_rejects_3(host_body: str) -> bool:
    return (
        guard_accepts(host_body, 1) is True
        and guard_accepts(host_body, 2) is True
        and guard_accepts(host_body, 3) is False
    )


def no_kernel3_ok(host_body: str, kernel_segment: str) -> bool:
    if re.search(r"imma_qsa_mixed_prep_rN_kernel\s*<\s*3\s*,", host_body):
        return False
    return static_assert_accepts(kernel_segment, 3) is not True


def caller_allows_3(cuda_src: str) -> bool:
    idx = cuda_src.find("fused_qsa_prep_fn(")
    if idx < 0:
        return False
    region = cuda_src[max(0, idx - 3500):idx]
    compact = re.sub(r"\s+", "", region)
    gate_pats = (
        r"\(n==1\|\|n==2\|\|n==3\)",
        r"\(n>=1&&n<=3\)",
        r"\(n>=1&&n<4\)",
        r"\(1<=n&&n<=3\)",
        r"\(1<=n&&n<4\)",
        r"\(n>0&&n<=3\)",
        r"\(n>0&&n<4\)",
    )
    return any(re.search(p, compact) for p in gate_pats)


# ---------------------------------------------------------------------------
# R3/R4 helpers
# ---------------------------------------------------------------------------

def env_optin_off_ok(body: str) -> bool:
    if "HERD_MUSA_QSA_FUSE_MIXED4_PREP" not in body:
        return False
    if "!enabled" not in body:
        return False
    compact = re.sub(r"\s+", "", body)
    if "returnv&&v[0]=='1';" in compact:
        return True
    # Any unset->true branch flips the default ON: kill it.
    if re.search(r"if\s*\(\s*!v[^)]*\)\s*(?:\{\s*)?return\s+true", body):
        return False
    return "v[0]=='1'" in compact and "returnfalse" in compact.replace("returnfalse", "return false", 1) if False else ("v[0]=='1'" in compact)


def passthrough_ok(cuda_src: str) -> bool:
    idx = cuda_src.find("fused_qsa_prep_fn(")
    if idx < 0:
        return False
    region = re.sub(r"\s+", " ", cuda_src[idx:idx + 2600])
    return "pos, first, n," in region


# ---------------------------------------------------------------------------
# Synthetic controls
# ---------------------------------------------------------------------------

GOOD_GUARD = """
bool herd_imma_qsa_mixed_prep_rN(int rows) noexcept {
    if ((rows < 1 || rows > 3) || wq_n_in != 2048) return false;
    return true;
}
"""
GOOD_GUARD_EQ = """
bool f(const ImmaQsaMixedPrepDesc& d) {
    if ((d.rows != 1 && d.rows != 2 && d.rows != 3) || !d.wq.base) return false;
    return true;
}
"""
OLD_GUARD = """
bool herd_imma_qsa_mixed_prep_rN(int rows) noexcept {
    if ((rows != 1 && rows != 2) || wq_n_in != 2048) return false;
    return true;
}
"""
UNBOUNDED_GUARD = """
bool herd_imma_qsa_mixed_prep_rN(int rows) noexcept {
    if (wq_n_in != 2048) return false;
    return true;
}
"""
LOWER_ONLY_GUARD = """
bool herd_imma_qsa_mixed_prep_rN(int rows) noexcept {
    if (rows < 1) return false;
    return true;
}
"""
GOOD_KERNEL_SEG = """
template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    static_assert(R == 1 || R == 2 || R == 3);
"""
OLD_KERNEL_SEG = """
template <int R, bool USE_HOT, int ROLE, int NBLK>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    static_assert(R == 1 || R == 2);
"""
GOOD_CABI_BODY = """
bool herd_imma_qsa_mixed_prep_rN(int rows, const float* x, float* qg_out, float* q_out, long long pos, long long turn0, const long long* at, void* stream) noexcept {
    if ((rows < 1 || rows > 3) || wq_n_in != 2048) return false;
    if (rows == 3) {
        desc.rows = 2;
        if (!gm::imma_qsa_mixed_prep_rN(desc, stream)) return false;
        desc.rows = 1;
        desc.x = x + size_t(2) * 2048;
        desc.qg_out = qg_out + 16384;
        desc.q_out = q_out + 8192;
        desc.pos = pos + 2;
        desc.turn0 = turn0 + 2;
        desc.at = at ? at + 4 : nullptr;
        return gm::imma_qsa_mixed_prep_rN(desc, stream);
    }
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
}
"""
KERNEL3_DISPATCH = """
bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    if (d.rows == 3) {
        imma_qsa_mixed_prep_rN_kernel<3, true, 0, 4><<<grid_kq, 256, 0, s>>>(args);
    }
    return true;
}
"""
GOOD_CALLER = """
if (qsa_5in1_single_on && saw() && (n >= 1 && n <= 3)) {
    if (fused_qsa_prep_fn(pos, first, n, eps)) { return true; }
}
"""
OLD_CALLER = """
if (qsa_5in1_single_on && saw() && (n == 1 || n == 2)) {
    if (fused_qsa_prep_fn(pos, first, n, eps)) { return true; }
}
"""
LOWER_ONLY_CALLER = """
if (n >= 1) { if (fused_qsa_prep_fn(pos, first, n, eps)) { return true; } }
"""
UPPER_ONLY_CALLER = """
if (n <= 3) { if (fused_qsa_prep_fn(pos, first, n, eps)) { return true; } }
"""
GOOD_ENV = """
static const bool enabled = [] {
    const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
    return v && v[0] == '1';
}();
if (!enabled || !wq_p) return false;
"""
BAD_ENV_DEFAULT_ON = """
static const bool enabled = [] {
    const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
    if (!v || !*v) return true;
    return v[0] == '1';
}();
if (!enabled || !wq_p) return false;
"""


class TestQsaPrepRows3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = strip_comments(SEAMS_CPP.read_text(encoding="utf-8", errors="replace"))
        cls.hip = strip_comments(REPACK_HIP.read_text(encoding="utf-8", errors="replace"))
        cls.cuda = strip_comments(SEAMS_CUDA.read_text(encoding="utf-8", errors="replace"))
        cls.cabi_body = function_body(cls.seams, "bool herd_imma_qsa_mixed_prep_rN(")
        cls.host_body = function_body(
            cls.hip, "bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream)"
        )
        kidx = cls.hip.find("imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d)")
        if kidx < 0:
            raise AssertionError("imma_qsa_mixed_prep_rN_kernel definition not found")
        cls.kernel_segment = cls.hip[max(0, kidx - 400):kidx + 2500]

    # R1 ------------------------------------------------------------------
    def test_r1_cabi_guard_admits_123_rejects_out_of_range(self) -> None:
        self.assertTrue(
            guard_contract_ok(self.cabi_body),
            "R1 RED (C ABI): rows guard must accept 1/2/3 and reject 0/4/5; "
            f"accepts={{r: { {r: guard_accepts(self.cabi_body, r) for r in (0, 1, 2, 3, 4, 5)} }}}",
        )

    def test_r1_host_guard_rejects_3_by_design(self) -> None:
        self.assertTrue(
            host_guard_rejects_3(self.host_body),
            "R1 RED (hip host): host guard must accept desc.rows 1/2 and reject 3 "
            "(host 2+1 decomposition guarantees desc.rows is never 3); "
            f"accepts={{r: { {r: guard_accepts(self.host_body, r) for r in (0, 1, 2, 3, 4, 5)} }}}",
        )

    def test_r1_controls(self) -> None:
        self.assertTrue(guard_contract_ok(GOOD_GUARD), "R1 positive control (range guard) failed")
        self.assertTrue(guard_contract_ok(GOOD_GUARD_EQ), "R1 positive control (eq guard) failed")
        self.assertFalse(guard_contract_ok(OLD_GUARD), "R1 mutant survived: legacy rows!=1&&rows!=2")
        self.assertFalse(guard_contract_ok(UNBOUNDED_GUARD), "R1 mutant survived: unbounded guard")
        self.assertFalse(guard_contract_ok(LOWER_ONLY_GUARD), "R1 mutant survived: lower-bound-only guard")
        widened_host = "bool f(const ImmaQsaMixedPrepDesc& d) { if ((d.rows < 1 || d.rows > 3)) return false; return true; }"
        self.assertTrue(guard_contract_ok(widened_host), "R1 control sanity: widened host guard form evaluates")
        self.assertFalse(host_guard_rejects_3(widened_host), "R1 mutant survived: hip host widened to accept desc.rows==3")

    # R2 ------------------------------------------------------------------
    def test_r2_rows3_host_decomposition_complete(self) -> None:
        missing = decomposition_missing(self.cabi_body)
        self.assertEqual(
            missing, [],
            "R2 RED: rows==3 host 2+1 decomposition incomplete; missing: " + ", ".join(missing),
        )
        self.assertTrue(
            decomposition_ok(self.cabi_body),
            "R2 RED: rows==3 host 2+1 decomposition incomplete",
        )

    def test_r2_no_kernel3_and_host_rejects_3(self) -> None:
        self.assertTrue(
            no_kernel3_ok(self.host_body, self.kernel_segment),
            "R2 RED: hip side must not instantiate kernel<3> (decomposition premise)",
        )
        self.assertTrue(
            static_assert_accepts(self.kernel_segment, 1) is True
            and static_assert_accepts(self.kernel_segment, 2) is True,
            "R2 regression: kernel template must still admit R=1/R=2",
        )
        self.assertTrue(
            host_guard_rejects_3(self.host_body),
            "R2 RED: hip host must reject desc.rows==3 (decomposition premise)",
        )

    def test_r2_caller_gate_admits_n3(self) -> None:
        self.assertTrue(
            caller_allows_3(self.cuda),
            "R2 RED: seams_cuda.cpp fused gate must admit n in [1,3]; "
            "rows==3 cannot reach herd_imma_qsa_mixed_prep_rN",
        )

    def test_r2_controls(self) -> None:
        self.assertTrue(decomposition_ok(GOOD_CABI_BODY), "R2 positive control (decomposition) failed")
        self.assertTrue(no_kernel3_ok(GOOD_CABI_BODY, OLD_KERNEL_SEG), "R2 positive control (no <3>) failed")
        self.assertTrue(caller_allows_3(GOOD_CALLER), "R2 positive control (caller gate) failed")
        mut_no_leg2 = GOOD_CABI_BODY.replace("        return gm::imma_qsa_mixed_prep_rN(desc, stream);\n    }\n    return gm::imma_qsa_mixed_prep_rN(desc, stream);", "        return true;\n    }\n    return gm::imma_qsa_mixed_prep_rN(desc, stream);")
        self.assertFalse(decomposition_ok(mut_no_leg2), "R2 mutant survived: second leg deleted")
        for frag in ("desc.x = x + size_t(2) * 2048;", "desc.qg_out = qg_out + 16384;", "desc.q_out = q_out + 8192;", "desc.pos = pos + 2;", "desc.turn0 = turn0 + 2;", "desc.at = at ? at + 4 : nullptr;"):
            self.assertFalse(
                decomposition_ok(GOOD_CABI_BODY.replace(frag, "")),
                f"R2 mutant survived: second-leg offset deleted: {frag}",
            )
        self.assertFalse(guard_contract_ok(GOOD_CABI_BODY.replace("rows > 3", "rows > 4")), "R2 mutant survived: C ABI upper bound widened to 4")
        self.assertFalse(guard_contract_ok(GOOD_CABI_BODY.replace("(rows < 1 || rows > 3)", "rows != 1 && rows != 2")), "R2 mutant survived: C ABI guard rejects 3 again")
        self.assertFalse(caller_allows_3(OLD_CALLER), "R2 mutant survived: caller gate back to {1,2}")
        self.assertFalse(caller_allows_3(LOWER_ONLY_CALLER), "R2 mutant survived: caller lower bound only (n unbounded above)")
        self.assertFalse(caller_allows_3(UPPER_ONLY_CALLER), "R2 mutant survived: caller upper bound only (n<=0 admitted)")
        self.assertFalse(no_kernel3_ok(KERNEL3_DISPATCH, GOOD_KERNEL_SEG), "R2 mutant survived: kernel<3> instantiated")

    # R3 ------------------------------------------------------------------
    def test_r3_no_regression_optin_and_rows12_dispatch(self) -> None:
        self.assertTrue(
            env_optin_off_ok(self.cabi_body),
            "R3 regression: HERD_MUSA_QSA_FUSE_MIXED4_PREP opt-in default-OFF semantics changed",
        )
        for r in (1, 2):
            self.assertRegex(
                self.host_body,
                rf"imma_qsa_mixed_prep_rN_kernel\s*<\s*{r}\s*,",
                f"R3 regression: rows<{r}> fused launch missing",
            )
        self.assertIn("herd_imma_qsa_mixed_prep_rN", self.cuda)
        self.assertIn("fused_qsa_prep_fn(", self.cuda)

    def test_r3_control_default_flip_killed(self) -> None:
        self.assertTrue(env_optin_off_ok(GOOD_ENV), "R3 positive control failed")
        self.assertFalse(env_optin_off_ok(BAD_ENV_DEFAULT_ON), "R3 mutant survived: default flipped ON")

    # R4 ------------------------------------------------------------------
    def test_r4_callsite_rows_passthrough(self) -> None:
        self.assertTrue(
            passthrough_ok(self.cuda),
            "R4 regression: fused_qsa_prep_fn call must pass variable n as rows (pos, first, n, ...)",
        )

    def test_r4_control_hardcoded_rows_killed(self) -> None:
        mutant = self.cuda.replace("pos, first, n,", "pos, first, 2,", 1)
        # passthrough_ok anchors on the first fused call site; the synthetic
        # mutant is evaluated on a minimal snippet carrying the same shape.
        snippet = "if (fused_qsa_prep_fn( pos, first, 2, e->rms_eps_)) { return true; }"
        good_snippet = "if (fused_qsa_prep_fn( pos, first, n, e->rms_eps_)) { return true; }"
        self.assertTrue(passthrough_ok(good_snippet), "R4 positive control failed")
        self.assertFalse(passthrough_ok(snippet), "R4 mutant survived: rows hardcoded to 2")
        self.assertNotEqual(mutant, self.cuda)


if __name__ == "__main__":
    unittest.main(verbosity=2)
