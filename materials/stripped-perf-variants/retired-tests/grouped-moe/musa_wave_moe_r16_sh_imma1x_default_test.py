#!/usr/bin/env python3
"""Wave X41-C1 静态合同: HERD_MUSA_MOE_R16_SH_IMMA1X 默认 OFF + fail-closed。

静态合同只锁默认与 fail-closed 形状；该开关的真机净收益与最终默认判定以
AGENTS.md §7.17 台账为准，本测试不声称已验真机或已转正。

被测源码(只读): features/grouped-moe/src/imma_u4_experts.hip
  - 解析函数 imma_musa_moe_r16_sh_imma1x_enabled() 现场行 14263-14275
    (static inline bool ... noexcept; 内部 static const bool on = lambda)。
  - 未设/""/"0" -> false: `if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;`
  - "1" -> true: `if (v[0] == '1' && v[1] == '\\0') return true;`
  - 非法值: 具名 std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_MOE_R16_SH_IMMA1X=...")
            + std::abort()。
  - 消费门控 imma_try_launch_moe_dedup_subr4_r16 内 use_sh_imma1x (现场 14320-14324):
        imma_musa_moe_r16_sh_imma1x_enabled() &&
        run_sh_gu && append_sh &&
        (info.n_embd & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u;
    即五项前置: 解析开关为真 && run_sh_gu && append_sh &&
    n_embd 16 对齐 && cx.x_u32 16B 对齐; use_sh_imma1x 为真时走 1x Shared
    IMMA 路径 (14334 GU / 14392 DOWN), 否则 fused_sh_gu/fused_sh_dn 回退
    既有 fused Shared 路径 (14328-14329)。
  - 计数基线(全文限 imma_u4_experts.hip, 2026-12-17 现场):
        getenv("HERD_MUSA_MOE_R16_SH_IMMA1X") == 1  (仅解析函数内, 行14265)
        imma_musa_moe_r16_sh_imma1x_enabled 出现 == 2 (定义14263 + 门控14321)
        HERD_MUSA_MOE_R16_SH_IMMA1X 字符串出现 == 2 (getenv + fprintf 诊断)
    不存在绕过解析函数的裸 getenv 直读。

去重结论(2026-12-17): musa_wave_x41_u4_subr4_4c_test.py 已断言缺省 false
(R3_ENV_SH1X, default_false=True, 行418) 且含删 abort 变异体 DM09_ENV_SH_IMMA1X_NO_ABORT
(行2149), 但其翻转缺省变异体 DM08_ENV_DN1P_DEFAULT_TRUE (行2140-2144) 仅作用于
DN1P 解析函数, 无 SH_IMMA1X 对应翻转变异体; 且其缺省锚为宽松正则, 未锁
"0" 与 "" 同分支逐字形态/单字符末尾校验/裸 getenv 计数。本测试补齐该窄合同,
不重复 DN1P/SUBR4 主体范围。

变异体(内存副本替换, 作用域限解析函数切片, 逐个须被评估器判红):
  M01_DEFAULT_TRUE: 缺省/零值分支 return false -> return true
  M02_NO_ABORT:     删 std::abort(); 分支 (改为 return false;)
  M03_ZERO_TRUE:    "0" 分支条件删除 (空值分支只剩 !v || v[0]=='\\0')
  M04_STRIP_FN:     剥离负例, 整段删除解析函数 -> 评估器判红(非空转)
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "features/grouped-moe/src/imma_u4_experts.hip"
ENV_VAR = "HERD_MUSA_MOE_R16_SH_IMMA1X"
FN_NAME = "imma_musa_moe_r16_sh_imma1x_enabled"
Callee = "imma_try_launch_moe_dedup_subr4_r16"

# 逐字锚(现场复核, 行14263-14275 切片内须命中)
ANCHOR_SIG = "static inline bool imma_musa_moe_r16_sh_imma1x_enabled() noexcept {"
ANCHOR_DEFAULT = r"if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;"
ANCHOR_ONE = r"if (v[0] == '1' && v[1] == '\0') return true;"
ANCHOR_FPRINTF_HEAD = 'std::fprintf(stderr,'
ANCHOR_INVALID = "[herd-musa] invalid HERD_MUSA_MOE_R16_SH_IMMA1X='%s' "
ANCHOR_ABORT = "std::abort();"
ANCHOR_GETENV = 'const char* v = std::getenv("HERD_MUSA_MOE_R16_SH_IMMA1X");'

# 消费门控锚(现场复核, 行14320-14324)
ANCHOR_USE_GATE = "const bool use_sh_imma1x ="
ANCHOR_USE_FN = "imma_musa_moe_r16_sh_imma1x_enabled() &&"
ANCHOR_USE_RUN_SH_GU = "run_sh_gu && append_sh &&"
ANCHOR_USE_EMBD_ALIGN = "(info.n_embd & 15) == 0 &&"
ANCHOR_USE_X_ALIGN = "(reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u;"
ANCHOR_FUSED_GU = "const bool fused_sh_gu = run_sh_gu && !use_sh_imma1x;"
ANCHOR_FUSED_DN = "const bool fused_sh_dn = append_sh && !use_sh_imma1x;"
ANCHOR_IF_GU = "if (use_sh_imma1x) {"
ANCHOR_SH_GU_KERNEL = "imma_u4_shared_gate_up_swiglu_kernel<false, 2>"

# 计数基线(全文)
BASELINE_GETENV_VAR = 1
BASELINE_FN_OCCURRENCES = 2
BASELINE_ENV_STRING = 2


def _matching(s: str, open_idx: int, o: str = "{", c: str = "}") -> int:
    depth = 0
    in_str = in_chr = in_line = in_blk = esc = False
    i = open_idx
    while i < len(s):
        ch = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if in_line:
            if ch == "\n":
                in_line = False
        elif in_blk:
            if ch == "*" and nxt == "/":
                in_blk = False
                i += 1
        elif in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif in_chr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "'":
                in_chr = False
        else:
            if ch == '"' :
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "/" and nxt == "/":
                in_line = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_blk = True
                i += 1
            elif ch == o:
                depth += 1
            elif ch == c:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    raise AssertionError("unbalanced braces")


def extract_fn_slice(text: str, fn_name: str) -> str | None:
    """提取 fn_name 定义切片(签名行首至匹配闭合)。"""
    m = re.search(rf"\b{re.escape(fn_name)}\s*\(", text)
    if m is None:
        return None
    ob = text.find("{", m.end())
    if ob < 0:
        return None
    cb = _matching(text, ob)
    line_start = text.rfind("\n", 0, m.start()) + 1
    return text[line_start: cb + 1]


class ShImma1xStaticAudit:
    """评估器: 对解析函数切片 + 门控文本跑静态检查, 返回错误码列表。"""

    def __init__(self) -> None:
        self.text = SRC.read_text(encoding="utf-8")
        self.fn = extract_fn_slice(self.text, FN_NAME)
        self.gate_txt = self._gate_slice()

    def _gate_slice(self) -> str:
        fn = extract_fn_slice(self.text, Callee)
        return fn or ""

    def evaluate(self, fn_slice: str | None, *, check_counts: bool = True) -> list[str]:
        errs: list[str] = []
        if fn_slice is None or not fn_slice.strip():
            return ["SH1X_FN_MISSING"]
        if ANCHOR_SIG not in fn_slice:
            errs.append("SH1X_SIG_ANCHOR_MISSING")
        if ANCHOR_GETENV not in fn_slice:
            errs.append("SH1X_GETENV_ANCHOR_MISSING")
        if ANCHOR_DEFAULT not in fn_slice:
            errs.append("SH1X_DEFAULT_BRANCH_MISSING")
        if ANCHOR_ONE not in fn_slice:
            errs.append("SH1X_ONE_BRANCH_MISSING")
        if ANCHOR_FPRINTF_HEAD not in fn_slice or ANCHOR_INVALID not in fn_slice:
            errs.append("SH1X_INVALID_FPRINTF_MISSING")
        if ENV_VAR not in fn_slice:
            errs.append("SH1X_INVALID_NAME_MISSING")
        if ANCHOR_ABORT not in fn_slice:
            errs.append("SH1X_ABORT_MISSING")
        # fail-closed 顺序: fprintf 具名诊断须在 abort 之前
        fi = fn_slice.find(ANCHOR_INVALID)
        ai = fn_slice.find(ANCHOR_ABORT)
        if fi >= 0 and ai >= 0 and ai < fi:
            errs.append("SH1X_ABORT_BEFORE_DIAGNOSTIC")
        # 默认 OFF 形状: 解析函数内首个 return 须为 false(缺省/零值), 不得默认 true
        first_ret = re.search(r"return\s+(true|false)\s*;", fn_slice)
        if first_ret is None or first_ret.group(1) != "false":
            errs.append("SH1X_DEFAULT_NOT_FALSE")
        if check_counts:
            errs.extend(self._count_errs())
            errs.extend(self._gate_errs())
        return errs

    def _count_errs(self) -> list[str]:
        errs: list[str] = []
        n_getenv = self.text.count(f'getenv("{ENV_VAR}")')
        if n_getenv != BASELINE_GETENV_VAR:
            errs.append(f"SH1X_GETENV_COUNT={n_getenv}!=1_BARE_GETENV")
        n_fn = self.text.count(FN_NAME)
        if n_fn != BASELINE_FN_OCCURRENCES:
            errs.append(f"SH1X_FN_COUNT={n_fn}!=2")
        n_env = self.text.count(ENV_VAR)
        if n_env != BASELINE_ENV_STRING:
            errs.append(f"SH1X_ENV_STRING_COUNT={n_env}!=2")
        return errs

    def _gate_errs(self) -> list[str]:
        errs: list[str] = []
        g = self.gate_txt
        if not g:
            return ["SH1X_GATE_FN_MISSING"]
        for anchor, code in (
            (ANCHOR_USE_GATE, "SH1X_USE_GATE_MISSING"),
            (ANCHOR_USE_FN, "SH1X_GATE_FN_NOT_CONDITION"),
            (ANCHOR_USE_RUN_SH_GU, "SH1X_GATE_RUN_APPEND_MISSING"),
            (ANCHOR_USE_EMBD_ALIGN, "SH1X_GATE_EMBD_ALIGN_MISSING"),
            (ANCHOR_USE_X_ALIGN, "SH1X_GATE_X_ALIGN_MISSING"),
            (ANCHOR_FUSED_GU, "SH1X_FUSED_GU_FALLBACK_MISSING"),
            (ANCHOR_FUSED_DN, "SH1X_FUSED_DN_FALLBACK_MISSING"),
            (ANCHOR_SH_GU_KERNEL, "SH1X_SH_GU_KERNEL_MISSING"),
        ):
            if anchor not in g:
                errs.append(code)
        if g.count(ANCHOR_IF_GU) < 1:
            errs.append("SH1X_IF_USE_GATE_MISSING")
        # 门控文本内不得绕过解析函数裸读该 env
        if f'getenv("{ENV_VAR}")' in g:
            errs.append("SH1X_GATE_BARE_GETENV")
        return errs


def _mutate_fn(src_fn: str, kind: str) -> str:
    if kind == "M01_DEFAULT_TRUE":
        out, n = re.subn(re.escape(ANCHOR_DEFAULT),
                         ANCHOR_DEFAULT.replace("return false;", "return true;"), src_fn, count=1)
        assert n == 1, "M01 anchor miss"
        return out
    if kind == "M02_NO_ABORT":
        out, n = re.subn(re.escape(ANCHOR_ABORT), "return false;", src_fn, count=1)
        assert n == 1, "M02 anchor miss"
        return out
    if kind == "M03_ZERO_TRUE":
        # 删 "0" 分支: 缺省行只保留空值判定 -> "0" 将落入非法 abort 分支,
        # 合同以逐字锚判红; 同时改写为 return true 形态覆盖任务表述。
        victim = r"if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;"
        repl = r"if (!v || v[0] == '\0') return false;"
        out, n = re.subn(re.escape(victim), repl, src_fn, count=1)
        assert n == 1, "M03 anchor miss"
        return out
    raise AssertionError(kind)


class TestShImma1xDefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = ShImma1xStaticAudit()
        cls.src_fn = cls.audit.fn or ""

    def test_01_parser_fn_present_and_default_false(self) -> None:
        self.assertIsNotNone(self.audit.fn, f"{FN_NAME}() missing in imma_u4_experts.hip")
        self.assertIn(ANCHOR_SIG, self.src_fn)
        self.assertIn(ANCHOR_DEFAULT, self.src_fn)
        errs = self.audit.evaluate(self.audit.fn)
        bad = [e for e in errs if "DEFAULT" in e or "FN_MISSING" in e or "SIG" in e]
        self.assertEqual([], bad, f"default-off contract broken: {errs}")

    def test_02_one_branch_legal(self) -> None:
        self.assertIn(ANCHOR_ONE, self.src_fn)
        self.assertIn(r"v[1] == '\0'", self.src_fn)

    def test_03_invalid_fprintf_and_abort(self) -> None:
        self.assertIn(ANCHOR_FPRINTF_HEAD, self.src_fn)
        self.assertIn(ANCHOR_INVALID, self.src_fn)
        self.assertIn(ENV_VAR, self.src_fn)
        self.assertIn(ANCHOR_ABORT, self.src_fn)
        fi = self.src_fn.find(ANCHOR_FPRINTF_HEAD)
        ai = self.src_fn.find(ANCHOR_ABORT)
        self.assertGreaterEqual(fi, 0)
        self.assertGreater(ai, fi, "abort must follow named fprintf diagnostic")

    def test_04_gate_and_bare_getenv_counts(self) -> None:
        errs = self.audit.evaluate(self.audit.fn)
        self.assertEqual([], errs, f"gate/count contract broken: {errs}")
        self.assertEqual(BASELINE_GETENV_VAR, self.audit.text.count(f'getenv("{ENV_VAR}")'))
        self.assertEqual(BASELINE_FN_OCCURRENCES, self.audit.text.count(FN_NAME))
        self.assertEqual(BASELINE_ENV_STRING, self.audit.text.count(ENV_VAR))
        self.assertIn(ANCHOR_USE_FN, self.audit.gate_txt)

    def test_05_mutants_killed(self) -> None:
        self.assertEqual([], self.audit.evaluate(self.audit.fn, check_counts=False))
        expect_codes = {
            "M01_DEFAULT_TRUE": "SH1X_DEFAULT_BRANCH_MISSING",
            "M02_NO_ABORT": "SH1X_ABORT_MISSING",
            "M03_ZERO_TRUE": "SH1X_DEFAULT_BRANCH_MISSING",
        }
        for kind, code in expect_codes.items():
            with self.subTest(mutant=kind):
                mutated = _mutate_fn(self.src_fn, kind)
                errs = self.audit.evaluate(mutated, check_counts=False)
                self.assertIn(code, errs, f"{kind} not killed: {errs}")
                self.assertTrue(errs, f"{kind} empty verdict (vacuous)")

    def test_06_strip_fn_negative(self) -> None:
        errs = self.audit.evaluate(None, check_counts=False)
        self.assertEqual(["SH1X_FN_MISSING"], errs)
        stripped = self.audit.text.replace(self.src_fn, "", 1)
        self.assertNotIn(ANCHOR_SIG, stripped)
        # 调用点同名调用仍在, 提取器会取到门控片段; 其签名锚缺失须判红
        errs2 = self.audit.evaluate(extract_fn_slice(stripped, FN_NAME), check_counts=False)
        self.assertTrue(errs2, "strip negative control vacuous")
        self.assertIn("SH1X_SIG_ANCHOR_MISSING", errs2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
