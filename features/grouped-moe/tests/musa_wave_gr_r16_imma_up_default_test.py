#!/usr/bin/env python3
"""Wave X38-3/X39-1 对抗性静态合同：GR R16 IMMA up 开关默认 OFF 且 fail-closed。

被测源码（只读）：features/grouped-moe/src/imma_repack.hip
  - 解析函数 musa_gr_r16_imma_up_enabled()，现场锚点 :17876 起
    （签名 :17876，getenv :17877，缺省分支 :17878，'1'->true :17879，
     '0'->false :17880，具名 fprintf :17881-17883，std::abort() :17884）。
  - 消费点 :18904-18905 以 musa_gr_r16_imma_up_enabled() 为门选择
    imma_gr_up_gate_mean_imma_r16_kernel，else 回退 256T 2-half 路径
    imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel。

有序需求（CCT）：
  R1 缺省 OFF：函数存在；未设/空 -> return false 逐字锚命中。
  R2 合法值：'1'（v[1]=='\\0' 末尾校验）-> true；'0'（同末尾校验）-> false。
  R3 fail-closed：非法值具名 fprintf（含变量名 HERD_MUSA_GR_R16_IMMA_UP）
     后紧跟 std::abort()，且四分支在函数体内按 默认<'1'<'0'<fprintf<abort 顺序。
  R4 消费门控与无绕过：up 发射点以解析函数为条件选 IMMA up 核、
     else-if 回退既有 256T 2-half up；全文件 getenv("HERD_MUSA_GR_R16_IMMA_UP")
     基线 = 1 处（现场点数，仅解析函数 :17877），解析函数调用点基线 = 1 处
     调用（另 1 处为定义本身），IMMA up 核发射基线 = 2（<true>/<false>）。
  R5 变异体（内存副本替换，逐个须判红）：缺省改 true、删 fprintf+abort 分支、
     '0' 分支改 true、剥离整个解析函数（负例非空转）、裸 getenv 绕过门控。

范围声明：本测试是静态合同，只锁默认与 fail-closed 形状。端到端隔离结论
（-0.98 tok/s、beat -0.228ms 待 QSA_FP16_KV=0 终验定默认）以 AGENTS.md
§7.15/§7.17 台账为准；本测试不声称已验真机或已定默认终局。
GR_R16_IMMA_DOWN 默认 ON 不在本域（另有合同域，文件互斥）。
"""
import pathlib
import unittest
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

FN_SIG = "static inline bool musa_gr_r16_imma_up_enabled() noexcept {"
ENV_VAR = "HERD_MUSA_GR_R16_IMMA_UP"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_GR_R16_IMMA_UP")'
DEFAULT_ANCHOR = r"if (!v || v[0] == '\0') return false;"
ONE_ANCHOR = r"if (v[0] == '1' && v[1] == '\0') return true;"
ZERO_ANCHOR = r"if (v[0] == '0' && v[1] == '\0') return false;"
FATAL_ANCHOR = "invalid HERD_MUSA_GR_R16_IMMA_UP='"
ABORT_ANCHOR = "std::abort();"
# 现场点数基线（2026-12-17 复核 imma_repack.hip）：该变量 getenv 全文恰 1 处。
GETENV_BASELINE = 1
CALL_BASELINE = 2  # 定义 1 处 + 调用 1 处（:18905）
IMMA_UP_LAUNCH_BASELINE = 2  # <true>/<false> 各 1


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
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
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def fn_slice(clean: str) -> str:
    s = clean.find(FN_SIG)
    if s == -1:
        return ""
    e = clean.find("\n}\n", s)
    return clean[s:] if e == -1 else clean[s : e + 3]


def evaluate(clean: str) -> List[Tuple[str, str]]:
    """纯评估器：对一份（可变异的）源码副本返回 (规则ID, 消息) 错误表。"""
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    fn = fn_slice(clean)
    if not fn:
        add("R1_FN_MISSING", f"解析函数签名缺失: {FN_SIG}")
    else:
        if GETENV_ANCHOR not in fn:
            add("R1_GETENV", f"解析函数须含 {GETENV_ANCHOR}")
        if DEFAULT_ANCHOR not in fn:
            add("R1_DEFAULT_FALSE", f"缺省 OFF 锚缺失/被改: {DEFAULT_ANCHOR}")
        if ONE_ANCHOR not in fn:
            add("R2_ONE_TRUE", f"'1'->true（含 v[1]=='\\0' 校验）锚缺失: {ONE_ANCHOR}")
        if ZERO_ANCHOR not in fn:
            add("R2_ZERO_FALSE", f"'0'->false（含 v[1]=='\\0' 校验）锚缺失: {ZERO_ANCHOR}")
        if "std::fprintf(stderr," not in fn or FATAL_ANCHOR not in fn:
            add("R3_FPRINTF_NAMED", "非法值须具名 fprintf(stderr) 且消息含 HERD_MUSA_GR_R16_IMMA_UP")
        if ABORT_ANCHOR not in fn:
            add("R3_ABORT", "非法值分支须含 std::abort()")
        anchors = [DEFAULT_ANCHOR, ONE_ANCHOR, ZERO_ANCHOR, FATAL_ANCHOR, ABORT_ANCHOR]
        pos = [fn.find(a) for a in anchors]
        if all(p >= 0 for p in pos) and pos != sorted(pos):
            add("R3_ORDER", f"函数内分支顺序须 默认<'1'<'0'<fprintf<abort，实测偏移 {pos}")

    # R4 消费门控：return 位置序 门控 < IMMA up 发射 < else-if 回退 < 256T 2-half 核
    gate_pos = clean.find("musa_gr_r16_imma_up_enabled()) {")
    if gate_pos == -1:
        add("R4_GATE_MISSING", "up 发射点未以 musa_gr_r16_imma_up_enabled() 为门控条件")
    imma_true = clean.find("imma_gr_up_gate_mean_imma_r16_kernel<true><<<128u, 128, 0, s>>>")
    imma_false = clean.find("imma_gr_up_gate_mean_imma_r16_kernel<false><<<128u, 128, 0, s>>>")
    if imma_true == -1 or imma_false == -1:
        add("R4_IMMA_LAUNCH", "IMMA up 核 <true>/<false> 发射（128u,128）缺失")
    fallback_pos = clean.find("} else if (gr_r16_2half_grid) {", gate_pos if gate_pos >= 0 else 0)
    grid_pos = clean.find(
        "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel",
        fallback_pos if fallback_pos >= 0 else 0,
    )
    if fallback_pos == -1 or grid_pos == -1:
        add("R4_FALLBACK_MISSING", "else-if gr_r16_2half_grid 回退或 256T 2-half grid 核缺失")
    if gate_pos >= 0 and imma_true >= 0 and fallback_pos >= 0 and grid_pos >= 0:
        if not (gate_pos < imma_true < fallback_pos < grid_pos):
            add(
                "R4_ORDER",
                f"门控序须 gate<IMMA-up<fallback<2half-grid，实测 {gate_pos},{imma_true},{fallback_pos},{grid_pos}",
            )
    if gate_pos >= 0:
        seg = clean[max(0, gate_pos - 220) : gate_pos]
        if "!w_up.is_u4" not in seg or "& 15u" not in seg:
            add("R4_GATE_GUARDS", "门控条件须保留 !w_up.is_u4 与 lo_u32 16B 对齐卫")
    n_imma_launch = clean.count("imma_gr_up_gate_mean_imma_r16_kernel<")
    if n_imma_launch > 0 and n_imma_launch != IMMA_UP_LAUNCH_BASELINE:
        add("R4_IMMA_COUNT", f"IMMA up 核发射模板实例基线 {IMMA_UP_LAUNCH_BASELINE}，实测 {n_imma_launch}")

    # R4 无绕过：裸 getenv 直读基线
    n_getenv = clean.count(GETENV_ANCHOR)
    if n_getenv != GETENV_BASELINE:
        add("R4_BYPASS_GETENV", f"getenv('{ENV_VAR}') 基线 {GETENV_BASELINE} 处，实测 {n_getenv} 处")
    n_call = clean.count("musa_gr_r16_imma_up_enabled()")
    if n_call != CALL_BASELINE:
        add("R4_CALL_COUNT", f"解析函数出现基线 {CALL_BASELINE}（定义+1调用），实测 {n_call}")
    return errs


def replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"变异锚缺失（现场已漂移）: {old!r}")
    return src.replace(old, new, 1)


FATAL_BLOCK = (
    "    std::fprintf(stderr,\n"
    r"""                 "[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_IMMA_UP='%s' (expected unset, 0, or 1)\n","""
    "\n                 v);\n"
    "    std::abort();"
)


def morph_in_fn(clean: str, fn_new: str) -> str:
    s = clean.find(FN_SIG)
    e = clean.find("\n}\n", s)
    if s == -1 or e == -1:
        raise AssertionError("变异锚缺失：解析函数切片不存在")
    return clean[:s] + fn_new + clean[e + 3 :]


def mutant_default_true(clean: str) -> str:
    # 同形锚在全文多开关出现，须限定在目标函数切片内替换（否则误杀别处开关）。
    return morph_in_fn(clean, replace_once(fn_slice(clean), DEFAULT_ANCHOR, r"if (!v || v[0] == '\0') return true;"))


def mutant_delete_abort(clean: str) -> str:
    return morph_in_fn(clean, replace_once(fn_slice(clean), FATAL_BLOCK, "    return false;"))


def mutant_zero_true(clean: str) -> str:
    return morph_in_fn(clean, replace_once(fn_slice(clean), ZERO_ANCHOR, r"if (v[0] == '0' && v[1] == '\0') return true;"))


def mutant_strip_fn(clean: str) -> str:
    s = clean.find(FN_SIG)
    if s == -1:
        raise AssertionError("剥离负例锚缺失：解析函数签名不存在")
    e = clean.find("\n}\n", s)
    if e == -1:
        raise AssertionError("剥离负例锚缺失：解析函数收尾不存在")
    return clean[:s] + clean[e + 3 :]


def mutant_bypass_getenv(clean: str) -> str:
    return replace_once(
        clean,
        "musa_gr_r16_imma_up_enabled()) {",
        'std::getenv("HERD_MUSA_GR_R16_IMMA_UP")) {',
    )


class GrR16ImmaUpDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP_SRC.read_text(encoding="utf-8", errors="strict")
        cls.clean = strip_comments(cls.raw)
        cls.errs = evaluate(cls.clean)

    def assert_has(self, rid: str) -> None:
        self.assertIn(rid, [r for r, _ in self.errs], f"规则 {rid} 须命中，实测 {self.errs}")

    def test_r1_fn_and_default_false(self) -> None:
        self.assertNotIn("R1_FN_MISSING", [r for r, _ in self.errs])
        self.assertNotIn("R1_GETENV", [r for r, _ in self.errs])
        self.assertNotIn("R1_DEFAULT_FALSE", [r for r, _ in self.errs])
        self.assertIn(DEFAULT_ANCHOR, fn_slice(self.clean))

    def test_r2_legal_values(self) -> None:
        fn = fn_slice(self.clean)
        self.assertIn(ONE_ANCHOR, fn)
        self.assertIn(ZERO_ANCHOR, fn)
        self.assertNotIn("R2_ONE_TRUE", [r for r, _ in self.errs])
        self.assertNotIn("R2_ZERO_FALSE", [r for r, _ in self.errs])

    def test_r3_fprintf_abort_and_order(self) -> None:
        self.assertNotIn("R3_FPRINTF_NAMED", [r for r, _ in self.errs])
        self.assertNotIn("R3_ABORT", [r for r, _ in self.errs])
        self.assertNotIn("R3_ORDER", [r for r, _ in self.errs])

    def test_r4_consumption_gate_and_fallback(self) -> None:
        for rid in ("R4_GATE_MISSING", "R4_IMMA_LAUNCH", "R4_FALLBACK_MISSING", "R4_ORDER", "R4_GATE_GUARDS", "R4_IMMA_COUNT"):
            self.assertNotIn(rid, [r for r, _ in self.errs], f"{rid} 不应命中: {self.errs}")

    def test_r4_no_bypass_baseline(self) -> None:
        self.assertEqual(self.clean.count(GETENV_ANCHOR), GETENV_BASELINE)
        self.assertEqual(self.clean.count("musa_gr_r16_imma_up_enabled()"), CALL_BASELINE)
        self.assertNotIn("R4_BYPASS_GETENV", [r for r, _ in self.errs])
        self.assertNotIn("R4_CALL_COUNT", [r for r, _ in self.errs])

    def test_r5_mutants_killed(self) -> None:
        self.assertEqual(self.errs, [], f"活源码须全绿（非空转前提）: {self.errs}")
        cases = [
            ("M1_DEFAULT_TRUE", mutant_default_true, {"R1_DEFAULT_FALSE"}),
            ("M2_DELETE_ABORT", mutant_delete_abort, {"R3_FPRINTF_NAMED", "R3_ABORT"}),
            ("M3_ZERO_TRUE", mutant_zero_true, {"R2_ZERO_FALSE"}),
            ("M5_BYPASS_GETENV", mutant_bypass_getenv, {"R4_BYPASS_GETENV", "R4_CALL_COUNT"}),
        ]
        for name, morph, expect in cases:
            with self.subTest(mutant=name):
                got = {r for r, _ in evaluate(morph(self.clean))}
                self.assertTrue(got & expect, f"{name} 未被杀：期望命中 {expect}，实测 {sorted(got)}")

    def test_r5_stripped_negative_nonvacuous(self) -> None:
        self.assertEqual(self.errs, [], f"活源码须全绿: {self.errs}")
        got = evaluate(mutant_strip_fn(self.clean))
        self.assertTrue(got, "剥离解析函数后评估器须判红（非空转）")
        self.assertIn("R1_FN_MISSING", [r for r, _ in got])


if __name__ == "__main__":
    unittest.main(verbosity=2)
