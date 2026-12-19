#!/usr/bin/env python3
"""静态合同测试：锁住 HERD_MUSA_U3_DENSE_R8_LOGITS 的默认 OFF 与 fail-closed 形状。

被测对象（只读）：
  features/grouped-moe/src/imma_u4_experts.hip
  - 解析函数 imma_musa_u3_dense_r8_logits_enabled() 定义于约第 24591 行（声明约第 22701 行）；
  - 唯一 getenv 直读点约第 24593 行；
  - 唯一消费/发射点约第 24250 行（U3 dense logits 分发）。

语义契约（Wave X19-C）：
  未设 / "" / "0" -> false（默认 OFF）；"1" -> true；其余非法值
  具名 fprintf 到 stderr 后 std::abort()（fail-closed，拒绝猜测）。

范围声明：
  本测试只锁默认与 fail-closed 的源码形状，不声称已验真机。
  该杠杆已实测证伪（FastDF2 head 2.662 -> 4.515 ms，+1.85 ms）并须保持默认
  OFF，结论台账以 AGENTS.md §7.15.4 为准。真机数字不在本测试复核范围内。
  本开关与 U3 experts 主体开关（HERD_MUSA_U3_EXPERTS 等）无关，不得混写；
  本测试不读、不断言任何主体开关的取值或行为。

现场点数基线（写入时对当前 imma_u4_experts.hip 实测，2026-12-17）：
  getenv("HERD_MUSA_U3_DENSE_R8_LOGITS") 共 1 处（解析函数内）；
  变量名字面量共 2 处（上述 getenv 1 处 + 非法值 fprintf 文案 1 处）。
  消费点对解析函数的调用共 1 处（&& 门控形态）。

变异体（内存副本替换，逐个断言评估器判红）：
  M1 DEFAULT_TRUE   —— 缺省分支 return false 改 return true；
  M2 ABORT_DELETED  —— 删除非法值 fprintf + std::abort() 分支；
  M3 ZERO_TRUE      —— "0" 分支 return false 改 return true；
  M4 STRIP_FUNCTION —— 整段删去解析函数（剥离负例，防空转）；
  M5 ONE_UNGUARDED  —— "1" 分支删去 v[1]=='\\0' 单字末尾校验；
  M6 BARE_GETENV    —— 消费点旁路解析函数、裸 getenv 直读。
"""
from __future__ import annotations

import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src" / "imma_u4_experts.hip"

FUNC_DEF = "static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept {"
NEXT_FUNC = "static inline bool imma_musa_u3_lmhead_r8_split4_enabled() noexcept"
# 缺省分支：未设（!v）或空串（v[0]=='\0'）-> false。
DEFAULT_OFF = r"if (!v || v[0] == '\0') return false;"
# "1" 合法分支：含单字符末尾校验 v[1]=='\0'。
ONE_ON = r"if (v[0] == '1' && v[1] == '\0') return true;"
ONE_UNGUARDED = "if (v[0] == '1' && true) return true;"
# "0" 分支 -> false。
ZERO_OFF = r"if (v[0] == '0' && v[1] == '\0') return false;"
# 非法值分支（具名 fprintf + abort），逐字取自现场源码。
INVALID_BRANCH = (
    "        std::fprintf(stderr,\n"
    '                     "[herd-musa] invalid HERD_MUSA_U3_DENSE_R8_LOGITS=\'%s\' "\n'
    '                     "(expected unset, 0, or 1); refusing to guess\\n",\n'
    "                     v);\n"
    "        std::abort();"
)
GETENV_CALL = 'std::getenv("HERD_MUSA_U3_DENSE_R8_LOGITS")'
# 消费点门控原文：rows 5..8 且解析函数为真才选 R8 logits 核。
EMISSION_GATE = (
    "cx.rows >= 5 && cx.rows <= 8 && imma_musa_u3_dense_r8_logits_enabled()"
)
R8_KERNEL = "imma_u3_g256_dense_r8_16row_logits_kernel"
FALLBACK_KERNEL = "imma_u3_g256_dense_rN_prequant_kernel<4>"


def evaluate(text: str) -> list[str]:
    """对源码文本评估全部静态合同；返回失败项清单（空 == 全过）。"""
    failures: list[str] = []

    # --- 核查项 1/2/3：解析函数本体与其分支顺序 ---
    if FUNC_DEF not in text:
        failures.append("解析函数定义缺失: " + FUNC_DEF)
        body = ""
    else:
        start = text.index(FUNC_DEF)
        nxt = text.find(NEXT_FUNC, start)
        body = text[start : nxt if nxt != -1 else len(text)]

    def need(cond: bool, label: str) -> None:
        if not cond:
            failures.append(label)

    need(DEFAULT_OFF in body, "缺省 OFF 分支原文锚缺失（未设/空串 return false）")
    need(ONE_ON in body, '"1" 合法分支原文锚缺失（含 v[1]==\'\\0\' 末尾校验）')
    need(ZERO_OFF in body, '"0" 分支原文锚缺失（return false）')
    need("std::fprintf(stderr," in body, "非法值分支缺具名 std::fprintf(stderr, ...)")
    need(
        "HERD_MUSA_U3_DENSE_R8_LOGITS" in body,
        "非法值 fprintf 须含变量名 HERD_MUSA_U3_DENSE_R8_LOGITS",
    )
    need("std::abort();" in body, "非法值分支缺 std::abort()")
    # 顺序：缺省 -> "1" -> "0" -> fprintf -> abort（语义先后不可调换）。
    if body and all(
        s in body
        for s in (DEFAULT_OFF, ONE_ON, ZERO_OFF, "std::fprintf(stderr,", "std::abort();")
    ):
        order = [
            body.index(s)
            for s in (DEFAULT_OFF, ONE_ON, ZERO_OFF, "std::fprintf(stderr,", "std::abort();")
        ]
        need(order == sorted(order), "分支顺序错乱：须缺省 < \"1\" < \"0\" < fprintf < abort")

    # --- 核查项 4a：不存在绕过解析函数的裸 getenv 直读 ---
    # 基线：该变量 getenv 共 1 处（解析函数内，现场点数 2026-12-17）。
    need(
        text.count(GETENV_CALL) == 1,
        f"该变量 getenv 直读须恰 1 处，实测 {text.count(GETENV_CALL)} 处（含可能的旁路）",
    )

    # --- 核查项 4b：消费点门控与回退路径 ---
    need(text.count(EMISSION_GATE) == 1, "消费点门控原文锚须恰 1 处")
    gate_at = text.find(EMISSION_GATE)
    if gate_at != -1:
        window = text[gate_at : gate_at + 2048]
        need(R8_KERNEL in window, "门控为真须选 R8 logits 核 imma_u3_g256_dense_r8_16row_logits_kernel")
        r8_at = window.find(R8_KERNEL)
        fb_at = window.find(FALLBACK_KERNEL, r8_at + 1) if r8_at != -1 else -1
        need(
            fb_at != -1,
            "门控为假须回退既有路径 imma_u3_g256_dense_rN_prequant_kernel<4>",
        )
    return failures


class U3DenseR8LogitsDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8", errors="replace")

    def test_live_contract_passes(self) -> None:
        failures = evaluate(self.text)
        self.assertEqual([], failures, "live 源码评估失败: %r" % (failures,))

    def _mutant(self, name: str, old: str, new: str) -> str:
        # 作用域限定解析函数体：DEFAULT_OFF/ONE_ON/ZERO_OFF 在全文多处复用，
        # 全文首替换会命中其它开关函数，必须先切片到本函数体再替换拼回。
        start = self.text.index(FUNC_DEF)
        nxt = self.text.find(NEXT_FUNC, start)
        end = nxt if nxt != -1 else len(self.text)
        body = self.text[start:end]
        self.assertIn(old, body, f"{name} 前置原文锚应在解析函数体内命中")
        mutated = self.text[:start] + body.replace(old, new, 1) + self.text[end:]
        self.assertNotEqual(self.text, mutated, f"{name} 变异未改变文本")
        return mutated

    def test_m1_default_true_killed(self) -> None:
        mutated = self._mutant(
            "M1_DEFAULT_TRUE", DEFAULT_OFF, r"if (!v || v[0] == '\0') return true;"
        )
        self.assertTrue(evaluate(mutated), "M1 缺省改 true 后评估器须判红")

    def test_m2_abort_branch_deleted_killed(self) -> None:
        mutated = self._mutant("M2_ABORT_DELETED", INVALID_BRANCH, "        return false;")
        self.assertTrue(evaluate(mutated), "M2 删除非法 abort 分支后评估器须判红")

    def test_m3_zero_true_killed(self) -> None:
        mutated = self._mutant(
            "M3_ZERO_TRUE", ZERO_OFF, r"if (v[0] == '0' && v[1] == '\0') return true;"
        )
        self.assertTrue(evaluate(mutated), 'M3 "0" 分支改 true 后评估器须判红')

    def test_m4_strip_function_killed(self) -> None:
        # 剥离负例：删整段解析函数，评估器须判红（证明评估器非空转）。
        start = self.text.index(FUNC_DEF)
        end = self.text.index(NEXT_FUNC, start)
        mutated = self.text[:start] + self.text[end:]
        self.assertNotIn(FUNC_DEF, mutated)
        self.assertTrue(evaluate(mutated), "M4 删解析函数后评估器须判红")

    def test_m5_one_unguarded_killed(self) -> None:
        mutated = self._mutant("M5_ONE_UNGUARDED", ONE_ON, ONE_UNGUARDED)
        self.assertTrue(evaluate(mutated), 'M5 "1" 删末尾校验后评估器须判红')

    def test_m6_bare_getenv_killed(self) -> None:
        # 旁路：消费点直接 getenv 同名变量，评估器须因直读计数 !=1 判红。
        # 消费点不在解析函数体内，故此处用全文替换（门控原文全文恰 1 处）。
        self.assertEqual(1, self.text.count(EMISSION_GATE))
        mutated = self.text.replace(
            EMISSION_GATE,
            EMISSION_GATE + ' || std::getenv("HERD_MUSA_U3_DENSE_R8_LOGITS")',
            1,
        )
        self.assertNotEqual(self.text, mutated)
        self.assertTrue(evaluate(mutated), "M6 裸 getenv 旁路后评估器须判红")


if __name__ == "__main__":
    unittest.main(verbosity=2)
