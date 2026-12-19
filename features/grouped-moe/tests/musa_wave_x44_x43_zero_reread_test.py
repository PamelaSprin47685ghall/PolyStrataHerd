#!/usr/bin/env python3
"""Wave X44 独立对抗静态合同 (RED): Wave X43 PerHead128 IMMA WO 核零重读重构。

被测对象 (现场复核, features/grouped-moe/src/imma_u4_experts.hip):
  - 核 imma_u4_c64_perhead128_souter_imma_n8_kernel<R> (:23564 起, 128T)
    当前缺陷形态: 第二基址 wseg_row (:23584) + 每 kt 对 wrow[j] 重读 4xuint4
    并跑 32 次 __dp4a(..., 0x01010101u, wsum) 自行求段行 nibble 和,
    ELF V=74-76 越过 64/48 悬崖且权重读流量翻倍。
  - 完工形态 (本测试锁定): 单基址 wp 复用已在寄存器的八个 nibble 平面字
    w0e/w0o/w1e/w1o/w2e/w2o/w3e/w3o, 以 7 次字节加合成段行和 (w_sum8 类符号,
    命名待 DevOps 落地, 本测试用宽松形状识别并在交付中标注), 再以恰 1 次
    imma_u8_m16n8k16 广播调用 (既有原语 :41, 一侧操作数为段行和或
    0x01010101u 全一向量) 横向求和; 核内 __dp4a 计数须为 0。
  - 开关 HERD_MUSA_WO_PERHEAD128_IMMA (解析 :4807 起): 默认 OFF
    (unset/""/"0"->false, "1"->true, 其余具名 fprintf + std::abort fail-closed),
    精确 getenv 全文件 1 次, 解析函数名全文件 2 次 (定义+消费点)。
    完整语义表由既有 musa_wave_x43_wo_perhead128_imma_default_test.py 锁定,
    本测试只锁与零重读重构的交叉不变量, 不得与之冲突。

分工与边界: 本域只新建本测试并只读复跑 DF2 双测记录现状; 不编辑任何
src 文件, 不编辑既有 X43/DF2 测试, 不连远端, 不派子域。
静态合同只锁源码形状, 不验真机; VGPR<=48 须远端 ELF 复核, 本测试只留
__launch_bounds__(128, 4) 锚不冒充 ELF 结论。
"""

from __future__ import annotations

import pathlib
import re
import unittest
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
KERNEL = "imma_u4_c64_perhead128_souter_imma_n8_kernel"
PARSE_FN = "imma_musa_wo_perhead128_imma_enabled"
CONSUMER_FN = "imma_u4_dense_decode_perhead128"
ENV_KEY = "HERD_MUSA_WO_PERHEAD128_IMMA"
IMMA_PRIMITIVE = "imma_u8_m16n8k16"

PLANE_WORDS = ("w0e", "w0o", "w1e", "w1o", "w2e", "w2o", "w3e", "w3o")
# 段行和合成结果符号的宽松形状 (现存 API 无 w_sum8, 待 DevOps 命名落地):
WSUM8_RE = re.compile(r"\bw_?su(?:m8|m_8|8)\b|\bwsum_kt\b|\bwsu8\b|\bw_sum_kt\b")
DEFAULT_ANCHOR = "if (!v || !v[0] || (v[0] == '0' && v[1] == '\\0')) return false;"
ONE_ANCHOR = "if (v[0] == '1' && v[1] == '\\0') return true;"


# =============================================================================
# 源码切片工具 (自包含轻量版: 掩码注释/字符串后大括号匹配)
# =============================================================================

def mask_source(src: str) -> str:
    """等长掩码: 注释与字符串/字符字面量一律空格化 (供大括号匹配定位)。"""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\":
                    out[i] = " "
                    if i + 1 < n:
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == q:
                    out[i] = " "
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def blank_comments(src: str) -> str:
    """等长去注释但保留字符串/字符字面量 (供逐字锚断言; 与 mask_source 等长对齐)。

    注意: 字面量内的花括号会干扰大括号匹配, 故函数体定位仍走 mask_source;
    本函数只供开关锚点与计数断言 (解析函数格式串内无花括号)。
    """
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, oc: str = "{", cc: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == oc:
            depth += 1
        elif src[i] == cc:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_body(masked: str, name: str) -> str:
    """提取 name(...) 定义切片 (含紧邻其前的属性/声明行); 找不到返回空串。

    切片起点向前吞并连续的 template/__global__/__device__/__launch_bounds__/
    inline/static 行, 以便 launch_bounds 断言与函数体同域审计。
    """
    m = re.search(r"\b" + re.escape(name) + r"\s*\(", masked)
    if not m:
        return ""
    paren = masked.find("(", m.start())
    pclose = find_matching(masked, paren, "(", ")")
    if pclose < 0:
        return ""
    brace = masked.find("{", pclose)
    if brace < 0:
        return ""
    bend = find_matching(masked, brace, "{", "}")
    if bend < 0:
        return ""
    start = masked.rfind("\n", 0, m.start()) + 1
    while start > 0:
        prev_end = start - 1
        prev_start = masked.rfind("\n", 0, prev_end) + 1
        prev_line = masked[prev_start:prev_end].strip()
        if prev_line.startswith(("template", "__global__", "__device__",
                                 "__launch_bounds__", "inline", "static",
                                 "__forceinline__")):
            start = prev_start
            continue
        break
    return masked[start : bend + 1]


def iter_statements(body: str) -> List[str]:
    """以 ; 切语句 (已掩码字符串, 不含字符串内分号风险)。"""
    return [s.strip() for s in body.split(";") if s.strip()]


# =============================================================================
# 审计器: 输入核函数体文本, 返回命中的规则 ID; 空列表 = 零重读完工形态
# =============================================================================

def audit_zero_reread(body: str) -> List[str]:
    if not body:
        return ["RULE_KERNEL_MISSING"]
    errs: List[str] = []

    # R1: 第二基址与冗余行重读 (当前缺陷形态) 须消失
    if re.search(r"\bwseg_row\b", body):
        errs.append("RULE_WSEG_ROW_PRESENT")
    if re.search(r"\bwrow\s*\[\s*j\s*\]", body) or re.search(r"=\s*wrow\s*\[", body):
        errs.append("RULE_ROW_REREAD_LOAD")
    # 现行核 4 语句 x #pragma unroll 4 展开 = 每 kt 32 次 __dp4a; 本规则只锁
    # 文本计数 > 0 (展开后仍 > 0), 展开数 32 = 8 文本 x 4 仅在交付说明中标注。
    dp4a_count = len(re.findall(r"__dp4a\s*\(", body))
    if dp4a_count > 0:
        errs.append(f"RULE_DP4A_WSUM_PRESENT[{dp4a_count}]")

    # R2: 单基址复用——段行和须由寄存器平面字合成 (w_sum8 类符号 + 7 次字节加)
    if not WSUM8_RE.search(body):
        errs.append("RULE_NO_WSUM8_SYNTH")
    plus_planes = set()
    plus_ops = 0
    for stmt in iter_statements(body):
        if "+" not in stmt:
            continue
        hit = [w for w in PLANE_WORDS if re.search(r"\b" + w + r"\b", stmt)]
        if hit:
            plus_planes.update(hit)
            plus_ops += stmt.count("+")
    # 发射位移 `wp[... + ...]`/索引加法不触平面字, 不误计; 要求至少 7 个平面字
    # 进入加法链且加法次数 >= 6 (八平面两两合并的下限, 容忍括号/分行写法)。
    if len(plus_planes) < 7 or plus_ops < 6:
        errs.append(
            f"RULE_PLANE_ADD_CHAIN_MISSING[planes={len(plus_planes)},plus={plus_ops}]"
        )

    # R3: 广播横向求和恰 1 次 imma_u8_m16n8k16, 一侧为段行和或全一向量。
    # 按调用点数: 任一次调用 arg1/arg2 任一侧命中段行和或全一向量即计 1;
    # 本核数据面另有 8 次 imma (w0e/b0.x 等), 两侧均不命中, 天然排除。
    wsum_side = r"(?:w_?su(?:m8|m_8|8)\b|wsum_kt\b|wsu8\b|w_sum_kt\b|0x01010101u)"
    call_pat = re.compile(
        r"imma_u8_m16n8k16\s*\(\s*([^,]*?)\s*,\s*([^,]*?)\s*,"
    )
    n_bcast = 0
    for arg1, arg2 in call_pat.findall(body):
        if re.search(wsum_side, arg1) or re.search(wsum_side, arg2):
            n_bcast += 1
    if n_bcast != 1:
        errs.append(f"RULE_BROADCAST_COUNT[{n_bcast}]")

    # R4: 核落地形态不变量——128T/4 launch bounds 锚须在 (ELF<=48V 须远端复核)
    if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*4\s*\)", body):
        errs.append("RULE_LAUNCH_BOUNDS_128_4_MISSING")
    return errs


def audit_switch_safety(clean: str) -> List[str]:
    """开关交叉不变量: 默认 OFF + fail-closed + 无裸直读; 全语义见既有 X43 默认测。"""
    errs: List[str] = []
    fn = extract_body(clean, PARSE_FN)
    if not fn:
        return ["RULE_PARSE_FN_MISSING"]
    if DEFAULT_ANCHOR not in fn:
        errs.append("RULE_DEFAULT_OFF_ANCHOR_MISSING")
    if ONE_ANCHOR not in fn:
        errs.append("RULE_ONE_ANCHOR_MISSING")
    if "std::abort();" not in fn:
        errs.append("RULE_FAILCLOSED_ABORT_MISSING")
    if f"invalid {ENV_KEY}=" not in fn:
        errs.append("RULE_FAILCLOSED_NAMED_STDERR_MISSING")
    n_getenv = len(re.findall(r'getenv\(\s*"HERD_MUSA_WO_PERHEAD128_IMMA"\s*\)', clean))
    if n_getenv != 1:
        errs.append(f"RULE_GETENV_COUNT[{n_getenv}]")
    n_fn = len(re.findall(r"\b" + re.escape(PARSE_FN) + r"\b", clean))
    if n_fn != 2:
        errs.append(f"RULE_PARSE_FN_COUNT[{n_fn}]")
    return errs


# 变异自检样本: 当前双基址坏形态 (节选现行核骨架) 与零重读好形态 (合成)
BAD_BODY = """
__global__ void k() {
    const uint4* wseg_row = w_u4 + size_t(tid >> 3) * 4u;
    for (int kt = 0; kt < k128_n; ++kt) {
        const uint4* wrow = wseg_row + size_t(kt) * 256u;
        uint32_t wsum = 0u;
        for (int j = 0; j < 4; ++j) {
            const uint4 wv = wrow[j];
            wsum = __dp4a(wv.x & 0x0F0F0F0Fu, 0x01010101u, wsum);
            wsum = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsum);
        }
        const uint32_t wsu7 = wsum << 7;
    }
}
"""

GOOD_BODY = """
__global__ void __launch_bounds__(128, 4) k() {
    for (int kt = 0; kt < k128_n; ++kt) {
        const uint32_t w0e = wc.x & 0x0F0F0F0Fu, w0o = (wc.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t w1e = wc.y & 0x0F0F0F0Fu, w1o = (wc.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t w2e = wc.z & 0x0F0F0F0Fu, w2o = (wc.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t w3e = wc.w & 0x0F0F0F0Fu, w3o = (wc.w >> 4) & 0x0F0F0F0Fu;
        const uint32_t w_sum8 = w0e + w0o + w1e + w1o + w2e + w2o + w3e + w3o;
        uint32_t wsum_kt = 0u;
        imma_u8_m16n8k16(w_sum8, 0x01010101u, wsum_kt);
        const uint32_t wsu7 = wsum_kt << 7;
    }
}
"""


class TestWaveX44X43ZeroReread(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP.read_text(encoding="utf-8")
        cls.clean = mask_source(cls.raw)
        cls.blank = blank_comments(cls.raw)
        cls.kernel_body = extract_body(cls.clean, KERNEL)
        cls.consumer_body = extract_body(cls.clean, CONSUMER_FN)

    # --- R1: 零重读合同对当前源码应判红 (RED 基线, GREEN 后须全绿) ---
    def test_r1_zero_reread_contract(self) -> None:
        errs = audit_zero_reread(self.kernel_body)
        self.assertEqual(errs, [], f"零重读合同未达完工形态: {errs}")

    # --- R2: 开关安全交叉不变量 (与既有默认测不冲突, 当前应绿) ---
    def test_r2_switch_safety(self) -> None:
        errs = audit_switch_safety(self.blank)
        self.assertEqual(errs, [], f"开关安全交叉不变量漂移: {errs}")

    # --- R3: 消费点门控与四档分发锚 (重构不得破坏派发面) ---
    def test_r3_consumer_dispatch(self) -> None:
        cons = self.consumer_body
        self.assertTrue(cons, "消费函数切片缺失")
        self.assertEqual(cons.count("if (" + PARSE_FN + "())"), 1,
                         "消费点门控须恰出现一次")
        # Wave X44 修4: PerHead128 三路径统一 <4> 模板 (取消 rows<=2 -> <2>)。
        for r in (4, 8, 16):
            self.assertIn(f"{KERNEL}<{r}>", cons, f"R={r} 分发锚缺失")
        self.assertIn("imma_u4_c64_perhead128_256cta_rN_kernel<4>", cons,
                      "false 回退 256cta_rN<4> 路径锚缺失")

    # --- R4: 广播原语现场存在性 (既有 API :41, 禁止虚构新原语名) ---
    def test_r4_broadcast_primitive_exists(self) -> None:
        self.assertTrue(
            re.search(r"__device__\s+__forceinline__\s+void\s+"
                      + IMMA_PRIMITIVE + r"\s*\(", self.blank),
            "既有广播原语 imma_u8_m16n8k16 定义锚缺失 (现场 API 变更须复核)",
        )

    # --- R5: 变异自检——审计器须杀死双基址坏样本且放行合成好样本 ---
    def test_r5_mutant_self_check(self) -> None:
        bad = audit_zero_reread(BAD_BODY)
        self.assertIn("RULE_WSEG_ROW_PRESENT", bad,
                      f"坏样本未被 wseg_row 规则击杀: {bad}")
        self.assertIn("RULE_ROW_REREAD_LOAD", bad,
                      f"坏样本未被行重读规则击杀: {bad}")
        self.assertTrue(any(e.startswith("RULE_DP4A_WSUM_PRESENT") for e in bad),
                        f"坏样本未被 dp4a 规则击杀: {bad}")
        self.assertIn("RULE_NO_WSUM8_SYNTH", bad,
                      f"坏样本未被段行和合成规则击杀: {bad}")
        good = audit_zero_reread(GOOD_BODY)
        self.assertEqual(good, [], f"合成好样本被审计器误杀: {good}")
        self.assertEqual(audit_zero_reread(""), ["RULE_KERNEL_MISSING"])


if __name__ == "__main__":
    unittest.main()
