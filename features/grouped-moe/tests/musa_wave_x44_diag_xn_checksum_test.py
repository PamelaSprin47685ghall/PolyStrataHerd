#!/usr/bin/env python3
"""Wave X44 POS295 diag xn checksum 静态契约测试（源码审计，不跑引擎）。

背景（H-a 最短证伪 E7）：POS295 已终判 row1=window 尾行（n=3, mode=2,
base=293, i=1）预测 idx7=271，row0=单行 eval 尾行（n=1, mode=1, evaldst=1）
重预测同一 idx7=8242。scout-splitxnscout 定论分叉点在 diag 单行 lin 之前：
两行共用同一 single-row 重算 lin 仍得数量级不同 logits——待证的是进入
output_rows 前的 xn_ 输入行本身在 tail 之前是否已不同（H-a）。

本诊断在 diag false 路径重算 lin 之前对 xn_row（2048 元）同步拷回主机
并打 checksum（sum/absmax/first/ok），只增诊断输出，不改任何数值路径：
  - 两行 checksum 不同 -> H-a 坐实（window 多行 xn 与 eval 单行 xn 状态
    来源不同），无需再查 lin；
  - 两行 checksum 相同而 logits 仍差 -> 转 H-b（重算与生产路径数值差）
    或 H-c（split 量化/归并副作用）。

合同（定案，与并行实现方锚点逐字一致）：
  C1 format：sample 的 fprintf format 串在 picked=%d 之后、同一拼接串
     内含 'xn_sum=%.9g'、'xn_absmax=%.9g'、'xn_first=%.9g'、
     'xn_ok=%d' 四字段，且顺序为 xn_sum < xn_absmax < xn_first < xn_ok。
  C2 计算锚点（sampler_region 内）：含 'xn_host_scratch'、
     'cudaMemcpy(xn_host_scratch.data(), xn_row'、'xn_sum_d'、
     'xn_absmax_f'、'xn_first_f'、'xn_ok_i' 各 >=1 次。
  C3 顺序：'if (!cfg.on || !cfg.has_pos) return;' 的 index 小于
     'cudaMemcpy(xn_host_scratch.data(), xn_row' 的 index，且该
     cudaMemcpy 的 index 小于 'e->lin(e->output_, xn_row, buf->d_row, 1);'
     的 index（checksum D2H 在重算 lin 之前、cfg 门之后）。
  C4 守卫先行：'if (e->recording_) return;' 的 index 小于 C3 的
     cudaMemcpy index。
  C5 diag-only/零数值扰动：含 'xn_host_scratch.data(), xn_row' 的行
     不得同时含 'branch=%s' 或 'mode=%d'（满足旧 B4 零同步误判边界）；
     且 lin 原串与四分支调用形态保持不变。
  C6 累加锚点：sampler 内含 'xn_sum_d +=' 或 'xn_sum_d='，且含
     'fmaxf' 与 'xn_absmax_f' 同行或同 200 字符共现（防空壳变量）。

变异体（内存字符串替换，须被对应评估器杀死）：
  甲 删 format 中 'xn_sum=%.9g ' 字段（杀 C1）；
  乙 删 'cudaMemcpy(xn_host_scratch.data(), xn_row' 整行（杀 C2/C3）；
  丙 把该 cudaMemcpy 行移到 'if (e->recording_) return;' 之前
     （文本重排，杀 C4）。
"""
from __future__ import annotations

import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SEAMS_PATH = HERE.parent / "src" / "seams.cpp"

CFG_GATE = "if (!cfg.on || !cfg.has_pos) return;"
REC_GUARD = "if (e->recording_) return;"
XN_MEMCPY = "cudaMemcpy(xn_host_scratch.data(), xn_row"
LIN_CALL = "e->lin(e->output_, xn_row, buf->d_row, 1);"
XN_FIELDS = ("xn_sum=%.9g", "xn_absmax=%.9g", "xn_first=%.9g", "xn_ok=%d")
XN_ANCHORS = ("xn_host_scratch", XN_MEMCPY, "xn_sum_d", "xn_absmax_f",
              "xn_first_f", "xn_ok_i")


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def sampler_region(text: str) -> str:
    s = text.find("inline void sym_pp_b2_top2_diag_sample(")
    e = text.find("void sym_pp_gpu1_tail_logits(")
    if s < 0 or e <= s:
        return ""
    return text[s:e]


def tail_region(text: str) -> str:
    s = text.find("void sym_pp_gpu1_tail_logits(")
    e = text.find("// Wave K (Slice 5 MTP)", s + 1)
    if s < 0 or e <= s:
        return ""
    return text[s:e]


# ---------------------------------------------------------------------------
# 评估器（live 与变异体共用同一判据，防自证）
# ---------------------------------------------------------------------------

def _format_literal(s: str) -> str:
    """提取日志 format 字面量原文：自 arm= 前缀起的整段拼接串。"""
    p = s.find("[herd-top2diag] arm=")
    if p < 0:
        return ""
    return s[p:p + 2000]


def format_xn_ok(text: str) -> bool:
    """C1：picked=%d 之后同串含四 xn 字段且顺序正确。"""
    s = sampler_region(text)
    frag = _format_literal(s)
    picked = frag.find("picked=%d")
    if picked < 0:
        return False
    tail = frag[picked:]
    pos = -1
    for f in XN_FIELDS:
        j = tail.find(f)
        if j < 0 or j <= pos:
            return False
        pos = j
    return True


def anchors_ok(text: str) -> bool:
    """C2：sampler_region 内六计算锚点各 >=1 次。"""
    s = sampler_region(text)
    if not s:
        return False
    return all(s.count(a) >= 1 for a in XN_ANCHORS)


def order_ok(text: str) -> bool:
    """C3：cfg 门 < xn D2H < lin 重算（同在 sampler_region 内）。"""
    s = sampler_region(text)
    gate = s.find(CFG_GATE)
    cpy = s.find(XN_MEMCPY)
    lin = s.find(LIN_CALL)
    if gate < 0 or cpy < 0 or lin < 0:
        return False
    return gate < cpy < lin


def guard_first_ok(text: str) -> bool:
    """C4：recording_ 守卫在 xn D2H 之前。"""
    s = sampler_region(text)
    rec = s.find(REC_GUARD)
    cpy = s.find(XN_MEMCPY)
    if rec < 0 or cpy < 0:
        return False
    return rec < cpy


def diag_only_ok(text: str) -> bool:
    """C5：xn D2H 行不得与 branch/mode 标记同行；数值路径原串保留。"""
    s = sampler_region(text)
    t = tail_region(text)
    for line in s.splitlines():
        if XN_MEMCPY in line and ("branch=%s" in line or "mode=%d" in line):
            return False
    return (
        LIN_CALL in s
        and "sym_pp_b2_top2_diag_sample(e1, false, nullptr," in t
        and "sym_pp_b2_top2_diag_sample(e1, true," in t
    )


def accum_ok(text: str) -> bool:
    """C6：xn_sum_d 有真实累加，且 fmaxf 与 xn_absmax_f 共现更新。"""
    s = sampler_region(text)
    if ("xn_sum_d +=" not in s) and ("xn_sum_d=" not in s):
        return False
    idx = 0
    while True:
        j = s.find("fmaxf", idx)
        if j < 0:
            return False
        window = s[max(0, j - 200):j + 200]
        if "xn_absmax_f" in window:
            return True
        idx = j + 1


ALL_EVALUATORS = [
    format_xn_ok,
    anchors_ok,
    order_ok,
    guard_first_ok,
    diag_only_ok,
    accum_ok,
]


# ---------------------------------------------------------------------------
# 变异体（内存文本副本，须被对应评估器杀死）
# ---------------------------------------------------------------------------

def _mutate_remove_xn_field(live: str) -> str:
    """甲：删 format 中 'xn_sum=%.9g ' 字段。"""
    return live.replace("xn_sum=%.9g ", "", 1)


def _mutate_remove_xn_memcpy(live: str) -> str:
    """乙：删含 xn D2H 的整行。"""
    lines = live.splitlines(keepends=True)
    out = []
    removed = False
    for line in lines:
        if not removed and XN_MEMCPY in line:
            removed = True
            continue
        out.append(line)
    return "".join(out)


def _mutate_xn_before_guard(live: str) -> str:
    """丙：把 xn D2H 行移到 recording_ 守卫之前（文本重排）。"""
    lines = live.splitlines(keepends=True)
    cpy_line = None
    out = []
    for line in lines:
        if cpy_line is None and XN_MEMCPY in line:
            cpy_line = line
            continue
        out.append(line)
    if cpy_line is None:
        return live
    res = []
    inserted = False
    for line in out:
        if not inserted and REC_GUARD in line:
            res.append(cpy_line)
            inserted = True
        res.append(line)
    return "".join(res)


def make_mutants(live: str) -> dict:
    return {
        # 甲：删 xn_sum 字段（杀 C1）
        "M_remove_xn_field": (_mutate_remove_xn_field(live), format_xn_ok),
        # 乙：删整行 D2H（杀 C2/C3）
        "M_remove_xn_memcpy": (_mutate_remove_xn_memcpy(live), anchors_ok),
        # 丙：D2H 前移到守卫之前（杀 C4）
        "M_xn_before_guard": (_mutate_xn_before_guard(live), guard_first_ok),
    }


class TestDiagXnChecksum(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = read_text(SEAMS_PATH)

    def test_c1_format_xn_fields(self) -> None:
        self.assertTrue(format_xn_ok(self.seams),
                        "C1: picked=%d 之后同串须含 xn_sum/xn_absmax/xn_first/xn_ok 四字段且顺序正确")

    def test_c2_anchors(self) -> None:
        self.assertTrue(anchors_ok(self.seams),
                        "C2: sampler 内须含 xn_host_scratch/xn D2H/xn_sum_d/xn_absmax_f/xn_first_f/xn_ok_i 锚点")

    def test_c3_order(self) -> None:
        self.assertTrue(order_ok(self.seams),
                        "C3: 须 cfg 门 < xn D2H < lin 重算（D2H 在 lin 之前）")

    def test_c4_guard_first(self) -> None:
        self.assertTrue(guard_first_ok(self.seams),
                        "C4: recording_ 守卫须在 xn D2H 之前")

    def test_c5_diag_only_numeric_unchanged(self) -> None:
        self.assertTrue(diag_only_ok(self.seams),
                        "C5: xn D2H 行不得与 branch/mode 同行；lin 原串与四分支调用形态须不变")

    def test_c6_accumulation_real(self) -> None:
        self.assertTrue(accum_ok(self.seams),
                        "C6: xn_sum_d 须真实累加且 fmaxf 与 xn_absmax_f 共现（防空壳）")

    def test_positive_control_live(self) -> None:
        for ev in ALL_EVALUATORS:
            self.assertTrue(ev(self.seams), f"正例控制失败: {ev.__name__}")

    def test_mutants_killed(self) -> None:
        for name, (mutant, ev) in make_mutants(self.seams).items():
            self.assertFalse(ev(mutant), f"变异体逃逸: {name} 未被 {ev.__name__} 杀死")

    def test_stripped_negative_control(self) -> None:
        s = self.seams.find("struct B2Top2DiagCfg")
        e = self.seams.find("// Wave K (Slice 5 MTP)")
        self.assertGreater(e, s)
        stripped = self.seams[:s] + self.seams[e:]
        for ev in ALL_EVALUATORS:
            self.assertFalse(ev(stripped), f"删诊断块后评估器仍真（空转）: {ev.__name__}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
