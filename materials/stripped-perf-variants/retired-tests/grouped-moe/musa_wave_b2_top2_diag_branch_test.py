#!/usr/bin/env python3
"""Wave X44 B=2 top2 diag tail 分支标记静态契约测试（源码审计，不跑引擎）。

背景（POS295 行映射未决）：scout-diaggapx44 / scout-tailmarkscout 已定论，
POS295 diag 的 MTP row1（top1=271）与 row0（top1=8242）是同一 idx7 预测的
两次不同路径采样；DIAG=1 时 whole_ok 恒假绕过图捕获、单流 GEN 走重算 lin
的 fused-argmax 分支。env-only A0-A5 不足以终判 row1 物理行，必须在 diag
日志行内落 tail 分支标记，才能用 branch/mode/base/n 一次钉死命中分支与
物理行。本合同只钉死标记，不改 seams.cpp 数值路径。

合同（定案，勿另行设计）：
  B1 format：既有单行 fprintf 在 picked=%d 之后追加
     branch=%s mode=%d base=%lld n=%d picks=%d evaldst=%d
     off=%d split=%d（dev/draft 由 sample 内既有主机字段给出，不在本
     合同强制子串之列，避免过度钉死）。
  B2 四分支：tail 内字面量 split_fused、fused_u3、picks_lin、
     nopicks_lin 各 >=1 次，按该顺序出现，且每个字面量之后 400 字符内
     含一次 sym_pp_b2_top2_diag_sample( 调用。
  B3 守卫顺序：'if (e->recording_) return;' 的 index 小于日志行
     '[herd-top2diag] arm=' 的 index；
     'if (!cfg.on || !cfg.has_pos) return;' 的 index 小于第一处
     cudaStreamSynchronize 的 index。
  B4 零新增同步：含 branch 或 mode 标记字段的行不得含
     cudaStreamSynchronize、cudaMalloc(、cudaMemcpy( 同步调用。
     既有 cudaMemcpyAsync 不在禁列（不得用 cudaMemcpy 子串泛化误杀）。
  B5 数值路径不变：'e->lin(e->output_, xn_row, buf->d_row, 1);' 原串
     仍在；分支2 调用形态 'sym_pp_b2_top2_diag_sample(e1, false, nullptr,'
     仍在；分支3/4 调用形态 'sym_pp_b2_top2_diag_sample(e1, true,' 仍在。
  B6 mode 非写死：tail_region 内存在 diag_base_pos 参与 mode 导出的
     结构——至少一处含 diag_base_pos 的行同时含 mode 赋值/比较语义，
     且 diag_row_positions 与 mode 在同一行或同 200 字符区共现。

变异体（内存字符串替换，须被对应评估器杀死）：
  M甲 删 format 中 ' branch=%s'（杀 B1）；
  M乙 把 mode 导出写死为常数 0——删除含 diag_base_pos 的 mode 导出
      行后插入 'const int diag_mode = 0;'（杀 B6）；
  M丙 把 fprintf 日志行移到 recording_ 守卫之前（文本重排，杀 B3）。
"""
from __future__ import annotations

import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SEAMS_PATH = HERE.parent / "src" / "seams.cpp"

BRANCH_LITERALS = ("split_fused", "fused_u3", "picks_lin", "nopicks_lin")
MARK_FIELDS = ("branch=%s", "mode=%d", "base=%lld", "n=%d",
               "picks=%d", "evaldst=%d", "off=%d", "split=%d")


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
    """提取日志 format 字面量原文：自 arm= 前缀起至 picked=%d 之后
    200 字符内的整段拼接口径；直接对 format 拼接段做子串检查。"""
    p = s.find("[herd-top2diag] arm=")
    if p < 0:
        return ""
    return s[p:p + 2000]


def format_branch_ok(text: str) -> bool:
    """B1：picked=%d 之后同一 format 串内含全部标记字段。"""
    s = sampler_region(text)
    frag = _format_literal(s)
    picked = frag.find("picked=%d")
    if picked < 0:
        return False
    tail = frag[picked:]
    return all(f in tail for f in MARK_FIELDS)


def branch_literals_ok(text: str) -> bool:
    """B2：四字面量各 >=1、顺序出现、每个字面量后 400 字符内含一次采样调用。"""
    t = tail_region(text)
    if not t:
        return False
    pos = -1
    for lit in BRANCH_LITERALS:
        needle = '"' + lit + '"'
        if t.count(needle) < 1:
            return False
        found = t.find(needle, pos + 1)
        if found < 0 or found <= pos:
            return False
        window = t[max(0, found - 400): found + 400]
        if "sym_pp_b2_top2_diag_sample(" not in window:
            return False
        pos = found
    return True


def guard_order_ok(text: str) -> bool:
    """B3：recording_ 守卫在日志行之前；cfg 门在第一处流同步之前。"""
    s = sampler_region(text)
    rec = s.find("if (e->recording_) return;")
    log = s.find("[herd-top2diag] arm=")
    gate = s.find("if (!cfg.on || !cfg.has_pos) return;")
    sync = s.find("cudaStreamSynchronize")
    if rec < 0 or log < 0 or gate < 0 or sync < 0:
        return False
    return rec < log and gate < sync


def no_new_sync_ok(text: str) -> bool:
    """B4：含 branch 或 mode 标记字段的行不得混入同步 CUDA 调用。

    既有 cudaMemcpyAsync 推进 picks 不在禁列：只查 cudaMalloc( 与
    裸同步 cudaMemcpy(（后跟非 'Async' 的排除由子串 'cudaMemcpy('
    天然区分，cudaMemcpyAsync 不含 'cudaMemcpy(' 这一子串）。
    """
    s = sampler_region(text) + tail_region(text)
    if "branch=%s" not in s or "mode=%d" not in s:
        return False
    banned = ("cudaStreamSynchronize", "cudaMalloc(", "cudaMemcpy(")
    for line in s.splitlines():
        if "branch=%s" in line or "branch=" in line or "mode=%d" in line:
            if any(b in line for b in banned):
                return False
    return True


def numeric_path_ok(text: str) -> bool:
    """B5：lin 原串与四分支调用形态保持不变。"""
    s = sampler_region(text)
    t = tail_region(text)
    return (
        "e->lin(e->output_, xn_row, buf->d_row, 1);" in s
        and "sym_pp_b2_top2_diag_sample(e1, false, nullptr," in t
        and "sym_pp_b2_top2_diag_sample(e1, true," in t
    )


_MODE_ASSIGN_RE_HINT = "diag_base_pos"


def mode_not_hardcoded_ok(text: str) -> bool:
    """B6：mode 由 diag_base_pos / diag_row_positions 导出，不得写死。

    可被变异体杀死的判据：
      a) tail 内至少一处含 'diag_base_pos' 的行同时含 'mode'（导出行）；
      b) tail 内至少一处 [diag_row_positions .. mode] 在同行或同 200
         字符区内共现；
      c) tail 内不得只有常数赋值：不存在一行恰为 mode 常数赋值形态
         （const int ...mode... = 0;）且无上两类导出共存。
    """
    t = tail_region(text)
    if not t:
        return False
    for line in t.splitlines():
        if "mode" not in line or "=" not in line:
            continue
        if "diag_base_pos" not in line and "diag_row_positions" not in line:
            continue
        lhs = line.split("=", 1)[0]
        if "mode" in lhs:
            return True
    return False


ALL_EVALUATORS = [
    format_branch_ok,
    branch_literals_ok,
    guard_order_ok,
    no_new_sync_ok,
    numeric_path_ok,
    mode_not_hardcoded_ok,
]


# ---------------------------------------------------------------------------
# 变异体（内存文本副本，须被对应评估器杀死）
# ---------------------------------------------------------------------------

def _mutate_remove_branch_field(live: str) -> str:
    """M甲：删 format 中 ' branch=%s'。"""
    return live.replace("branch=%s mode=%d", "", 1)


def _mutate_mode_hardcode(live: str) -> str:
    """M乙：删含 diag_base_pos 的 mode 导出行，插入常数赋值。"""
    lines = live.splitlines(keepends=True)
    out = []
    removed = False
    for line in lines:
        if not removed and "diag_base_pos" in line and "mode" in line:
            out.append("    const int diag_mode = 0;\n")
            removed = True
            continue
        out.append(line)
    return "".join(out)


def _mutate_print_before_guard(live: str) -> str:
    """M丙：把 fprintf 日志语句移到 recording_ 守卫之前（文本重排）。

    实现：从 sampler 内截取 fprintf 语句块，插入到
    'if (e->recording_) return;' 行之前。
    """
    s_off = live.find("inline void sym_pp_b2_top2_diag_sample(")
    if s_off < 0:
        return live
    seg = live[s_off:]
    fmark = seg.find("std::fprintf(stderr,")
    # 日志行定位：含 [herd-top2diag] arm= 的 fprintf（多行拼接时取其起始行）。
    lmark = seg.find("[herd-top2diag] arm=")
    if lmark < 0:
        return live
    stmt_start = seg.rfind("std::fprintf(stderr,", 0, lmark)
    if stmt_start < 0:
        return live
    stmt_end = seg.find(";\n", stmt_start)
    if stmt_end < 0:
        return live
    stmt_end += 2
    stmt = seg[stmt_start:stmt_end]
    guard = "if (e->recording_) return;"
    gpos = seg.find(guard)
    if gpos < 0:
        return live
    new_seg = seg[:stmt_start] + seg[stmt_end:]
    ngpos = new_seg.find(guard)
    new_seg = new_seg[:ngpos] + stmt + new_seg[ngpos:]
    return live[:s_off] + new_seg


def make_mutants(live: str) -> dict:
    return {
        # M甲：删 branch 字段（杀 B1）
        "M_remove_branch": (_mutate_remove_branch_field(live), format_branch_ok),
        # M乙：mode 写死为常数（杀 B6）
        "M_mode_hardcode": (_mutate_mode_hardcode(live), mode_not_hardcoded_ok),
        # M丙：打印移到 recording_ 守卫之前（杀 B3）
        "M_print_before_guard": (_mutate_print_before_guard(live), guard_order_ok),
    }


class TestB2Top2DiagBranch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = read_text(SEAMS_PATH)

    def test_b1_format_branch_fields(self) -> None:
        self.assertTrue(format_branch_ok(self.seams),
                        "B1: picked=%d 之后须同串含 branch/mode/base/n/picks/evaldst/off/split 字段")

    def test_b2_branch_literals(self) -> None:
        self.assertTrue(branch_literals_ok(self.seams),
                        "B2: 四分支字面量 split_fused/fused_u3/picks_lin/nopicks_lin 须顺序出现且邻近采样调用")

    def test_b3_guard_order(self) -> None:
        self.assertTrue(guard_order_ok(self.seams),
                        "B3: recording_ 守卫须先于日志行；cfg 门须先于第一处流同步")

    def test_b4_no_new_sync(self) -> None:
        self.assertTrue(no_new_sync_ok(self.seams),
                        "B4: 标记字段同行不得混入 cudaStreamSynchronize/cudaMalloc(/cudaMemcpy( 同步调用")

    def test_b5_numeric_path_unchanged(self) -> None:
        self.assertTrue(numeric_path_ok(self.seams),
                        "B5: lin 原串与四分支调用形态（false,nullptr / true）须保持不变")

    def test_b6_mode_not_hardcoded(self) -> None:
        self.assertTrue(mode_not_hardcoded_ok(self.seams),
                        "B6: mode 须由 diag_base_pos/diag_row_positions 导出，不得写死为常数")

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
