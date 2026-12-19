#!/usr/bin/env python3
"""Wave X44 U4 dedup DOWN R==2 PREQUANT_H 共享内存竞态静态契约测试（源码审计，不跑引擎）。

已确诊 bug（scout-u3-and-dedup-exact-verify）：imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel
的 R==2 && PREQUANT_H 分支中，route 是 union{ ids[kMaxSlots]; ep{ selected; hsc[kSubR]; hsu[kSubR]; } }，
ep.hsc/hsu 与 ids[] 尾部重叠。修复前 tid==0 先写 s_hsc/s_hsu（覆盖 ids[10..13]），
retire __syncthreads() 在其后——token0 CTA 扫描 token1 slots 2..5 计算 cnt 时 ids 已被覆写，
交错下会漏收集同专家槽，而重复槽 CTA 因 first_in_tok=false 且更早 token 已命中直接 return，
该行无人写入。修复：在 tid==0 写 s_hsc/s_hsu 之前插入 retire __syncthreads()（原屏障保留，
第二道屏障再发布 s_hsc/s_hsu 后才写 s_ti_u.selected），无新增 SMEM。

合同：
  C1 修复注释锚点存在（'Retire s_ti reads before tid0 publishes s_hsc/s_hsu below'）。
  C2 顺序：注释锚点 < 其后第一道 __syncthreads() < 's_hsc[0] = h_sc_preq[idx0]'。
  C3 原 selected-retire 屏障仍在（'__syncthreads(); // Retire s_ti reads before
     s_ti_u.selected write below!'）且位于 s_hsc 写入之后。
  C4 union 重叠事实：同一核内含 'int32_t ids[kMaxSlots];' 与 'float hsc[kSubR];'。
  C5 非 PREQUANT_H 分支（量化器内部屏障后 tid0 才写）保持不变：
     'u4_quant_h512_256t_smem128(p0' 之后仍有 's_hsc[0] = hsc;'。

变异体（内存字符串替换，须被同一评估器杀死）：
  甲 把修复屏障行移到 s_hsc 写入之后（复现修复前顺序）-> 杀 C2。
  乙 删除修复屏障行 -> 杀 C2。
"""
from __future__ import annotations

import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SRC_PATH = HERE.parent / "src" / "imma_u4_experts.hip"

FIX_COMMENT = "Retire s_ti reads before tid0 publishes s_hsc/s_hsu below"
SELECTED_RETIRE = "__syncthreads(); // Retire s_ti reads before s_ti_u.selected write below!"
HSC_WRITE = "s_hsc[0] = h_sc_preq[idx0]"
IDS_DECL = "int32_t ids[kMaxSlots];"
HSC_DECL = "float hsc[kSubR];"


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def dedup_down_region(src: str) -> str:
    start = src.find("imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if start < 0:
        return ""
    end = src.find("imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel", start)
    if end < 0:
        end = start + 60000
    return src[start:end]


def retire_before_hsc(region: str) -> bool:
    """C2/C3 评估器：修复注释 -> 裸 retire 屏障 -> s_hsc 写入，且原 selected 屏障仍在写入之后。"""
    a = region.find(FIX_COMMENT)
    if a < 0:
        return False
    sync = region.find("__syncthreads();", a)
    hsc = region.find(HSC_WRITE)
    if sync < 0 or hsc < 0:
        return False
    if not (a < sync < hsc):
        return False
    sel = region.find(SELECTED_RETIRE)
    return sel > hsc


def find_fix_sync_line(lines: list[str]) -> int:
    a = next(i for i, ln in enumerate(lines) if FIX_COMMENT in ln)
    for i in range(a, len(lines)):
        if "__syncthreads();" in lines[i]:
            return i
    return -1


class DownR2PrequantHRaceContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read_text(SRC_PATH)
        cls.region = dedup_down_region(cls.src)

    def test_c1_fix_comment_exists(self) -> None:
        self.assertIn(FIX_COMMENT, self.region)

    def test_c2_retire_barrier_before_hsc_write(self) -> None:
        self.assertTrue(retire_before_hsc(self.region),
                        "R==2 PREQUANT_H 分支中 retire __syncthreads() 必须早于 tid0 写 s_hsc")

    def test_c3_selected_retire_still_after_hsc(self) -> None:
        hsc = self.region.find(HSC_WRITE)
        sel = self.region.find(SELECTED_RETIRE)
        self.assertGreaterEqual(hsc, 0)
        self.assertGreater(sel, hsc)

    def test_c4_union_overlap_fact(self) -> None:
        self.assertIn(IDS_DECL, self.region)
        self.assertIn(HSC_DECL, self.region)

    def test_c5_non_prequant_branch_unchanged(self) -> None:
        self.assertIn("u4_quant_h512_256t_smem128(p0", self.region)
        self.assertIn("s_hsc[0] = hsc;", self.region)

    def test_mutant_swap_killed(self) -> None:
        # 甲：把修复屏障行移到 s_hsc 写入之后（复现修复前顺序）必须被杀死
        lines = self.region.splitlines(keepends=True)
        sync_idx = find_fix_sync_line(lines)
        self.assertGreaterEqual(sync_idx, 0)
        hsc_idx = next(i for i, ln in enumerate(lines) if HSC_WRITE in ln)
        self.assertLess(sync_idx, hsc_idx)  # 前置：live 顺序正确
        sync_line = lines.pop(sync_idx)
        hsc_idx2 = next(i for i, ln in enumerate(lines) if HSC_WRITE in ln)
        lines.insert(hsc_idx2 + 1, sync_line)
        mutant = "".join(lines)
        self.assertFalse(retire_before_hsc(mutant))

    def test_mutant_delete_killed(self) -> None:
        # 乙：删修复屏障行必须被杀死
        lines = self.region.splitlines(keepends=True)
        sync_idx = find_fix_sync_line(lines)
        self.assertGreaterEqual(sync_idx, 0)
        del lines[sync_idx]
        mutant = "".join(lines)
        self.assertFalse(retire_before_hsc(mutant))


if __name__ == "__main__":
    unittest.main(verbosity=2)
