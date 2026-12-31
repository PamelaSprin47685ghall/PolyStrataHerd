#!/usr/bin/env python3
"""GDN chain_readout PRIV 静态合同（__forceinline__ 改动与隔离范围锁）。

背景（2026-12-17 现场只读复核，`features/leapquant-v3/src/gdn_leap.hip`，共 10904 行）：
  - `leap_chain_readout` 由 `__device__ __noinline__` 改为 `__device__ __forceinline__`
    （函数体不变）；远端第二集成 ELF 抽样 leap_chain 相关核 PRIV 全 0：
    keep_slice 105/2212/0/0、keep_finish 36/20/0/0、keep 108/2216/0/1、
    prepare 两变体 54/572/0/0 与 57/572/0/0（VGPR/SMEM/PRIV/ATOM 口径），
    且 chain_readout 无独立核（已内联）。
  - 现场锚点（写死，不得放宽）：定义 1 处在第 7517 行；调用点 2 处在第 7607、7728 行
    （均为 `leap_chain_readout(&readout, delta, &journal);`）；
    `leap_chain_readout` 全文出现次数 = 3（定义 1 + 调用 2）；
    `__forceinline__` 全文 66 处（仅信息记录，本测试只锁目标定义行）；
    `__noinline__` 全文基线计数 = 0（隔离基线：目标行之外亦不得新增，
    本测试不因任何后续改动放宽该基线）。

本测试能力边界（docstring 明示，不得越界声称）：
  - 静态合同只锁限定词（`__forceinline__` 而非 `__noinline__`）与调用形状
    （定义 1 处 + 调用 2 处原文锚、签名原文锚、全文件 `__noinline__` 基线 0）。
  - 最终以远端 ELF `.private_memory_size` 为准；对象级 PRIV 仍有存量
    （gdn_leap 对象尚有 PRIV11 存量核），不得声称整对象清零，
    本测试亦不连远端、不运行编译、不读取 ELF。

变异体（全部内存字符串替换，逐一须被评估器杀死）：
  M01 把目标行 `__forceinline__` 改回 `__noinline__`；
  M02 删除一处调用点；
  M03 给其它函数新增一处 `__noinline__`；
  M04 剥离负例：删去整个目标函数定义后评估器须红（防空转）；
  M05 签名漂移：参数类型改变须被签名原文锚杀死。
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"

# 现场写死基线（2026-12-17，gdn_leap.hip 10904 行；不得放宽）：
BASELINE_TOTAL_OCCURRENCES = 3  # 定义 1（7517 行）+ 调用 2（7607、7728 行）
BASELINE_CALL_COUNT = 2
BASELINE_NOINLINE_COUNT = 0  # 全文件 `__noinline__` 基线；目标行之外亦为 0

DEF_PREFIX = "__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, float* delta,"
DEF_CONTINUATION = "ReadoutJournal* journal) {"
DEF_BLOCK = (
    "__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, float* delta,\n"
    "    ReadoutJournal* journal) {\n"
    "    leap_skinny_slice<true, true>(row->qkv, row->decay, row->share, row->state, row->header,\n"
    "        row->out, row->head, row->keys, kMaxWindow, delta, nullptr, 0.0f,\n"
    "        row->draft, row->right, journal);\n"
    "}\n"
)
CALL_TEXT = "leap_chain_readout(&readout, delta, &journal);"

DEF_RE = re.compile(r"__device__.*\bleap_chain_readout\s*\(")


def evaluate_source(text: str) -> list[tuple[str, str]]:
    """纯评估器：返回 (规则 id, 说明) 失败列表；空列表 = 合同全绿。"""
    failures: list[tuple[str, str]] = []
    lines = text.splitlines()

    def_lines = [ln for ln in lines if DEF_RE.search(ln)]
    if len(def_lines) != 1:
        failures.append(
            ("DEF_COUNT", f"leap_chain_readout 定义行须恰 1 处，实得 {len(def_lines)} 处")
        )
        return failures  # 无唯一定义时其余锚点无意义，直接判红（剥离负例走此路）

    def_line = def_lines[0]
    if "__forceinline__" not in def_line:
        failures.append(
            ("DEF_HAS_FORCEINLINE", f"定义行须含 __forceinline__，实得: {def_line.strip()!r}")
        )
    if "__noinline__" in def_line:
        failures.append(
            ("DEF_NO_NOINLINE", f"定义行不得含 __noinline__，实得: {def_line.strip()!r}")
        )
    if "__global__" in def_line:
        failures.append(
            ("DEF_NOT_GLOBAL", f"chain_readout 须为 __device__ 内联函数、不得为独立 __global__ 核: {def_line.strip()!r}")
        )

    # 签名原文锚：返回类型 void + 参数列表，仅限定词可变（本改动已变），其余须等价。
    def_idx = lines.index(def_line)
    signature_text = def_line + ("\n" + lines[def_idx + 1] if def_idx + 1 < len(lines) else "")
    if DEF_PREFIX not in signature_text or DEF_CONTINUATION not in signature_text:
        failures.append(
            (
                "SIGNATURE_ANCHOR",
                "签名原文锚漂移：须含 "
                f"{DEF_PREFIX!r} 与 {DEF_CONTINUATION!r}，实得签名段: {signature_text.strip()!r}",
            )
        )

    call_count = text.count(CALL_TEXT)
    if call_count != BASELINE_CALL_COUNT:
        failures.append(
            (
                "CALL_COUNT",
                f"调用点原文 {CALL_TEXT!r} 须恰 {BASELINE_CALL_COUNT} 处（7607、7728 行锚），实得 {call_count} 处",
            )
        )

    total = text.count("leap_chain_readout")
    if total != BASELINE_TOTAL_OCCURRENCES:
        failures.append(
            (
                "TOTAL_OCCURRENCES",
                f"leap_chain_readout 全文出现须恰 {BASELINE_TOTAL_OCCURRENCES} 处（定义 1 + 调用 2），实得 {total} 处",
            )
        )

    noinline_count = text.count("__noinline__")
    if noinline_count != BASELINE_NOINLINE_COUNT:
        failures.append(
            (
                "ISOLATION_NOINLINE_BASELINE",
                f"全文件 __noinline__ 隔离基线须为 {BASELINE_NOINLINE_COUNT} 处（现场点数，不得放宽），实得 {noinline_count} 处",
            )
        )

    return failures


class TestGdnChainPrivContract(unittest.TestCase):
    live_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.live_text = SOURCE.read_text(encoding="utf-8", errors="replace")

    def test_live_source_satisfies_contract(self) -> None:
        failures = evaluate_source(self.live_text)
        self.assertEqual(
            failures,
            [],
            "live gdn_leap.hip 与 chain_readout 合同不符（具名规则）:\n"
            + "\n".join(f"[{rid}] {msg}" for rid, msg in failures),
        )

    def _assert_mutant_killed(self, name: str, mutant: str, expected_ids: set[str]) -> None:
        self.assertNotEqual(mutant, self.live_text, f"{name}: 变异未改变源码（替换未命中，空转）")
        failures = evaluate_source(mutant)
        got_ids = {rid for rid, _ in failures}
        self.assertTrue(failures, f"{name}: 变异体逃逸（评估器返回空），未被杀")
        self.assertTrue(
            expected_ids & got_ids,
            f"{name}: 变异体被杀但规则 id 不符，期望含 {sorted(expected_ids)}，实得 {sorted(got_ids)}",
        )

    def test_m01_forceinline_reverted_to_noinline_killed(self) -> None:
        mutant = self.live_text.replace(
            "__device__ __forceinline__ void leap_chain_readout",
            "__device__ __noinline__ void leap_chain_readout",
            1,
        )
        self._assert_mutant_killed(
            "M01",
            mutant,
            {"DEF_HAS_FORCEINLINE", "DEF_NO_NOINLINE", "ISOLATION_NOINLINE_BASELINE"},
        )

    def test_m02_delete_one_call_killed(self) -> None:
        mutant = self.live_text.replace(CALL_TEXT, "", 1)
        self._assert_mutant_killed("M02", mutant, {"CALL_COUNT", "TOTAL_OCCURRENCES"})

    def test_m03_add_noinline_to_other_function_killed(self) -> None:
        lines = self.live_text.splitlines(keepends=True)
        mutant_lines = list(lines)
        flipped = False
        for i, ln in enumerate(mutant_lines):
            if "__forceinline__" in ln and "leap_chain_readout" not in ln:
                mutant_lines[i] = ln.replace("__forceinline__", "__noinline__", 1)
                flipped = True
                break
        self.assertTrue(flipped, "M03 前置失败：未找到其它 __forceinline__ 函数行可变异")
        self._assert_mutant_killed(
            "M03", "".join(mutant_lines), {"ISOLATION_NOINLINE_BASELINE"}
        )

    def test_m04_strip_target_function_killed(self) -> None:
        # 剥离负例：删去整个目标函数定义后评估器必须红，不得空转。
        self.assertIn(DEF_BLOCK, self.live_text, "剥离负例前置失败：live 源码不含目标定义块原文")
        mutant = self.live_text.replace(DEF_BLOCK, "", 1)
        self._assert_mutant_killed("M04", mutant, {"DEF_COUNT", "TOTAL_OCCURRENCES"})

    def test_m05_signature_drift_killed(self) -> None:
        mutant = self.live_text.replace(
            "__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, float* delta,",
            "__device__ __forceinline__ void leap_chain_readout(const ChainReadout* row, double* delta,",
            1,
        )
        self._assert_mutant_killed("M05", mutant, {"SIGNATURE_ANCHOR"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
