#!/usr/bin/env python3
"""Wave X99 GDN PXSUM SMEM-reduce R2 静态合同（只审源码）。

背景与窄命题边界：
  - X94 的 ``x_part_sums[2][16]`` 旧消费者保留在树内，但其 epilogue
    在 BA 与 WQKV 两处重复读取并归约 16 路分片；历史上该形态为 56V。
  - 本合同验收的新变体是：保留 32-CTA PMAX pack，把消费者换成
    以 42V prequant 为骨架的独立新核；开局只归约一次 32 个分片，
    得到标准 SMEM 行和 ``s_xsu[2]``，随后主循环与 epilogue 不再
    读取 ``x_part_sums``。
  - 失败或开关关闭时必须逐字回 X94 pxsum 旧核；非 part-sum 输入
    仍走标准 prequant。本测试不以静态绿灯冒充 ELF、数值 0-ULP 或
    远端 beat 已验收。

Algorithm G 坐标（同一需求子集下不按名称去重）：
  输入 {x_part_sums 有效, 空指针, n_part_sums != 16, 标准 CompactX}
  × 开关 {关, 开} × BA {do_ba 真, do_ba 假}
  × 分片边界 {128 列一段, 零分片, 全 255}
  × 形状 {v_heads=16, v_heads=32, snaps 不同掩码}
  × 后果 {SMEM 预归约新核, pxsum 旧核, 标准 prequant}。
"""

from __future__ import annotations

import pathlib
import re
import unittest


HERE = pathlib.Path(__file__).resolve().parent
GROUPED = HERE.parent
FEATURES = GROUPED.parent
REPO = FEATURES.parent
REPACK = GROUPED / "src" / "imma_repack.hip"

ENV_NAME = "HERD_MUSA_GDN_PXSUM_SMEM_REDUCE_R2"
GETENV_EXACT = f'std::getenv("{ENV_NAME}")'
NEW_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_smemred_r2_kernel"
OLD_PXSUM_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_pxsum_r2_kernel"
OLD_PREQUANT_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel"
HOST_FN = "imma_mixed2_u4u8_prequant_gdn_conv_r2"

# 静态合同不能证明这些见证。保留为显式未覆盖轴，供 MAIN/远端接力；
# 不得把源码中存在分支写成已经完成运行期验证。
RUNTIME_UNCOVERED_AXES = (
    "分片边界：128 列一段的起止列与行和覆盖关系逐值正确",
    "零行：每分片 16384、双行总和 262144 且 codes 全为 0x80808080",
    "全 255 码字及混合极值行与旧 pxsum 的整数修正逐位一致",
    "do_ba 真/假 CTA 均不读到未初始化或被覆盖的 s_xsu",
    "v_heads=16/32 与 ba_row 边界的 BA 输出逐位一致",
    "snaps 不同掩码下 snap_past 写回与旧核逐位一致",
    "ELF 的 VGPR<=48、priv/atom/has_barrier 与实际 SMEM",
    "512-tok 双槽 pfx=511/511、rep3 与 beat/st0/st1/dr 实测",
)


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def find_matching(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_named_definitions(text: str, name: str) -> list[str]:
    """Extract function definitions named ``name``; skip declarations/calls."""
    definitions: list[str] = []
    for match in re.finditer(rf"\b{re.escape(name)}\s*\(", text):
        open_paren = match.end() - 1
        close_paren = find_matching(text, open_paren, "(", ")")
        if close_paren < 0:
            continue
        i = close_paren + 1
        while i < len(text) and text[i] not in "{;":
            i += 1
        if i >= len(text) or text[i] != "{":
            continue
        end = find_matching(text, i, "{", "}")
        if end >= 0:
            definitions.append(text[match.start() : end + 1])
    return definitions


def extract_global_kernels(text: str) -> dict[str, tuple[str, str]]:
    """Map kernel name -> (header-through-signature, body), launch-bounds aware."""
    kernels: dict[str, tuple[str, str]] = {}
    for match in re.finditer(r"__global__\b", text):
        open_brace = text.find("{", match.end())
        semi = text.find(";", match.end())
        if open_brace < 0 or (0 <= semi < open_brace):
            continue
        header = text[match.start() : open_brace]
        candidates = [
            c
            for c in re.findall(r"\b([A-Za-z_]\w*)\s*\(", header)
            if c != "__launch_bounds__"
        ]
        if not candidates:
            continue
        end = find_matching(text, open_brace, "{", "}")
        if end < 0:
            raise AssertionError(f"__global__ 定义花括号未闭合: {candidates[-1]}")
        kernels[candidates[-1]] = (header, text[open_brace : end + 1])
    return kernels


def extract_host_definition(text: str) -> str | None:
    """Return the host dispatcher definition, avoiding same-prefix kernel text."""
    match = re.search(
        rf"\bbool\s+{re.escape(HOST_FN)}\s*\(",
        text,
    )
    if not match:
        return None
    open_paren = text.find("(", match.start())
    close_paren = find_matching(text, open_paren, "(", ")")
    if close_paren < 0:
        return None
    open_brace = text.find("{", close_paren)
    if open_brace < 0:
        return None
    end = find_matching(text, open_brace, "{", "}")
    if end < 0:
        return None
    return text[match.start() : end + 1]


def extract_part_if_else(host: str) -> tuple[str, str] | None:
    """Return (part-sums if-block, following else-block) from the host body."""
    match = re.search(
        r"if\s*\(\s*cx\.x_part_sums\s*&&\s*cx\.n_part_sums\s*==\s*16\s*\)\s*\{",
        host,
    )
    if not match:
        return None
    open_brace = match.end() - 1
    close_brace = find_matching(host, open_brace, "{", "}")
    if close_brace < 0:
        return None
    if_block = host[match.start() : close_brace + 1]
    rest = host[close_brace + 1 :]
    else_match = re.match(r"\s*else\s*\{", rest)
    if not else_match:
        return if_block, ""
    else_open = close_brace + 1 + else_match.end() - 1
    else_close = find_matching(host, else_open, "{", "}")
    if else_close < 0:
        return if_block, ""
    return if_block, host[else_open : else_close + 1]


class MusaX99GdnPxsumSmemredR2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_raw = read_text(REPACK)
        cls.repack = strip_comments(cls.repack_raw)
        cls.repack_norm = norm(cls.repack)
        cls.impl_sources: dict[str, str] = {}
        for path in FEATURES.glob("*/src/**/*"):
            if path.is_file() and path.suffix in {
                ".c",
                ".cc",
                ".cpp",
                ".cu",
                ".cuh",
                ".h",
                ".hip",
                ".hpp",
            }:
                cls.impl_sources[str(path.relative_to(REPO))] = strip_comments(
                    read_text(path)
                )

        cls.parser_name, cls.parser_slice = cls._discover_parser()
        cls.kernels = extract_global_kernels(cls.repack)
        cls.host = extract_host_definition(cls.repack)
        cls.part_if_else = (
            extract_part_if_else(cls.host) if cls.host is not None else None
        )

    @classmethod
    def _discover_parser(cls) -> tuple[str | None, str | None]:
        names = sorted(
            set(
                re.findall(
                    r"\b([A-Za-z_]\w*gdn\w*pxsum\w*smem\w*(?:red\w*|reduce\w*))\s*\(",
                    cls.repack,
                    flags=re.I,
                )
            )
        )
        for name in names:
            for definition in extract_named_definitions(cls.repack, name):
                if GETENV_EXACT in definition:
                    return name, definition
        return None, None

    def require_parser(self) -> tuple[str, str]:
        self.assertIsNotNone(self.parser_name, "未找到含新 getenv 的 SMEM-reduce 解析函数")
        self.assertIsNotNone(self.parser_slice, "新开关解析函数切片为空")
        assert self.parser_name is not None and self.parser_slice is not None
        return self.parser_name, self.parser_slice

    def require_kernel(self) -> tuple[str, str]:
        self.assertIn(
            NEW_KERNEL,
            self.kernels,
            f"未找到独立 __global__ 新核定义: {NEW_KERNEL}",
        )
        return self.kernels[NEW_KERNEL]

    def require_host(self) -> str:
        self.assertIsNotNone(self.host, f"未找到 host 分发定义: {HOST_FN}")
        assert self.host is not None
        return self.host

    # S1: one parser across features, default OFF, exact 0/1, fail closed.
    def test_s1_single_fail_closed_parser_default_off(self) -> None:
        hits: list[tuple[str, int]] = []
        for path, text in sorted(self.impl_sources.items()):
            count = text.count(GETENV_EXACT)
            if count:
                hits.append((path, count))
        self.assertEqual(
            hits,
            [("features/grouped-moe/src/imma_repack.hip", 1)],
            f"{ENV_NAME} 的精确 getenv 须全局恰 1 处且位于 imma_repack.hip，实得 {hits}",
        )

        parser_name, parser = self.require_parser()
        p = norm(parser)
        checks = {
            "getenv_once": parser.count(GETENV_EXACT) == 1,
            "default_off_unset_or_empty": bool(
                re.search(r"if \(!v(?: \|\| !v\[0\])?[^)]*\) return false;", p)
            ),
            "zero_off": bool(
                re.search(r"v\[0\] == '0' && v\[1\] == '\\0'[^}]*return false;", p)
            ),
            "one_on": bool(
                re.search(r"v\[0\] == '1' && v\[1\] == '\\0'[^}]*return true;", p)
            ),
            "named_fprintf": "std::fprintf" in p and ENV_NAME in p,
            "abort": "std::abort();" in p,
            "no_silent_strcmp_off": not re.search(
                r"return v && std::strcmp\(v, \"1\"\) == 0", p
            ),
        }
        for label, ok in checks.items():
            with self.subTest(parser=parser_name, check=label):
                self.assertTrue(ok, f"解析器合同失败: {label}\n{parser}")

        self.assertLess(
            p.find("return false;"),
            p.find("std::abort();"),
            "默认 OFF 早退必须在非法值 abort 之前",
        )

    # S2: standalone kernel, part sums only in prologue, no atomics.
    def test_s2_standalone_kernel_and_smem_prologue(self) -> None:
        header, body = self.require_kernel()
        full = header + body
        header_c = compact(header)
        load_pos = body.find("load_chunk(0)")
        self.assertGreaterEqual(load_pos, 0, "新核未找到 load_chunk(0) 调用")
        prologue = body[:load_pos]

        checks = {
            "global_definition": "__global__" in header,
            "partial_amax_not_kernel": "partial_amax" not in full,
            "x_part_sums_parameter": bool(
                re.search(r"\bx_part_sums\b", header)
            ),
            "zero_atomic": re.search(r"\batomic\w*", full) is None,
            "part_sums_read_in_prologue": "x_part_sums" in prologue,
            "sxsu_pair_declared": bool(re.search(r"\bs_xsu\s*\[\s*2\s*\]", body)),
            "sxsu_written_in_prologue": bool(
                re.search(r"\bs_xsu\s*\[[^\]]+\]\s*=", prologue)
            ),
        }
        for label, ok in checks.items():
            with self.subTest(kernel=NEW_KERNEL, check=label):
                self.assertTrue(ok, f"新核独立性/前置归约合同失败: {label}")

        self.assertIn(
            "x_part_sums",
            header_c,
            "新核签名必须显式接收 x_part_sums",
        )

    # S3: epilogue consumes only the two standard sums, with both formulas.
    def test_s3_epilogue_uses_standard_sxsu_only(self) -> None:
        _header, body = self.require_kernel()
        do_ba_positions = [m.start() for m in re.finditer(r"if \(do_ba\) \{", body)]
        self.assertTrue(do_ba_positions, "新核未找到 BA epilogue 的 if (do_ba) 块")
        reduce_pos = body.find("imma_reduce4_u32_pair_smem(")
        self.assertGreater(reduce_pos, 0, "新核未找到 WQKV epilogue 前的 reduce4")

        ba_start = max(pos for pos in do_ba_positions if pos < reduce_pos)
        ba_epilogue = body[ba_start:reduce_pos]
        wqkv_epilogue = body[reduce_pos:]
        epilogue = body[ba_start:]
        e = norm(epilogue)
        ba = norm(ba_epilogue)
        wqkv = norm(wqkv_epilogue)

        def tied(var: str, idx: int, scope: str) -> bool:
            if var == "s_xsu":
                return True
            return bool(re.search(rf"\b{re.escape(var)}\s*=\s*s_xsu\[{idx}\]", scope))

        bad_patterns = {
            "second_row_offset_form": r"x_part_sums\s*\[\s*16\s*\+",
            "offset_after_variable_form": r"x_part_sums\s*\[[^\]]+\+\s*16\s*\]",
            "part_sum_16_way_loop": (
                r"for \([^)]*<\s*16[^)]*\)[^}]*x_part_sums\s*\["
            ),
        }
        for label, pattern in bad_patterns.items():
            with self.subTest(check=label):
                self.assertIsNone(
                    re.search(pattern, e),
                    f"epilogue 不得重复归约 x_part_sums: {label}",
                )

        self.assertNotIn(
            "x_part_sums",
            epilogue,
            "epilogue 只应消费 prologue 已归约的 s_xsu[2]",
        )

        formula_cases = [
            (
                "ba_row0_shift7",
                ba,
                r"\(\s*wsu\s*\+\s*(s_xsu\[0\]|xsu0)\s*\)\s*<<\s*7",
                0,
            ),
            (
                "ba_row1_shift7",
                ba,
                r"\(\s*wsu\s*\+\s*(s_xsu\[1\]|xsu1)\s*\)\s*<<\s*7",
                1,
            ),
            (
                "wqkv_row0_shift3",
                wqkv,
                r"\((s_xsu\[0\]|xsu0)\s*<<\s*3\)",
                0,
            ),
            (
                "wqkv_row1_shift3",
                wqkv,
                r"\((s_xsu\[1\]|xsu1)\s*<<\s*3\)",
                1,
            ),
        ]
        for label, scope, pattern, idx in formula_cases:
            with self.subTest(formula=label):
                match = re.search(pattern, scope)
                self.assertIsNotNone(match, f"公式锚点缺失: {label}")
                assert match is not None
                token = match.group(1)
                var = "s_xsu" if token.startswith("s_xsu") else token
                self.assertTrue(
                    tied(var, idx, scope),
                    f"公式中的 {var} 必须来自 s_xsu[{idx}]: {label}",
                )

    # S4: host selection is local to the exact part-sums capability.
    def test_s4_host_dispatch_selects_inside_part_branch_only(self) -> None:
        parser_name, _parser = self.require_parser()
        host = self.require_host()
        self.assertIsNotNone(self.part_if_else, "host 未找到 x_part_sums==16 分支")
        assert self.part_if_else is not None
        part_block, else_block = self.part_if_else

        h = norm(host)
        part = norm(part_block)
        fallback = norm(else_block)
        new_launch = f"{NEW_KERNEL}<<<"
        old_launch = f"{OLD_PXSUM_KERNEL}<<<"
        std_launch = f"{OLD_PREQUANT_KERNEL}<<<"

        checks = {
            "new_switch_called_in_part_branch": f"{parser_name}(" in part,
            "new_kernel_launched_in_part_branch": new_launch in part,
            "old_pxsum_launched_in_part_branch": old_launch in part,
            "old_pxsum_not_in_else": old_launch not in fallback,
            "new_kernel_not_in_else": new_launch not in fallback,
            "standard_prequant_in_else": std_launch in fallback,
            "standard_prequant_not_in_part": std_launch not in part,
            "new_launch_once_in_host": h.count(new_launch) == 1,
            "old_launch_once_in_host": h.count(old_launch) == 1,
            "standard_launch_once_in_host": h.count(std_launch) == 1,
        }
        for label, ok in checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"host 分发合同失败: {label}")

        parser_pos = part.find(f"{parser_name}(")
        new_pos = part.find(new_launch)
        old_pos = part.find(old_launch)
        self.assertGreaterEqual(parser_pos, 0)
        self.assertGreaterEqual(new_pos, 0)
        self.assertGreaterEqual(old_pos, 0)
        self.assertLess(
            parser_pos,
            new_pos,
            "新开关必须在新核发射前决定 part 分支内的二选一",
        )

    # S5: adding the opt-in consumer must not rename/delete either old kernel.
    def test_s5_legacy_kernels_and_signatures_retained(self) -> None:
        cases = {
            OLD_PREQUANT_KERNEL: (
                "const uint32_t* __restrict__ x_u32",
                "const float* __restrict__ x_scales",
                "const uint32_t* __restrict__ x_sums",
            ),
            OLD_PXSUM_KERNEL: (
                "const uint32_t* __restrict__ x_u32",
                "const float* __restrict__ x_scales",
                "const uint32_t* __restrict__ x_part_sums",
            ),
        }
        for kernel_name, anchors in cases.items():
            with self.subTest(kernel=kernel_name):
                self.assertIn(
                    kernel_name,
                    self.kernels,
                    f"现役核定义不得被改名或删除: {kernel_name}",
                )
                header, _body = self.kernels[kernel_name]
                header_norm = norm(header)
                self.assertIn("__global__", header)
                positions = []
                for anchor in anchors:
                    pos = header_norm.find(norm(anchor))
                    self.assertGreaterEqual(
                        pos, 0, f"{kernel_name} 签名锚点缺失: {anchor}"
                    )
                    positions.append(pos)
                self.assertEqual(
                    positions,
                    sorted(positions),
                    f"{kernel_name} 前三参数顺序必须保持不变",
                )


if __name__ == "__main__":
    unittest.main()
