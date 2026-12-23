#!/usr/bin/env python3
"""Wave X99 GDN inline-PMAX R2 钢铁人静态合同（只审源码，不跑引擎/远端）。

背景与被测命题（只关已测过的窄形态，不把整类路线写死）：
  - 现存 192-CTA ``imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel``
    虽为 0-ULP，但每 CTA 仍全量重读两行 FP32 重算 2048 维 row amax，
    且现有形态为 56V；它只关闭“全冗余 amax + 56V”窄命题。
  - 本合同验收的未试变体是：GR_up 已产
    ``partial_amax[2][128]`` 后，GDN conv 消费者用一个独立新核首趟
    读 partial、寄存器/SMEM 内 pack 自用 tile，并维持标准本地 row-sum
    语义；不复活 X94 的 ``x_part_sums``/pxsum 消费者契约。
  - 新路只允许认领“同设备、同 x 指针、rows=2、n=2048、同 stream、
    x 16B 对齐”的一次性 PMAX 产物。认领失败必须无条件落回原
    ``imma_quant_compact_u8_gdn_scratch`` + prequant 路。

Algorithm G 坐标（同一需求子集下保留不同见证行，不按开关名去重）：
  生产者 {GR_up 本次 out_mixed, 同指针异生产者, 已释放/已认领}
  × 设备/流 {同 dev 同 stream, 异 dev, 异 stream, capture 未预分配}
  × 形状 {rows=2, rows!=2} × 对齐 {16B, 非 16B}
  × 行数据 {双零行, 单零行, 最大值列边界, NaN/非有限}
  × 后果 {新核, 原 scratch+prequant}。
本静态合同只能锁接线与源码语义锚；上方运行期组合仍须由远端/KL/
逐 token 验收覆盖，见文件尾 ``RUNTIME_UNCOVERED_AXES`` 与最终交接。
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
GDN_LEAP = REPO / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

ENV_NAME = "HERD_MUSA_GDN_INLINE_PMAX_R2"
OLD_ENV_NAME = "HERD_MUSA_GR_PMAX_QUANT"
GETENV_EXACT = f'std::getenv("{ENV_NAME}")'
OLD_PARSER = "imma_gr_pmax_quant_enabled"
GATES_FN = "imma_mixed2_gdn_conv_gates_r2"
RELEASE_FN = "imma_release_repack_scratch"
OLD_INLINE_KERNEL = "imma_mixed2_u4u8_inline_gdn_conv_192_0shfl_r2_kernel"
HEAD32_BODY = "leap_q4_gdn_raw_fp16_head32_512_musa_body"

# 静态合同无法证明这些运行期见证；保留为显式未覆盖轴，禁止在交接时
# 把“源码里有条件”冒充为已运行验证。
RUNTIME_UNCOVERED_AXES = (
    "同 x 指针异生产者时不得误认领上一次 partial_amax",
    "同一产物二次认领必须因 one-shot 清理而回退",
    "异 stream 与异 device 不得跨流/跨卡认领",
    "双零行、单零行、零与非零混合行的 scale/inv/sum",
    "最大值位于列 0/15/16/1024/2047 与并列最大值的逐位一致性",
    "NaN/Inf/次正规输入下 fmaxf 传播与 prequant 的逐位一致性",
    "rows!=2 不得误入 R2 新核",
    "x 或 partial_amax 非 16B 对齐必须回退",
    "Graph capture 时 PMAX 缓冲未预分配必须回退且不得在捕获期分配",
)


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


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


def first_match(pattern: str, text: str) -> re.Match[str] | None:
    return re.search(pattern, text, flags=re.S)


class MusaX99GdnInlinePmaxR2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_raw = read_text(REPACK)
        cls.repack = strip_comments(cls.repack_raw)
        cls.repack_norm = norm(cls.repack)
        cls.gdn = strip_comments(read_text(GDN_LEAP))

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

        cls.stream_vars = sorted(
            set(re.findall(r"\bg_last_pmax\w*stream\w*\b", cls.repack))
        )
        cls.parser_name, cls.parser_slice = cls._discover_parser()
        cls.kernels = extract_global_kernels(cls.repack)
        cls.gates = cls._discover_gates()
        cls.new_kernel_name, cls.new_kernel = cls._discover_new_kernel()

    @classmethod
    def _discover_parser(cls) -> tuple[str | None, str | None]:
        names = sorted(
            set(
                re.findall(
                    r"\b([A-Za-z_]\w*gdn_inline_pmax_r2\w*)\s*\(",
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

    @classmethod
    def _discover_gates(cls) -> str | None:
        for definition in extract_named_definitions(cls.repack, GATES_FN):
            if (
                OLD_INLINE_KERNEL in definition
                and "imma_quant_compact_u8_gdn_scratch(" in definition
            ):
                return definition
        return None

    @classmethod
    def _discover_new_kernel(cls) -> tuple[str | None, tuple[str, str] | None]:
        launched = (
            set(re.findall(r"\b([A-Za-z_]\w*)\s*<<<", cls.gates or "")) - {""}
        )
        for name, kernel in sorted(cls.kernels.items()):
            low = name.lower()
            header, _body = kernel
            if (
                "pmax" in low
                and "gdn" in low
                and "conv" in low
                and "r2" in low
                and "partial_amax" in header
                and name in launched
            ):
                return name, kernel
        return None, None

    def require_parser(self) -> tuple[str, str]:
        self.assertIsNotNone(self.parser_name, "未找到含新 getenv 的 PMAX 解析函数")
        self.assertIsNotNone(self.parser_slice, "新开关解析函数切片为空")
        assert self.parser_name is not None and self.parser_slice is not None
        return self.parser_name, self.parser_slice

    def require_gates(self) -> str:
        self.assertIsNotNone(self.gates, f"未找到真实 {GATES_FN} 分发定义")
        assert self.gates is not None
        return self.gates

    def require_kernel(self) -> tuple[str, tuple[str, str]]:
        self.assertIsNotNone(self.new_kernel_name, "gates_r2 未发射独立 PMAX 新核")
        self.assertIsNotNone(self.new_kernel, "独立 PMAX 新核定义为空")
        assert self.new_kernel_name is not None and self.new_kernel is not None
        return self.new_kernel_name, self.new_kernel

    # S1: one parser, default OFF, exact 0/1, named fail-closed abort.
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

        _name, parser = self.require_parser()
        p = norm(parser)
        checks = {
            "getenv_once": parser.count(GETENV_EXACT) == 1,
            "default_off": bool(
                re.search(
                    r"if \(!v(?: \|\| !v\[0\])?[^)]*\) return (?:false|0);",
                    p,
                )
            ),
            "zero_off": bool(
                re.search(
                    r"v\[0\] == '0' && v\[1\] == '\\0'[^}]*return (?:false|0);",
                    p,
                )
            ),
            "one_on": bool(
                re.search(
                    r"v\[0\] == '1' && v\[1\] == '\\0'[^}]*return (?:true|1);",
                    p,
                )
            ),
            "named_fprintf": "std::fprintf" in p and ENV_NAME in p,
            "abort": "std::abort();" in p,
            "no_silent_strcmp": not re.search(
                r"return v && std::strcmp\(v, \"1\"\) == 0", p
            ),
        }
        for label, ok in checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"解析器合同失败: {label}\n{parser}")

        default_pos = min(
            pos
            for pos in (p.find("return false;"), p.find("return 0;"))
            if pos >= 0
        )
        self.assertLess(
            default_pos,
            p.find("std::abort();"),
            "默认 OFF 早退必须在非法值 abort 之前",
        )

    # S2: a genuinely standalone device kernel, not a body-template graft.
    def test_s2_standalone_partial_amax_kernel(self) -> None:
        name, (header, body) = self.require_kernel()
        full = header + body
        checks = {
            "global_definition": "__global__" in header,
            "partial_amax_parameter": bool(
                re.search(r"\bpartial_amax\b", header)
            ),
            "partial_amax_consumed_in_body": "partial_amax" in body,
            "zero_atomic": re.search(r"\batomic\w*", full) is None,
            "no_head32_body_name": HEAD32_BODY not in full,
            "no_head32_call": re.search(r"\b\w*head32\w*\s*(?:<<<|\()", full, re.I)
            is None,
            "switch_not_in_gdn_leap": ENV_NAME not in self.gdn,
            "kernel_not_in_gdn_leap": name not in self.gdn,
        }
        for label, ok in checks.items():
            with self.subTest(kernel=name, check=label):
                self.assertTrue(ok, f"新核独立性合同失败: {label}")

    # S3: the claim is narrow, ordered, one-shot, and fail-safe.
    def test_s3_gated_claim_before_0shfl_and_fallback(self) -> None:
        parser_name, _parser = self.require_parser()
        kernel_name, _kernel = self.require_kernel()
        gates = self.require_gates()
        g = norm(gates)

        new_launch = g.find(f"{kernel_name}<<<")
        old_launch = g.find(f"{OLD_INLINE_KERNEL}<<<")
        self.assertGreaterEqual(new_launch, 0, "gates_r2 未发射 PMAX 新核")
        self.assertGreaterEqual(old_launch, 0, "gates_r2 丢失原 0-shfl 分支")
        self.assertLess(new_launch, old_launch, "PMAX claim 必须位于 inline_0shfl 分支前")

        parser_call = g.rfind(f"{parser_name}(", 0, new_launch)
        self.assertGreaterEqual(parser_call, 0, "新核发射前未见新开关解析器调用")
        claim = g[parser_call:new_launch]

        dev_var = None
        dev_match = re.search(
            r"\b((?:[A-Za-z_]\w*)?dev(?:\w*)?)\s*>=\s*0\s*&&\s*\1\s*<\s*8\b", claim
        )
        if dev_match:
            dev_var = dev_match.group(1)
        self.assertTrue(self.stream_vars, "缺少 g_last_pmax*_stream* 追踪变量")
        stream_var = next(
            (v for v in self.stream_vars if f"{v}[" in claim),
            self.stream_vars[0],
        )

        buf_match = re.search(
            r"([A-Za-z_]\w*)\s*=\s*imma_gr_pmax_buf\(", claim
        )
        buf_ok = False
        if buf_match:
            buf_name = re.escape(buf_match.group(1))
            buf_ok = bool(
                re.search(
                    rf"(?:if\s*\(\s*{buf_name}\b|&&\s*{buf_name}\b|{buf_name}\s*(?:!=|==)\s*nullptr)",
                    claim,
                )
            )

        index = r"\[[^\]]+\]"
        condition_checks = {
            "parser_on": f"{parser_name}(" in claim,
            "device_via_cuda_get_device": "cudaGetDevice(" in claim,
            "device_bounds": dev_var is not None,
            "same_x_pointer": bool(
                re.search(rf"g_last_pmax_x_ptr{index}\s*==\s*x\b", claim)
            ),
            "rows_two": bool(
                re.search(rf"g_last_pmax_rows{index}\s*==\s*2\b", claim)
            ),
            "n_2048": bool(
                re.search(rf"g_last_pmax_n{index}\s*==\s*2048\b", claim)
            ),
            "same_stream": bool(
                re.search(
                    rf"{re.escape(stream_var)}{index}\s*==\s*"
                    r"(?:s|stream|static_cast<(?:cudaStream_t|void\*)>\(stream\)|static_cast<void\*>\(s\))(?![A-Za-z0-9_])",
                    claim,
                )
            ),
            "x_16b_aligned": bool(
                re.search(
                    r"\(\s*reinterpret_cast<uintptr_t>\(x\)\s*&\s*15u?\s*\)\s*==\s*0u?",
                    claim,
                )
            ),
            "pmax_buffer_fetched": "imma_gr_pmax_buf(" in claim,
            "pmax_buffer_nonnull": buf_ok,
        }
        for label, ok in condition_checks.items():
            with self.subTest(claim_check=label):
                self.assertTrue(ok, f"PMAX claim 条件缺失: {label}\n{claim}")

        return_pos = g.find("return true;", new_launch)
        self.assertGreater(return_pos, new_launch, "PMAX 新核发射后未见 return true")
        claim_and_launch = g[parser_call:return_pos]
        clear_checks = {
            "clear_x_ptr": rf"g_last_pmax_x_ptr{index}\s*=\s*nullptr;",
            "clear_rows": rf"g_last_pmax_rows{index}\s*=\s*0;",
            "clear_n": rf"g_last_pmax_n{index}\s*=\s*0;",
            "clear_stream": rf"{re.escape(stream_var)}{index}\s*=\s*nullptr;",
        }
        for label, pattern in clear_checks.items():
            with self.subTest(claim_check=label):
                self.assertRegex(
                    claim_and_launch,
                    pattern,
                    f"成功认领后必须清理追踪状态: {label}",
                )

        scratch_pos = g.find("imma_quant_compact_u8_gdn_scratch(", new_launch)
        prequant_pos = g.find("imma_mixed2_u4u8_prequant_gdn_conv_r2(", new_launch)
        self.assertGreater(scratch_pos, new_launch, "失败 fallback 丢失原 GDN scratch 量化")
        self.assertGreater(prequant_pos, scratch_pos, "失败 fallback 丢失原 prequant 消费")

    # S4: either switch may arm production; stream state has a full lifecycle.
    def test_s4_production_gate_and_stream_lifecycle(self) -> None:
        parser_name, _parser = self.require_parser()
        self.assertTrue(self.stream_vars, "缺少 g_last_pmax*_stream* 追踪变量")
        stream_var = self.stream_vars[0]

        production_call = self.repack_norm.find("imma_gr_pmax_buf(udev, s)")
        self.assertGreaterEqual(production_call, 0, "未找到 GR_up PMAX 生产缓冲获取点")
        production_window = self.repack_norm[
            max(0, production_call - 700) : production_call + 700
        ]
        gate_patterns = (
            rf"{OLD_PARSER}\(\)\s*\|\|\s*{re.escape(parser_name)}\(\)",
            rf"{re.escape(parser_name)}\(\)\s*\|\|\s*{OLD_PARSER}\(\)",
        )
        self.assertTrue(
            any(re.search(pattern, production_window) for pattern in gate_patterns),
            "GR_up 生产门必须是 (GR_PMAX OR 新开关)",
        )

        set_pos = self.repack_norm.find(
            "g_last_pmax_x_ptr[udev] = out_mixed;", production_call
        )
        self.assertGreater(set_pos, production_call, "未找到 PMAX 产物 x 指针置位")
        set_window = self.repack_norm[set_pos : set_pos + 500]
        self.assertRegex(
            set_window,
            rf"{re.escape(stream_var)}\[udev\]\s*=\s*(?:(?:s|stream)\b|static_cast<void\*>\((?:s|stream)\)|static_cast<cudaStream_t>\(stream\))\s*;",
            "PMAX 生产后必须同步记录 stream",
        )
        self.assertRegex(
            set_window,
            r"g_last_pmax_rows\[udev\]\s*=\s*rows;",
            "PMAX 生产后必须记录 rows",
        )
        self.assertRegex(
            set_window,
            r"g_last_pmax_n\[udev\]\s*=\s*2048;",
            "PMAX 生产后必须记录 n=2048",
        )

        releases = extract_named_definitions(self.repack, RELEASE_FN)
        self.assertEqual(len(releases), 1, f"{RELEASE_FN} 定义须恰 1 处")
        release = norm(releases[0])
        for label, pattern in {
            "release_clear_x": r"g_last_pmax_x_ptr\[dev\]\s*=\s*nullptr;",
            "release_clear_rows": r"g_last_pmax_rows\[dev\]\s*=\s*0;",
            "release_clear_n": r"g_last_pmax_n\[dev\]\s*=\s*0;",
            "release_clear_stream": (
                rf"{re.escape(stream_var)}\[dev\]\s*=\s*nullptr;"
            ),
        }.items():
            with self.subTest(check=label):
                self.assertRegex(release, pattern)

    # S5: scale/inverse/zero semantics must match the legacy pack exactly.
    def test_s5_scale_inverse_zero_and_pack_semantics(self) -> None:
        _name, (_header, body) = self.require_kernel()
        load_pos = body.find("load_chunk(0)")
        prologue = body[:load_pos] if load_pos >= 0 else body[:5000]
        p = norm(prologue)
        b = norm(body)

        scale_rx = (
            r"\(\s*([A-Za-z_]\w*)\s*>\s*0\.0f\s*\)\s*\?\s*"
            r"\(\s*\1\s*\*\s*\(1\.0f\s*/\s*127\.0f\)\s*\)\s*:\s*0\.0f"
        )
        inv_rx = (
            r"\(\s*([A-Za-z_]\w*)\s*>\s*0\.0f\s*\)\s*\?\s*"
            r"\(\s*127\.0f\s*/\s*\1\s*\)\s*:\s*0\.0f"
        )
        checks = {
            "partial_amax_read_before_pack": "partial_amax" in prologue,
            "no_rcpf_fast_in_reduction": "rcpf_fast" not in prologue,
            "no_fabs_x_rescan_in_prologue": "fabsf" not in prologue,
            "exact_scale_formula": bool(re.search(scale_rx, p)),
            "exact_inverse_formula": bool(re.search(inv_rx, p)),
            "pack_helper_used": "pack4_u8_from_f4(" in b,
            "zero_code": "0x80808080u" in b,
            "zero_sum_per_float4": bool(re.search(r"4u\s*\*\s*128u|\b512u\b", b)),
        }
        for label, ok in checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"PMAX 量化语义合同失败: {label}")

    # S6: standard scalar row sums only; the X94 part-sum contract stays dead.
    def test_s6_standard_local_row_sum_not_part_sums(self) -> None:
        _name, (header, body) = self.require_kernel()
        full = header + body
        f = norm(full)
        forbidden = (
            "x_part_sums",
            "x_part_sum",
            "part_xsum",
            "n_part_sums",
            "pxsum",
        )
        for token in forbidden:
            with self.subTest(forbidden_contract=token):
                self.assertNotIn(
                    token,
                    full,
                    f"新核不得复活 part-sum 消费者契约: {token}",
                )

        standard_checks = {
            "local_lsum_row0": r"\blsum0\b",
            "local_lsum_row1": r"\blsum1\b",
            "shared_scalar_xsu_pair": r"\bs_xsu\s*\[\s*2\s*\]",
            "consume_xsu_row0": r"\bs_xsu\s*\[\s*0\s*\]",
            "consume_xsu_row1": r"\bs_xsu\s*\[\s*1\s*\]",
        }
        for label, pattern in standard_checks.items():
            with self.subTest(check=label):
                self.assertRegex(f, pattern)


if __name__ == "__main__":
    unittest.main()
