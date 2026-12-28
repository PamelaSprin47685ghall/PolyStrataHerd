#!/usr/bin/env python3
"""Wave X100 GR PMAX vector-tail producer 静态合同（只审源码）。

背景与窄命题边界：
  - 现役 X94 PMAX producer 把 fabs staging 写入已释放的 s_lo，尾同步后
    仅 rows 个线程各自用 16 次标量 SMEM 载入串行求 CTA 的 partial maximum。
  - 本合同验收的新变体是独立克隆：以额外对齐的 s_pmax4[8] 接收同样的
    final fabs 集合，再由每行一个线程读 4 个 float4 做寄存器 fmaxf 树。
    它故意保留尾部屏障，只隔离独立 staging 与向量尾读这一变量。
  - 关闭新开关时必须逐字回现役 pmax 核；pmax_buf 为空时不得进入任何
    PMAX 变体，仍走更外层原 vec4 producer。

Algorithm G 坐标（不能把同名项当重复项去重）：
  staging {s_lo 别名, s_pmax4 独立} × 尾同步 {同一次}
  × 尾读 {16 次标量, 4 次 float4} × rows {1, 2}
  × partial 覆盖 {b16 的 16 列全覆盖, 漏列, 串行槽位}
  × 分发 {新开关关, 新开关开, pmax_buf 空, UPDATE_R 真/假}。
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

ENV_NAME = "HERD_MUSA_GR_PMAX_TAIL_VEC"
GETENV_EXACT = f'std::getenv("{ENV_NAME}")'
PARSER_NAME = "imma_gr_pmax_tail_vec_enabled"
NEW_KERNEL = "imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_vec_r2_kernel"
OLD_KERNEL = "imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_pmax_r2_kernel"
NEW_TEMPLATE = "template <bool UPDATE_R, bool OPT_WARP = false>"

# 静态合同不能证明这些见证。保留为显式残差，供 MAIN/远端接力；源码绿灯
# 不得冒充 ELF、数值 0-ULP、Graph replay、prof4 或远端 beat 已经验收。
RUNTIME_UNCOVERED_AXES = (
    "ELF 的 VGPR<=48、SMEM、priv/atom/has_barrier 与实际占用档",
    "s_pmax4 的实际对齐与 32 个 final fabs 的 16B 槽位无越界/串行",
    "rows=1 时只写第一行 partial 与 rows=2 时双行 partial 分别正确",
    "零行、单行零、正负极值、最大绝对值位于 16 列各位置的覆写与最大值",
    "NaN 在 16 次串行 fmaxf 与 4xfloat4 fmaxf 树中的传播/屏蔽语义逐值一致",
    "Inf、次正规数与 -0/+0 下 partial_amax 及 out_mixed 与现役 pmax 核逐位一致",
    "同指针异生产者、跨 stream 与一次认领后第二消费者不会误用 stale PMAX",
    "Graph capture 时 PMAX 缓冲未预分配必须回退且不得捕获期分配",
    "Graph replay 多次执行的 partial_amax 与 out_mixed 均不串扰",
    "PROFILE_STAGE=4 的 gr0/gr1 桶显示 producer 尾税真实下降",
    "512-tok 双槽 pfx、rep3 与 beat/st0/st1/dr 不以退化接受率冒充收益",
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


def extract_static_bool_parser(text: str, name: str) -> str | None:
    """Return one ``static bool name(...)`` definition, never a call site."""
    for match in re.finditer(rf"\bstatic\s+bool\s+{re.escape(name)}\s*\(", text):
        open_paren = text.find("(", match.start())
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
            return text[match.start() : end + 1]
    return None


def extract_global_kernels(text: str) -> dict[str, list[tuple[int, str, str, str]]]:
    """Map name -> [(start, full-definition, header, body)]."""
    kernels: dict[str, list[tuple[int, str, str, str]]] = {}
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
        # Include the immediately preceding template line in the definition so a
        # templated branch accidentally added to the old kernel cannot hide.
        start = match.start()
        prefix = text.rfind("\n", 0, match.start())
        prev_start = text.rfind("\n", 0, prefix) + 1 if prefix >= 0 else 0
        prev_line = text[prev_start:match.start()].strip()
        if prev_line.startswith("template"):
            start = prev_start
            header = text[start:open_brace]
        full = text[start : end + 1]
        body = text[open_brace : end + 1]
        kernels.setdefault(candidates[-1], []).append((start, full, header, body))
    return kernels


def after_anchor_line(text: str, anchor: str) -> str:
    pos = text.find(anchor)
    if pos < 0:
        raise AssertionError(f"分段锚点缺失: {anchor}")
    newline = text.find("\n", pos)
    if newline < 0:
        raise AssertionError(f"分段锚点后无换行: {anchor}")
    return text[newline:]


def extract_if_branch(text: str, start: int) -> tuple[str, str, int] | None:
    """Extract an ``if { ... } else { ... }`` beginning at ``start``."""
    if not re.match(r"if\s*\(", text[start:]):
        return None
    open_paren = text.find("(", start)
    close_paren = find_matching(text, open_paren, "(", ")")
    if close_paren < 0:
        return None
    i = close_paren + 1
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    if_end = find_matching(text, i, "{", "}")
    if if_end < 0:
        return None
    if_block = text[i : if_end + 1]
    rest = text[if_end + 1 :]
    else_match = re.match(r"\s*else\s*\{", rest)
    if not else_match:
        return if_block, "", if_end
    else_open = if_end + 1 + else_match.end() - 1
    else_end = find_matching(text, else_open, "{", "}")
    if else_end < 0:
        return None
    return if_block, text[else_open : else_end + 1], else_end


class MusaX100GrPmaxTailVecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_raw = read_text(REPACK)
        cls.repack = strip_comments(cls.repack_raw)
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
        cls.parser = extract_static_bool_parser(cls.repack, PARSER_NAME)
        cls.kernels = extract_global_kernels(cls.repack)

    def require_parser(self) -> str:
        self.assertIsNotNone(self.parser, f"未找到 static bool 解析函数: {PARSER_NAME}")
        assert self.parser is not None
        return self.parser

    def require_kernel(self, name: str) -> tuple[int, str, str, str]:
        self.assertIn(name, self.kernels, f"未找到独立 __global__ 核定义: {name}")
        defs = self.kernels[name]
        self.assertEqual(len(defs), 1, f"{name} 必须恰有一个 __global__ 定义")
        return defs[0]

    # S1: one parser across implementation sources, default OFF, fail closed.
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

        parser = self.require_parser()
        p = norm(parser)
        checks = {
            "getenv_once": parser.count(GETENV_EXACT) == 1,
            "default_off_unset_or_empty": bool(
                re.search(
                    r"if \(!v \|\| v\[0\] == '\\0' \|\| "
                    r"\(v\[0\] == '0' && v\[1\] == '\\0'\)\) return false;",
                    p,
                )
            ),
            "zero_off_in_default_clause": bool(
                re.search(r"\(v\[0\] == '0' && v\[1\] == '\\0'\)\) return false;", p)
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
            with self.subTest(parser=PARSER_NAME, check=label):
                self.assertTrue(ok, f"解析器合同失败: {label}\n{parser}")
        self.assertLess(
            p.find("return false;"),
            p.find("std::abort();"),
            "默认 OFF 早退必须在非法值 abort 之前",
        )

    # S2: a separate kernel, an independent vector staging buffer, four reads.
    def test_s2_standalone_kernel_vector_tail_only(self) -> None:
        _start, full, header, body = self.require_kernel(NEW_KERNEL)
        _old_start, _old_full, old_header, old_body = self.require_kernel(OLD_KERNEL)
        b = body

        definition_positions = [
            m.start()
            for m in re.finditer(rf"\b{re.escape(NEW_KERNEL)}\s*\(", self.repack)
        ]
        launch_positions = [
            m.start()
            for m in re.finditer(
                rf"\b{re.escape(NEW_KERNEL)}\s*<\s*(?:true|false)\s*,\s*(?:true|false)\s*>\s*<<<",
                self.repack,
            )
        ]
        checks = {
            "global_definition": "__global__" in header,
            "single_definition_plus_launch": len(definition_positions) == 1
            and len(launch_positions) == 4,
            "same_update_template_not_branch": NEW_TEMPLATE in full,
            "dedicated_aligned_staging_object": bool(
                re.search(
                    r"__shared__\s+float4\s+s_pmax4\s*\[\s*8\s*\]\s*;",
                    b,
                )
            ),
            "float_view_of_staging": bool(
                re.search(
                    r"float\*\s+s_pmax\s*=\s*reinterpret_cast<float\*>\(s_pmax4\)\s*;",
                    b,
                )
            ),
            "staging_not_s_lo_tail": not re.search(
                r"s_lo\s*\[\s*r\s*\*\s*16\s*\+\s*row16\s*\]\s*=\s*fabsf\(val\)",
                b,
            ),
            "stages_final_fabs": bool(
                re.search(
                    r"s_pmax\s*\[\s*r\s*\*\s*16\s*\+\s*row16\s*\]\s*=\s*fabsf\(val\)\s*;",
                    b,
                )
            ),
            "four_float4_tail_loads": all(
                re.search(rf"pm4\[{idx}\]", b) for idx in range(4)
            ),
            "row_base_is_four_float4": bool(
                re.search(
                    r"const\s+float4\*\s+pm4\s*=\s*s_pmax4\s*\+\s*tid\s*\*\s*4\s*;",
                    b,
                )
            ),
            "no_16_step_scalar_loop": not re.search(
                r"for\s*\(\s*int\s+i\s*=\s*1\s*;\s*i\s*<\s*16\s*;",
                b,
            ),
            "no_scalar_smem_tail_indexing": not re.search(
                r"\bpm\s*\[\s*i\s*\]",
                b,
            ),
            "no_shfl": "__shfl" not in full,
            "no_atomic": not re.search(r"\batomic\w*", full),
        }
        for label, ok in checks.items():
            with self.subTest(kernel=NEW_KERNEL, check=label):
                self.assertTrue(ok, f"新核尾段合同失败: {label}")

        self.assertEqual(
            len(re.findall(r"\bpm4\[\d\]", b)),
            4,
            "尾段必须恰有 4 次 pm4[n] 向量读",
        )
        self.assertIn(
            "__global__",
            old_header,
            "现役 pmax 核必须保持为独立的旧定义基线",
        )
        self.assertIn(
            "s_lo[r * 16 + row16] = fabsf(val);",
            old_body,
            "旧核仍须保留 s_lo staging，作为新核对比基线",
        )

    # S3: erase only declaration/tail differences; the shared skeleton is exact.
    def test_s3_skeleton_identical_after_erasing_tail(self) -> None:
        _new_start, new_full, _new_header, new_body = self.require_kernel(NEW_KERNEL)
        _old_start, old_full, _old_header, old_body = self.require_kernel(OLD_KERNEL)

        staging_anchor = "__shared__ float s_mix[128];"
        self.assertIn(staging_anchor, new_body)
        self.assertIn(staging_anchor, old_body)
        # Comments were stripped before extraction; discard the rest of the
        # anchor line so comment-column whitespace cannot leak into the
        # verbatim skeleton comparison.
        new_after_staging = after_anchor_line(new_body, staging_anchor)
        old_after_staging = after_anchor_line(old_body, staging_anchor)
        for declaration in (
            "    __shared__ float4 s_pmax4[8];  \n",
            "    float* s_pmax = reinterpret_cast<float*>(s_pmax4);\n",
        ):
            self.assertIn(
                declaration,
                new_after_staging,
                f"新核独立 staging 声明缺失或已漂移: {declaration.strip()}",
            )
            new_after_staging = new_after_staging.replace(declaration, "", 1)

        out_anchor = "out_mixed[size_t(r) * 2048u + size_t(d)] = val;"
        self.assertIn(out_anchor, new_after_staging)
        self.assertIn(out_anchor, old_after_staging)
        new_before_tail, new_tail = new_after_staging.split(out_anchor, 1)
        old_before_tail, old_tail = old_after_staging.split(out_anchor, 1)
        # Wave X107 OPT_WARP branch writes final fabs before the non-OPT_WARP out_anchor.
        self.assertEqual(
            new_before_tail.count("s_pmax[tid] = fabsf(val);"),
            1,
            "新核 OPT_WARP 分支须恰有 1 处 s_pmax[tid] = fabsf(val);", 
        )
        self.assertEqual(
            old_before_tail.count("s_lo[tid] = fabsf(val);"),
            1,
            "旧核 OPT_WARP 分支须恰有 1 处 s_lo[tid] = fabsf(val);", 
        )
        new_before_tail = new_before_tail.replace(
            "s_pmax[tid] = fabsf(val);",
            "s_lo[tid] = fabsf(val);",
            1,
        )

        self.assertEqual(
            new_before_tail,
            old_before_tail,
            "擦除 s_pmax4 独立声明后，首段、UPDATE_R、四轮主循环、s_mix 与 "
            "out_mixed 公式主体必须逐字符一致",
        )

        required_old_tail = (
            "s_lo[r * 16 + row16] = fabsf(val);",
            "__syncthreads();",
            "if (tid < rows) {",
            "const float* pm = s_lo + tid * 16;",
            "float mx = pm[0];",
            "for (int i = 1; i < 16; ++i) mx = fmaxf(mx, pm[i]);",
            "partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;",
        )
        for anchor in required_old_tail:
            with self.subTest(old_tail_anchor=anchor):
                self.assertIn(anchor, old_tail)

        required_new_tail = (
            "s_pmax[r * 16 + row16] = fabsf(val);",
            "__syncthreads();",
            "if (tid < rows) {",
            "const float4* pm4 = s_pmax4 + tid * 4;",
            "const float4 q0 = pm4[0];",
            "const float4 q1 = pm4[1];",
            "const float4 q2 = pm4[2];",
            "const float4 q3 = pm4[3];",
            "partial_amax[size_t(tid) * 128u + size_t(b16)] = mx;",
        )
        for anchor in required_new_tail:
            with self.subTest(new_tail_anchor=anchor):
                self.assertIn(anchor, new_tail)

        self.assertEqual(
            new_full.count("__syncthreads()"),
            old_full.count("__syncthreads()"),
            "向量尾变体故意保留同等同步点；同步数变化意味着混入第二变量",
        )

    # S4: new path is local to pmax_buf and leaves publication after branching.
    def test_s4_dispatch_only_inside_pmax_buf_branch(self) -> None:
        text = self.repack
        pmax_match = re.search(r"\bif\s*\(\s*pmax_buf\s*\)\s*\{", text)
        self.assertIsNotNone(pmax_match, "未找到唯一的 if (pmax_buf) 分发入口")
        assert pmax_match is not None
        extracted = extract_if_branch(text, pmax_match.start())
        self.assertIsNotNone(extracted, "pmax_buf 分支抽取失败")
        assert extracted is not None
        pmax_if, pmax_else, pmax_end = extracted

        inner_match = re.search(
            rf"\bif\s*\(\s*{re.escape(PARSER_NAME)}\s*\(\s*\)\s*\)",
            pmax_if,
        )
        self.assertIsNotNone(inner_match, "pmax_buf 内未找到新解析器前置选择")
        assert inner_match is not None
        inner = extract_if_branch(pmax_if, inner_match.start())
        self.assertIsNotNone(inner, "新开关内层 if/else 抽取失败")
        assert inner is not None
        new_branch, old_branch, inner_end = inner

        new_launch_re = (
            rf"{re.escape(NEW_KERNEL)}\s*<\s*(?:true|false)\s*,\s*(?:true|false)\s*>\s*<<<"
        )
        old_launch_re = (
            rf"{re.escape(OLD_KERNEL)}\s*<\s*(?:true|false)\s*,\s*(?:true|false)\s*>\s*<<<"
        )

        def launch_templates(branch: str, kernel: str) -> list[tuple[str, str]]:
            return re.findall(
                rf"{re.escape(kernel)}\s*<\s*(true|false)\s*,\s*(true|false)\s*>\s*<<<",
                branch,
            )

        expected_templates = [
            ("true", "true"),
            ("false", "true"),
            ("true", "false"),
            ("false", "false"),
        ]
        checks = {
            "new_branch_has_both_templates": launch_templates(new_branch, NEW_KERNEL)
            == expected_templates,
            "old_branch_has_both_templates": launch_templates(old_branch, OLD_KERNEL)
            == expected_templates,
            "new_branch_has_no_old_launch": not re.search(old_launch_re, new_branch),
            "old_branch_has_no_new_launch": not re.search(new_launch_re, old_branch),
            "pmax_empty_else_has_no_new_launch": not re.search(
                new_launch_re, pmax_else
            ),
            "pmax_empty_else_has_no_old_pmax_launch": not re.search(
                old_launch_re, pmax_else
            ),
            "pmax_empty_keeps_plain_vec4": bool(
                re.search(
                    r"imma_gr_up_gate_mean_128cta_f32magic_v3_vec4_r2_kernel"
                    r"\s*<\s*(?:true|false)\s*,\s*(?:true|false)\s*>\s*<<<",
                    pmax_else,
                )
            ),
            "new_launches_total_two_templates": len(
                re.findall(new_launch_re, text)
            )
            == 4,
            "old_launches_total_two_templates": len(
                re.findall(old_launch_re, text)
            )
            == 4,
        }
        for label, ok in checks.items():
            with self.subTest(dispatch=label):
                self.assertTrue(ok, f"PMAX 分发合同失败: {label}")

        # g_last_pmax_* publication is inside if (pmax_buf), after the inner
        # tail-vec if/else and before that outer block closes (then else).
        publication_zone = pmax_if[inner_end + 1 :]
        self.assertTrue(
            publication_zone.rstrip().endswith("}"),
            "发布区必须位于 pmax_buf 外层块闭合之前",
        )
        publication_lines = (
            "g_last_pmax_x_ptr[udev] = out_mixed;",
            "g_last_pmax_rows[udev] = rows;",
            "g_last_pmax_n[udev] = 2048;",
            "g_last_pmax_stream[udev] = static_cast<void*>(s);",
        )
        positions = []
        for line in publication_lines:
            with self.subTest(publication=line):
                pos = publication_zone.find(line)
                self.assertGreaterEqual(
                    pos, 0, "两分支之后必须保留统一的 g_last_pmax 发布赋值"
                )
                positions.append(pos)
        self.assertEqual(
            positions,
            sorted(positions),
            "g_last_pmax 四项发布赋值必须保持既有顺序",
        )

    # S5: keep the runtime evidence boundary explicit and non-empty.
    def test_s5_runtime_axes_remain_explicit(self) -> None:
        required = (
            "ELF",
            "VGPR",
            "has_barrier",
            "对齐",
            "rows=1",
            "rows=2" if "rows=2" in " ".join(RUNTIME_UNCOVERED_AXES) else "双行",
            "NaN",
            "Graph capture",
            "PROFILE_STAGE=4",
            "512-tok",
        )
        joined = "\n".join(RUNTIME_UNCOVERED_AXES)
        self.assertGreaterEqual(len(RUNTIME_UNCOVERED_AXES), 8)
        for token in required:
            with self.subTest(runtime_axis=token):
                self.assertIn(token, joined)


if __name__ == "__main__":
    unittest.main()
