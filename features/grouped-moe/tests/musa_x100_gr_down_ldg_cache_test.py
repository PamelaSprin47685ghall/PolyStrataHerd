#!/usr/bin/env python3
"""Wave X100 GR down vec4 __ldg 独立克隆静态合同（只审源码）。

窄命题边界：
  - 现役 ``imma_gr_down_136_f32m_smem4k_vec4_r2_kernel`` 的 SMEM 布局、
    点积顺序、屏障、归约树与 ``partials`` 写回保持不动；新核只能把
    只读激活 ``float4`` 与权重 ``uint4`` 全局载入改为 ``__ldg``。
  - 新核必须独立定义且默认关闭；开关关闭、或原 vec4 资格不满足时，
    必须继续走原有分支，尤其原 vec4 分支内的现役发射逐字可达。
  - 本测试只证明源码级隔离与骨架等价，不证明 ELF 资源、运行数值或
    性能结论；这些见证在文末明确列为未覆盖轴。

Algorithm G 坐标（同一需求子集下不按要求名称去重）：
  rows {1, 2} x 新开关 {关, 开} x 原 vec4 资格 {满足, 不满足}
  x 指针 {16B 对齐, 非对齐} x 载入 {激活 float4, 权重 uint4, partials 写}
  x 执行 {普通 stream, Graph capture/replay}
  -> {现役 down 核, __ldg 克隆核, 其它既有 down 分支}。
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

ENV_NAME = "HERD_MUSA_GR_DOWN_LD128_CACHE"
GETENV_EXACT = f'std::getenv("{ENV_NAME}")'
PARSER_FN = "imma_gr_down_ld128_cache_enabled"
OLD_KERNEL = "imma_gr_down_136_f32m_smem4k_vec4_r2_kernel"
NEW_KERNEL = "imma_gr_down_136_f32m_smem4k_vec4_ldg_r2_kernel"

OLD_LAUNCH = (
    f"{OLD_KERNEL}<<<dgrid_noq,256,0,s>>>"
    "(wd_u4,gr_xn,partials,w_down.n_in,n_pad,rows);"
)
NEW_LAUNCH = (
    f"{NEW_KERNEL}<<<dgrid_noq,256,0,s>>>"
    "(wd_u4,gr_xn,partials,w_down.n_in,n_pad,rows);"
)

# S5: static source inspection cannot witness these runtime axes.  Keep them
# explicit so a green contract is never mistaken for device validation.
RUNTIME_UNCOVERED_AXES = (
    "rows=1 时第二行零填与 rows=2 时双行 partials 分别逐位一致",
    "gr_xn 与 w_down 的 16B 对齐成立，非对齐指针不会误入 __ldg float4/uint4 路径",
    "Graph capture/replay 多次执行与普通 stream 发射结果一致",
    "partials 全元素与现役核数值逐位一致，覆盖零、极值、次正规与非有限输入",
    "ELF 的 VGPR、SMEM、priv、atom、has_barrier 与实际占用档",
    "远端物理 beat、双槽 token prefix 与 rep3 实测不退化",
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


def extract_static_bool_definitions(text: str, name: str) -> list[str]:
    """Extract exact ``static bool name() noexcept`` definitions.

    The generic named-definition scan can mistake ``if (name()) { ... }`` for a
    definition because the call also ends before a braced block. This exact
    signature scan keeps the dispatch call out of the parser count.
    """
    definitions: list[str] = []
    pattern = rf"\bstatic\s+bool\s+{re.escape(name)}\s*\(\s*\)\s*noexcept\s*\{{"
    for match in re.finditer(pattern, text):
        open_brace = match.end() - 1
        end = find_matching(text, open_brace, "{", "}")
        if end >= 0:
            definitions.append(text[match.start() : end + 1])
    return definitions


def extract_global_kernel_records(text: str) -> list[dict[str, object]]:
    """Return every __global__ definition without collapsing duplicate names."""
    records: list[dict[str, object]] = []
    for match in re.finditer(r"__global__\b", text):
        open_brace = text.find("{", match.end())
        semi = text.find(";", match.end())
        if open_brace < 0 or (0 <= semi < open_brace):
            continue
        header = text[match.start() : open_brace]
        candidates = [
            candidate
            for candidate in re.findall(r"\b([A-Za-z_]\w*)\s*\(", header)
            if candidate != "__launch_bounds__"
        ]
        if not candidates:
            continue
        end = find_matching(text, open_brace, "{", "}")
        if end < 0:
            raise AssertionError(f"__global__ 定义花括号未闭合: {candidates[-1]}")
        records.append(
            {
                "name": candidates[-1],
                "start": match.start(),
                "header": header,
                "body": text[open_brace : end + 1],
            }
        )
    return records


def extract_braced_block(text: str, open_brace: int) -> tuple[str, int] | None:
    if open_brace < 0 or open_brace >= len(text) or text[open_brace] != "{":
        return None
    close_brace = find_matching(text, open_brace, "{", "}")
    if close_brace < 0:
        return None
    return text[open_brace : close_brace + 1], close_brace


def extract_if_else(
    text: str, pattern: str
) -> tuple[re.Match[str], str, str, int] | None:
    """Extract one if-block and its optional directly following else-block."""
    match = re.search(pattern, text)
    if not match:
        return None
    open_brace = text.find("{", match.start(), match.end())
    extracted = extract_braced_block(text, open_brace)
    if extracted is None:
        return None
    if_block, close_brace = extracted
    rest = text[close_brace + 1 :]
    else_match = re.match(r"\s*else\s*\{", rest)
    if not else_match:
        return match, if_block, "", close_brace
    else_open = close_brace + 1 + else_match.end() - 1
    else_extracted = extract_braced_block(text, else_open)
    if else_extracted is None:
        return match, if_block, "", close_brace
    else_block, else_close = else_extracted
    return match, if_block, else_block, else_close


class MusaX100GrDownLdgCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_raw = read_text(REPACK)
        cls.repack = strip_comments(cls.repack_raw)
        cls.repack_norm = norm(cls.repack)
        cls.repack_compact = compact(cls.repack)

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

        cls.parser_definitions = extract_static_bool_definitions(
            cls.repack, PARSER_FN
        )
        cls.kernel_records = extract_global_kernel_records(cls.repack)
        cls.old_records = [
            record for record in cls.kernel_records if record["name"] == OLD_KERNEL
        ]
        cls.new_records = [
            record for record in cls.kernel_records if record["name"] == NEW_KERNEL
        ]
        cls.dispatch = cls._locate_dispatch()

    @classmethod
    def _locate_dispatch(cls) -> dict[str, object] | None:
        old_launch_pos = cls.repack.find(f"{OLD_KERNEL}<<<")
        if old_launch_pos < 0:
            return None
        region_start = cls.repack.rfind(
            "const bool noq_vec4 = imma_gr_noq_vec4_enabled();",
            0,
            old_launch_pos,
        )
        if region_start < 0:
            return None
        region = cls.repack[region_start : old_launch_pos + len(OLD_KERNEL) + 512]

        branch_matches = list(
            re.finditer(
                r"else\s+if\s*\(\s*noq_vec4\s*\)\s*\{",
                cls.repack[:old_launch_pos],
            )
        )
        if not branch_matches:
            return None
        branch_match = branch_matches[-1]
        branch_open = cls.repack.find("{", branch_match.start(), branch_match.end())
        extracted_branch = extract_braced_block(cls.repack, branch_open)
        if extracted_branch is None:
            return None
        branch_block, branch_close = extracted_branch

        nested = extract_if_else(
            branch_block,
            rf"if\s*\(\s*{re.escape(PARSER_FN)}\s*\(\)\s*\)\s*\{{",
        )
        if nested is None:
            nested_if = ""
            nested_else = ""
        else:
            _match, nested_if, nested_else, _close = nested

        return {
            "old_launch_pos": old_launch_pos,
            "region_start": region_start,
            "region": region,
            "branch_start": branch_match.start(),
            "branch_header": cls.repack[branch_match.start() : branch_open + 1],
            "branch_block": branch_block,
            "branch_close": branch_close,
            "nested_if": nested_if,
            "nested_else": nested_else,
            "after_branch": cls.repack[branch_close + 1 : branch_close + 512],
        }

    def require_parser(self) -> str:
        self.assertEqual(
            len(self.parser_definitions),
            1,
            f"{PARSER_FN} 必须恰有一个定义，实得 {len(self.parser_definitions)}",
        )
        return self.parser_definitions[0]

    def require_single_kernel(
        self, records: list[dict[str, object]], name: str
    ) -> dict[str, object]:
        self.assertEqual(
            len(records),
            1,
            f"{name} 必须恰有一个 __global__ 定义，实得 {len(records)}",
        )
        return records[0]

    def require_old_kernel(self) -> dict[str, object]:
        return self.require_single_kernel(self.old_records, OLD_KERNEL)

    def require_new_kernel(self) -> dict[str, object]:
        return self.require_single_kernel(self.new_records, NEW_KERNEL)

    def require_dispatch(self) -> dict[str, object]:
        self.assertIsNotNone(self.dispatch, "未定位到原 noq_vec4 GR down 分发支")
        assert self.dispatch is not None
        return self.dispatch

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
            f"{ENV_NAME} 的精确 getenv 须全实现源码恰 1 处，实得 {hits}",
        )

        parser = self.require_parser()
        pc = compact(parser)
        first_false = pc.find("returnfalse;")
        abort_pos = pc.find("std::abort();")
        self.assertGreaterEqual(first_false, 0, "解析器缺少默认 OFF 的 return false")
        self.assertGreaterEqual(abort_pos, 0, "解析器缺少 fail-closed abort")
        before_first_false = pc[:first_false]

        checks = {
            "bool_noexcept_signature": bool(
                re.search(
                    rf"staticbool{PARSER_FN}\(\)noexcept",
                    compact(self.repack),
                )
            ),
            "getenv_once_in_parser": parser.count(GETENV_EXACT) == 1,
            "unset_is_off": "!v" in before_first_false,
            "empty_is_off": "v[0]=='\\0'" in before_first_false,
            "zero_is_off": "v[0]=='0'&&v[1]=='\\0'" in before_first_false,
            "one_is_on": "v[0]=='1'&&v[1]=='\\0'" in pc and "returntrue;" in pc,
            "exactly_one_true_return": pc.count("returntrue;") == 1,
            "named_stderr": "std::fprintf(stderr" in norm(parser)
            and ENV_NAME in parser,
            "abort_after_default_off": first_false < abort_pos,
            "no_silent_strcmp_off": "std::strcmp" not in parser,
        }
        for label, ok in checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"解析器合同失败: {label}\n{parser}")

    # S2: a separate global kernel changes only the two read-only load kinds.
    def test_s2_standalone_kernel_contains_only_ldg_loads(self) -> None:
        old = self.require_old_kernel()
        new = self.require_new_kernel()
        old_header = str(old["header"])
        old_body = str(old["body"])
        new_header = str(new["header"])
        new_body = str(new["body"])
        new_full = new_header + new_body
        new_compact = compact(new_full)

        def prefix_has_template(record: dict[str, object]) -> bool:
            start = int(record["start"])
            previous_close = self.repack.rfind("}", 0, start)
            prefix = self.repack[previous_close + 1 : start]
            return "template" in prefix

        declaration_checks = {
            "old_is_plain_global": "__global__" in old_header
            and not prefix_has_template(old),
            "new_is_plain_global": "__global__" in new_header
            and not prefix_has_template(new),
            "old_launch_bounds": "__launch_bounds__(256,4)"
            in compact(old_header),
            "new_launch_bounds": "__launch_bounds__(256,4)"
            in compact(new_header),
            "new_name_is_distinct": OLD_KERNEL != NEW_KERNEL,
            "new_does_not_call_old": OLD_KERNEL not in new_full,
            "old_has_no_ldg_or_new_parser": "__ldg(" not in old_body
            and PARSER_FN not in old_body,
        }
        for label, ok in declaration_checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"独立新核合同失败: {label}")

        signature_anchors = (
            "constuint4*__restrict__w_down",
            "constfloat*__restrict__gr_xn",
            "float*__restrict__partials",
            "intn_in,intn_out_padded,introws",
        )
        for name, header in ((OLD_KERNEL, old_header), (NEW_KERNEL, new_header)):
            with self.subTest(kernel=name, check="signature_order"):
                hc = compact(header)
                positions = [hc.find(anchor) for anchor in signature_anchors]
                self.assertTrue(
                    all(pos >= 0 for pos in positions),
                    f"{name} 签名锚点缺失: {signature_anchors}",
                )
                self.assertEqual(
                    positions,
                    sorted(positions),
                    f"{name} 参数顺序必须保持不变",
                )

        pointer_anchors = {
            "activation0_float4_pointer": (
                "constfloat4*x0_4=reinterpret_cast<constfloat4*>("
                "gr_xn+size_t(ks)*2048u);"
            ),
            "activation1_float4_pointer": (
                "constfloat4*x1_4=reinterpret_cast<constfloat4*>("
                "gr_xn+8192u+size_t(ks)*2048u);"
            ),
            "weight_uint4_pointer": "constuint4*wp=w_down+",
        }
        for label, anchor in pointer_anchors.items():
            with self.subTest(check=label):
                self.assertIn(anchor, new_compact)

        load_checks = {
            "activation_row0_ldg": "__ldg(x0_4+p*128+c_ld)" in new_compact,
            "activation_row1_ldg": "__ldg(x1_4+p*128+c_ld)" in new_compact,
            "weight_uint4_ldg": (
                "__ldg(wp+size_t(p*k_p+kt-k_sub)*256u)" in new_compact
            ),
            "exactly_three_ldg_calls": new_body.count("__ldg(") == 3,
            "no_plain_activation_or_weight_load_left": (
                "x0_4[p*128+c_ld]" not in new_compact
                and "x1_4[p*128+c_ld]" not in new_compact
                and "wp[size_t(p*k_p+kt-k_sub)*256u]" not in new_compact
            ),
        }
        for label, ok in load_checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"__ldg 载入合同失败: {label}")

        forbidden = {
            "ldca": r"\b__ldca\b",
            "stcs": r"\b__stcs\b",
            "musa_prefetch_only": r"\b__musa_prefetch_only\b",
            "prefetch": r"\bprefetch\b",
            "cp_async_asm": r"\bcp\.async\b",
            "pipeline_async": r"__pipeline_memcpy_async|pipeline_memcpy_async",
            "atomic_call": r"\batomic[A-Za-z_]*\s*\(",
        }
        for label, pattern in forbidden.items():
            with self.subTest(forbidden=label):
                self.assertIsNone(
                    re.search(pattern, new_full, flags=re.I),
                    f"新核不得引入禁用机制: {label}",
                )

    # S3: the new launch is nested in the pre-existing vec4 branch only.
    def test_s3_dispatch_is_prefixed_only_inside_existing_vec4_branch(self) -> None:
        dispatch = self.require_dispatch()
        branch_block = str(dispatch["branch_block"])
        branch_header = str(dispatch["branch_header"])
        nested_if = str(dispatch["nested_if"])
        nested_else = str(dispatch["nested_else"])
        after_branch = str(dispatch["after_branch"])
        region_norm = norm(str(dispatch["region"]))

        branch_checks = {
            "branch_is_noq_vec4": bool(
                re.match(
                    r"\s*else\s+if\s*\(\s*noq_vec4\s*\)\s*\{",
                    branch_header,
                )
            ),
            "new_parser_guards_new_kernel": bool(
                re.search(
                    rf"if\s*\(\s*{re.escape(PARSER_FN)}\s*\(\)\s*\)\s*\{{",
                    branch_block,
                )
            ),
            "new_launch_exact_in_if": NEW_LAUNCH in compact(nested_if),
            "old_launch_exact_in_else": OLD_LAUNCH in compact(nested_else),
            "new_launch_absent_from_else": NEW_LAUNCH not in compact(nested_else),
            "old_launch_absent_from_if": OLD_LAUNCH not in compact(nested_if),
            "new_launch_once_filewide": self.repack_compact.count(NEW_LAUNCH) == 1,
            "old_launch_once_filewide": self.repack_compact.count(OLD_LAUNCH) == 1,
            "parser_call_count_is_definition_plus_dispatch": self.repack.count(
                f"{PARSER_FN}("
            )
            == 2,
            "next_fallback_is_legacy_r2": bool(
                re.match(
                    r"\s*else\s*\{\s*"
                    r"imma_gr_down_136_f32m_smem4k_r2_kernel<false><<<",
                    after_branch,
                )
            ),
        }
        for label, ok in branch_checks.items():
            with self.subTest(check=label):
                self.assertTrue(ok, f"分发隔离合同失败: {label}")

        ordered_anchors = (
            "const bool noq_vec4 = imma_gr_noq_vec4_enabled();",
            "if (use_noq_4k_r34) {",
            "} else if (w_down.is_u4) {",
            "} else if (noq_dn_v2 == 1) {",
            "} else if (noq_dn_v2 == 2) {",
            "} else if (noq_dn_v2 == 3) {",
            "} else if (noq_vec4) {",
        )
        # Search sequentially: the r34 subchain also contains an earlier
        # noq_vec4 branch, so an unconstrained first-match search would bind
        # the final anchor to the wrong branch.
        positions: list[int] = []
        cursor = 0
        for anchor in ordered_anchors:
            pos = region_norm.find(anchor, cursor)
            positions.append(pos)
            if pos >= 0:
                cursor = pos + len(anchor)
        self.assertTrue(
            all(pos >= 0 for pos in positions),
            f"原分发资格链锚点缺失: {list(zip(ordered_anchors, positions))}",
        )
        self.assertEqual(
            positions,
            sorted(positions),
            "新核只能前置到原分支链末端的 noq_vec4 分支内",
        )
        self.assertEqual(
            region_norm[
                positions[-1] + 2 : positions[-1] + 2 + len(norm(branch_header))
            ],
            norm(branch_header),
            "顺序锚点末项必须与已定位的原 vec4 发射支相同",
        )

    # S4: after erasing only name/load spellings, kernels are textually equal.
    def test_s4_new_kernel_matches_existing_skeleton_after_load_erasure(self) -> None:
        old = self.require_old_kernel()
        new = self.require_new_kernel()

        def canonical(record: dict[str, object], *, is_new: bool) -> str:
            text = compact(str(record["header"]) + str(record["body"]))
            text = text.replace(OLD_KERNEL, "<KERNEL>").replace(
                NEW_KERNEL, "<KERNEL>"
            )
            if is_new:
                replacements = {
                    "__ldg(x0_4+p*128+c_ld)": "x0_4[p*128+c_ld]",
                    "__ldg(x1_4+p*128+c_ld)": "x1_4[p*128+c_ld]",
                    "__ldg(wp+size_t(p*k_p+kt-k_sub)*256u)": (
                        "wp[size_t(p*k_p+kt-k_sub)*256u]"
                    ),
                }
                for source, target in replacements.items():
                    self.assertEqual(
                        text.count(source),
                        1,
                        f"新核目标载入表达式必须恰出现一次: {source}",
                    )
                    text = text.replace(source, target)
            return text

        old_canonical = canonical(old, is_new=False)
        new_canonical = canonical(new, is_new=True)
        if old_canonical != new_canonical:
            limit = min(len(old_canonical), len(new_canonical))
            diff = next(
                (i for i in range(limit) if old_canonical[i] != new_canonical[i]),
                limit,
            )
            lo = max(0, diff - 100)
            hi = diff + 160
            self.fail(
                "去掉核名与三处目标载入后，新旧核仍不一致；"
                f"first_diff={diff}\nold={old_canonical[lo:hi]}\n"
                f"new={new_canonical[lo:hi]}"
            )

        old_body = str(old["body"])
        new_body = str(new["body"])
        key_anchors = (
            "__shared__float4sx4[256];",
            "autodot4v_u8=[&](uint32_tww,float4v0,float4v1)",
            "dot4v_u8(wv.x,p0[0],p1[0]);",
            "dot4v_u8(wv.y,p0[4],p1[4]);",
            "dot4v_u8(wv.z,p0[8],p1[8]);",
            "dot4v_u8(wv.w,p0[12],p1[12]);",
            "float*sx=reinterpret_cast<float*>(sx4);",
            "sx[512+slot]=(sx[tid]+sx[tid+1])+(sx[tid+2]+sx[tid+3]);",
            "sx[576+slot]=(sx[256+tid]+sx[256+tid+1])+(sx[256+tid+2]+sx[256+tid+3]);",
            "partials[size_t(ks)*size_t(n_out_padded)+size_t(mr)]=s0;",
            "partials[(4u+size_t(ks))*size_t(n_out_padded)+size_t(mr)]=s1;",
        )
        for anchor in key_anchors:
            with self.subTest(key_anchor=anchor):
                self.assertIn(anchor, old_canonical)
                self.assertIn(anchor, new_canonical)

        self.assertEqual(
            old_body.count("__syncthreads()"),
            new_body.count("__syncthreads()"),
            "新旧核 __syncthreads 次数必须一致",
        )
        self.assertEqual(
            old_body.count("dot4v_u8("),
            new_body.count("dot4v_u8("),
            "新旧核 dot 调用次数必须一致",
        )

    # S5: keep unwitnessed runtime axes explicit rather than implying coverage.
    def test_s5_runtime_axes_remain_explicit_residuals(self) -> None:
        joined = "\n".join(RUNTIME_UNCOVERED_AXES)
        required_terms = (
            "rows=1",
            "rows=2",
            "16B 对齐",
            "非对齐",
            "Graph capture/replay",
            "逐位一致",
            "ELF",
            "VGPR",
            "has_barrier",
        )
        self.assertGreaterEqual(len(RUNTIME_UNCOVERED_AXES), 5)
        for term in required_terms:
            with self.subTest(runtime_axis=term):
                self.assertIn(term, joined)


if __name__ == "__main__":
    unittest.main()
