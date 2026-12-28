#!/usr/bin/env python3
"""Wave X100 GDN head32 真 2-split/256T 静态对抗合同（不跑引擎/远端）。

被测命题
--------
在不改现役 ``head32_512`` body/kernel 与 legacy 分发的前提下，新增一条
只覆盖 rows=2 快栈子集的独立 2-split 生产者：

* 64 CTA x 256T（每 head 两个 tile），4 线程/行；
* 每线程仍持有与现役完全相同的四个 ``uint4`` 状态段；
* 只写未归一化 ``o_raw`` 与 ``[rows][v_heads][4]`` 四段 ``o_sq``，
  RMS/gate 继续由既有 exact-gate wo 消费端完成；
* host 资格不全时必须完整回到现役 ``state_only_rN``，snap 不得静默丢失。

这只关闭待验收的新形态，不把 LOWREG、RS4、单核 splitv 或 splitv_2k 的
旧负例扩写成整个 v-split 方向已关闭。静态源码只能证明接线与公式锚点；
VGPR、逐位状态和 Graph 行为仍属于文件尾声明的运行期未覆盖轴。

Algorithm G 坐标：同一 ``{R：按现役顺序产出 GDN 状态与 wo 输入}`` 下保留
rows × snap × 对齐 × 消费者可用性 × 数值极端值等不同见证，不按开关名去重。
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest


HERE = pathlib.Path(__file__).resolve().parent
FEATURE = HERE.parent
FEATURES = FEATURE.parent
REPO = FEATURES.parent
GDN_HIP = FEATURE / "src" / "gdn_leap.hip"
GDN_HPP = FEATURE / "include" / "leapquant" / "gdn_leap_gpu.hpp"
SEAMS = FEATURE / "src" / "seams_qwen4.cpp"

ENV_CANDIDATES = (
    "HERD_MUSA_GDN_HEAD32_VSPLIT2_256",
    "HERD_MUSA_GDN_HEAD32_VSPLIT_256",
    "HERD_MUSA_GDN_HEAD32_VSPLIT256",
    "HERD_MUSA_GDN_HEAD32_VSPLIT_2X256",
)
ENV_PATTERN = re.compile(r"HERD_\w*VSPLIT\w*256\w*|HERD_\w*256\w*VSPLIT\w*")

BODY_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_body"
KERNEL_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"
HOST_NAME = "leap_q4_gdn_raw_fp16_state_only_rN"
PROVIDER_NAME = "leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2"

RUNTIME_UNCOVERED_AXES = (
    "ELF 的 VGPR<=48、SMEM、priv/atom/has_barrier 与实际占用档",
    "rows=1 与 rows=2 在 host 分发中的实际选择",
    "最终 state、o_raw 与四段 ss 逐元素/逐半字一致",
    "零行、单行零、正负极值、次正规数下 state 与 ss 正确",
    "NaN/Inf 在 q/k、pred、o 与 o_sq 中的传播语义逐值一致",
    "qkv/state/out/ss 的 16B 对齐成立，非对齐指针不会误入新路",
    "snap mask 0、仅 bit0、仅后续 bit 时状态快照不丢失不串槽",
    "ss 缓冲在 Graph capture 前已预分配且跨 replay 生命周期有效",
    "Graph capture/replay 与普通 stream 的结果一致",
    "512-tok 双槽 beat、st0/st1/dr、pfx 与 rep3 实测",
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
    """Extract definitions named ``name``; skip declarations and calls."""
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
            # Include a possible template/qualifier lead-in for signature locks.
            start = max(
                text.rfind("template", 0, match.start()),
                text.rfind("__global__", 0, match.start()),
                text.rfind("__device__", 0, match.start()),
                text.rfind("inline ", 0, match.start()),
                text.rfind("static ", 0, match.start()),
                text.rfind("void ", 0, match.start()),
                text.rfind("bool ", 0, match.start()),
                text.rfind("int ", 0, match.start()),
            )
            definitions.append(text[(start if start >= 0 else match.start()) : end + 1])
    return definitions


def extract_global_kernels(text: str) -> dict[str, tuple[str, str]]:
    """Map kernel name -> (header, body), tolerant of __launch_bounds__."""
    kernels: dict[str, tuple[str, str]] = {}
    for match in re.finditer(r"__global__\b", text):
        open_brace = text.find("{", match.end())
        semi = text.find(";", match.end())
        if open_brace < 0 or (0 <= semi < open_brace):
            continue
        header = text[match.start() : open_brace]
        candidates = [
            c for c in re.findall(r"\b([A-Za-z_]\w*)\s*\(", header)
            if c != "__launch_bounds__"
        ]
        if not candidates:
            continue
        end = find_matching(text, open_brace, "{", "}")
        if end < 0:
            raise AssertionError(f"__global__ 定义花括号未闭合: {candidates[-1]}")
        kernels[candidates[-1]] = (header, text[open_brace : end + 1])
    return kernels


def ordered_positions(haystack: str, patterns: list[str]) -> list[int]:
    positions: list[int] = []
    cursor = 0
    for pattern in patterns:
        match = re.search(pattern, haystack[cursor:], flags=re.S)
        if match is None:
            return []
        positions.append(cursor + match.start())
        cursor += match.end()
    return positions


class MusaX100GdnHead32Vsplit2256Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_raw = read_text(GDN_HIP)
        cls.gdn = strip_comments(cls.gdn_raw)
        cls.gdn_norm = norm(cls.gdn)
        cls.hpp = strip_comments(read_text(GDN_HPP))
        cls.seams = strip_comments(read_text(SEAMS))
        cls.seams_norm = norm(cls.seams)

        cls.impl_sources: dict[str, str] = {}
        for path in FEATURES.glob("*/src/**/*"):
            if path.is_file() and path.suffix in {
                ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hip", ".hpp",
            }:
                cls.impl_sources[str(path.relative_to(REPO))] = strip_comments(
                    read_text(path)
                )
        for path in FEATURES.glob("*/include/**/*"):
            if path.is_file() and path.suffix in {".cuh", ".h", ".hpp"}:
                cls.impl_sources[str(path.relative_to(REPO))] = strip_comments(
                    read_text(path)
                )

        cls.env_name, cls.parser_name, cls.parser = cls._discover_switch()
        cls.kernels = extract_global_kernels(cls.gdn)
        cls.new_kernel_name, cls.new_kernel = cls._discover_new_kernel()
        cls.provider_defs = extract_named_definitions(cls.gdn, PROVIDER_NAME)
        cls.gate_corpus = cls._build_gate_corpus()

    @classmethod
    def _discover_switch(cls) -> tuple[str | None, str | None, str | None]:
        env_hits: dict[str, list[str]] = {}
        for rel, text in cls.impl_sources.items():
            for env in re.findall(r'std::getenv\("([A-Z0-9_]+)"\)', text):
                if env in ENV_CANDIDATES or ENV_PATTERN.fullmatch(env):
                    env_hits.setdefault(env, []).append(rel)

        # The recommended spelling wins; otherwise a single unambiguous spelling
        # from the whitelist/pattern is accepted. Multiple spellings are a
        # contract failure, not something to guess around.
        selected: str | None = None
        for candidate in ENV_CANDIDATES:
            if candidate in env_hits:
                selected = candidate
                break
        if selected is None and len(env_hits) == 1:
            selected = next(iter(env_hits))
        if selected is None:
            return None, None, None

        exact = f'std::getenv("{selected}")'
        for name in sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", cls.gdn))):
            for definition in extract_named_definitions(cls.gdn, name):
                if exact in definition:
                    return selected, name, definition
        return selected, None, None

    @classmethod
    def _discover_new_kernel(cls) -> tuple[str | None, tuple[str, str] | None]:
        candidates: list[tuple[str, tuple[str, str]]] = []
        for name, kernel in sorted(cls.kernels.items()):
            low = name.lower()
            if "vsplit" not in low or "256" not in low:
                continue
            if "scaled" in low or "splitv_scaled" in low:
                continue
            if "head32" not in low and "gdn" not in low:
                continue
            candidates.append((name, kernel))
        if len(candidates) != 1:
            return None, None
        return candidates[0]

    @classmethod
    def _build_gate_corpus(cls) -> str:
        needles = [
            x
            for x in (
                cls.parser_name,
                cls.new_kernel_name,
                PROVIDER_NAME,
                cls.env_name,
            )
            if x
        ]
        chunks: list[str] = []
        for text in (cls.gdn, cls.seams, cls.hpp):
            for needle in needles:
                for match in re.finditer(rf"\b{re.escape(needle)}\b", text):
                    chunks.append(
                        text[max(0, match.start() - 6000) : match.start() + 6000]
                    )
        return norm("\n".join(chunks))

    def require_parser(self) -> tuple[str, str, str]:
        self.assertIsNotNone(self.env_name, "未发现 VSPLIT2/256 候选环境开关")
        self.assertIsNotNone(self.parser_name, "未发现包含候选 getenv 的解析器定义")
        self.assertIsNotNone(self.parser, "未发现候选解析器定义体")
        assert self.env_name is not None
        assert self.parser_name is not None
        assert self.parser is not None
        return self.env_name, self.parser_name, self.parser

    def require_new_kernel(self) -> tuple[str, str, str]:
        self.assertIsNotNone(self.new_kernel_name, "未发现单一 vsplit2/256 新核定义")
        self.assertIsNotNone(self.new_kernel, "未发现新核定义体")
        assert self.new_kernel_name is not None
        assert self.new_kernel is not None
        header, body = self.new_kernel
        return self.new_kernel_name, header, body

    def test_s1_single_fail_closed_parser_default_off(self) -> None:
        env_name, _parser_name, parser = self.require_parser()
        exact = f'std::getenv("{env_name}")'
        hits = {
            rel: text.count(exact)
            for rel, text in self.impl_sources.items()
            if exact in text
        }
        self.assertEqual(
            hits,
            {"features/leapquant-v3/src/gdn_leap.hip": 1},
            f"{env_name} 的精确 getenv 必须在实现源码中恰一处，实际: {hits}",
        )

        p = norm(parser)
        self.assertIn("static const bool", p)
        self.assertRegex(
            p,
            r"if \(!v \|\| v\[0\] == '\\0' \|\| \(v\[0\] == '0' && v\[1\] == '\\0'\)\) return false;",
        )
        self.assertRegex(p, r"if \(v\[0\] == '1' && v\[1\] == '\\0'\) return true;")
        self.assertIn("std::fprintf(stderr", p)
        self.assertIn(env_name, p)
        self.assertIn("std::abort();", p)
        self.assertNotIn("return false;\n    }();", parser)
        self.assertNotRegex(p, r"strcmp\([^)]*\)\s*==\s*0[^;]*;\s*\}\(\)")

        # Runtime-probe the discovered self-contained parser rather than only
        # pattern-matching it. A compile failure here is a contract failure:
        # the task's expected parser is a plain bool getenv helper.
        _env, parser_name, parser_def = self.require_parser()
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            cpp = td_path / "probe.cpp"
            exe = td_path / "probe"
            cpp.write_text(
                "#include <cstdio>\n#include <cstdlib>\n\n"
                + parser_def
                + f"\nint main() {{ return {parser_name}() ? 1 : 0; }}\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 str(cpp), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for value, expected in ((None, 0), ("", 0), ("0", 0), ("1", 1)):
                env = os.environ.copy()
                if value is None:
                    env.pop(env_name, None)
                else:
                    env[env_name] = value
                run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, (value, run.returncode, run.stderr))
            for bad in ("2", "true", "on", "01", "-1", "false"):
                env = os.environ.copy()
                env[env_name] = bad
                run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
                self.assertNotIn(run.returncode, (0, 1), (bad, run.returncode))
                self.assertIn(env_name, run.stderr)

    def test_s2_standalone_kernel_and_legacy_untouched(self) -> None:
        new_name, header, body = self.require_new_kernel()
        definitions = [
            d for d in extract_named_definitions(self.gdn, new_name)
            if "__global__" in self.gdn[max(0, self.gdn.find(d[:40]) - 200) : self.gdn.find(d[:40]) + 200]
        ]
        self.assertEqual(len(self.kernels.get(new_name, ())), 2)
        self.assertEqual(
            len([n for n in self.kernels if n == new_name]),
            1,
            "新核必须只有一个独立 __global__ 定义",
        )
        self.assertNotIn(BODY_NAME, header + body)
        self.assertNotRegex(body, r"\bstd::getenv\s*\(")
        self.assertNotRegex(
            body,
            r"\b(atomicAdd|atomicExch|atomicMax|atomicMin|atomicCAS|atomicAnd|atomicOr|atomicXor)\s*\(",
        )
        self.assertNotRegex(body, r"__musa_barrier_(?:slc|ext)\s*\(")
        self.assertTrue(definitions or self.kernels[new_name])

        body_defs = extract_named_definitions(self.gdn, BODY_NAME)
        self.assertEqual(len(body_defs), 1, "现役 head32 body 必须仍只有一个定义")
        self.assertRegex(
            self.gdn_norm,
            r"__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body\( "
            r"const float\* __restrict__ qkv_p, const float\* __restrict__ dec_p, "
            r"const float\* __restrict__ shr_p, float\* __restrict__ state_h, "
            r"float\* __restrict__ out_p, const float\* __restrict__ z_p,",
        )
        self.assertIn(
            "__global__ void __launch_bounds__(512, 2) "
            "leap_q4_gdn_raw_fp16_head32_512_musa_kernel(",
            self.gdn_norm,
        )
        self.assertIn(
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, "
            "false, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, TID_ITER_FENCE>(",
            self.gdn_norm,
        )
        self.assertRegex(
            self.gdn_norm,
            r"void leap_q4_gdn_raw_fp16_state_only_rN\( const float\* qkv_gate, "
            r"const float\* qkv_tmp, const float\* alpha_tmp, const float\* beta_tmp,",
        )
        self.assertIn("leap_q4_gdn_raw_fp16_state_only_rN(", norm(self.hpp))
        self.assertIn("launch_with_ph(std::integral_constant<int, 2>{})", self.gdn_norm)
        self.assertNotIn(new_name, body_defs[0])

    def test_s3_geometry_and_state_mapping(self) -> None:
        _name, header, body = self.require_new_kernel()
        b = norm(body)

        self.assertRegex(norm(header), r"__launch_bounds__\(\s*256\b")
        launch_sites = re.findall(
            rf"\b{re.escape(_name)}(?:\s*<[^>]+>)?\s*<<<(.*?)>>>",
            self.gdn_norm,
            flags=re.S,
        )
        self.assertTrue(launch_sites, "新核必须有可静态核查的发射点")
        self.assertTrue(
            any(
                re.search(r"unsigned\s*\(\s*v_heads\s*\*\s*2u?\s*\)", site)
                or re.search(r"v_heads\s*\*\s*2u?\b", site)
                or re.search(r"v_heads\s*<<\s*1", site)
                or re.search(
                    r"dim3\s*\(\s*(?:unsigned\s*\(\s*)?v_heads\s*\)?\s*,\s*2u?\s*\)",
                    site,
                )
                for site in launch_sites
            ),
            f"grid 必须覆盖 v_heads*2 个 CTA，实际发射: {launch_sites}",
        )
        self.assertTrue(
            any(re.search(r",\s*256\s*,", site) for site in launch_sites),
            "发射 block 必须是 256T",
        )

        one_dim_decode = bool(
            re.search(
                r"\bh\s*=\s*(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x)\s*>>\s*1\s*;",
                b,
            )
            and re.search(
                r"\btile\s*=\s*(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x)\s*&\s*1\s*;",
                b,
            )
        )
        two_dim_decode = bool(
            re.search(
                r"\bh\s*=\s*(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x)\s*;",
                b,
            )
            and re.search(
                r"\btile\s*=\s*(?:int\s*\(\s*blockIdx\.y\s*\)|blockIdx\.y)\s*;",
                b,
            )
        )
        self.assertTrue(one_dim_decode or two_dim_decode, "必须明确解码 h 与 tile")

        self.assertRegex(b, r"=\s*tid\s*>>\s*2\s*;")
        self.assertRegex(b, r"=\s*tid\s*&\s*3\s*;")
        self.assertRegex(b, r"(?:tile\w*\s*\*\s*64|tile\w*\s*<<\s*6|tile\w*\s*\*\s*\(?\s*kHeadDim\s*/\s*2)")
        self.assertRegex(b, r"\+(?:\s*std::size_t\()?[^;]*\)\s*\*\s*16u|\+\s*[A-Za-z_]\w*row\w*\s*\*\s*16")

        for sp_index in ("g", "4 + g", "8 + g", "12 + g"):
            self.assertRegex(
                b,
                rf"sp\s*\[\s*{re.escape(sp_index)}\s*\]",
                f"状态映射缺少 sp[{sp_index}]",
            )
        read_positions = [
            m.start() for m in re.finditer(r"\bsp\s*\[\s*(?:g|4 \+ g|8 \+ g|12 \+ g)\s*\]\s*;", b)
        ]
        write_positions = [
            m.start()
            for m in re.finditer(
                r"\bsp\s*\[\s*(?:g|4 \+ g|8 \+ g|12 \+ g)\s*\]\s*=", b
            )
        ]
        self.assertGreaterEqual(len(read_positions), 4)
        self.assertGreaterEqual(len(write_positions), 4)

    def test_s4_numeric_chain_and_segment_mapping(self) -> None:
        _name, header, body = self.require_new_kernel()
        b = norm(body)

        # Q/K L2: four current 32-lane segments per vector, in s_warp[0..7].
        self.assertRegex(
            b,
            r"\(s_warp\[0\] \+ s_warp\[1\]\) \+ \(s_warp\[2\] \+ s_warp\[3\]\)",
        )
        self.assertRegex(
            b,
            r"\(s_warp\[4\] \+ s_warp\[5\]\) \+ \(s_warp\[6\] \+ s_warp\[7\]\)",
        )
        self.assertRegex(b, r"rsqrtf_fast\(ss \+ eps\)")
        self.assertRegex(
            b,
            r"0\.08838834764831845f|kInvSqrtHeadDim|1\.0f\s*/\s*sqrtf\(float\(kHeadDim\)\)",
        )

        decay_calls = re.findall(r"raw_fp16_dot8_decay\((s[0-3])\b", b)
        self.assertEqual(decay_calls[:4], ["s0", "s1", "s2", "s3"])
        update_calls = re.findall(r"raw_fp16_update8_dotq\((s[0-3])\b", b)
        self.assertEqual(update_calls[:4], ["s0", "s1", "s2", "s3"])

        first_decay = b.index("raw_fp16_dot8_decay(s0")
        last_decay = b.rindex("raw_fp16_dot8_decay(s3")
        first_update = b.index("raw_fp16_update8_dotq(s0")
        last_update = b.rindex("raw_fp16_update8_dotq(s3")
        pred_segment = b[last_decay:first_update]
        self.assertEqual(
            [int(x) for x in re.findall(r"__shfl_xor_sync\([^;]*?,\s*(1|2)\)", pred_segment)][:2],
            [1, 2],
        )
        self.assertRegex(pred_segment, r"delta\s*=\s*\(s_v\[[^\]]+\]\s*-\s*pred\)\s*\*")

        post_update = b[last_update:]
        self.assertEqual(
            [int(x) for x in re.findall(r"__shfl_xor_sync\([^;]*?,\s*(1|2)\)", post_update)][:2],
            [1, 2],
        )

        # o_raw must be the unnormalized post-reduction value. Reject a
        # producer-side gate/normalization path even if parameter names differ.
        self.assertNotIn("dev_output_gate", b)
        self.assertNotIn("o_norm", norm(header))
        stores = list(
            re.finditer(
                r"\b([A-Za-z_]\w*(?:raw|out)\w*)\s*\[[^\]]+\]\s*=\s*([A-Za-z_]\w*)\s*;",
                b,
            )
        )
        self.assertTrue(
            any(m.group(2) in {"o", "o_val", "raw_o", "oval"} for m in stores),
            f"o_raw 必须直接写未归一化累加值，实际写回: {[m.group(0) for m in stores]}",
        )

        # Four output-column segments: tile0 owns current seg0/1, tile1 seg2/3.
        self.assertRegex(b, r"s_out\s*\[")
        self.assertRegex(b, r"s_warp\s*\[\s*8")
        self.assertRegex(b, r"tile\w*\s*(?:\*\s*2|<<\s*1)")
        self.assertRegex(b, r"tid\s*>>\s*5|local\w*warp|warp\w*\s*=.*>>\s*5")
        self.assertRegex(b, r"\*\s*4(?:u)?\b")
        ss_writes: list[tuple[str, str, str, str]] = []
        for match in re.finditer(r"\b([A-Za-z_]\w*)\s*\[", b):
            base = match.group(1)
            if "ss" not in base.lower():
                continue
            close_bracket = find_matching(b, match.end() - 1, "[", "]")
            if close_bracket < 0:
                continue
            assignment = re.match(
                r"\s*=\s*([A-Za-z_]\w*)\s*;", b[close_bracket + 1 :]
            )
            if assignment is None:
                continue
            ss_writes.append(
                (
                    base,
                    b[match.end() : close_bracket].strip(),
                    assignment.group(1),
                    b[match.start() : close_bracket + 1 + assignment.end()],
                )
            )
        self.assertTrue(
            any(
                base == "ss_outputs" and index == "out_idx" and rhs == "o_sq"
                for base, index, rhs, _text in ss_writes
            ),
            f"新核必须显式以 ss_outputs[out_idx] 写 o_sq，实际 ss 写回: {ss_writes}",
        )
        self.assertRegex(b, r"const int seg = tile \* 2 \+ \(tid >> 5\);")
        self.assertRegex(
            b,
            r"const std::size_t out_idx = \(std::size_t\(t\) \* "
            r"std::size_t\(v_heads\) \+ std::size_t\(h\)\) \* 4u \+ "
            r"std::size_t\(seg\);",
        )

        # The existing wo gate consumer remains the normalization owner.
        self.assertIn("herd_imma_u4_dense_gdn_scale_gate_decode", self.seams_norm)
        self.assertRegex(
            self.seams_norm,
            r"musa_gdn_vsplit_wo_gate_decode\([^;]*ss_buf",
        )

    def test_s5_host_qualification_fallback_and_runtime_axes(self) -> None:
        _env_name, parser_name, _parser = self.require_parser()
        self.require_new_kernel()
        gate = self.gate_corpus
        self.assertTrue(gate, "未找到新开关/新核的 host 引用窗口")

        self.assertEqual(
            len(self.provider_defs), 1, "vsplit2 provider 必须恰有一个定义"
        )
        provider = norm(self.provider_defs[0])
        self.assertIn(PROVIDER_NAME + "(", norm(self.hpp))
        self.assertRegex(
            provider,
            rf"if \(!{re.escape(parser_name)}\(\)\) return false;",
        )
        self.assertRegex(
            provider,
            r"s_dim != kHeadDim \|\| rows != 2 \|\| v_heads != 32",
        )
        self.assertIn("!ss_out", provider)

        required_gate_fragments = {
            "rows=2": r"(?:\brows\s*==\s*2|\bn\s*==\s*2|\brows\s*!=\s*2)",
            "s_dim=128": r"(?:s_dim_?\s*==\s*(?:128|kHeadDim)|s_dim\s*!=\s*kHeadDim)",
            "v_heads=32": r"(?:v_heads_?\s*==\s*32|v_heads\s*!=\s*32)",
            "k_heads power-of-two": r"k_heads_?\s*&\s*\(\s*(?:e->)?k_heads_?\s*-\s*1\s*\)\)?\s*(?:==|!=)\s*0",
            "not INT8": r"!\s*(?:int8_state|musa_gdn_int8_state_env\(\))",
            "not PH128": r"!\s*(?:do_ph128|use_ph128|write_ph128)",
            "out_xq/raw_wo_q8 null": r"(?:out_xq|raw_wo_q8)\s*==\s*nullptr",
            "16B alignment": r"(?:&\s*15u?\s*\)\s*==\s*0|%\s*16\s*==\s*0|align\w*\s*\(\s*16)",
            "ss non-null": r"(?:!\s*ss_out\b|ss_(?:out|buf)\s*!=\s*nullptr|e->q8_\s*!=\s*nullptr)",
            "wo gate consumer": r"(?:gdn_scale_gate_decode|vsplit_wo_gate_decode)",
        }
        for label, pattern in required_gate_fragments.items():
            self.assertRegex(gate, pattern, f"host 资格缺失: {label}")

        new_body_norm = norm(self.new_kernel[1])
        snap_supported = bool(
            re.search(r"leap_snap_hit\(snaps, t\)", new_body_norm)
            and re.search(r"leap_snap_off\(snap_stride, snaps, t\)", new_body_norm)
            and all(
                re.search(
                    rf"\bsnp\s*\[\s*{re.escape(index)}\s*\]\s*=", new_body_norm
                )
                for index in ("g", "4 + g", "8 + g", "12 + g")
            )
        )
        snap_gated_off = bool(
            re.search(r"snap_state\s*==\s*nullptr|snaps\s*==\s*0", gate)
        )
        self.assertTrue(
            snap_supported or snap_gated_off,
            "snap 必须在新核内被写，或在 host 资格中显式禁用以回现役",
        )
        if snap_supported:
            self.assertRegex(norm(self.new_kernel[1]), r"snap_state\w*|snap_h|snp")
            self.assertRegex(norm(self.new_kernel[1]), r"leap_snap_off\(")

        self.assertIn(HOST_NAME + "(", self.gdn_norm)
        self.assertIn(HOST_NAME + "(", norm(self.hpp))
        self.assertRegex(self.gdn_norm, r"launch_with_ph\(std::integral_constant<int, 2>\{\}\)")
        self.assertIn(HOST_NAME + "(", self.seams_norm)

        # These are proof obligations, not runtime evidence. Keeping them as
        # explicit strings prevents a static PASS from being misreported as
        # having established buffer lifetime or device behavior.
        for axis in RUNTIME_UNCOVERED_AXES:
            self.assertIsInstance(axis, str)
            self.assertTrue(axis.strip())
        joined = " ".join(RUNTIME_UNCOVERED_AXES)
        for token in ("VGPR", "SMEM", "16B", "rows=1", "rows=2", "NaN", "Graph capture", "512-tok"):
            self.assertIn(token, joined)


if __name__ == "__main__":
    unittest.main()
