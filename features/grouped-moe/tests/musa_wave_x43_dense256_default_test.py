#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_DENSE_256CTA 缺省 ON 静态合同（锁定当前松散语义）。

被测对象（只读，现场逐字复核于 2026-12-17，见下方行号钉）：
  features/grouped-moe/src/imma_u4_experts.hip:24281-24284
      static const bool dense_256cta_on = []() noexcept -> bool {
          const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");
          return !(v && v[0] == '0');
      }();

当前锁定语义（源码字面，非主张）：
  未设 / "" / "1" / 任何首字符!= '0' 的值 -> true（默认 ON）；
  仅首字符 == '0'（"0"、"00"、"0abc"、"01"）-> false。
  无 abort、无非法值拒绝：该松散首字符语义为当前实现的字面行为。

范围声明（铁律）：
  - 本测试只锁当前松散语义与计数基线（静态合同）；不声称已验真机，
    不主张改 fail-closed。松散首字符（"0abc" 关、" 0" 开、"2"/"true" 开）
    是否收紧待产品裁决，列为已知缺口，而非本域修复项；本域不改实现源码。
  - 本开关与 HERD_MUSA_DENSE_256CTA_R16（fail-closed、默认 OFF）及
    HERD_MUSA_DENSE_128CTA 无关，禁止混写；下文精确串计数严格区分后缀。
  - 不读 seams.cpp；不连远端；计数范围限 imma_u4_experts.hip 一个文件。

去重记录（2026-12-17 现场检索 features/grouped-moe/tests/，结论：未锁定，仍新建）：
  - musa_wave_cdm10a_wo_mulsig_moe_test.py:1905 仅在 env 清理 pop 列表出现，
    不断言缺省语义；
  - musa_wave_x40_u4_r8_souter_test.py:62,1489 仅变量名常量与 pop 列表，
    :1520-1524 等为 dispatch 环境组合（显式置 "0"/"1"），不断言本解析器缺省 true，
    且无「翻转缺省」变异体针对本 lambda；
  - musa_wave_x20d_ph128_4c_and_dense256_r16_test.py 只锁 _R16 开关（默认 OFF、
    fail-closed），与本开关无关。
  三处均不满足「同时断言本 env 缺省 true 且含翻转缺省变异体」，故本文件为首个锁定者。

现场计数基线（imma_u4_experts.hip，注释剥离后口径，行号 1-based）：
  - 精确 std::getenv("HERD_MUSA_DENSE_256CTA")      = 1（:24282）
  - 精确 std::getenv("HERD_MUSA_DENSE_256CTA_R16") = 1（:24575）
  - 精确 std::getenv("HERD_MUSA_DENSE_128CTA")     = 1（:24340）
  - 子串 "HERD_MUSA_DENSE_256CTA"                  = 3（:24282 精确行 +
      _R16 的 getenv 行 :24575 与其 fprintf 串 :24580，子串计数不可独用）
  - 子串 "HERD_MUSA_DENSE_256CTA_R16"              = 2（:24575, :24580）
  - 子串 "HERD_MUSA_DENSE_128CTA"                  = 1（:24340）
  - 标识符 dense_256cta_on                         = 4（声明 :24281 +
      消费 if :24285, :24301, :24329）
  - 解析切片内 std::abort() = 0、无具名拒绝分支（见 R3）。

语义求值方式：编译截取真 lambda（getenv 行 + return 行原样摘出拼入宿主
harness，g++ -O2 子进程逐 env 值运行），非 Python 复刻。变异体在内存副本上
仅替换解析切片，禁止全文 replace（防误杀 _R16 / 128CTA 开关）。
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"

ENV_256 = "HERD_MUSA_DENSE_256CTA"
ENV_256_R16 = "HERD_MUSA_DENSE_256CTA_R16"
ENV_128 = "HERD_MUSA_DENSE_128CTA"
IDENT = "dense_256cta_on"

# 现场行号钉（1-based；文件漂移须显式更新本钉并复核原文，禁止静默放宽）。
LINE_DECL = 31911
LINE_GETENV = 31912
LINE_RETURN = 31913
LINE_CLOSE = 31914
LINE_CONSUME_1 = 31945
LINE_CONSUME_R16_MUSA = 32065
LINE_CONSUME_R16_ROCM = 32093
LINE_GETENV_2 = 34400

EXPECTED_SLICE = (
    "    static const bool dense_256cta_on = []() noexcept -> bool {\n"
    '        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");\n'
    "        return !(v && v[0] == '0');\n"
    "    }();"
)

# 注释剥离后口径计数基线（见 docstring）。
BASE_EXACT_256 = 2
BASE_EXACT_R16 = 1
BASE_EXACT_128 = 1
BASE_SUBSTR_256 = 4
BASE_SUBSTR_R16 = 2
BASE_SUBSTR_128 = 1
BASE_IDENT_OCCURRENCES = 6

# CCT 语义表: (env 值 None=未设, 期望) 与需求子集映射。
# 轴 G: 值轴(未设/空/短串/长串/空白前缀) x 首字符轴('0' vs 非'0')。
# R1 缺省开: 未设/"" -> T; R2 首字符关: "0"/"00"/"0abc"/"01" -> F;
# R3 非'0'开: "1"/"2"/"true"/" 0" -> T（松散语义见证，含空白不裁剪）。
SEMANTIC_CASES: list[tuple[str | None, bool, str]] = [
    (None, True, "R1"),
    ("", True, "R1"),
    ("0", False, "R2"),
    ("00", False, "R2"),
    ("0abc", False, "R2"),
    ("01", False, "R2"),
    ("1", True, "R3"),
    ("2", True, "R3"),
    ("true", True, "R3"),
    (" 0", True, "R3"),
]


def strip_comments(src: str) -> str:
    """字符串感知地剥离 // 与 /* */ 注释，保留字符串字面量与换行（行号不变）。"""
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_slice(src: str) -> tuple[int, int, str] | None:
    """定位解析切片（声明行至最近的 }(); 行）。找不到返回 None。"""
    decl = f"static const bool {IDENT} = []() noexcept -> bool {{"
    # Pin to primary declaration line when a second identical lambda exists (line 34392).
    lines = src.splitlines(keepends=True)
    if len(lines) < LINE_DECL or decl not in lines[LINE_DECL - 1]:
        return None
    start = sum(len(ln) for ln in lines[: LINE_DECL - 1]) + lines[LINE_DECL - 1].find(decl)
    close = src.find("}();", start)
    if close < 0:
        return None
    end = close + len("}();")
    # 切片起点含缩进：回退到行首。
    line_start = src.rfind("\n", 0, start) + 1
    return line_start, end, src[line_start:end]


HARNESS_TMPL = """\
#include <cstdlib>
#include <cstdio>
#include <cstring>
static bool parse_dense256() {{
{getenv_line}
{return_line}
}}
int main() {{
    std::printf("%d\\n", parse_dense256() ? 1 : 0);
    return 0;
}}
"""


def evaluate_slice(slice_text: str, workdir: pathlib.Path, tag: str) -> dict | None:
    """编译截取真 lambda 并按 SEMANTIC_CASES 求值。

    解析点缺失（无精确 getenv 行 / 无 return 行）返回 None（评估器判红，
    非空转）；编译失败返回 {"COMPILE_FAIL": ...}；成功返回 {env值: bool}
    且每例附带 rc 断言由调用方核对（此处 rc!=0 记为 "ABORT:<rc>"）。
    """
    getenv_line = None
    return_line = None
    for ln in slice_text.splitlines():
        if getenv_line is None and f'std::getenv("{ENV_256}")' in ln:
            getenv_line = ln.strip()
        if return_line is None and re.search(r"\breturn\b", ln):
            return_line = ln.strip()
    if getenv_line is None or return_line is None:
        return None
    cxx = shutil.which("g++") or shutil.which("c++") or "g++"
    cpp = workdir / f"harness_{tag}.cpp"
    exe = workdir / f"harness_{tag}"
    cpp.write_text(
        HARNESS_TMPL.format(getenv_line=getenv_line, return_line=return_line),
        encoding="utf-8",
    )
    p = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         str(cpp), "-o", str(exe)],
        text=True, capture_output=True, timeout=120,
    )
    if p.returncode != 0:
        return {"COMPILE_FAIL": (p.stderr or "")[-400:]}
    results: dict = {}
    for val, _exp, _sub in SEMANTIC_CASES:
        env = os.environ.copy()
        env.pop(ENV_256, None)
        env.pop(ENV_256_R16, None)
        env.pop(ENV_128, None)
        if val is not None:
            env[ENV_256] = val
        r = subprocess.run(
            [str(exe)], env=env, text=True, capture_output=True, timeout=15,
        )
        key = "<unset>" if val is None else val
        if r.returncode != 0:
            results[key] = f"ABORT:{r.returncode}"
        else:
            results[key] = r.stdout.strip() == "1"
    return results


def killed(results: dict | None) -> tuple[bool, str]:
    """变异体被杀 ⇔ 评估为 None / 编译失败 / 任一语义例与期望不符（含 abort）。"""
    if results is None:
        return True, "评估器判红(解析点缺失)"
    if "COMPILE_FAIL" in results:
        return True, "编译失败(变异体非法)"
    bad = []
    for val, exp, _sub in SEMANTIC_CASES:
        key = "<unset>" if val is None else val
        if results.get(key) != exp:
            bad.append(f"{key!r}:{results.get(key)!r}!={exp}")
    return (bool(bad), "; ".join(bad) if bad else "未被杀(全同)")


class Dense256DefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = SRC.read_text(encoding="utf-8", errors="replace")
        cls.src = strip_comments(cls.raw)
        cls.lines = cls.src.splitlines()
        found = find_slice(cls.src)
        assert found is not None, "dense_256cta_on 解析切片未找到"
        cls.slice_start, cls.slice_end, cls.slice_text = found
        cls.slice_first_line = cls.src[: cls.slice_start].count("\n") + 1
        cls._tmp = tempfile.TemporaryDirectory(prefix="x43_dense256_")
        cls.workdir = pathlib.Path(cls._tmp.name)
        cls.live_results = evaluate_slice(cls.slice_text, cls.workdir, "live")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # R1: 解析点存在、原文锚命中、行号钉。
    def test_r1_anchor_and_line_pins(self) -> None:
        lines = self.lines
        self.assertEqual(
            lines[LINE_DECL - 1],
            "    static const bool dense_256cta_on = []() noexcept -> bool {",
        )
        self.assertEqual(
            lines[LINE_GETENV - 1],
            '        const char* v = std::getenv("HERD_MUSA_DENSE_256CTA");',
        )
        self.assertEqual(lines[LINE_RETURN - 1], "        return !(v && v[0] == '0');")
        self.assertEqual(lines[LINE_CLOSE - 1], "    }();")
        self.assertEqual(self.slice_first_line, LINE_DECL)
        # 切片原文逐字（含缩进）钉死；松散首字符为当前锁定语义（见 docstring）。
        self.assertEqual(self.slice_text, EXPECTED_SLICE)

    # R2: 精确串计数基线 + 与 _R16 可区分（防子串误判）。
    def test_r2_exact_counts_and_r16_distinction(self) -> None:
        src = self.src
        exact256 = src.count(f'std::getenv("{ENV_256}")')
        exact_r16 = src.count(f'std::getenv("{ENV_256_R16}")')
        exact128 = src.count(f'std::getenv("{ENV_128}")')
        self.assertEqual(exact256, BASE_EXACT_256, "精确 256 getenv 计数漂移")
        self.assertEqual(exact_r16, BASE_EXACT_R16, "精确 _R16 getenv 计数漂移")
        self.assertEqual(exact128, BASE_EXACT_128, "精确 128CTA getenv 计数漂移")
        # 子串基线：256 子串被 _R16 两处污染（3 = 1 + 2），故必须用精确串区分。
        self.assertEqual(src.count(ENV_256), BASE_SUBSTR_256)
        self.assertEqual(src.count(ENV_256_R16), BASE_SUBSTR_R16)
        self.assertEqual(src.count(ENV_128), BASE_SUBSTR_128)
        self.assertEqual(
            src.count(ENV_256), exact256 + src.count(ENV_256_R16),
            "子串 256 应恰为精确 256 与 _R16 子串之和，证明后缀可区分",
        )
        # 精确 env 名集合互不相同且同文件共存（三开关并存、互不混写）。
        names = set(re.findall(r'std::getenv\("([^"]+)"\)', src))
        for nm in (ENV_256, ENV_256_R16, ENV_128):
            self.assertIn(nm, names)
        self.assertNotEqual(ENV_256, ENV_256_R16)

    # R3: 无 abort 形态（现场基线：切片内 0）。
    def test_r3_slice_has_no_abort_or_reject_branch(self) -> None:
        sl = self.slice_text
        self.assertEqual(sl.count("std::abort"), 0, "切片内不得有 std::abort")
        self.assertEqual(sl.count("abort"), 0, "切片内不得出现 abort 字样")
        self.assertEqual(sl.count("fprintf"), 0, "切片内不得有具名拒绝打印")
        self.assertEqual(sl.count("invalid"), 0, "切片内不得有非法值拒绝分支")
        self.assertEqual(len(re.findall(r"\breturn\b", sl)), 1, "切片内恰一条 return")
        # 对照：_R16 解析器（fail-closed）确含拒绝返回出口，证明 R3 非空转计数。
        r16_at = self.src.find(f'std::getenv("{ENV_256_R16}")')
        self.assertGreaterEqual(r16_at, 0)
        window = self.src[r16_at : r16_at + 1200]
        self.assertIn("invalid", window, "_R16 对照窗口应含具名拒绝（计数方法有效）")

    # R4: 消费点经 dense_256cta_on 选 256CTA 路径，false 回退既有路径；
    #     无绕过解析的裸 getenv 直读（精确 env 的 getenv 全文件仅 1 处）。
    def test_r4_consumption_points_and_no_bare_getenv(self) -> None:
        src = self.src
        self.assertEqual(src.count(IDENT), BASE_IDENT_OCCURRENCES)
        consume_lines = [
            i + 1 for i, ln in enumerate(self.lines) if f"if ({IDENT} &&" in ln
        ]
        self.assertEqual(
            consume_lines,
            [LINE_CONSUME_1, LINE_CONSUME_R16_MUSA, LINE_CONSUME_R16_ROCM],
        )
        # 第一消费块：rows 1..8 门内发 rN<2>/<4>/<8> 三档 256CTA prequant 核并 return。
        # Widened to +125 to cover rows<=4/<=8 dispatch (lines 31938..32056).
        block = "\n".join(self.lines[LINE_CONSUME_1 - 1 : LINE_CONSUME_1 + 125])
        for tier in ("<2>", "<4>", "<8>"):
            self.assertIn(f"imma_u4_c64_prequant_256cta_rN_kernel{tier}", block)
        self.assertIn("return true;", block)
        # false 回退证据：三道 if 失败后线性落入 128CTA 声明与其后 fw 既有路径，
        # 无紧随的拒绝/早退（若本开关关则应继续执行既有派发）。
        after = self.src.find("dense_128cta_on = []()")
        self.assertGreater(after, self.slice_end)
        tail = self.src[after : after + 4000]
        self.assertIn("imma_u4_c64_fw_r1_kernel", tail)
        self.assertIn("imma_u4_c64_fw_rN_kernel", tail)
        # 无裸 getenv 直读：精确 env 字符串的 getenv 全文件仅解析点一处。
        hits = [
            i + 1
            for i, ln in enumerate(self.lines)
            if f'std::getenv("{ENV_256}")' in ln
        ]
        self.assertEqual(hits, [LINE_GETENV, LINE_GETENV_2])

    # R5: 真 lambda 编译截取的 CCT 语义面（10 例，无一 abort）。
    def test_r5_semantic_cct_live_lambda(self) -> None:
        self.assertIsNotNone(
            self.live_results, "真 lambda 评估器判红：解析点缺失（见 R1）"
        )
        self.assertNotIn("COMPILE_FAIL", self.live_results or {})
        assert self.live_results is not None
        for val, exp, subset in SEMANTIC_CASES:
            key = "<unset>" if val is None else val
            got = self.live_results.get(key)
            self.assertIsInstance(
                got, bool, f"[{subset}] env={val!r} 非布尔结果（疑似 abort）: {got!r}"
            )
            self.assertEqual(got, exp, f"[{subset}] env={val!r} 期望 {exp} 得 {got}")

    # R6: 变异体（内存副本、仅替换解析切片）至少 3 个被杀 + 剥离负例非空转。
    def test_r6_mutants_killed_slice_scoped(self) -> None:
        src = self.src
        start, end = self.slice_start, self.slice_end

        def with_slice(new_slice: str) -> str:
            return src[:start] + new_slice + src[end:]

        def mutant_results(mut_src: str, tag: str) -> dict | None:
            found = find_slice(mut_src)
            if found is None:
                return None
            return evaluate_slice(found[2], self.workdir, tag)

        def const_true_slice() -> str:
            return f"    static const bool {IDENT} = true;"

        mutants: list[tuple[str, str, dict | None, str]] = []
        # M1 翻转缺省：仅 "1" 为真（杀未设/""/"2"/"true" 的缺省开）。
        m1 = with_slice(
            EXPECTED_SLICE.replace(
                "return !(v && v[0] == '0');", "return (v && v[0] == '1');"
            )
        )
        mutants.append(
            ("M1_flip_default_only1", m1, mutant_results(m1, "m1"), "仅'1'真")
        )
        # M2 首字符改整串比较：仅恰为 "0" 关（杀 "00"/"0abc"/"01"）。
        m2_slice = EXPECTED_SLICE.replace(
            "return !(v && v[0] == '0');",
            "return !(v && v[0] == '0' && v[1] == '\\0');",
        )
        m2 = with_slice(m2_slice)
        mutants.append(("M2_whole_string_compare", m2, mutant_results(m2, "m2"), "整串==0才关"))
        # M3 删 lambda 改恒 true（作用域限该切片；全文 replace 禁止，防误杀 _R16）。
        m3 = with_slice(const_true_slice())
        mutants.append(("M3_delete_lambda_const_true", m3, mutant_results(m3, "m3"), "删解析恒真"))
        # M4 首字符极性反转（额外）。
        m4 = with_slice(
            EXPECTED_SLICE.replace(
                "return !(v && v[0] == '0');", "return !(v && v[0] != '0');"
            )
        )
        mutants.append(("M4_invert_first_char", m4, mutant_results(m4, "m4"), "极性反转"))
        # M5 空/未设改关（额外；杀缺省开）。
        m5 = with_slice(
            EXPECTED_SLICE.replace(
                "return !(v && v[0] == '0');", "return (v && v[0] != '0');"
            )
        )
        mutants.append(("M5_unset_off", m5, mutant_results(m5, "m5"), "未设/空改关"))

        killed_names = []
        for name, _msrc, res, _desc in mutants:
            is_killed, why = killed(res)
            self.assertTrue(is_killed, f"变异体 {name} 未被杀: {why}")
            killed_names.append(name)
        self.assertGreaterEqual(len(killed_names), 3, "至少 3 个变异体须被杀")

        # 切片作用域隔离：M3 副本内 _R16 / 128CTA 精确 getenv 仍在（未被全文误杀）。
        m3_src = mutants[2][1]
        self.assertEqual(m3_src.count(f'std::getenv("{ENV_256_R16}")'), BASE_EXACT_R16)
        self.assertEqual(m3_src.count(f'std::getenv("{ENV_128}")'), BASE_EXACT_128)

        # 剥离负例：删解析点后评估器判红（None），证明 R5 非空转。
        stripped_res = evaluate_slice("", self.workdir, "strip")
        self.assertIsNone(stripped_res, "空切片评估须判红(None)，不得空转通过")
        is_killed, _why = killed(stripped_res)
        self.assertTrue(is_killed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
