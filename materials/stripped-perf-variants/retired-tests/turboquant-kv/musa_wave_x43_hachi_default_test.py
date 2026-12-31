#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_HACHI 扩展开关缺省语义（当前锁定语义）。

分工与边界（只锁当前语义，不验真机、不主张收紧/翻默认）：
  - 只锁 `features/turboquant-kv/src/seams_cuda.cpp` `preflight()` 内
    双扩展公共循环对 HERD_HACHI 的解析语义：env 名不在该循环里以
    `std::getenv("HERD_HACHI")` 直调，而是数组字面
    `extension_names[]{"HERD_BFLA", "HERD_HACHI"}`（:81）中下标 1，经
    `std::getenv(extension_names[i])`（:661）读取；`i==1` 即 HERD_HACHI，
    `i==0` 即 HERD_BFLA，共用同一循环体（本域只锁 i==1 分支语义）。
  - 现场逐字形态（2026-12-17 复核，以现场 grep 为准；盘点约 :661）：
        for (unsigned i = 0; i < std::size(providers); ++i) {
            const char* value = std::getenv(extension_names[i]);
            if (!value || !*value || !std::strcmp(value, "0")) continue;
            if (!std::strcmp(value, "1")) providers[i] = registry.find(extension_names[i]);
            if (!providers[i] || layout == KvLayout::native) { fprintf(...); std::abort(); }
        }
    判定形态为当前锁定语义（注释标明：变更须先改本表并真机 A/B）：
      * unset / "" / "0" -> `continue` 跳过：providers[1] 保持空、不启用；
      * "1" -> providers[1] = registry.find(...) 启用（本表以「provider
        已注册 + compressed(HERD_TQ_KV 非 none)」隔离，正常不 abort）；
      * 其余一切非空非 "0"/"1" 值（"00"/"0x"/"10"/"1abc"/"abc"/" 1"/
        "true"/"2"）-> 不进 find、providers[1] 仍空 -> 触发具名
        stderr + `std::abort()`（fail-closed，无回落、无默认启用）。
    即：不是存在性判据（"0" 关而非开），也不是 `v[1]=='\\0'` 精确布尔
    守卫形态（无首字符+末尾校验），而是 `!value || !*value || strcmp"0"`
    跳过 + `strcmp"1"` 启用 + 其余 abort 的三态形态；与
    HERD_HACHI_MIN_KEYS 的 strtol 数值 fail-closed、HERD_SEAM_TRACE 的
    存在性判据（"0"/"" 皆开）三者互不相同，禁止混写。
  - 非法值基线（写死）：abort 路径 stderr 逐字含
    `turboquant-kv: %s=%s requires a registered CUDA V2 provider and compressed HERD_TQ_KV`
    （%s 依次为 extension_names[i] 与原始 value）；本文件计数基线见 R1。
  - 消费点门控（一句话锁定，不验执行）：启用后 `providers[1]` 非空是
    Hachi 路径的总门——`extensions_active()`（:807
    `return providers[0] || providers[1];`）与多处 `providers[1]` 直判
    （如 :964 `if (q4_vmm && (!providers[1] || !q4compressed(e)))` 要求
    HERD_HACHI=1）共用该真值；OFF 时 providers[1] 为空、走上游原生
    attention。本域只逐字锁定 :807 与 :964 两处比较式原文。
  - 与既有覆盖分工（盘点来源：turboquant-kv/tests + grouped-moe/tests
    带引号精确名 `"HERD_HACHI"` 检索，排除 MIN_KEYS 前缀误计）：
      * `hachi_attention_test.cpp:272-344` 断言的是
        `herd::hachi::parse_config_from_env()` 的 `cfg.enabled`
        （hachi_attention.hip:3565 另一解析点，接受 none|off|0|1|on），
        不断言 preflight 公共循环的 providers[1] 三态/abort——独立解析点，
        不构成已锁，不停建。
      * `cuda/qwen35_cold_vmm_test.py`、`cuda_model_paths.py`、
        `cuda/qwen4_state_test.py`、`cuda/verify_t049_graph_full.py`、
        `grouped-moe/tests/cross_model_matrix_test.py` 仅以 "1"/"0"/unset
        作行为矩阵入参或 pop 设置，不锁本循环缺省/合法/非法全形态，
        无翻转缺省变异体。
      * `musa_wave_x43_hachi_min_keys_default_test.py` 已结算
        HERD_HACHI_MIN_KEYS 数值合同（strtol/[128,1<<24]/16384 覆盖），
        只锁数值 env，本域带引号全名 `"HERD_HACHI"` 独立成行计数，
        禁止混写；`musa_wave_x43_seam_trace_default_test.py` 锁
        HERD_SEAM_TRACE 存在性判据，与本三态形态独立；HERD_BFLA 共用
        同一循环但另一 QA 域在读，本域不锁其语义、变异限 i==1 切片。
      * 盘点来源注明：env 缺口盘点弱项记 `HERD_HACHI` ext（约 :661，
        与 BFLA 开关同区），本文件为该弱项的结算合同。
  - 红线：只读 seams_cuda.cpp，不改任何被测源码；变异只作用于内存
    副本的循环切片（限解析/读取切片，防全文 replace 误杀同文件其他 env）。

有序需求（CCT，保持先后；Algorithm G 轴 = env 形态 × {跳过/启用/abort}
判定轴，provider/native 以 harness 前置条件隔离判定类本身）：
  R1 解析点与计数：`"HERD_HACHI"` 带引号全名在被测文件恰 1 处（:81
     数组字面）、`std::getenv("HERD_HACHI")` 直调恰 0 处、
     `std::getenv(extension_names[i])` 间接读取恰 1 处、循环锚恰 1 处。
  R2 逐字形态：循环三行（getenv/跳过/启用）+ abort 两行须逐字在场且
     顺序固定；无 `v[1]=='\\0'` 形态；abort 计数基线写死。
  R3 消费门控原文：`:807 extensions_active` 与 `:964 providers[1]` 门
     逐字恰 1 处（以原文整行 strip 相等锁定）。
  R4 编译语义表（12 值）：截取真循环体编译子进程逐项实测——
     unset/""/"0"->skip 关，"1"->on 开，其余 8 值->abort+具名 stderr。
  R5 变异体（内存副本、限循环切片，至少 3 个须判红）：M1 翻转缺省
     （删 !*value 守卫，"" 变 abort）、M2 改判据为反向（"1"->"2"，
     "1" 变 abort、"2" 变启用）、M3 删末尾 abort 守卫（删
     `!providers[i] ||`，非法值静默通过）、M4 改精确形态（跳过判据
     改 strcmp"1" 反向……即首字符判据化，"" 经区分用例判红）；
     另含剥离负例：删循环锚后提取器判红非空转。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_hachi_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_SRC = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

ENV_NAME = "HERD_HACHI"
QUOTED_NAME = '"HERD_HACHI"'
DIRECT_GETENV = 'std::getenv("HERD_HACHI")'
INDIRECT_GETENV = "std::getenv(extension_names[i])"
ARRAY_LINE = 'constexpr const char* extension_names[]{"HERD_BFLA", "HERD_HACHI"};'
LOOP_ANCHOR = "for (unsigned i = 0; i < std::size(providers); ++i) {"
GETENV_LINE = "const char* value = std::getenv(extension_names[i]);"
SKIP_LINE = 'if (!value || !*value || !std::strcmp(value, "0")) continue;'
ENABLE_LINE = 'if (!std::strcmp(value, "1")) providers[i] = registry.find(extension_names[i]);'
ABORT_GUARD_LINE = "if (!providers[i] || layout == KvLayout::native) {"
ABORT_MSG_LINE = '"turboquant-kv: %s=%s requires a registered CUDA V2 provider and compressed HERD_TQ_KV\\n",'
EXTENSIONS_ACTIVE_LINE = "bool extensions_active() { return providers[0] || providers[1]; }"
CONSUMER_GATE_LINE = "if (q4_vmm && (!providers[1] || !q4compressed(e)))"

RULE_SKIP = "R_HACHI_SKIP_OFF"
RULE_ON = "R_HACHI_ON_ENABLE"
RULE_ABORT = "R_HACHI_ABORT_INVALID"

# R4 语义表：(用例 ID, env 值[None=unset], 期望kind, 期望规则 ID)
# 判定形态 = 当前锁定语义「unset/""/"0" 跳过关；"1" 启用开；
# 其余非空非 0/1 一律 abort 具名拒绝」。harness 前置：provider 已注册
# 且 layout=compressed，隔离判定类本身（native/无 provider 时 "1" 亦 abort，
# 见 docstring，不在本表语义内）。
SEMANTIC_TABLE = [
    ("unset", None, "skip", RULE_SKIP),
    ("empty", "", "skip", RULE_SKIP),
    ("zero", "0", "skip", RULE_SKIP),
    ("one", "1", "on", RULE_ON),
    ("double_zero", "00", "abort", RULE_ABORT),
    ("zero_x", "0x", "abort", RULE_ABORT),
    ("ten", "10", "abort", RULE_ABORT),
    ("one_abc", "1abc", "abort", RULE_ABORT),
    ("abc", "abc", "abort", RULE_ABORT),
    ("space_one", " 1", "abort", RULE_ABORT),
    ("true_word", "true", "abort", RULE_ABORT),
    ("two", "2", "abort", RULE_ABORT),
]

# R5 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于内存副本切片。
MUTANTS = [
    ("M1_drop_empty_guard", RULE_SKIP, "empty"),
    ("M2_reverse_enable_token", RULE_ON, "one"),
    ("M3_drop_abort_guard", RULE_ABORT, "abc"),
    ("M4_exact_form_skip", RULE_SKIP, "one"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("HACHI HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _extract_loop_slice(src: str) -> tuple[int, int, str]:
    """截取 preflight 扩展循环切片（第二次出现的同形 for 锚为本循环）。

    文件内另有 dispatch() 的同形态 for（1620 我方区外），故以紧邻的
    getenv 行锚定唯一切片：自 LOOP_ANCHOR 处起、花括号平衡到块尾，
    且要求切片含 GETENV_LINE + SKIP_LINE + ENABLE_LINE。
    """
    idxs = []
    pos = 0
    while True:
        i = src.find(LOOP_ANCHOR, pos)
        if i < 0:
            break
        idxs.append(i)
        pos = i + len(LOOP_ANCHOR)
    if len(idxs) < 1:
        raise AssertionError("R_HACHI_SLICE VIOLATED: 扩展循环锚缺失")
    for start in idxs:
        brace = src.find("{", start)
        depth = 0
        end = None
        for j in range(brace, len(src)):
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end is None:
            continue
        body = src[start:end]
        if GETENV_LINE in body and SKIP_LINE in body and ENABLE_LINE in body:
            return start, end, body
    raise AssertionError("R_HACHI_SLICE VIOLATED: 无含 getenv/跳过/启用三行的循环切片")


def _build(loop_body: str) -> pathlib.Path:
    """真循环体（i 固定 1）+ 最小 stub 拼 harness：registry.find 返回非空、
    layout=compressed，使 "1" 正常启用；abort 路径见 stderr 具名断言。"""
    body = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        "#include <cstddef>\n#include <iterator>\n\n"
        "enum class KvLayout { native, compressed };\n"
        "struct FakeProvider { int id; };\n"
        "struct FakeRegistry {\n"
        "    const FakeProvider* find(const char*) { static const FakeProvider p{1}; return &p; }\n"
        "};\n"
        "static const char* extension_names[]{\"HERD_BFLA\", \"HERD_HACHI\"};\n"
        "static const FakeProvider* providers[2]{};\n"
        "static KvLayout layout = KvLayout::compressed;\n"
        "static const char* layout_name = \"saw4k4v\";\n"
        "int main() {\n"
        "    FakeRegistry registry;\n"
        "    unsigned i = 1;\n"
        + loop_body + "\n"
        "    std::printf(providers[1] ? \"ON\\n\" : \"OFF\\n\");\n"
        "    return 0;\n"
        "}\n"
    )
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    global _tmpdir_obj
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="hachi_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(body, encoding="utf-8")
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"HACHI HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None) -> tuple:
    """skip -> ("skip",)；on -> ("on",)；abort -> ("abort", stderr)。"""
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    env.pop("HERD_BFLA", None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        out = proc.stdout.strip()
        if out == "ON":
            return ("on",)
        if out == "OFF":
            return ("skip",)
        raise AssertionError(f"HACHI HARNESS BAD ON/OFF value={value!r} out={out!r}")
    if proc.returncode == -signal.SIGABRT:
        return ("abort", proc.stderr)
    raise AssertionError(
        f"HACHI UNEXPECTED EXIT (value={value!r}): rc={proc.returncode} stderr={proc.stderr[:500]!r}"
    )


def _evaluate(loop_body: str) -> dict:
    exe = _build(loop_body)
    return {cid: _run_case(exe, val) for cid, val, _k, _r in SEMANTIC_TABLE}


def _outcome_matches(got: tuple, kind: str, value) -> bool:
    if kind == "skip":
        return got == ("skip",)
    if kind == "on":
        return got == ("on",)
    if got[0] != "abort":
        return False
    err = got[1]
    return f"{ENV_NAME}={value} requires a registered CUDA V2 provider" in err


class TestHachiParseAnchors(unittest.TestCase):
    """R1-R3：唯一站点、逐字形态、计数基线、消费门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        cls.lines = cls.seams.splitlines()
        cls.s, cls.e, cls.slice_body = _extract_loop_slice(cls.seams)

    def _line_texts_with(self, needle: str) -> list[str]:
        return [l.strip() for l in self.lines if needle in l]

    def test_r1_unique_sites_and_counts(self) -> None:
        # 带引号全名计数（闭引号防 HERD_HACHI_MIN_KEYS 前缀误计）。
        self.assertEqual(self.seams.count(QUOTED_NAME), 1,
                         "R_HACHI_COUNT: 带引号全名 HERD_HACHI 须恰 1 处（:81 数组字面）")
        self.assertEqual(self.seams.count(DIRECT_GETENV), 0,
                         "R_HACHI_COUNT: std::getenv(HERD_HACHI) 直调基线须为 0（经 extension_names[i] 间接读）")
        self.assertEqual(self.seams.count(INDIRECT_GETENV), 1,
                         "R_HACHI_COUNT: std::getenv(extension_names[i]) 须恰 1 处")
        self.assertEqual(self.seams.count(ARRAY_LINE), 1,
                         "R_HACHI_SITES: extension_names 数组行须逐字恰 1 处")
        self.assertEqual(self.seams.count(SKIP_LINE), 1,
                         "R_HACHI_SITES: 跳过判据行须逐字恰 1 处")
        self.assertEqual(self.seams.count(ENABLE_LINE), 1,
                         "R_HACHI_SITES: 启用行须逐字恰 1 处")
        self.assertEqual(self.seams.count(ABORT_MSG_LINE), 1,
                         "R_HACHI_COUNT: abort 具名文案行须逐字恰 1 处")
        # 唯一间接读取站点须落在循环切片内且 i==1 方为 HERD_HACHI。
        gpos = self.seams.find(INDIRECT_GETENV)
        self.assertGreaterEqual(gpos, self.s)
        self.assertLess(gpos, self.e)
        arr = self.seams.find(ARRAY_LINE)
        self.assertIn('"HERD_HACHI"', self.seams[arr:arr + len(ARRAY_LINE)])
        self.assertLess(self.seams.find(ARRAY_LINE),
                        self.seams.find(EXTENSIONS_ACTIVE_LINE),
                        "R_HACHI_SITES: 数组字面须在消费门控之前定义")

    def test_r2_verbatim_loop_form_and_no_exact_bool(self) -> None:
        body = self.slice_body
        for anchor, rule in [
            (GETENV_LINE, "R_HACHI_SLICE"),
            (SKIP_LINE, RULE_SKIP),
            (ENABLE_LINE, RULE_ON),
            (ABORT_GUARD_LINE, RULE_ABORT),
        ]:
            self.assertIn(anchor, body, f"{rule} VIOLATED: 循环切片须逐字含 {anchor!r}")
        order = [body.index(a) for a in (GETENV_LINE, SKIP_LINE, ENABLE_LINE, ABORT_GUARD_LINE)]
        self.assertEqual(order, sorted(order),
                         "R_HACHI_SLICE VIOLATED: getenv/跳过/启用/abort 四行顺序须固定")
        # fail-closed 基线写死：切片内 abort 恰 1、fprintf 恰 2（abort 具名 + SEAM_TRACE 注册日志）。
        self.assertEqual(body.count("std::abort()"), 1,
                         "R_HACHI_ABORT_INVALID: 切片内 abort 基线须为 1")
        self.assertEqual(body.count("std::fprintf"), 2,
                         "R_HACHI_ABORT_INVALID: 切片内 fprintf 基线须为 2（abort 具名 + SEAM_TRACE 注册日志）")
        # 三态判据铁证：无 v[1]=='\0' 精确布尔守卫、无 atoi/stoi 数值解析。
        self.assertNotIn("[1] == '\\0'", body)
        self.assertNotIn("[1]=='\\0'", body)
        self.assertNotIn("atoi", body)
        self.assertNotIn("stoi", body)
        # 跳过判据含首字符判空 !*value 与精确 "0"（非存在性、非首字符精确布尔）。
        self.assertIn("!*value", body)
        self.assertIn('!std::strcmp(value, "0")', body)
        # 独立性：切片内不得混入 MIN_KEYS 数值解析形态。
        self.assertNotIn("HERD_HACHI_MIN_KEYS", body)

    def test_r3_consumer_gates_verbatim(self) -> None:
        # 消费门控原文锁定：ON->providers[1] 非空走 Hachi 路径，
        # OFF->providers[1] 空走原生路径（一句话锁定，不验执行）。
        self.assertEqual(self.seams.count(EXTENSIONS_ACTIVE_LINE), 1,
                         "R_HACHI_CONSUMER: extensions_active 定义行须逐字恰 1 处")
        self.assertEqual(self.seams.count(CONSUMER_GATE_LINE), 1,
                         "R_HACHI_CONSUMER: providers[1] 消费门行须逐字恰 1 处")
        # 两门均为 providers[1] 真值门控（逐字比较式）。
        self.assertIn("providers[1]", EXTENSIONS_ACTIVE_LINE)
        self.assertIn("!providers[1]", CONSUMER_GATE_LINE)


class TestHachiCompiledSemantics(unittest.TestCase):
    """R4-R5：编译真循环体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        _s, _e, cls.loop_body = _extract_loop_slice(cls.seams)

    def test_r4_semantic_table(self) -> None:
        got = _evaluate(self.loop_body)
        for cid, val, kind, rule in SEMANTIC_TABLE:
            with self.subTest(case=cid):
                self.assertTrue(
                    _outcome_matches(got[cid], kind, val),
                    f"{rule} VIOLATED case={cid} value={val!r}: "
                    f"expected kind={kind}, got {got[cid]!r}",
                )

    def test_r5_mutants_killed(self) -> None:
        expected_by_case = {cid: (kind, val) for cid, val, kind, _r in SEMANTIC_TABLE}
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}

        def mutations(body: str) -> dict[str, str]:
            return {
                # M1 删判空守卫："" 由 skip 变 abort（区分用例 empty）。
                "M1_drop_empty_guard": body.replace("!*value || ", "", 1),
                # M2 反向启用令牌："1"->"2"（"1" 变 abort、"2" 变启用；one 判红）。
                "M2_reverse_enable_token": body.replace(
                    '!std::strcmp(value, "1")', '!std::strcmp(value, "2")', 1),
                # M3 删 abort 守卫：非法值静默通过（abc 由 abort 变 skip）。
                "M3_drop_abort_guard": body.replace(
                    "if (!providers[i] || layout == KvLayout::native) {",
                    "if (false) {", 1),
                # M4 改精确形态：跳过判据 strcmp"0" -> strcmp"1"（"1" 变 skip；
                # 用 empty 无区分力，改以 one 为区分见证，规则仍 R_HACHI_SKIP_OFF）。
                "M4_exact_form_skip": body.replace(
                    '!std::strcmp(value, "0")', '!std::strcmp(value, "1")', 1),
            }

        # M4 区分用例改锁 "one"（skip 判据被翻为 "1" 时启用值变跳过）。
        case_by_id["M4_exact_form_skip"] = "one"

        for mid, mutated in mutations(self.loop_body).items():
            with self.subTest(mutant=mid):
                self.assertNotEqual(mutated, self.loop_body,
                                    f"{mid}: 变异体为空转（副本未改变）")
                joined = mutated
                self.assertNotIn("HERD_BFLA_MIN_KEYS", joined)
                got = _evaluate(mutated)
                distinguish = case_by_id[mid]
                kind, val = expected_by_case[distinguish]
                self.assertFalse(
                    _outcome_matches(got[distinguish], kind, val),
                    f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} "
                    f"未在区分用例 {distinguish} 判红（got={got[distinguish]!r}）",
                )

    def test_r5_strip_parse_point_red(self) -> None:
        # 剥离负例 1：删循环锚后提取器判红（非空转）。
        stripped = self.seams.replace(LOOP_ANCHOR + "\n", "", 1)
        self.assertEqual(self.seams.count(LOOP_ANCHOR), 2,
                         "剥离前循环锚基线须为 2（preflight+dispatch，只删首处）")
        with self.assertRaises(AssertionError):
            _extract_loop_slice(stripped)
        # 剥离负例 2：删启用行后提取器判红（切片须含启用行）。
        stripped2 = self.seams.replace(ENABLE_LINE + "\n", "", 1)
        self.assertEqual(self.seams.count(ENABLE_LINE), 1,
                         "剥离前启用行基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_loop_slice(stripped2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
