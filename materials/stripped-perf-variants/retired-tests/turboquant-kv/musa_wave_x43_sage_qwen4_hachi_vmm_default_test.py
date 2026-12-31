#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_SAGE_HACHI_VMM 与 HERD_QWEN4_HACHI_VMM
缺省语义（当前锁定语义，两 env 成对解析、分节锁定，互不引用）。

分工与边界（只锁当前语义，不验真机、不主张收紧/翻默认）：
  - 只锁 `features/turboquant-kv/src/seams_cuda.cpp` `preflight()`(:634)
    内成对出现的两条 VMM 使能解析块（SAGE 块在前、QWEN4 块在后，
    一行之隔）。现场逐字形态（2026-12-17 复核，以现场带引号精确全名
    与 grep 为准）：
        if (const char* value=std::getenv("HERD_SAGE_HACHI_VMM"); value && *value && std::strcmp(value,"0")) {
            if (std::strcmp(value,"1") || !herd_cuda_turboquant_diagnostic || layout==KvLayout::native)
                fail("HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV");
            q35_vmm=true;
        }
        if (const char* value=std::getenv("HERD_QWEN4_HACHI_VMM"); value && *value && std::strcmp(value,"0")) {
            if (std::strcmp(value,"1") || !herd_cuda_turboquant_diagnostic || layout==KvLayout::native)
                fail("HERD_QWEN4_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV");
            q4_vmm=true;
        }
  - 判定形态为当前锁定语义（注释标明；变更须先改本表并真机 A/B）：
      * unset / "" / "0" -> 外层 if 不进，标志保持 false（关）。这是
        「value && *value && strcmp"0"」三重守卫；无 `v[1]=='\\0'`
        首字符+末尾精确布尔守卫、不是存在性判据（存在性会把 "0"/""
        也当开），也非数值解析（无 atoi/stoi/strtol）。
      * "1" 且 diagnostic 可执行存在（weak 符号
        `herd_cuda_turboquant_diagnostic` 非空，:46）且
        layout 非 native -> 置标志 true（开）：SAGE->q35_vmm，
        QWEN4->q4_vmm。
      * 其余一切非空非 "0" 值（"00"/"0x"/"10"/"1abc"/"abc"/" 1"/
        "true"/"2"）-> 内层首项 strcmp"1" 非零 -> fail() 具名拒绝；
        "1" 但缺 diagnostic 或 layout==native 时同样 fail()。
        fail()(:84) 为 [[noreturn]]，抛
        std::runtime_error("turboquant-kv: " + message)；本表 harness
        以等价 stub 观测「具名消息 + abort」签名，不锁异常类型细节。
        无回落、无钳制、无默认启用（fail-closed）。
  - 消费点门控（一句话锁定，不验执行）：ON 时各自标志走 VMM 路径——
    q35_vmm 在 Qwen35 侧（:756 要求 providers[1] 即 HERD_HACHI=1 +
    kQ8_0 + 非 kv_ring），q4_vmm 在 Qwen4 侧（:964 要求 providers[1]
    + q4compressed）；preflight 尾部 :676 `if (q4_vmm || q35_vmm)`
    与 HERD_MUSA_QSA_FP16_KV=1 互斥拒绝。OFF 时两标志恒 false、
    走上游原生 KV 路径。本域只逐字锁定上述三处比较式原文。
  - 与既有覆盖分工（盘点来源：turboquant-kv/tests + grouped-moe/tests
    带引号精确全名检索，2026-12-17）：
      * `cuda/qwen35_cold_vmm_test.py` REFUSAL_CASES(R1-R5) 与
        `cuda_model_paths.py`(:337-341)、`cuda/qwen4_state_test.py`
        (:269,:294) 仅以整机二进制行为矩阵断言 "1"/"2"/"yes"/native
        等少数入参的拒绝存在性，不断言 unset/""/"0"/"00"/"10" 等
        全形态下「关」的返回语义，无翻转缺省变异体——不构成已锁
        本解析语义，不停建。
      * `musa_wave_x43_hachi_min_keys_default_test.py` 已结算
        HERD_HACHI_MIN_KEYS 数值合同（strtol/[128,1<<24]），与本对
        strcmp"0"/"1" 布尔形态独立；本域带引号全名
        `"HERD_QWEN4_HACHI_VMM"` 闭引号计数，不得与 HACHI_MIN_KEYS
        前缀互计误判。
      * `musa_wave_x43_hachi_default_test.py` 锁 HERD_HACHI ext 三态
        （extension_names 数组下标 1，经 providers[1] 消费）；
        `musa_wave_x43_seam_trace_default_test.py` 锁 HERD_SEAM_TRACE
        存在性判据；HERD_BFLA 与本对 env 仅在 preflight 相邻，
        各自独立合同，本域不锁其语义。
      * 盘点来源注明：env 缺口盘点弱项记 `SAGE`/`QWEN4_HACHI_VMM`
        fail-closed 对（约 :81/:324/:661 一带为起点，现场复核落点
        :647/:652 两块），本文件为该弱项的结算合同。
  - 红线：只读 seams_cuda.cpp（同文件 attend rows=3 写域在
    :2254+ 远离本域 :647/:652 锚，本域只以逐字文本定位、禁写死
    行号），不改任何被测源码；变异只作用于内存副本的各解析切片
    （限切片防全文 replace 误杀另一侧 env）。

有序需求（CCT，保持先后；Algorithm G 轴 = env 形态 ×
{关/开/fail} 判定轴，diagnostic+compressed 以 harness 前置固定）：
  R1 解析点与计数：两 env 带引号全名在被测文件各恰 1 处（getenv
     直调），两 fail 具名串各恰 1 处，两置位行各恰 1 处，
     `fail()` 定义恰 1 处；SAGE 块须在 QWEN4 块之前。
  R2 逐字形态：两块三行（外层 getenv 守卫/内层 fail 守卫/置位）
     须逐字在场且块内顺序固定；无 `v[1]=='\\0'`、无 atoi/stoi；
     fail 两行相对次序写死（SAGE fail 在前、QWEN4 fail 在后）。
  R3 消费门控原文：:676 互斥门、:756 q35 门、:964 q4 门逐字各 1 处。
  R4 编译语义表（两侧各 12 值）：截取真解析块编译子进程逐项
     实测——unset/""/"0"->off 关，"1"->on 开（harness 前置
     diagnostic 在场+layout compressed），其余 8 值->fail 具名
     abort；两侧独立断言、互不引用。
  R5 变异体（内存副本、限各解析切片，ID 带 SAGE_/QWEN4_ 前缀）：
     M1 翻转缺省"0"比较（strcmp"0"->!strcmp"0"， "0" 变 fail）、
     M2 反向启用令牌
     ("1"->"2")、M3 删 fail 守卫（非法值静默置位 true）、
     M4 删置位行（"1" 变 off）、M5 首字符松散化（strcmp"0"->
     value[0]=='0'，使 "00" 变 off）；另含剥离负例：删任一解析
     锚后提取器判红非空转。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_sage_qwen4_hachi_vmm_default_test.py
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

# 两侧独立配置表：env 全名、标志变量、fail 具名串、规则前缀互不引用。
SIDES = {
    "SAGE": {
        "env": "HERD_SAGE_HACHI_VMM",
        "flag": "q35_vmm",
        "prefix": "SAGE",
    },
    "QWEN4": {
        "env": "HERD_QWEN4_HACHI_VMM",
        "flag": "q4_vmm",
        "prefix": "QWEN4",
    },
}


def _side_anchors(side: str) -> dict:
    cfg = SIDES[side]
    env, flag, p = cfg["env"], cfg["flag"], cfg["prefix"]
    return {
        "env": env,
        "flag": flag,
        "prefix": p,
        "quoted": f'"{env}"',
        "getenv_line": f'if (const char* value=std::getenv("{env}"); value && *value && std::strcmp(value,"0")) {{',
        "guard_line": 'if (std::strcmp(value,"1") || !herd_cuda_turboquant_diagnostic || layout==KvLayout::native)',
        "fail_line": f'fail("{env}=1 requires a diagnostic executable and compressed HERD_TQ_KV");',
        "set_line": f"{flag}=true;",
        "rule_off": f"R_{p}_OFF_DEFAULT",
        "rule_on": f"R_{p}_ON_ENABLE",
        "rule_fail": f"R_{p}_FAIL_INVALID",
        "fail_named": f"turboquant-kv: {env}=1 requires a diagnostic executable and compressed HERD_TQ_KV",
    }


ANCH = {s: _side_anchors(s) for s in SIDES}

FAIL_DEF_LINE = "[[noreturn]] void fail(const char* message) {"
FAIL_THROW_LINE = 'throw std::runtime_error(std::string("turboquant-kv: ") + message);'
PREFLIGHT_LINE = "void preflight() {"
GUARD_SHARED = ANCH["SAGE"]["guard_line"]  # 两块内层守卫逐字相同（计数为 2）
CONFLICT_GATE = "if (q4_vmm || q35_vmm)"
CONFLICT_FAIL = 'fail("HERD_MUSA_QSA_FP16_KV=1 is incompatible with HERD_QWEN4_HACHI_VMM / HERD_SAGE_HACHI_VMM");'
Q35_GATE = "if (q35_vmm && (!providers[1] || e->opt_.kv_format != KvFmt::kQ8_0 || e->kv_ring()))"
Q4_GATE = "if (q4_vmm && (!providers[1] || !q4compressed(e)))"

# R4 语义表：(用例 ID, env 值[None=unset], 期望 kind)
# 当前锁定语义「unset/""/"0" 关；"1"(diagnostic+compressed 前置) 开；
# 其余非空非 "0"/"1" 一律 fail() 具名拒绝」。
SEMANTIC_TABLE = [
    ("unset", None, "off"),
    ("empty", "", "off"),
    ("zero", "0", "off"),
    ("one", "1", "on"),
    ("double_zero", "00", "fail"),
    ("zero_x", "0x", "fail"),
    ("ten", "10", "fail"),
    ("one_abc", "1abc", "fail"),
    ("abc", "abc", "fail"),
    ("space_one", " 1", "fail"),
    ("true_word", "true", "fail"),
    ("two", "2", "fail"),
]

# R5 变异体：(ID, 期望规则后缀, 区分用例 ID)；规则 ID 由侧前缀拼接，
# ID 本身带 SAGE_/QWEN4_ 前缀防两侧串扰。
def _mutant_specs(side: str):
    p = SIDES[side]["prefix"]
    return [
        (f"{p}_M1_flip_default_guard", "OFF", "zero"),
        (f"{p}_M2_reverse_enable_token", "ON", "one"),
        (f"{p}_M3_drop_fail_guard", "FAIL", "abc"),
        (f"{p}_M4_drop_set_flag", "ON", "one"),
        (f"{p}_M5_loosen_to_first_char", "FAIL", "double_zero"),
    ]


_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("VMM HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _extract_slice(src: str, side: str) -> tuple[int, int, str]:
    """截取该侧解析块切片：自 getenv 行锚起、花括号平衡到块尾，
    且须含 guard/fail/set 三行（逐字）。"""
    a = ANCH[side]
    start = src.find(a["getenv_line"])
    if start < 0:
        raise AssertionError(f'{a["rule_fail"]} SLICE VIOLATED: {a["env"]} 解析锚缺失')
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
        raise AssertionError(f'{a["rule_off"]} SLICE VIOLATED: {a["env"]} 块花括号不平衡')
    body = src[start:end]
    for anchor, rule in (
        (a["guard_line"], a["rule_fail"]),
        (a["fail_line"], a["rule_fail"]),
        (a["set_line"], a["rule_on"]),
    ):
        if anchor not in body:
            raise AssertionError(f"{rule} SLICE VIOLATED: {a['env']} 切片缺 {anchor!r}")
    return start, end, body


_HARNESS_HEAD = """#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
enum class KvLayout { native, compressed };
extern "C" void herd_cuda_turboquant_diagnostic() __attribute__((weak, visibility("hidden")));
[[noreturn]] static void fail(const char* message) {
    std::fprintf(stderr, "turboquant-kv: %s\\n", message);
    std::abort();
}
static KvLayout layout = KvLayout::compressed;
"""


def _build(slice_body: str, flag: str) -> pathlib.Path:
    """真解析块（单侧）+ 最小 stub 拼 harness：diagnostic 弱符号取真
    函数（模拟诊断可执行）、layout=compressed，使 "1" 正常开标志；
    fail 路径以 stderr 具名串 + SIGABRT 观测。"""
    body = (
        _HARNESS_HEAD
        + f"static bool {flag};\n"
        + 'extern "C" void herd_cuda_turboquant_diagnostic() {}\n'
        + "int main() {\n"
        + slice_body + "\n"
        + f'    std::printf({flag} ? "ON\\n" : "OFF\\n");\n'
        + "    return 0;\n}\n"
    )
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    global _tmpdir_obj
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="sage_qwen4_vmm_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(body, encoding="utf-8")
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"VMM HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, side: str, value) -> tuple:
    """off -> ("off",)；on -> ("on",)；fail -> ("fail", stderr)。"""
    env = dict(os.environ)
    for other in ("HERD_SAGE_HACHI_VMM", "HERD_QWEN4_HACHI_VMM"):
        env.pop(other, None)
    if value is not None:
        env[ANCH[side]["env"]] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        out = proc.stdout.strip()
        if out == "ON":
            return ("on",)
        if out == "OFF":
            return ("off",)
        raise AssertionError(f"VMM HARNESS BAD ON/OFF side={side} value={value!r} out={out!r}")
    if proc.returncode == -signal.SIGABRT:
        return ("fail", proc.stderr)
    raise AssertionError(
        f"VMM UNEXPECTED EXIT (side={side} value={value!r}): rc={proc.returncode} stderr={proc.stderr[:500]!r}"
    )


def _evaluate(side: str, slice_body: str) -> dict:
    exe = _build(slice_body, SIDES[side]["flag"])
    return {cid: _run_case(exe, side, val) for cid, val, _k in SEMANTIC_TABLE}


def _outcome_matches(side: str, got: tuple, kind: str, value) -> bool:
    if kind == "off":
        return got == ("off",)
    if kind == "on":
        return got == ("on",)
    if got[0] != "fail":
        return False
    return ANCH[side]["fail_named"] in got[1]


class TestVmmParseAnchors(unittest.TestCase):
    """R1-R3：唯一站点、逐字形态、计数基线、消费门控（静态锚，两侧分节）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        cls.slices = {s: _extract_slice(cls.seams, s) for s in SIDES}

    def test_r1_unique_sites_and_counts(self) -> None:
        for side in SIDES:
            a = ANCH[side]
            with self.subTest(side=side):
                # 带引号全名计数（闭引号防 HACHI_MIN_KEYS 前缀互计；
                # SAGE 侧全名内含 HACHI_VMM 后缀亦靠闭引号隔离）。
                self.assertEqual(self.seams.count(a["quoted"]), 1,
                                 f'{a["rule_off"]} COUNT: 带引号全名 {a["quoted"]} 须恰 1 处')
                self.assertEqual(self.seams.count(f'std::getenv({a["quoted"]})'), 1,
                                 f'{a["rule_off"]} COUNT: getenv 直调 {a["env"]} 须恰 1 处')
                self.assertEqual(self.seams.count(a["fail_line"]), 1,
                                 f'{a["rule_fail"]} COUNT: fail 具名行须逐字恰 1 处')
                self.assertEqual(self.seams.count(a["set_line"]), 1,
                                 f'{a["rule_on"]} COUNT: 置位行须逐字恰 1 处')
                self.assertEqual(self.seams.count(a["getenv_line"]), 1,
                                 f'{a["rule_off"]} COUNT: 外层 getenv 守卫行须逐字恰 1 处')
                s_, e_, _b = self.slices[side]
                gpos = self.seams.find(f'std::getenv({a["quoted"]})')
                self.assertGreaterEqual(gpos, s_)
                self.assertLess(gpos, e_)
        # 共用基线：内层守卫逐字相同出现 2 次（两块各一），fail 定义各 1。
        self.assertEqual(self.seams.count(GUARD_SHARED), 2,
                         "R_SAGE_FAIL_INVALID/R_QWEN4_FAIL_INVALID COUNT: 内层 fail 守卫须恰 2 处（两块共用逐字）")
        self.assertEqual(self.seams.count(FAIL_DEF_LINE), 1,
                         "R_SAGE_FAIL_INVALID COUNT: fail() 定义行须逐字恰 1 处")
        self.assertEqual(self.seams.count(FAIL_THROW_LINE), 1,
                         "R_SAGE_FAIL_INVALID COUNT: fail() 抛错行须逐字恰 1 处")
        self.assertEqual(self.seams.count(PREFLIGHT_LINE), 1,
                         "R_SAGE_OFF_DEFAULT COUNT: preflight() 定义须逐字恰 1 处")
        # 两块相对次序：SAGE 解析块在 QWEN4 之前（fail 两行同序）。
        self.assertLess(self.seams.find(ANCH["SAGE"]["getenv_line"]),
                        self.seams.find(ANCH["QWEN4"]["getenv_line"]),
                        "R_SAGE_OFF_DEFAULT VIOLATED: SAGE 块须在 QWEN4 块之前")
        self.assertLess(self.seams.find(ANCH["SAGE"]["fail_line"]),
                        self.seams.find(ANCH["QWEN4"]["fail_line"]),
                        "R_QWEN4_FAIL_INVALID VIOLATED: SAGE fail 行须在 QWEN4 fail 行之前")

    def test_r2_verbatim_form_and_no_exact_bool(self) -> None:
        for side in SIDES:
            a = ANCH[side]
            _s, _e, body = self.slices[side]
            with self.subTest(side=side):
                order = [body.index(x) for x in
                         (a["getenv_line"], a["guard_line"], a["fail_line"], a["set_line"])]
                self.assertEqual(order, sorted(order),
                                 f'{a["rule_off"]} VIOLATED: {a["env"]} 块内 '
                                 "getenv守卫/fail守卫/fail行/置位 四行顺序须固定")
                # fail-closed 基线写死：切片内 fail( 调用恰 1（具名拒绝在场）。
                self.assertEqual(body.count("fail("), 1,
                                 f'{a["rule_fail"]} VIOLATED: 切片内 fail( 基线须为 1')
                # 三重守卫铁证：*value 判空 + strcmp"0" 精确关 + strcmp"1" 精确开。
                self.assertIn("value && *value &&", body)
                self.assertIn('std::strcmp(value,"0")', body)
                self.assertIn('std::strcmp(value,"1")', body)
                # 无 v[1]=='\0' 精确布尔守卫、无数值解析。
                self.assertNotIn("[1] == '\\0'", body)
                self.assertNotIn("[1]=='\\0'", body)
                self.assertNotIn("atoi", body)
                self.assertNotIn("stoi", body)
                self.assertNotIn("strtol", body)
                self.assertNotIn("atol", body)
                # 独立性：切片内不得混入另一侧 env 或 MIN_KEYS 数值形态。
                other = SIDES["QWEN4" if side == "SAGE" else "SAGE"]["env"]
                self.assertNotIn(other, body)
                self.assertNotIn("HERD_HACHI_MIN_KEYS", body)
                self.assertNotIn("HERD_BFLA", body)
                self.assertNotIn("HERD_SEAM_TRACE", body)

    def test_r3_consumer_gates_verbatim(self) -> None:
        # 消费门控原文锁定：ON->各自标志走 VMM 路径（要求 HERD_HACHI=1
        # 即 providers[1]），OFF->标志恒 false 走原生路径（一句话锁定，
        # 不验执行）。:676 互斥门与其它合同共用同一标志真值。
        self.assertEqual(self.seams.count(CONFLICT_GATE), 1,
                         "R_SAGE_OFF_DEFAULT CONSUMER: :676 互斥门行须逐字恰 1 处")
        self.assertEqual(self.seams.count(CONFLICT_FAIL), 1,
                         "R_QWEN4_FAIL_INVALID CONSUMER: :676 互斥 fail 行须逐字恰 1 处")
        self.assertEqual(self.seams.count(Q35_GATE), 1,
                         "R_SAGE_ON_ENABLE CONSUMER: q35 消费门行须逐字恰 1 处")
        self.assertEqual(self.seams.count(Q4_GATE), 1,
                         "R_QWEN4_ON_ENABLE CONSUMER: q4 消费门行须逐字恰 1 处")
        self.assertIn("q35_vmm", Q35_GATE)
        self.assertIn("q4_vmm", Q4_GATE)
        self.assertIn("!providers[1]", Q35_GATE)
        self.assertIn("!providers[1]", Q4_GATE)


class TestVmmCompiledSemantics(unittest.TestCase):
    """R4-R5：编译真解析块语义表 + 变异体判红（CCT，两侧独立）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = _read(SEAMS_SRC)
        cls.slices = {s: _extract_slice(cls.seams, s)[2] for s in SIDES}

    def test_r4_semantic_table_both_sides(self) -> None:
        for side in SIDES:
            a = ANCH[side]
            rule = {"off": a["rule_off"], "on": a["rule_on"], "fail": a["rule_fail"]}
            got = _evaluate(side, self.slices[side])
            for cid, val, kind in SEMANTIC_TABLE:
                with self.subTest(side=side, case=cid):
                    self.assertTrue(
                        _outcome_matches(side, got[cid], kind, val),
                        f"{rule[kind]} VIOLATED side={side} case={cid} value={val!r}: "
                        f"expected kind={kind}, got {got[cid]!r}",
                    )

    def _mutations(self, side: str, body: str) -> dict:
        a = ANCH[side]
        return {
            # M1 翻转缺省"0"比较：strcmp"0" -> !strcmp"0"（"0" 由 off
            # 变 fail；其余值短路语义不变，无空指针解引用）。
            f'{a["prefix"]}_M1_flip_default_guard': body.replace(
                'std::strcmp(value,"0")',
                '!std::strcmp(value,"0")', 1),
            # M2 反向启用令牌："1"->"2"（"1" 变 fail、"2" 变 on；one 判红）。
            f'{a["prefix"]}_M2_reverse_enable_token': body.replace(
                'std::strcmp(value,"1")', 'std::strcmp(value,"2")', 1),
            # M3 删 fail 守卫：非法值静默置位 true（abc 由 fail 变 on）。
            f'{a["prefix"]}_M3_drop_fail_guard': body.replace(
                a["guard_line"], "if (false)", 1),
            # M4 删置位行："1" 由 on 变 off。
            f'{a["prefix"]}_M4_drop_set_flag': body.replace(
                a["set_line"], "(void)0;", 1),
            # M5 首字符松散化：正形 strcmp"0" -> value[0]!='0'
            # （"00" 由 fail 变 off、"0" 仍 off；现场外层为正形非 ! 形）。
            f'{a["prefix"]}_M5_loosen_to_first_char': body.replace(
                'std::strcmp(value,"0")', "value[0]!='0'", 1),
        }

    def test_r5_mutants_killed_both_sides(self) -> None:
        expected_by_case = {cid: (kind, val) for cid, val, kind in SEMANTIC_TABLE}
        for side in SIDES:
            a = ANCH[side]
            body = self.slices[side]
            other_env = SIDES["QWEN4" if side == "SAGE" else "SAGE"]["env"]
            for mid, rule_suffix, distinguish in _mutant_specs(side):
                with self.subTest(side=side, mutant=mid):
                    rule = {"OFF": a["rule_off"], "ON": a["rule_on"],
                            "FAIL": a["rule_fail"]}[rule_suffix]
                    mutated = self._mutations(side, body)[mid]
                    self.assertNotEqual(mutated, body,
                                        f"{mid}: 变异体为空转（副本未改变）")
                    # 切片隔离：变异不得引入另一侧 env 字面（防全文误杀串扰）。
                    self.assertNotIn(other_env, mutated)
                    got = _evaluate(side, mutated)
                    kind, val = expected_by_case[distinguish]
                    self.assertFalse(
                        _outcome_matches(side, got[distinguish], kind, val),
                        f"{rule} VIOLATED: 变异体 {mid} "
                        f"未在区分用例 {distinguish} 判红（got={got[distinguish]!r}）",
                    )

    def test_r5_strip_parse_point_red(self) -> None:
        # 剥离负例：删任一侧解析锚后提取器判红（非空转）。
        for side in SIDES:
            a = ANCH[side]
            with self.subTest(side=side):
                stripped = self.seams.replace(a["getenv_line"] + "\n", "", 1)
                self.assertEqual(self.seams.count(a["getenv_line"]), 1,
                                 "剥离前 getenv 锚基线须为 1（证明删除真实生效）")
                with self.assertRaises(AssertionError):
                    _extract_slice(stripped, side)
                stripped2 = self.seams.replace(a["set_line"] + "\n", "", 1)
                self.assertEqual(self.seams.count(a["set_line"]), 1,
                                 "剥离前置位行基线须为 1（证明删除真实生效）")
                with self.assertRaises(AssertionError):
                    _extract_slice(stripped2, side)


if __name__ == "__main__":
    unittest.main(verbosity=2)
