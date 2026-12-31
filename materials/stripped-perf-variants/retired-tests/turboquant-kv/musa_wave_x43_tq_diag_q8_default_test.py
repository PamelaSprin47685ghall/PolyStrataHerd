#!/usr/bin/env python3
"""Wave X43：HERD_TURBOQUANT_DIAG_Q8 缺省语义静态合同（只锁当前语义）。

现场真值（features/turboquant-kv/src/seams.cpp，带引号精确全名
``std::getenv("HERD_TURBOQUANT_DIAG_Q8")`` 全文件仅 1 站，:1022）：
  - 专用解析函数 ``diag_q8()``（:1018-1029）为**精确布尔判据**：
    ``return value && std::strcmp(value, "1") == 0;`` —— 仅字面量 ``"1"``
    为真；``"0"``/``"00"``/``"abc"``/``"true"``/``" 1"``/``"10"``/``"1abc"``/
    ``"2"`` 皆假（与存在性判据截然不同：``"0"`` 不启用诊断）。
  - 无非法值 abort：解析层不拒绝、不报错，其余一切非 ``"1"`` 值静默回落
    关闭（卫生断言称合法域 unset/""/"0" 与此一致，但卫生域不构成语义锁）。
  - 编译期门控：``#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)``（:1019）
    未定义时 ``return false`` 恒关；该宏由 CMakeLists.txt:58 在
    ``HERD_BUILD_TESTS`` 时连同生产 feature 一并定义（:59 注释「Diagnostic
    hooks are absent from production feature builds」），宏关时 env 再设
    ``"1"`` 亦恒假。本测试两臂皆锁（见 R2）。
  - 消费形态：``value_q8()``（:1030）直转 ``diag_q8()``；``storage_layout()``
    （:1034-1037）诊断开时非 SAW 走 ``turbo4k_q8v_diagnostic``/
    ``q8k_q8v_diagnostic``（V 存 Q8_0），关时走 ``turbo4k_turbo3v_v1``/
    ``q8k_turbo3v_v1``；SAW4 三元序在诊断之前，不受影响。
  - 非法处理（消费侧互斥）：``preflight()``（:2433-2462）两段具名
    ``fprintf+abort``——先段（:2446-2449）``HERD_TQ_KV=saw4k4v`` 与诊断开
    互斥，后段（:2450-2460）``HERD_ROCM_QSA_FP16_KV=1`` 与诊断开互斥；
    顺序写死（SAW 段先于 FP16 段）。解析层本身无 abort 原文。

本测试只锁：精确判据形态、12 值语义表（编译截取真解析体 CCT 子进程
逐项实测，含宏开/关两臂）、getenv 精确计数 1 基线、消费门控比较式原文、
preflight 互斥 abort 子进程实测与变异体。不验真机、不主张收紧或翻默认、
不验诊断路径执行结果。

与既有覆盖分工（盘点来源：turboquant-kv/tests、grouped-moe/tests、tools
带引号精确全名与解析函数名检索）：
  - features/turboquant-kv/tests/cuda/verify_t049_graph_full.py:207
    【卫生断言】要求该 env ∈ {None,"","0"}（禁止诊断覆盖混入验收运行），
    不锁解析语义、无变异体；与本文件分工：卫生域保证验收环境干净，
    本文件锁真体判定形态。
  - features/turboquant-kv/tests/rocm_wave_r1a_qsa_fp16_test.py:525-528
    【独立 stub 副本】自写一份同逻辑 ``diag_q8()`` 副本测 preflight 互斥
    产品表（:598-645），非真体编译截取，不锁真体原文/计数/编译门。
  - tools/bench_modules.py:123、tools/bench_modules_test.py:120
    【卫生提及】UNSET_ENV 清单要求，禁设而已，不锁语义。
  - 无既有测试同时断言真体缺省语义 + 合法分支等价形态 + 翻转缺省变异体，
    故本文件为首个锁定真解析体语义的合同。
  - 与 HERD_TQ_KV 布局合同独立：本文件仅在 preflight 互斥段以
    ``tq_kv()==TqKv::kSaw4K4V`` 原文锚引用布局枚举，不复述其解析语义；
    与 HERD_ROCM_QSA_FP16_KV 合同独立：仅锁互斥段原文与顺序。
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/seams.cpp"
ENV_NAME = "HERD_TURBOQUANT_DIAG_Q8"
GETENV_EXPR = 'std::getenv("HERD_TURBOQUANT_DIAG_Q8")'

# 现场基线（编写时实测 md5；增删站点即红，须人工复核后更新基线）。
BASELINE_MD5 = "35f55b950d06abde33a776050fda6635"
# diag_q8() 函数头行、getenv 行、精确判据行、else 恒假行（1 基）。
FUNC_LINE = 1136
COMPILE_GATE_LINE = 1137
GETENV_LINE = 1140
CRITERION_LINE = 1141
ELSE_FALSE_LINE = 1145
VALUE_Q8_LINE = 1148
# storage_layout 诊断分支三元行（1 基）。
LAYOUT_DIAG_LINE = 1154
# preflight 互斥段行（1 基）。
PF_SAW_LINE = 2601
PF_SAW_ABORT_LINE = 2603
PF_FP16_LINE = 2611
# getenv 带引号全名精确计数基线（全文件限 seams.cpp）。
BASELINE_GETENV_COUNT = 1
# 带引号全名出现（仅 getenv 解析 :1022 一处）；无引号子串总出现
# 再含 2 段 fprintf 消息（:2447/:2457 内嵌全名子串）。
BASELINE_QUOTED_COUNT = 1
BASELINE_SUBSTRING_COUNT = 3
# diag_q8() 子串出现：定义/value_q8/storage_layout/preflight×2 = 5。
BASELINE_CALL_COUNT = 5

# 12 值语义表：(规则臂, env 值或 None=unset, 期望 diag_q8())。
# 宏开臂：仅 "1" 为真（精确 strcmp）；宏关臂：恒假。
SEMANTIC_VALUES = [None, "", "0", "00", "0x", "1", "10", "1abc", "abc",
                   " 1", "true", "2"]
SEMANTIC_ON = {None: 0, "": 0, "0": 0, "00": 0, "0x": 0, "1": 1, "10": 0,
               "1abc": 0, "abc": 0, " 1": 0, "true": 0, "2": 0}
SEMANTIC_OFF = {v: 0 for v in SEMANTIC_VALUES}


def _lines() -> list[str]:
    return SRC.read_text(encoding="utf-8").splitlines()


def _compile_and_run(src_text: str, cases: list, extra_env: dict | None = None,
                     workdir: Path | None = None) -> dict:
    """编译截取源并逐案子进程运行；返回 {env值: (rc, stdout, stderr)}。"""
    cxx = os.environ.get("CXX", "c++")
    tmp = workdir or Path(tempfile.mkdtemp(prefix="x43_tqdiag_"))
    src_p = tmp / "harness.cpp"
    exe_p = tmp / "harness"
    src_p.write_text(src_text, encoding="utf-8")
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra",
                    str(src_p), "-o", str(exe_p)], check=True,
                   capture_output=True, text=True)
    results = {}
    for val in cases:
        env = {k: v for k, v in os.environ.items()
               if k not in (ENV_NAME, "HERD_TQ_KV", "HERD_ROCM_QSA_FP16_KV",
                            "HERD_BFLA", "HERD_HACHI")}
        if extra_env:
            env.update(extra_env)
        argv = [str(exe_p)]
        if val != "__UNSET__":
            if val is not None:
                env[ENV_NAME] = val
            argv.append(val if val is not None else "__UNSET__")
        proc = subprocess.run(argv, env=env, capture_output=True, text=True)
        results[val] = (proc.returncode, proc.stdout.strip(),
                        proc.stderr.strip())
    return results


HARNESS_PRELUDE = (
    "#include <cstdlib>\n#include <cstring>\n#include <cstdio>\n"
)


def _diag_slice() -> str:
    """截取真解析体 :1136-1147（含编译门两分支）。"""
    lines = _lines()
    return "\n".join(lines[FUNC_LINE - 1:FUNC_LINE + 11]) + "\n"


def _harness(diag_text: str, macro_on: bool) -> str:
    define = "#define HERD_TURBOQUANT_TEST_DIAGNOSTICS 1\n" if macro_on else ""
    main = (
        "int main(int argc, char** argv) {\n"
        "    if (argc < 2) { std::printf(\"%d\\n\", diag_q8() ? 1 : 0);"
        " return 0; }\n"
        "    if (std::strcmp(argv[1], \"__UNSET__\") == 0) {"
        " ::unsetenv(\"HERD_TURBOQUANT_DIAG_Q8\"); }\n"
        "    else { ::setenv(\"HERD_TURBOQUANT_DIAG_Q8\", argv[1], 1); }\n"
        "    std::printf(\"%d\\n\", diag_q8() ? 1 : 0);\n"
        "    return 0;\n}\n"
    )
    return define + HARNESS_PRELUDE + diag_text + main


PF_PRELUDE = (
    "#include <cstdlib>\n#include <cstring>\n#include <cstdio>\n"
    "enum class TqKv { kSaw4K4V, kOther };\n"
    "static TqKv tq_kv() {\n"
    "    const char* v = std::getenv(\"HERD_TQ_KV\");\n"
    "    return (v && std::strcmp(v, \"saw4k4v\") == 0)"
    " ? TqKv::kSaw4K4V : TqKv::kOther;\n}\n"
    "struct StubCfg { bool enabled = false; };\n"
    "static StubCfg bfla_cfg() { return StubCfg{}; }\n"
    "static StubCfg hachi_cfg() { return StubCfg{}; }\n"
    "static bool rocm_qsa_fp16_kv() {\n"
    "    const char* v = std::getenv(\"HERD_ROCM_QSA_FP16_KV\");\n"
    "    return v && std::strcmp(v, \"1\") == 0;\n}\n"
)


def _preflight_slice() -> str:
    lines = _lines()
    # Covers lines 2598..2617 (1-based): fp16_kv decl through closing brace of if (fp16_kv).
    return "void preflight() {\n" + "\n".join(lines[PF_SAW_LINE - 5:PF_FP16_LINE + 6]) + "\n}\n"


def _pf_harness(pf_text: str) -> str:
    return (PF_PRELUDE + _diag_slice() + pf_text +
            "int main() { preflight(); std::printf(\"PF_OK\\n\");"
            " return 0; }\n")


class TqDiagQ8ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lines = _lines()
        cls.text = "\n".join(cls.lines)
        cls.md5 = hashlib.md5(SRC.read_bytes()).hexdigest()

    # R0 md5 对账：被测文件未被改动。
    def test_r0_md5_matches_baseline(self) -> None:
        self.assertEqual(self.md5, BASELINE_MD5,
                         f"seams.cpp md5 漂移: {self.md5} != {BASELINE_MD5}")

    # R1 解析点存在与原文锚；解析层无 abort/fprintf。
    def test_r1_parse_site_verbatim(self) -> None:
        L = self.lines
        self.assertIn("bool diag_q8() {", L[FUNC_LINE - 1])
        self.assertIn("#if defined(HERD_TURBOQUANT_TEST_DIAGNOSTICS)",
                      L[COMPILE_GATE_LINE - 1])
        self.assertIn(f"const char* value = {GETENV_EXPR};",
                      L[GETENV_LINE - 1])
        self.assertIn('return value && std::strcmp(value, "1") == 0;',
                      L[CRITERION_LINE - 1])
        self.assertIn("return false;", L[ELSE_FALSE_LINE - 1])
        body = "\n".join(L[FUNC_LINE - 1:FUNC_LINE + 11])
        self.assertNotIn("abort", body)
        self.assertNotIn("fprintf", body)
        self.assertIn("#else\n    return false;\n#endif", body)

    # R2 语义表：编译截取真解析体，宏开/关两臂逐项实测。
    def test_r2_semantic_table_macro_on(self) -> None:
        res = _compile_and_run(_harness(_diag_slice(), True),
                               ["__UNSET__"] + SEMANTIC_VALUES[1:])
        for val, exp in SEMANTIC_ON.items():
            key = "__UNSET__" if val is None else val
            rc, out, _err = res[key]
            self.assertEqual(rc, 0, f"R2_ON[{val!r}] rc={rc}")
            self.assertEqual(out, str(exp),
                             f"R2_ON[{val!r}] 期望 {exp} 实测 {out!r}")

    def test_r2_semantic_table_macro_off(self) -> None:
        res = _compile_and_run(_harness(_diag_slice(), False),
                               ["__UNSET__"] + SEMANTIC_VALUES[1:])
        for val, exp in SEMANTIC_OFF.items():
            key = "__UNSET__" if val is None else val
            rc, out, _err = res[key]
            self.assertEqual(rc, 0, f"R2_OFF[{val!r}] rc={rc}")
            self.assertEqual(out, str(exp),
                             f"R2_OFF[{val!r}] 宏关恒假 实测 {out!r}")

    # R3 计数基线：getenv 精确 1、带引号总 3、调用子串 5。
    def test_r3_count_baselines(self) -> None:
        self.assertEqual(self.text.count(GETENV_EXPR),
                         BASELINE_GETENV_COUNT)
        self.assertEqual(self.text.count(f'"{ENV_NAME}"'),
                         BASELINE_QUOTED_COUNT)
        self.assertEqual(self.text.count(ENV_NAME),
                         BASELINE_SUBSTRING_COUNT)
        self.assertEqual(self.text.count("diag_q8()"), BASELINE_CALL_COUNT)
        hit_lines = [i + 1 for i, ln in enumerate(self.lines)
                     if GETENV_EXPR in ln]
        self.assertEqual(hit_lines, [GETENV_LINE])

    # R4 消费门控形态：value_q8 转发、storage_layout 诊断分支、SAW 序在前。
    def test_r4_consumption_anchors(self) -> None:
        L = self.lines
        self.assertIn("bool value_q8(const Qwen35*, const Block&) "
                      "{ return diag_q8(); }", L[VALUE_Q8_LINE - 1])
        layout = "\n".join(L[LAYOUT_DIAG_LINE - 3:LAYOUT_DIAG_LINE + 2])
        self.assertIn("const bool diagnostic=diag_q8();", layout)
        self.assertIn("F::turbo4k_q8v_diagnostic", layout)
        self.assertIn("F::q8k_q8v_diagnostic", layout)
        self.assertIn("F::turbo4k_turbo3v_v1", layout)
        self.assertIn("F::q8k_turbo3v_v1", layout)
        # SAW 分支在三元序首位、诊断三元在其后。
        self.assertLess(layout.index("is_saw4()"),
                        layout.index("diagnostic?"))

    # R5 preflight 互斥：原文顺序 + 子进程 abort 实测。
    def test_r5_preflight_anchors_and_order(self) -> None:
        L = self.lines
        self.assertIn("if (tq_kv() == TqKv::kSaw4K4V && diag_q8()) {",
                      L[PF_SAW_LINE - 1])
        self.assertIn("incompatible with HERD_TURBOQUANT_DIAG_Q8=1",
                      L[PF_SAW_LINE])  # :2447 fprintf 消息
        self.assertIn("std::abort();", L[PF_SAW_ABORT_LINE - 1])
        self.assertIn("if (bfla_cfg().enabled || hachi_cfg().enabled "
                      "|| diag_q8()) {", L[PF_FP16_LINE - 1])
        self.assertLess(PF_SAW_LINE, PF_FP16_LINE)

    def test_r5_preflight_abort_runtime(self) -> None:
        src = "#define HERD_TURBOQUANT_TEST_DIAGNOSTICS 1\n" + _pf_harness(
            _preflight_slice())
        res = _compile_and_run(src, ["__UNSET__"], extra_env={
            "HERD_TQ_KV": "saw4k4v", ENV_NAME: "1"})
        rc, _out, err = res["__UNSET__"]
        self.assertEqual(rc, -signal.SIGABRT,
                         f"R5 saw4+diag=1 期望 SIGABRT rc={rc} err={err!r}")
        self.assertIn("HERD_TQ_KV=saw4k4v is incompatible with "
                      "HERD_TURBOQUANT_DIAG_Q8=1", err)
        # diag="0" 不触发互斥（精确判据）。
        res0 = _compile_and_run(src, ["__UNSET__"], extra_env={
            "HERD_TQ_KV": "saw4k4v", ENV_NAME: "0"})
        rc0, out0, _ = res0["__UNSET__"]
        self.assertEqual(rc0, 0, f"R5 saw4+diag=0 期望 rc=0 rc={rc0}")
        self.assertIn("PF_OK", out0)

    # R6 变异体（内存副本、限切片）：翻转缺省 / 改判据字符 / 改存在性 / 删 abort。
    def _mutant_table_differs(self, mutant_src: str, watch: list) -> bool:
        """变异子进程在 watch 用例上至少一处与真表不同即判被区分。"""
        res = _compile_and_run(mutant_src, watch)
        for val in watch:
            exp = SEMANTIC_ON[None if val == "__UNSET__" else val]
            rc, out, _ = res[val]
            if rc != 0 or out != str(exp):
                return True
        return False

    def test_r6_mutant_flip_default_killed(self) -> None:
        # MUT_FLIP_DEFAULT：unset→true（区分用例 unset；"1" 不变）。
        mut = _diag_slice().replace(
            'return value && std::strcmp(value, "1") == 0;',
            'return !value || std::strcmp(value, "1") == 0;')
        self.assertNotEqual(mut, _diag_slice())
        self.assertTrue(
            self._mutant_table_differs(
                _harness(mut, True),
                ["__UNSET__", "1", "0"][0:1] + ["1", "0"]),
            "R6 MUT_FLIP_DEFAULT 未被区分（unset 应翻转为真）")

    def test_r6_mutant_criterion_char_killed(self) -> None:
        # MUT_CRIT_CHAR：判据 "1"→"0"（"0" 与 "1" 双向分流）。
        mut = _diag_slice().replace('std::strcmp(value, "1")',
                                    'std::strcmp(value, "0")')
        self.assertNotEqual(mut, _diag_slice())
        self.assertTrue(
            self._mutant_table_differs(_harness(mut, True), ["0", "1"]),
            "R6 MUT_CRIT_CHAR 未被区分")

    def test_r6_mutant_existence_killed(self) -> None:
        # MUT_EXISTENCE（剥离负例）：删 strcmp 守卫改存在性判据；
        # "0"/"abc" 原假变真，与真表分流。
        mut = _diag_slice().replace(
            'return value && std::strcmp(value, "1") == 0;',
            'return value != nullptr;')
        self.assertNotEqual(mut, _diag_slice())
        self.assertTrue(
            self._mutant_table_differs(_harness(mut, True),
                                       ["0", "abc", "1"]),
            "R6 MUT_EXISTENCE 未被区分")

    def test_r6_mutant_delete_abort_killed(self) -> None:
        # MUT_DELETE_ABORT：preflight 首互斥段删 abort 后 saw4+diag=1 不再红。
        pf = _preflight_slice()
        mut_pf = pf.replace("std::abort();", "/* mutant: abort removed */", 1)
        self.assertNotEqual(mut_pf, pf)
        src = "#define HERD_TURBOQUANT_TEST_DIAGNOSTICS 1\n" + _pf_harness(
            "\n".join(mut_pf.splitlines()))
        res = _compile_and_run(src, ["__UNSET__"], extra_env={
            "HERD_TQ_KV": "saw4k4v", ENV_NAME: "1"})
        rc, out, _ = res["__UNSET__"]
        self.assertEqual(rc, 0, "R6 MUT_DELETE_ABORT 子进程应 rc=0")
        self.assertIn("PF_OK", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
