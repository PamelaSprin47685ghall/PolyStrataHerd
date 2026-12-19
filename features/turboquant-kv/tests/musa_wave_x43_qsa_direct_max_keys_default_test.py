#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_MUSA_QSA_DIRECT_MAX_KEYS 数值解析语义（当前锁定语义）。

分工与边界（只锁当前语义，不主张收紧/改界/翻默认）：
  - 只锁 `features/turboquant-kv/src/attention_overhaul.hip` 中
    `ov_musa_qsa_direct_max_keys()` 解析切片的当前数值语义、缺省值、
    非法/越界处理（静默回落/钳制，无 abort）与计数基线；不验真机
    吞吐/质量，不主张改 fail-closed、不主张改钳制界、不主张翻默认。
    注释须标明：判定形态为当前锁定语义，变更须先改本表与真机 A/B。
  - 现场判定形态（逐字锁定，2026-12-17 复核，与盘点一致，非布尔、
    非 fail-closed；函数名/变量现场签名为 `ov_musa_qsa_direct_max_keys`
    与 `static const int max_k`）：
        static inline int ov_musa_qsa_direct_max_keys() {
            static const int max_k = []() -> int {
                const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS");
                if (!v || !*v) return 2048;
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                if (end == v || *end != '\\0' || parsed <= 0) return 2048;
                if (parsed < 64) return 64;
                if (parsed > 4096) return 4096;
                return int(parsed);
            }();
            return max_k;
        }
    即当前锁定语义：
      * unset / "" -> 2048（缺省）；
      * 无法整串解析（`end == v` 或 `*end != '\\0'`）或 `parsed <= 0`
        -> 静默回落 2048（无 abort、无 stderr 拒绝）；
      * 合法正数钳制到 [64, 4096]；`strtol` 前导空白/正号按标准库
        语义接受（`" 64"`/`"+64"` -> 64，本表锁定该行为）。
  - 唯一解析站点：`attention_overhaul.hip` 约 :6507 函数定义、
    :6509 getenv 行（本测试动态定位，不写死绝对行号）。消费点在同文件
    `ov_launch_saw4_hot_tail_musa` 内 `direct_qg4` 门控行：
    `(ov_musa_qsa_direct_qgroups() == 4) && (bound <= ov_musa_qsa_direct_max_keys())`，
    合法值经此比较改变 direct QSA 允许的最大 bound，缺省/非法回落
    2048 后按 2048 比较，越界值先钳制再比较。
  - 与兄弟开关无关、禁止混写：HERD_MUSA_QSA_DIRECT_QGROUPS、
    HERD_MUSA_QSA_SPLIT_STEP、HERD_MUSA_QSA_SELECTED_BUCKET 相邻但
    独立，各自另有合同域；本测试只对兄弟做计数未被误杀的健全性锚
    （限本文件）与解析切片内零混入断言，语义表只覆盖 DIRECT_MAX_KEYS。
    （消费门控行现场含 DIRECT_QGROUPS 调用，那是其自身门控条件，
    本域只锚门控逐字形态，不锁 QGROUPS 语义。）
  - 与既有覆盖分工：既有 `musa_wave_m10m1_qsa_adaptive_splits_test.py`
    已断言缺省 2048、合法值域钳制部分用例（"32"->64、"8192"->4096）
    与 direct_qg4 门控（其 R1.2 约 :1176 起），但无「翻转缺省」变异体、
    无精确 getenv 计数基线、无本表全量非法形态（尾随/前导空白/溢出）
    与限切片变异闭环。本域补：编译截取真解析体的完整语义表、
    翻转缺省/改钳制界/删回落或整串校验变异体、精确计数与消费门控锚。

有序需求（CCT，保持先后；Algorithm G 轴 = env 形态 × 钳制区 两轴）：
  R1 解析点唯一：`std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS")`
     在 attention_overhaul.hip 全文恰 1 处，属 `ov_musa_qsa_direct_max_keys`
     定义切片；函数名全文恰 2 处（定义 + 消费调用）。
  R2 逐字形态：strtol 整串校验行、缺省/回落 2048 行、下界 64 行、
     上界 4096 行、直通 `return int(parsed);` 行须逐字在场且顺序固定；
     切片内 abort/fprintf 计数基线为 0（非 fail-closed）。
  R3 消费点门控：`direct_qg4` 门控行逐字在场恰 1 处，`if (direct_qg4)`
     分发恰 2 处且均在门控行之后。
  R4 编译语义表（env {unset,empty,0,1,63,64,65,2048,4096,4097,8192,
     -1,abc,12x,space64,plus64,tailspace,overflow}）：截取真解析
     lambda 编译逐项实测返回值，见 SEMANTIC_TABLE。
  R5 变异体（内存副本、限解析切片，至少 3 个须判红）：
     M1 翻转缺省 2048->1024、M2 改上界钳制 4096->8192、
     M3 改下界钳制 64->128、M4 删整串校验尾随项、
     M5 删非正回落项；另含剥离负例：删解析函数后评估器判红非空转，
     逐个断言期望规则 ID 与区分用例。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_direct_max_keys_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
ENV_NAME = "HERD_MUSA_QSA_DIRECT_MAX_KEYS"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS")'
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_QSA_DIRECT_MAX_KEYS");'
FN_ANCHOR = "static inline int ov_musa_qsa_direct_max_keys() {"
FN_NAME = "ov_musa_qsa_direct_max_keys"
FN_CALL = "ov_musa_qsa_direct_max_keys()"
LAMBDA_ANCHOR = "static const int max_k = []() -> int {"

UNSET_LINE = "if (!v || !*v) return 2048;"
STRTOL_LINE = "const long parsed = std::strtol(v, &end, 10);"
INVALID_LINE = r"if (end == v || *end != '\0' || parsed <= 0) return 2048;"
LOW_LINE = "if (parsed < 64) return 64;"
HIGH_LINE = "if (parsed > 4096) return 4096;"
PASS_LINE = "return int(parsed);"

BOUND_LINE = "const int bound = std::max(1, at ? room : int(pos + tokens));"
GATE_LINE = ("const bool direct_qg4 = (ov_musa_qsa_direct_qgroups() == 4) "
             "&& (bound <= ov_musa_qsa_direct_max_keys());")
GATE_ANCHOR = "const bool direct_qg4 ="
IF_DIRECT = "if (direct_qg4)"

RULE_DEFAULT = "R_DMAXK_DEFAULT_2048"
RULE_INVALID = "R_DMAXK_INVALID_FALLBACK_2048"
RULE_LOW = "R_DMAXK_CLAMP_LOW_64"
RULE_HIGH = "R_DMAXK_CLAMP_HIGH_4096"
RULE_PASS = "R_DMAXK_PASS_THROUGH"

# R4 语义表：(用例 ID, env 值[None=unset], 期望返回值, 期望规则 ID)
# 判定形态 = 当前锁定语义「缺省/非法回落 2048，合法正数钳制 [64,4096]，无 abort」。
# " 64"/"+64" 按 std::strtol 标准语义接受 -> 64；"64 " 尾随空格使 *end!='\0' -> 回落；
# 超长数字 strtol 饱和 LONG_MAX -> 上界钳制 4096。
SEMANTIC_TABLE = [
    ("unset", None, 2048, RULE_DEFAULT),
    ("empty", "", 2048, RULE_DEFAULT),
    ("zero", "0", 2048, RULE_INVALID),
    ("one", "1", 64, RULE_LOW),
    ("v63", "63", 64, RULE_LOW),
    ("v64", "64", 64, RULE_PASS),
    ("v65", "65", 65, RULE_PASS),
    ("v2048", "2048", 2048, RULE_PASS),
    ("v4096", "4096", 4096, RULE_PASS),
    ("v4097", "4097", 4096, RULE_HIGH),
    ("v8192", "8192", 4096, RULE_HIGH),
    ("neg1", "-1", 2048, RULE_INVALID),
    ("word_abc", "abc", 2048, RULE_INVALID),
    ("tail_12x", "12x", 2048, RULE_INVALID),
    ("space_64", " 64", 64, RULE_PASS),
    ("plus_64", "+64", 64, RULE_PASS),
    ("tailspace_64", "64 ", 2048, RULE_INVALID),
    ("overflow", "999999999999999999999", 4096, RULE_HIGH),
]

# R5 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于解析切片副本。
MUTANTS = [
    ("M1_flip_default_1024", RULE_DEFAULT, "unset"),
    ("M2_clamp_high_8192", RULE_HIGH, "v4097"),
    ("M3_clamp_low_128", RULE_LOW, "v63"),
    ("M4_drop_tail_check", RULE_INVALID, "tail_12x"),
    ("M5_drop_nonpos_fallback", RULE_INVALID, "zero"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read() -> str:
    return SRC.read_text(encoding="utf-8", errors="replace")


def _brace_end(src: str, start: int) -> int:
    """花括号平衡求块尾（start 为块起始下标，含起始 '{' 的块）。"""
    brace = src.find("{", start)
    if brace < 0:
        raise AssertionError("DMAXK SLICE UNTERMINATED: no body brace")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError("DMAXK SLICE UNTERMINATED: unbalanced braces")


def _extract_fn_slice(src: str) -> tuple[int, int, str]:
    """截取 ov_musa_qsa_direct_max_keys 定义切片；缺失即判红（剥离负例依赖）。"""
    idxs = []
    pos = 0
    while True:
        i = src.find(FN_ANCHOR, pos)
        if i < 0:
            break
        idxs.append(i)
        pos = i + len(FN_ANCHOR)
    if len(idxs) != 1:
        raise AssertionError(
            f"R_DMAXK_SLICE VIOLATED: function anchors={len(idxs)}, expected 1"
        )
    start = idxs[0]
    end = _brace_end(src, start)
    return start, end, src[start:end]


def _extract_lambda(slice_text: str) -> str:
    rel = slice_text.find(LAMBDA_ANCHOR)
    if rel < 0:
        raise AssertionError("R_DMAXK_SLICE VIOLATED: max_k lambda missing in slice")
    end = _brace_end(slice_text, rel) + 3  # 覆盖其后 '();'，切片含完整语句终结符
    return slice_text[rel:end]


def _line_of(src: str, char_idx: int) -> int:
    return src.count("\n", 0, char_idx) + 1


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("DMAXK HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _build(lambda_body: str) -> pathlib.Path:
    """把截取的真解析 lambda 拼进最小 harness 编译（缓存于临时目录）。"""
    global _tmpdir_obj
    key = hashlib.sha256(lambda_body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="dmaxk_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + lambda_body
        + '\nint main(){ std::printf("%d\\n", max_k); return 0; }\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"DMAXK HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None) -> int:
    """返回解析整数；当前锁定语义无 abort，非法退出即判红。"""
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise AssertionError(
            f"DMAXK UNEXPECTED EXIT (value={value!r}): "
            f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
        )
    try:
        return int(proc.stdout.strip())
    except ValueError as exc:
        raise AssertionError(
            f"DMAXK HARNESS BAD OUTPUT value={value!r}: {proc.stdout!r}"
        ) from exc


def _evaluate(lambda_body: str) -> dict:
    exe = _build(lambda_body)
    return {cid: _run_case(exe, val) for cid, val, _exp, _rule in SEMANTIC_TABLE}


class TestDmaxkParseAnchors(unittest.TestCase):
    """R1-R3：唯一站点、逐字形态、无 abort 基线、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.start, cls.end, cls.slice_text = _extract_fn_slice(cls.src)
        cls.lambda_body = _extract_lambda(cls.slice_text)
        cls.lines = cls.src.splitlines()

    def test_r1_unique_parse_site_and_counts(self) -> None:
        # 精确 env 字符串 getenv 全文计数写死基线（限本文件）：恰 1 处。
        self.assertEqual(self.src.count(GETENV_ANCHOR), 1,
                         "R_DMAXK_COUNT: std::getenv(DIRECT_MAX_KEYS) 全文须恰 1 处")
        self.assertEqual(self.src.count(ENV_NAME), 1,
                         "R_DMAXK_COUNT: env 名全文须恰 1 处（限本文件基线）")
        self.assertEqual(self.src.count(FN_ANCHOR), 1,
                         "R_DMAXK_SITES: 函数定义锚须恰 1 处")
        # 函数名全文恰 2 处：1 定义 + 1 消费调用。
        self.assertEqual(self.src.count(FN_NAME), 2,
                         "R_DMAXK_COUNT: 函数名全文须恰 2 处（定义+消费）")
        self.assertEqual(self.src.count(FN_CALL), 2,
                         "R_DMAXK_COUNT: 函数名带调用括号须恰 2 处")
        # getenv 行在定义切片内且顺序 fn < lambda < getenv（动态定位行号）。
        gpos = self.src.find(GETENV_ANCHOR)
        self.assertGreaterEqual(gpos, self.start)
        self.assertLess(gpos, self.end)
        fn_line = _line_of(self.src, self.start)
        lam_line = _line_of(self.src, self.src.find(LAMBDA_ANCHOR, self.start))
        get_line = _line_of(self.src, gpos)
        self.assertLess(fn_line, lam_line)
        self.assertLess(lam_line, get_line)
        self.assertEqual(self.lines[fn_line - 1].strip(),
                         "static inline int ov_musa_qsa_direct_max_keys() {")
        self.assertEqual(self.lines[lam_line - 1].strip(), LAMBDA_ANCHOR)
        self.assertEqual(self.lines[get_line - 1].strip(), GETENV_LINE)

    def test_r2_verbatim_slice_and_no_abort(self) -> None:
        body = self.slice_text
        for anchor, rule in [
            (GETENV_LINE, "R_DMAXK_SLICE"),
            (UNSET_LINE, RULE_DEFAULT),
            (STRTOL_LINE, "R_DMAXK_SLICE"),
            (INVALID_LINE, RULE_INVALID),
            (LOW_LINE, RULE_LOW),
            (HIGH_LINE, RULE_HIGH),
            (PASS_LINE, RULE_PASS),
        ]:
            self.assertIn(anchor, body, f"{rule} VIOLATED: 切片须逐字含 {anchor!r}")
        # 顺序固定：getenv < strtol < 非法回落 < 下界 < 上界 < 直通。
        order = [body.index(a) for a in
                 (GETENV_LINE, STRTOL_LINE, INVALID_LINE, LOW_LINE, HIGH_LINE, PASS_LINE)]
        self.assertEqual(order, sorted(order),
                         "R_DMAXK_SLICE VIOLATED: 解析行顺序须固定")
        self.assertIn("char* end = nullptr;", body)
        self.assertIn("return max_k;", body)
        # 2048 在切片内恰 2 处（缺省行 + 非法回落行），无第三处回落值。
        self.assertEqual(body.count("2048"), 2,
                         "R_DMAXK_DEFAULT_2048: 切片内 2048 须恰 2 处")
        # 当前锁定形态非 fail-closed：abort/fprintf 基线为 0。
        self.assertEqual(body.count("std::abort()"), 0,
                         "R_DMAXK_NO_ABORT: 切片内 abort 基线须为 0（钳制/回落形态）")
        self.assertEqual(body.count("std::fprintf"), 0,
                         "R_DMAXK_NO_ABORT: 切片内 fprintf 基线须为 0")
        self.assertNotIn("atoi", body)

    def test_r3_sibling_counts_and_no_mixing(self) -> None:
        # 独立性健全性锚：兄弟开关计数基线未被误杀（限本文件写死）。
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_DIRECT_QGROUPS")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_SPLIT_STEP")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET")'), 2)
        # 解析切片内零兄弟混入（禁止混写）。
        self.assertNotIn("DIRECT_QGROUPS", self.slice_text)
        self.assertNotIn("SPLIT_STEP", self.slice_text)
        self.assertNotIn("SELECTED_BUCKET", self.slice_text)

    def test_r3_consumer_gate(self) -> None:
        self.assertEqual(self.src.count(GATE_LINE), 1,
                         "R_DMAXK_CONSUMER: direct_qg4 门控行须逐字恰 1 处")
        self.assertEqual(self.src.count(GATE_ANCHOR), 1,
                         "R_DMAXK_CONSUMER: direct_qg4 定义须恰 1 处")
        self.assertEqual(self.src.count(IF_DIRECT), 2,
                         "R_DMAXK_CONSUMER: if (direct_qg4) 分发须恰 2 处")
        gate_pos = self.src.find(GATE_LINE)
        # bound 定义在门控之前（门控比较 bound <= max_keys 的被比较量先行成立）。
        self.assertGreater(self.src.find(BOUND_LINE), 0,
                           "R_DMAXK_CONSUMER: bound 定义行缺失")
        self.assertLess(self.src.find(BOUND_LINE), gate_pos,
                        "R_DMAXK_CONSUMER: bound 定义须在门控行之前")
        # 门控须先于两处 direct 分发（合法值经门控改变分发路径）。
        ifs = [i for i in range(len(self.src))
               if self.src.startswith(IF_DIRECT, i)]
        self.assertEqual(len(ifs), 2)
        self.assertTrue(all(gate_pos < p for p in ifs),
                        "R_DMAXK_CONSUMER: 两处 if (direct_qg4) 须在门控行之后")
        # 门控逻辑形态：&& 联接两条件，无 || 旁路。
        self.assertIn("&&", GATE_LINE)
        self.assertNotIn("||", GATE_LINE)
        # 解析函数定义须在消费门控之前（被调函数先于调用点定义）。
        self.assertLess(self.end, gate_pos,
                        "R_DMAXK_CONSUMER: 解析定义须在门控行之前")


class TestDmaxkCompiledSemantics(unittest.TestCase):
    """R4-R5：编译真解析 lambda 语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        _s, _e, slice_text = _extract_fn_slice(cls.src)
        cls.slice_text = slice_text
        cls.lambda_body = _extract_lambda(slice_text)

    def test_r4_semantic_table(self) -> None:
        got = _evaluate(self.lambda_body)
        for cid, _val, expected, rule in SEMANTIC_TABLE:
            self.assertEqual(
                got[cid], expected,
                f"{rule} VIOLATED case={cid}: expected {expected!r}, got {got[cid]!r}",
            )

    def test_r5_mutants_killed(self) -> None:
        expected_by_case = {cid: exp for cid, _v, exp, _r in SEMANTIC_TABLE}
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}

        def mutations(body: str) -> dict[str, str]:
            return {
                # M1 翻转缺省：unset 行 2048 -> 1024（期望规则 DEFAULT，unset 区分）。
                "M1_flip_default_1024": body.replace(
                    UNSET_LINE, "if (!v || !*v) return 1024;", 1),
                # M2 改上界钳制：4096 -> 8192（v4097 由 4096 变 4097）。
                "M2_clamp_high_8192": body.replace(
                    HIGH_LINE, "if (parsed > 8192) return 8192;", 1),
                # M3 改下界钳制：64 -> 128（v63 由 64 变 128）。
                "M3_clamp_low_128": body.replace(
                    LOW_LINE, "if (parsed < 128) return 128;", 1),
                # M4 删整串校验尾随项：12x 由回落 2048 变钳制 64。
                "M4_drop_tail_check": body.replace(
                    INVALID_LINE,
                    r"if (end == v || parsed <= 0) return 2048;", 1),
                # M5 删非正回落项：0 由回落 2048 变钳制 64。
                "M5_drop_nonpos_fallback": body.replace(
                    INVALID_LINE,
                    r"if (end == v || *end != '\0') return 2048;", 1),
            }

        for mid, mutated in mutations(self.lambda_body).items():
            with self.subTest(mutant=mid):
                self.assertNotEqual(mutated, self.lambda_body,
                                    f"{mid}: 变异体为空转（副本未改变）")
                # 变异限解析切片：兄弟 env 名不得被误杀（全文视角由静态锚覆盖，
                # 此处断言副本相对原切片仅锚行变化、兄弟名仍为 0 混入）。
                self.assertNotIn("DIRECT_QGROUPS", mutated)
                got = _evaluate(mutated)
                distinguish = case_by_id[mid]
                self.assertNotEqual(
                    got[distinguish], expected_by_case[distinguish],
                    f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} "
                    f"未在区分用例 {distinguish} 判红（got={got[distinguish]!r}）",
                )

    def test_r5_strip_parse_point_red(self) -> None:
        # 剥离负例：删解析函数后评估器判红（非空转）。
        s, e, text = _extract_fn_slice(self.src)
        stripped = self.src[:s] + self.src[e:]
        self.assertNotIn(GETENV_ANCHOR, stripped)
        self.assertEqual(self.src.count(GETENV_ANCHOR), 1,
                         "剥离前 getenv 基线须为 1（证明删除真实生效）")
        with self.assertRaises(AssertionError):
            _extract_fn_slice(stripped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
