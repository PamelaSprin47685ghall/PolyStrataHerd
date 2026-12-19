#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X43 对抗性静态合同测试：HERD_MUSA_QSA_SELECTED_BUCKET 解析语义（当前锁定语义）。

分工与边界（只锁当前语义，不主张收紧/翻默认）：
  - 只锁 `features/turboquant-kv/src/attention_overhaul.hip` 两处内联解析
    切片的当前语义、缺省值、非法值处理与计数基线；不验真机吞吐/质量，
    不主张改 fail-closed、不主张翻默认。ON 路径改变 splits 分区大小
    （按 split_room_hint 缩放）属已知语义，不得在本域改默认；OFF 时
    hint 被忽略、splits 按 capacity 走既有路径不变。
  - 现场判定形态（逐字锁定，2026-12-17 复核，与盘点一致）：
        static const bool sel_bucket_on = []() noexcept -> bool {
            const char* v = std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET");
            if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
            if (v[0] == '1' && v[1] == '\\0') return true;
            std::fprintf(stderr,
                         "[herd-musa] invalid HERD_MUSA_QSA_SELECTED_BUCKET='%s' "
                         "(expected unset, 0, or 1); refusing to guess\\n",
                         v);
            std::abort();
        }();
    即 fail-closed 精确形态（非松散首字符、非静默回落）：
      * unset / "" / 精确 "0" -> false（默认 OFF）；
      * 精确 "1" -> true；
      * 其余一切值（含 "2"/"10"/"01"/"abc"/" 1"/"true"/尾随填充）
        具名 fprintf（含变量名与回显值）后 std::abort()，绝不猜测。
    注释须标明：判定形态为当前锁定语义，变更须先改本表与真机 A/B。
  - 两站点（grep 现场行号 6164 与 6852，见本测试动态定位锚）：
      站点1 attend_selected_turbo3 内（codec==kSaw4K4V && v_scales &&
        heads==kv_heads*8 守卫内）；
      站点2 ov_launch_saw4_selected_hot_tail_musa 内（热尾分发后）。
    两站点解析切片逐行 strip 后完全一致（仅缩进不同），本测试逐站点
    分别锁定并断言全等；任一站点翻转缺省/形态变化即判红。
  - 与兄弟开关无关、禁止混写：HERD_MUSA_QSA_SPLIT_WAVECAP、
    HERD_MUSA_QSA_SELECTED_COLD16、HERD_MUSA_QSA_SPLIT_STEP 相邻但
    独立，各自另有合同域；本测试只对兄弟做计数未被误杀的健全性锚
    （限本文件）与解析切片内零混入断言，语义表只覆盖 SELECTED_BUCKET。
  - 与既有覆盖分工：三测试目录（turboquant-kv/tests、grouped-moe/tests）
    对本 env 名与 sel_bucket_on 零命中（复核在案）；本域补：两站点
    编译截取真解析体的完整语义表（unset/空/0/1/长值/尾随）、翻转缺省
    与删 abort/删尾随校验变异体、getenv 精确计数基线与消费点门控锚。

有序需求（CCT，保持先后；Algorithm G 轴 = env 形态 × 站点 两轴）：
  R1 解析点双站点：`std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET")`
     在 attention_overhaul.hip 全文恰 2 处，分属两站点函数，各恰 1 处。
  R2 逐字形态：OFF 行含 `!v || !*v` 与尾随校验 `v[1] == '\\0'`，
     ON 行精确单字符 '1' 含尾随校验，两站点逐行 strip 后全等。
  R3 非法值 fail-closed：每站点恰 1 处具名 fprintf + 1 处
     std::abort()，顺序 fprintf 在 abort 前，格式串含变量名、
     回显 '%s' 与 "(expected unset, 0, or 1); refusing to guess"。
  R4 消费点门控：两站点切片后均 `int eff_room = capacity;` ->
     `if (sel_bucket_on && split_room_hint >= 0 && split_room_hint <= capacity)`
     -> `eff_room = std::max(1, split_room_hint);`，splits 由 eff_room
     经 saw_splits 决定；OFF 时 eff_room 恒 capacity（既有路径不变）。
  R5 编译语义表（env {unset,empty,exact0,exact1,long,tail,word,space}
     × 站点 {site1,site2}）：截取真解析切片两站点分别编译逐项实测，
     非法值以 SIGABRT 信号 + 具名 stderr 断言，见 SEMANTIC_TABLE。
  R6 变异体（内存副本、限各解析切片，至少 3 个须判红，两站点各测）：
     M1 翻转 OFF 缺省、M2 删尾随校验、M3 删 abort 分支、
     M4 翻 ON 返回值、M5 改 OFF 判别字符；
     另含剥离负例：删两解析点、只删任一站点后评估器判红非空转，
     逐个断言期望规则 ID。

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_selected_bucket_default_test.py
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
ENV_NAME = "HERD_MUSA_QSA_SELECTED_BUCKET"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_SELECTED_BUCKET")'
LAMBDA_ANCHOR = "static const bool sel_bucket_on = []() noexcept -> bool {"
SITE1_SIG = "void attend_selected_turbo3(const float* query"
SITE2_SIG = "static void ov_launch_saw4_selected_hot_tail_musa("

OFF_LINE = r"if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;"
ON_LINE = r"if (v[0] == '1' && v[1] == '\0') return true;"
FMT_LINE_1 = '"[herd-musa] invalid HERD_MUSA_QSA_SELECTED_BUCKET=\'%s\' "'
FMT_LINE_2 = r'"(expected unset, 0, or 1); refusing to guess\n"'
ABORT_ANCHOR = "std::abort();"
FPRINTF_ANCHOR = "std::fprintf(stderr,"

CONSUMER_GATE = ("if (sel_bucket_on && split_room_hint >= 0 "
                 "&& split_room_hint <= capacity)")

# R5 语义表：(用例 ID, env 值[None=unset], 期望结果[True/False/"ABORT"], 期望规则 ID)
# 判定形态 = 当前锁定语义「默认 OFF，精确 0|1，余者具名 abort」。
SEMANTIC_TABLE = [
    ("unset", None, False, "R_SELBUCKET_DEFAULT_OFF"),
    ("empty", "", False, "R_SELBUCKET_DEFAULT_OFF"),
    ("exact_0", "0", False, "R_SELBUCKET_EXACT0_OFF"),
    ("exact_1", "1", True, "R_SELBUCKET_EXACT1_ON"),
    ("long_2", "2", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("long_10", "10", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("tail_01", "01", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("tail_00", "00", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("tail_0space", "0 ", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("word_abc", "abc", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("space_1", " 1", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
    ("word_true", "true", "ABORT", "R_SELBUCKET_INVALID_ABORT"),
]

# R6 变异体：(ID, 期望规则 ID, 区分用例 ID)。变异只作用于解析切片副本。
# INVALID_ABORT 用例上变异体可返回 True/False（非 ABORT）即判红。
MUTANTS = [
    ("M1_flip_off_default", "R_SELBUCKET_DEFAULT_OFF", "unset"),
    ("M2_drop_tail_checks", "R_SELBUCKET_INVALID_ABORT", "long_10"),
    ("M3_drop_abort", "R_SELBUCKET_INVALID_ABORT", "word_abc"),
    ("M4_flip_on_return", "R_SELBUCKET_EXACT1_ON", "exact_1"),
    ("M5_off_char_9", "R_SELBUCKET_EXACT0_OFF", "exact_0"),
]

_compile_cache: dict[str, pathlib.Path] = {}
_tmpdir_obj: tempfile.TemporaryDirectory | None = None


def _read() -> str:
    return SRC.read_text(encoding="utf-8", errors="replace")


def _brace_end(src: str, start: int) -> int:
    """花括号平衡求块尾（start 为块起始下标，含起始 '{' 的块）。"""
    brace = src.find("{", start)
    if brace < 0:
        raise AssertionError("SELBUCKET SLICE UNTERMINATED: no body brace")
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError("SELBUCKET SLICE UNTERMINATED: unbalanced braces")


def _extract_slices(src: str) -> list[tuple[int, int, str]]:
    """截取两站点解析切片 [(start, end含();, 文本)]；缺一即判红（剥离负例依赖）。"""
    idxs = []
    pos = 0
    while True:
        i = src.find(LAMBDA_ANCHOR, pos)
        if i < 0:
            break
        idxs.append(i)
        pos = i + len(LAMBDA_ANCHOR)
    if len(idxs) != 2:
        raise AssertionError(
            f"R_SELBUCKET_SITES VIOLATED: sel_bucket_on lambda anchors={len(idxs)}, expected 2"
        )
    out = []
    for i in idxs:
        end = _brace_end(src, i) + 3  # 覆盖其后 '();'，切片含完整语句终结符
        out.append((i, end, src[i:end]))
    return out


def _line_of(src: str, char_idx: int) -> int:
    return src.count("\n", 0, char_idx) + 1


def _compiler() -> str:
    for cand in ("c++", "g++", "clang++"):
        if shutil.which(cand):
            return cand
    raise AssertionError("SELBUCKET HARNESS NO COMPILER: none of c++/g++/clang++ on PATH")


def _build(body: str) -> pathlib.Path:
    """把截取的真解析切片拼进最小 harness 编译（缓存于临时目录）。"""
    global _tmpdir_obj
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    if key in _compile_cache:
        return _compile_cache[key]
    if _tmpdir_obj is None:
        _tmpdir_obj = tempfile.TemporaryDirectory(prefix="selbucket_harness_")
    work = pathlib.Path(_tmpdir_obj.name)
    srcp = work / f"harness_{key}.cpp"
    exe = work / f"harness_{key}"
    srcp.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + body
        + '\nint main(){ std::printf("%d\\n", sel_bucket_on?1:0); return 0; }\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [_compiler(), "-std=c++17", "-O0", "-w", str(srcp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(f"SELBUCKET HARNESS COMPILE FAILED:\n{proc.stderr[:2000]}")
    _compile_cache[key] = exe
    return exe


def _run_case(exe: pathlib.Path, value: str | None):
    """返回 True/False（合法路径）或字符串 "ABORT"（信号结束且具名 stderr）。"""
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode == 0:
        out = proc.stdout.strip()
        if out not in ("0", "1"):
            raise AssertionError(f"SELBUCKET HARNESS BAD OUTPUT value={value!r}: {out!r}")
        return out == "1"
    # fail-closed 路径：必须以信号（SIGABRT）结束且 stderr 具名拒绝。
    if proc.returncode < 0 and ENV_NAME in proc.stderr \
            and "invalid HERD_MUSA_QSA_SELECTED_BUCKET=" in proc.stderr \
            and "refusing to guess" in proc.stderr:
        return "ABORT"
    raise AssertionError(
        f"SELBUCKET UNEXPECTED EXIT (value={value!r}): "
        f"rc={proc.returncode} stderr={proc.stderr[:500]!r}"
    )


def _evaluate(body: str) -> dict:
    exe = _build(body)
    return {cid: _run_case(exe, val) for cid, val, _exp, _rule in SEMANTIC_TABLE}


class TestSelBucketParseAnchors(unittest.TestCase):
    """R1-R4：双站点唯一、逐字形态、fail-closed 锚、消费点门控（静态锚）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.slices = _extract_slices(cls.src)  # [(start,end,text)] x2
        cls.bodies = [s[2] for s in cls.slices]

    def test_r1_both_sites_and_getenv_count(self) -> None:
        # 精确 env 字符串 getenv 全文计数写死基线（限本文件）：恰 2 处。
        self.assertEqual(self.src.count(GETENV_ANCHOR), 2,
                         "R_SELBUCKET_COUNT: std::getenv(SELBUCKET) 全文须恰 2 处")
        self.assertEqual(self.src.count(LAMBDA_ANCHOR), 2,
                         "R_SELBUCKET_SITES: sel_bucket_on lambda 须恰 2 处")
        # env 名全文基线：2 getenv + 2 fprintf 格式串 + 1 注释 = 5。
        self.assertEqual(self.src.count(ENV_NAME), 5,
                         "R_SELBUCKET_COUNT: env 名全文须恰 5 处（限本文件基线）")
        # 两站点分属各自函数：站点1 前最近签名 attend_selected_turbo3，
        # 站点2 前最近签名 ov_launch_saw4_selected_hot_tail_musa 定义。
        (s1, _e1, _t1), (s2, _e2, _t2) = self.slices
        sig1 = self.src.rfind(SITE1_SIG, 0, s1)
        sig2 = self.src.rfind(SITE2_SIG, 0, s2)
        self.assertGreaterEqual(sig1, 0, "R_SELBUCKET_SITES: 站点1 函数签名缺失")
        self.assertGreaterEqual(sig2, 0, "R_SELBUCKET_SITES: 站点2 函数签名缺失")
        self.assertLess(sig1, s1)
        self.assertLess(sig2, s2)
        # 两 getenv 行号严格递增且各落在所属函数签名之后（动态定位，
        # 不写死绝对行号：兄弟域改同文件会移行，站点身份由签名锚定）。
        gpos = [m for m in range(len(self.src))
                if self.src.startswith(GETENV_ANCHOR, m)]
        lines = [_line_of(self.src, p) for p in gpos]
        self.assertEqual(len(lines), 2)
        self.assertLess(lines[0], lines[1])
        self.assertGreater(gpos[0], sig1)
        self.assertGreater(gpos[1], sig2)
        # 站点1 在 codec 守卫内（切片前近窗）；站点2 在本函数内无此守卫。
        self.assertIn("codec == KvCodec::kSaw4K4V", self.src[max(0, s1 - 600):s1],
                      "R_SELBUCKET_SITES: 站点1 须在 kSaw4K4V 守卫内")

    def test_r2_verbatim_forms_both_sites(self) -> None:
        for site, body in enumerate(self.bodies, start=1):
            with self.subTest(site=site):
                self.assertIn(OFF_LINE, body,
                              f"R_SELBUCKET_DEFAULT_OFF 站点{site}: OFF 行须逐字在场")
                self.assertIn(ON_LINE, body,
                              f"R_SELBUCKET_EXACT1_ON 站点{site}: ON 行须逐字在场")
                self.assertIn("!v || !*v", body)
                self.assertIn(r"v[1] == '\0'", body,
                              f"R_SELBUCKET_INVALID_ABORT 站点{site}: 尾随校验须在场")
                # 松散回落形态不得出现：无首字符-only 判定与 atoi 路径。
                self.assertNotIn("atoi", body)
        # 两站点逐行 strip 后全等（形态一致性锁定；不一致即判红须逐站点拆分）。
        stripped = [[ln.strip() for ln in b.splitlines()] for b in self.bodies]
        self.assertEqual(stripped[0], stripped[1],
                         "R_SELBUCKET_SITES: 两站点解析切片 strip 后须全等")

    def test_r3_failclosed_abort_anchors_both_sites(self) -> None:
        for site, body in enumerate(self.bodies, start=1):
            with self.subTest(site=site):
                self.assertEqual(body.count(FPRINTF_ANCHOR), 1,
                                 f"sites{site}: fprintf 具名拒绝须恰 1 处")
                self.assertEqual(body.count(ABORT_ANCHOR), 1,
                                 f"R_SELBUCKET_INVALID_ABORT 站点{site}: abort 须恰 1 处")
                self.assertIn(FMT_LINE_1, body,
                              "R_SELBUCKET_INVALID_ABORT: 格式串须含变量名与 '%s' 回显")
                self.assertIn(FMT_LINE_2, body,
                              "R_SELBUCKET_INVALID_ABORT: 格式串须含拒绝语")
                # 顺序：具名 fprintf 在 abort 之前（拒绝须先于终止）。
                self.assertLess(body.index(FPRINTF_ANCHOR), body.index(ABORT_ANCHOR),
                                f"R_SELBUCKET_INVALID_ABORT 站点{site}: fprintf 须先于 abort")
                self.assertIn("std::fprintf(stderr,", body)

    def test_r4_consumer_gates_both_sites(self) -> None:
        for site, (_s, end, _t) in enumerate(self.slices, start=1):
            with self.subTest(site=site):
                tail = self.src[end:end + 500]
                i_cap = tail.find("int eff_room = capacity;")
                i_gate = tail.find(CONSUMER_GATE)
                i_assign = tail.find("eff_room = std::max(1, split_room_hint);")
                i_splits = tail.find("saw_splits(eff_room, kSkinnySplits)")
                self.assertGreaterEqual(i_cap, 0,
                                        f"R_SELBUCKET_CONSUMER 站点{site}: eff_room 初值缺失")
                self.assertGreater(i_gate, i_cap)
                self.assertGreater(i_assign, i_gate)
                self.assertGreater(i_splits, i_assign)
                # OFF 路径数值不变：初值恒 capacity，仅 gate 为真才改；
                # hint 越界（<0 或 >capacity）由 gate 条件排除回落 capacity。

    def test_r8_sibling_counts_and_no_mixing(self) -> None:
        # 独立性健全性锚：兄弟开关计数基线未被误杀（限本文件写死）。
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_SPLIT_WAVECAP")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_SELECTED_COLD16")'), 1)
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_QSA_SPLIT_STEP")'), 1)
        # 解析切片内零兄弟混入（禁止混写）。
        for body in self.bodies:
            self.assertNotIn("SPLIT_WAVECAP", body)
            self.assertNotIn("SELECTED_COLD16", body)
            self.assertNotIn("SPLIT_STEP", body)


class TestSelBucketCompiledSemantics(unittest.TestCase):
    """R5-R6：编译两站点真解析体语义表 + 变异体判红（CCT）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = _read()
        cls.bodies = [s[2] for s in _extract_slices(cls.src)]

    def test_r5_semantic_table_both_sites(self) -> None:
        for site, body in enumerate(self.bodies, start=1):
            with self.subTest(site=site):
                got = _evaluate(body)
                for cid, _val, expected, rule in SEMANTIC_TABLE:
                    self.assertEqual(
                        got[cid], expected,
                        f"{rule} VIOLATED site={site} case={cid}: "
                        f"expected {expected!r}, got {got[cid]!r}",
                    )

    def test_r6_mutants_killed_both_sites(self) -> None:
        expected_by_case = {cid: exp for cid, _v, exp, _r in SEMANTIC_TABLE}
        rule_by_id = {mid: rule for mid, rule, _c in MUTANTS}
        case_by_id = {mid: case for mid, _r, case in MUTANTS}

        def mutations(body: str) -> dict[str, str]:
            return {
                # M1 翻转 OFF 缺省：OFF 行 return false 变 true（unset 期望 False）。
                "M1_flip_off_default": body.replace(
                    OFF_LINE,
                    r"if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return true;", 1),
                # M2 删尾随校验：'10' 由 ABORT 变 True（期望规则 INVALID_ABORT）。
                "M2_drop_tail_checks": body.replace(
                    r"(v[0] == '0' && v[1] == '\0')", "(v[0] == '0')", 1).replace(
                    r"(v[0] == '1' && v[1] == '\0')", "(v[0] == '1')", 1),
                # M3 删 abort 分支：'abc' 由 ABORT 变 False。
                "M3_drop_abort": body.replace(ABORT_ANCHOR, "return false;", 1),
                # M4 翻 ON 返回值：精确 '1' 由 True 变 False。
                "M4_flip_on_return": body.replace(
                    ON_LINE, r"if (v[0] == '1' && v[1] == '\0') return false;", 1),
                # M5 改 OFF 判别字符 '0'->'9'：精确 '0' 由 False 变 ABORT。
                "M5_off_char_9": body.replace(
                    r"(v[0] == '0' && v[1] == '\0')", r"(v[0] == '9' && v[1] == '\0')", 1),
            }

        for site, body in enumerate(self.bodies, start=1):
            for mid, mutated in mutations(body).items():
                with self.subTest(site=site, mutant=mid):
                    self.assertNotEqual(mutated, body,
                                        f"{mid} site={site}: 变异体为空转（副本未改变）")
                    got = _evaluate(mutated)
                    distinguish = case_by_id[mid]
                    self.assertNotEqual(
                        got[distinguish], expected_by_case[distinguish],
                        f"{rule_by_id[mid]} VIOLATED: 变异体 {mid} 站点{site} "
                        f"未在区分用例 {distinguish} 判红（got={got[distinguish]!r}）",
                    )

    def test_r6_strip_parse_points_red(self) -> None:
        # 剥离负例：删两解析点后评估器判红（非空转）。
        stripped = self.src
        for _s, _e, text in _extract_slices(self.src):
            stripped = stripped.replace(text, "", 1)
        self.assertNotIn(LAMBDA_ANCHOR, stripped)
        with self.assertRaises(AssertionError):
            _extract_slices(stripped)
        # 只删任一站点也须判红并注明（计数基线 2 -> 1）。
        for site, (_s, _e, text) in enumerate(_extract_slices(self.src), start=1):
            with self.subTest(stripped_site=site):
                one = self.src.replace(text, "", 1)
                self.assertEqual(one.count(GETENV_ANCHOR), 1,
                                 f"site={site}: 单删后 getenv 计数须为 1")
                with self.assertRaises(AssertionError):
                    _extract_slices(one)


if __name__ == "__main__":
    unittest.main(verbosity=2)
