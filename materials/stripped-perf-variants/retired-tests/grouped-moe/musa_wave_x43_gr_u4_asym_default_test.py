#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：``HERD_MUSA_GR_U4_ASYM`` 解析语义静态锁定（严格整串 fail-closed）。

被测对象（只读）：``features/grouped-moe/src/seams.cpp`` 内
``std::getenv("HERD_MUSA_GR_U4_ASYM")`` 恰 1 处解析点（现场基线 1，
见 ``test_01``；带引号精确全名计数——本名是
``HERD_MUSA_GR_U4_ASYM_FUSED2`` / ``HERD_MUSA_GR_U4_ASYM_INPLACE_R``
变体的前缀，无引号子串计数会误计，本文件一律用带引号全名）：

- 站点 S1（``seams.cpp`` ``static const int gr_u4_asym_group = []() -> int {``
  lambda，现场约 :1417-:1428）：

  ```cpp
  if (!v || v[0] == '\\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return 0;
  if (std::strcmp(v, "1") == 0 || std::strcmp(v, "g64") == 0) return 64;
  if (std::strcmp(v, "g128") == 0) return 128;
  std::fprintf(stderr, "[herd-imma-u4] FATAL: invalid ...", v); std::abort();
  ```

判定形态为当前锁定语义：**严格整串相等**（逐分支 ``std::strcmp(v, "...") == 0``，
全文件该 lambda 内无 ``v[1]`` 尾随校验——尾随校验即整串相等本身）。
合法枚举：未设/``""``/``"0"``/``"off"`` -> 0；``"1"``/``"g64"`` -> 64；
``"g128"`` -> 128。其余一切取值（含 ``"00"``/``"0x"``/``"10"``/``"1abc"``/
``"abc"``/``" 1"``/``"true"``/``"2"``/``"G64"``/``"U4"`` 等）一律走
具名 ``fprintf`` + ``std::abort()`` fail-closed（先写 stderr 后 abort，
顺序锁定）。本测试只锁当前语义、非法值 fail-closed 形态与计数基线；
不验真机、不验执行精度、不主张收紧或翻默认
（``HERD_MUSA_GR_U4_ASYM`` 默认 OFF 且 B=16 历史回退仅作注记，
不得在本测试主张默认开启）。

消费门控（``test_05`` 逐字锁定，不验执行）：``gr_u4_asym_group`` 结果
在同函数内以 ``(gr_u4_asym_group == 64 || gr_u4_asym_group == 128)``
决定 ``use_gr_u4_asym``——0 档不走 asym 路径，64/128 档在
``is_hc && !is_draft_block && name.rfind("blk.",0)==0`` 等条件齐备时
走非对称分组 U4 路径（布局/打包/meta 三处消费同值）。

与相邻合同分工（互不混写、互不锚定对方 env，带引号精确全名单独立行）：

- ``HERD_MUSA_GR_U4_ASYM_FUSED2``（已结算，
  ``musa_wave_cdm12b_fused2_test.py``）：解析在
  ``imma_gr_u4_asym.hip``/``.hpp`` 的 fused2 helper，本文件不锚定；
- ``HERD_MUSA_GR_SHARE_WEIGHTS``（已结算，
  ``musa_wave_x43_gr_share_weights_default_test.py``）：三站点首字符
  形态（``imma_repack.hip``），本文件不锚定；
- ``HERD_MUSA_GR_FUSE_FINISH``（已结算，
  ``musa_wave_x43_gr_fuse_finish_default_test.py``）：严格整串
  ``v[0]/v[1]`` 形态，本文件不锚定；
- ``HERD_MUSA_GR_U4_ASYM_INPLACE_R``（``musa_wave_x19e_gr_asym_inplace_prefetch_test.py``
  一带）：解析在 ``imma_gr_u4_asym.hip``，本文件不锚定。

前置去重结论（2026-12-17 现场带引号精确全名检索
``features/grouped-moe/tests/``，逐文件定性）：无同时锁定现场缺省、
完整合法分支语义（含现场等价形态）且含改缺省值变异体的既有测试，
故新建。各提及文件分工：

- ``musa_wave_cdm12_gr_u4_asym_test.py``（R3 :34-:39 docstring、
  ``ENV_CCT_CASES`` :525-:545、``compile_and_run_env_cct`` :547-一带、
  变异体清单 :2376-:2555）：已以编译子进程逐项实测解析语义表
  （unset/``""``/``"0"``/``"off"``->0、``"1"``/``"g64"``->64、
  ``"g128"``->128 及 10 个非法值 abort），但其变异体里改缺省的只有
  ``M08_ENV_SILENT_FALLBACK``（``std::abort();`` -> ``return 0;``，
  锁的是静默回落而非缺省值本身）；无「unset -> 非 0」改缺省值变异体，
  无带引号精确全名计数基线，其 CCT 域缺 ``"00"``/``"0x"``/``"10"``/
  ``"1abc"``/``"abc"``/``"U4"`` 等任务枚举项。故该文件锁核形状/R1-R5
  全合同_fallback，缺省值变异维度未锁，不算已锁；
- ``musa_wave_gr_asym_r2_4c_contract_test.py``（R0 :17-:18/:537
  ``test_r0_defaults_unchanged``，:428-:462 一带）：仅以 200/1200
  字符窗正则断言 ``return 0 < return 64 < return 128 < std::abort()``
  顺序与提示串，不编译实测语义表，无缺省值变异体（其变异体
  :501-:509 全为核网格/VGPR 面），不算已锁；
- ``musa_wave_cdm12b_fused2_test.py`` / ``rocm_wave_r10b_gr_asym_test.py``：
  只锁 ``_FUSED2`` 子开关，不锁本名解析；``musa_wave_x19e_*.py``：
  只锁 ``_INPLACE_R``；``musa_wave_x43_gdn_scale_128cta_default_test.py``
  :29 仅 docstring 提及分工。
盘点来源：env 缺口盘点弱项（x43 同波 ``_SHARE_WEIGHTS`` /
``_FUSE_FINISH`` / ``_FAST`` 等合同同形态）。

并发容忍：``seams.cpp`` 另有 dev 在写远区段（约 :5766 一带），
本文件全部锚以函数名/逐字文本定位、禁止写死行号；行号漂移只更新
期望并报告。开工 ``seams.cpp`` md5 见收尾对账（只读被测源码，
不读 seams.cpp 其他区段求锚，消费门控仅读解析点同函数紧邻行）。
"""

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_GR_U4_ASYM"
# 带引号精确全名：防 _FUSED2 / _INPLACE_R 前缀子串误计
ENV_EXACT_QUOTED = '"HERD_MUSA_GR_U4_ASYM"'
ENV_EXACT_CALL = 'std::getenv("HERD_MUSA_GR_U4_ASYM")'
LAMBDATA_DECL = "static const int gr_u4_asym_group = []() -> int {"
CASE0_LINE = "if (!v || v[0] == '\\0' || std::strcmp(v, \"0\") == 0 || std::strcmp(v, \"off\") == 0) return 0;"
CASE64_LINE = "if (std::strcmp(v, \"1\") == 0 || std::strcmp(v, \"g64\") == 0) return 64;"
CASE128_LINE = 'if (std::strcmp(v, "g128") == 0) return 128;'
FATAL_SUB = "[herd-imma-u4] FATAL: invalid HERD_MUSA_GR_U4_ASYM='%s' (expected unset, 0, off, 1, g64, or g128)"
ABORT_LINE = "std::abort();"
CONSUME_LINE = "(gr_u4_asym_group == 64 || gr_u4_asym_group == 128) &&"

TEXT = SEAMS.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(ENV_EXACT_QUOTED), TEXT)]


def _slice(off):
    start = TEXT.rfind(LAMBDATA_DECL, 0, off)
    end = TEXT.find("}();", off) + len("}();")
    return TEXT[start:end] if start >= 0 else ""


SLICE = _slice(OFFS[0]) if OFFS else ""

# (env 值, 规则名后缀, 期望映射后整数值): None=abort 期望
# 严格整串：逐项锁定回落/映射
CASES = [
    (None, "UNSET", 0),
    ("", "EMPTY", 0),
    ("0", "ZERO", 0),
    ("off", "OFF", 0),
    ("1", "ONE", 64),
    ("g64", "G64", 64),
    ("g128", "G128", 128),
    ("00", "ZEROZERO", None),
    ("0x", "ZEROX", None),
    ("10", "TEN", None),
    ("1abc", "ONEABC", None),
    ("abc", "ABC", None),
    (" 1", "SPACEONE", None),
    ("true", "TRUE", None),
    ("2", "TWO", None),
    ("G64", "UPPERG64", None),
    ("U4", "U4UPPER", None),
]

CACHE = Path(tempfile.gettempdir()) / "herd_qa_x43_gr_u4_asym_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def _compile_and_run(src_text, tag):
    """编译截取真解析 lambda 体逐项 CCT 实测；src_text 为完整切片文本。"""
    outs = {}
    errs = {}
    cache_src = CACHE / f"x43_gr_u4_asym_{tag}.cpp"
    cache_bin = CACHE / f"x43_gr_u4_asym_{tag}.bin"
    driver = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <string>\n"
        + src_text
        + "\nint main() { int g = (gr_u4_asym_group); std::printf(\"%d\\n\", g); return 0; }\n"
    )
    cache_src.write_text(driver, encoding="utf-8")
    c = subprocess.run(
        ["g++", "-O2", "-std=c++17", str(cache_src), "-o", str(cache_bin)],
        capture_output=True, text=True,
    )
    if c.returncode != 0:
        return None, c.stderr.strip()[:600]
    for val, suffix, _exp in CASES:
        env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
        if val is not None:
            env[ENV_NAME] = val
        r = subprocess.run([str(cache_bin)], env=env, capture_output=True, text=True, timeout=5)
        outs[suffix] = (r.returncode, r.stdout.strip(), r.stderr.strip())
    return outs, ""


# 模块级实测一次（现场切片）
_LIVE_OUTS, _LIVE_COMPILE_ERR = _compile_and_run(SLICE, "live") if SLICE else (None, "no slice")


def _expect(rule, outs_slice_compiled):
    """rule 后缀 -> True 表示与锁定语义表一致。"""
    if outs_slice_compiled is None:
        return False
    for val, suffix, exp in CASES:
        if suffix not in outs_slice_compiled:
            return False
        rc, out, err = outs_slice_compiled[suffix]
        if exp is None:
            if rc == 0 or "FATAL" not in err or "HERD_MUSA_GR_U4_ASYM" not in err:
                return False
        else:
            if rc != 0 or out != str(exp):
                return False
    return True


def _mutant_slice(old, new):
    assert old in SLICE, f"mutant anchor missing: {old!r}"
    return SLICE.replace(old, new, 1)


class X43GrU4AsymDefaultTest(unittest.TestCase):
    def test_01_parse_sites_and_exact_count(self):
        # 带引号精确全名计数基线（限解析文件 seams.cpp）：恰 1 处
        self.assertEqual(len(OFFS), 1, f'"HERD_MUSA_GR_U4_ASYM" count={len(OFFS)} != 1')
        self.assertEqual(TEXT.count(ENV_EXACT_CALL), 1)
        self.assertEqual(TEXT.count(LAMBDATA_DECL), 1)
        self.assertIn(LAMBDATA_DECL, TEXT)
        # 解析切片逐字形态（多站点逐处列明：本名仅 S1 一站）
        self.assertIn(CASE0_LINE, SLICE)
        self.assertIn(CASE64_LINE, SLICE)
        self.assertIn(CASE128_LINE, SLICE)
        self.assertIn(FATAL_SUB, SLICE)
        self.assertIn(ABORT_LINE, SLICE)
        # 顺序：fprintf 在 abort 之前；0 分支 < 64 分支 < 128 分支 < abort
        self.assertLess(SLICE.index("return 0;"), SLICE.index("return 64;"))
        self.assertLess(SLICE.index("return 64;"), SLICE.index("return 128;"))
        self.assertLess(SLICE.index("return 128;"), SLICE.index("std::fprintf"))
        self.assertLess(SLICE.index("std::fprintf"), SLICE.index(ABORT_LINE))
        # 尾随校验形态：整串 strcmp，无 v[1] 末尾校验（现场为准，此处锁定）
        self.assertNotIn("v[1]", SLICE)
        # 防子串误计：兄弟开关不得在本切片内出现
        self.assertNotIn("HERD_MUSA_GR_SHARE_WEIGHTS", SLICE)
        self.assertNotIn("HERD_MUSA_GR_FUSE_FINISH", SLICE)

    def test_02_semantic_table_compiled_cct(self):
        # 语义表以编译截取真解析体 CCT 子进程逐项实测（枚举域写全）
        if _LIVE_OUTS is None:
            self.fail(f"R2_COMPILE_FAIL: {_LIVE_COMPILE_ERR} (slice={SLICE[:200]!r})")
        for val, suffix, exp in CASES:
            with self.subTest(case=suffix, val=val):
                self.assertIn(suffix, _LIVE_OUTS)
                rc, out, err = _LIVE_OUTS[suffix]
                if exp is None:
                    # fail-closed：退出信号 abort + 具名 stderr
                    self.assertNotEqual(rc, 0, f"R2_{suffix}: expected abort, got rc=0 out={out!r}")
                    self.assertIn("FATAL", err)
                    self.assertIn("HERD_MUSA_GR_U4_ASYM", err)
                else:
                    self.assertEqual(rc, 0, f"R2_{suffix}: valid rejected rc={rc} err={err!r}")
                    self.assertEqual(out, str(exp), f"R2_{suffix}: got {out!r} expected {exp}")

    def test_03_illegal_form_fatal_anchor_and_order(self):
        # 非法值形态以现场基线写死：具名 fprintf + abort 锚及顺序
        self.assertIn('std::fprintf(stderr,', SLICE)
        self.assertIn(FATAL_SUB, SLICE)
        self.assertLess(SLICE.index('std::fprintf(stderr,'), SLICE.index(ABORT_LINE))
        # 提示串逐字：expected unset, 0, off, 1, g64, or g128
        self.assertIn("(expected unset, 0, off, 1, g64, or g128)", SLICE)

    def test_04_consumption_gate_verbatim(self):
        # 消费点门控：gr_u4_asym_group 结果同函数紧邻比较行逐字锁定
        self.assertEqual(TEXT.count(CONSUME_LINE), 1)
        self.assertIn("use_gr_u4_asym", TEXT)
        # 三处消费同值：布局 / 打包 / meta（仅锁定存在，不验执行）
        self.assertIn("gm::imma_gr_asym_layout(int(n_in), int(n_out), gr_u4_asym_group)", TEXT)
        self.assertIn("gm::imma_gr_asym_pack_host(f_full.data(), int(n_in), real_rows, gr_u4_asym_group, packed_out.data())", TEXT)
        self.assertIn("meta.asym_group = gr_u4_asym_group;", TEXT)
        # 一句话路径锁定：0 档不走 asym，64/128 档在 is_hc 等条件齐备时走 asym

    def test_05_mutants_killed(self):
        # 变异体：内存副本、限解析切片，逐个断言期望规则 ID
        mutants = []

        # MUT-A 改缺省值：unset/"" 分支 return 0 -> return 64（以 unset 区分）
        m_a = _mutant_slice(CASE0_LINE, CASE0_LINE.replace("return 0;", "return 64;"))
        mutants.append(("MUT_A_DEFAULT_FLIP", "R2_UNSET", m_a))

        # MUT-B 改枚举字面映射：g128 -> 64（以该字面区分）
        m_b = _mutant_slice(CASE128_LINE, CASE128_LINE.replace("return 128;", "return 64;"))
        mutants.append(("MUT_B_G128_TO_64", "R2_G128", m_b))

        # MUT-C 删尾随/整串校验使长值语义变化：g64 行 strcmp -> 前缀匹配
        # 现场形态为整串 strcmp；改为 (v[0]=='1'||v[0]=='g') 首字符宽松判定，
        # 使 "g64x"/"1abc" 等长值由 abort 变 64，长值语义变化可区分
        m_c_old = CASE64_LINE
        m_c_new = "if (v[0] == '1' || v[0] == 'g') return 64;"
        m_c = _mutant_slice(m_c_old, m_c_new)
        mutants.append(("MUT_C_PREFIX_RELAX", "R2_ONEABC", m_c))

        for mid, rule, msl in mutants:
            with self.subTest(mutant=mid):
                outs, cerr = _compile_and_run(msl, mid.lower())
                self.assertIsNotNone(outs, f"{mid} compile fail: {cerr}")
                self.assertFalse(
                    _expect(rule, outs),
                    f"{mid} escaped {rule}: mutant produced no distinguishable semantic change",
                )
                # 变异体须确实改变了至少一项语义（非空转）
                self.assertNotEqual(outs, _LIVE_OUTS)

    def test_06_stripped_negative_control(self):
        # 剥离负例：删解析点后判红非空转（切片置空 -> 编译失败 -> 期望红）
        outs, cerr = _compile_and_run("", "stripped")
        self.assertIsNone(outs)
        self.assertTrue(cerr)
        # 且 test_01 的锚在剥离文本上必红
        self.assertNotIn(CASE0_LINE, "")


if __name__ == "__main__":
    unittest.main()
