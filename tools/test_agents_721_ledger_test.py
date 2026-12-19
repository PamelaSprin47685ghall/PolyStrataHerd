#!/usr/bin/env python3
"""AGENTS.md §7.21 部分账本与顶部快照静态合同（只读、对抗性）。

范围与边界：
- 只读仓库根目录 AGENTS.md，禁止编辑它与任何源码/测试；本文件只新增本测试。
- evaluate(text) 是纯文本评估器：同一评估器既判现场文本，也判内存变异体副本。
  活文件 md5 钉死检查在 evaluate() 之外单独断言，变异体不因 md5 假红。
- 现场重锚说明（核查项 1，§7.22 收口世代）：顶部快照现场已轮换为
  2026-12-17 §7.22 账本版：远端二进制 1d1c4825…，上一条 663e6311…
  自此为历史口径；该二进制含 seams.cpp 5f68e62e… sampler 修复、
  不含 D1 c0bef1dd…/DF2 拍环，DF2 拍环结果待集成后补、不得预写。
  §7.21.1 原文不变，仍查 663e6311/BUILD_RC=0/95be1f2d/本轮未动。
  AGENTS_MD5_PINNED 对应 §7.22 收口时版本的 md5（11b07e17…）。
  不改 AGENTS.md 求绿。
- §7.21.5 只锁「未结算」表述与解除条件原文形态；远端 top2 复测已另行结算
  的数字不在本节原文内，本测试不预写、不改账本。

禁语扫描豁免规则（核查项 5，仅限顶部快照与 §7.21 正文）：
- 逐行扫描：某禁语短语在某行出现时，若其前 40 字符窗口内出现否定线索
  （不得 / 不写 / 不得写成 / 不得外推 / 未 / 仍未 / 仍在 / 不代表 / 非），
  该次出现视为否定语境，逐行豁免，不判红；
- 无否定线索的肯定式出现才判红。禁止对全文无差别禁词扫描，以免误杀
  「不得写成双流已接线」「不得外推为全表红项消除」类否定句造成假红。
"""

import hashlib
import unittest
from pathlib import Path

AGENTS_PATH = Path(__file__).resolve().parent.parent / "AGENTS.md"
# §7.22 收口时版本：AGENTS.md md5sum 实测 11b07e17f13db2179b3d0cdd57dca2ed
AGENTS_MD5_PINNED = "11b07e17f13db2179b3d0cdd57dca2ed"

REMOTE_BIN_CURRENT = "1d1c4825634fc78dd0b3492264cda591"
REMOTE_BIN_PREV = "663e631122067c70ae2d8db386cf2145"
REMOTE_BIN_CURRENT_MUTATED = "1d1c4825634fc78dd0b3492264cda592"  # 末位一位变异
PREV_BIN = "e405c8bdbe106224dd200944942c7761"
SEAMS_UNCHANGED = "95be1f2df4d94d95c515efc7cf5ef46b"
LOCAL_SEAMS = "5f68e62e0666f8bc2728e70020dbada2"
LOCAL_D1 = "c0bef1ddc710bdce0b861e4aa29be399"

OFF_TOKENS = "[539,1510,35126,74794,2318,63,681,1542]"
FUSE_TOKENS = "[539,53810,6971,63,20312,57,5042,11]"

SNAPSHOT_START = "最新移交快照（2026-12-17，§7.22 账本"
SNAPSHOT_END = "\n**历史快照（2026-12-17，第二集成轮"
S721_START = "## 7.21 第二集成轮与本地落盘结算（部分账本）"

FORBIDDEN_PHRASES = (
    "B=2 达标",
    "每流达标",
    "ELF 全表通过",
    "全表通过",
    "priv=0 已达成",
    "atom 清零",
    "ATOM 清零",
    "DF2 双流可用",
    "双流已接线",
    "全表红项消除",
    "全表清零",
)
NEGATION_CUES = ("不得", "不写", "未", "仍在", "不代表", "非", "禁止")


def _between(text, start, end=None):
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start)) if end else -1
    return text[i:] if j < 0 else text[i:j]


def _require(cond, tag, failures):
    if not cond:
        failures.append(tag)


def _forbidden_hits(scoped_text):
    """逐行禁语扫描；否定语境按行豁免（规则见模块 docstring）。"""
    hits = []
    for lineno, line in enumerate(scoped_text.splitlines(), 1):
        for phrase in FORBIDDEN_PHRASES:
            idx = line.find(phrase)
            if idx < 0:
                continue
            prefix = line[max(0, idx - 40):idx]
            if any(cue in prefix for cue in NEGATION_CUES):
                continue  # 否定语境逐行豁免
            hits.append("FORBIDDEN_AFFIRMATIVE:{}@scoped-line{}".format(phrase, lineno))
    return hits


def evaluate(text):
    """纯文本评估器：返回失败标签列表（空 = 全过）。变异体复用此函数。"""
    f = []
    snap = _between(text, SNAPSHOT_START, SNAPSHOT_END)
    s721 = _between(text, S721_START)
    s1 = _between(text, "### 7.21.1", "### 7.21.2")
    s2 = _between(text, "### 7.21.2", "### 7.21.3")
    s3 = _between(text, "### 7.21.3", "### 7.21.4")
    s4 = _between(text, "### 7.21.4", "### 7.21.5")
    s5 = _between(text, "### 7.21.5")

    for tag, sec in (("SECTION_SNAPSHOT", snap), ("SECTION_721", s721),
                     ("SECTION_7211", s1), ("SECTION_7212", s2),
                     ("SECTION_7213", s3), ("SECTION_7214", s4),
                     ("SECTION_7215", s5)):
        _require(bool(sec), tag + "_MISSING", f)

    # 核查项 1：顶部快照谱系（§7.22 世代：现行 1d1c… + 上一条 663e… 历史口径，见 docstring）
    _require(REMOTE_BIN_CURRENT in snap, "SNAPSHOT_BIN_1d1c", f)
    _require(REMOTE_BIN_PREV in snap, "SNAPSHOT_PREV_BIN_663e", f)
    _require(LOCAL_SEAMS in snap and "含** sampler 修复" in snap, "SNAPSHOT_LOCAL_SEAMS_INCLUDED", f)
    _require("不含" in snap and LOCAL_D1 in snap, "SNAPSHOT_LOCAL_D1_EXCLUDED", f)
    _require("DF2 拍环结果待集成后补" in snap and "不得预写" in snap, "SNAPSHOT_UNSETTLED", f)
    # 核查项 1：§7.21.1 谱系 + 95be 未动 seams.cpp 限定语（原文不变）
    _require(REMOTE_BIN_PREV in s1, "S7211_BIN_663e", f)
    _require(PREV_BIN in s1, "S7211_PREV_BIN", f)
    _require("BUILD_RC=0" in s1, "S7211_BUILD_RC0", f)
    _require(SEAMS_UNCHANGED in s1, "S7211_SEAMS_95be", f)
    _require("本轮未动" in s1, "S7211_SEAMS_UNTOUCHED", f)
    _require("单文件组同步" in s1 and "恰一次 ninja" in s1, "S7211_SYNC_MODE", f)

    # 核查项 2：§7.21.2 ELF 对账关键数字 + PASS2 红项仍在限定
    for frag in ("1157", "PRIV 30", "SMEM 137", "ATOM 55", "AUDIT_FAIL", "222",
                 "cliff 42", "UNKNOWN 887", "VGPR>64=375", "VGPR>48=665",
                 "75/79", "2532", "43/2080/0/0", "fused_prep_down",
                 "fuse_merge_window", "PASS2 红项仍在", "PASS1", "RC=0", "RC=1"):
        _require(frag in s2, "S7212_FRAG:" + frag, f)
    for row in ("| decode | 822 | 2 | 63 | 5 |",
                "| saw4 | 30 | 1 | 0 | 0 |",
                "| attention_overhaul | 95 | 16 | 21 | 0 |",
                "| qsa_fp16_musa | 23 | 0 | 0 | 0 |",
                "| gdn_leap | 187 | 11 | 53 | 50 |"):
        _require(row in s2, "S7212_ROW:" + row, f)
    _require("不得外推为全表红项消除" in s2, "S7212_NO_EXTRAPOLATE", f)

    # 核查项 3：§7.21.3 两组 tokens 原文 + 默认仍 OFF
    _require(OFF_TOKENS in s3, "S7213_OFF_TOKENS", f)
    _require(FUSE_TOKENS in s3, "S7213_FUSE_TOKENS", f)
    _require("默认仍 OFF" in s3, "S7213_DEFAULT_STILL_OFF", f)
    _require("HERD_MUSA_QSA_FUSE_MERGE=1" in s3, "S7213_FUSE_SWITCH", f)

    # 核查项 4a：§7.21.4 本地 md5 与六合同计数 + sargs 定性
    for frag in (LOCAL_SEAMS, LOCAL_D1, "seams.cpp:6017", "seams.cpp:6092-6093",
                 "sym_pp_b2_top2_diag_sample", "HerdQRow2v",
                 "keyunion `Ran 26`", "GR fused SMEM `Ran 8`",
                 "D1 byval `Ran 12`", "sargs park `Ran 8`",
                 "QSA twostage PASS（8/8 变异）", "GDN chain `Ran 6`",
                 "GATE_SELECTED_COLD16_NOT_ON", "旧测试字节漂移",
                 "evaluate()==[]", "源码默认仍 ON",
                 "attention_overhaul.hip:1380",
                 "未同步远端、未重链、未验真机"):
        _require(frag in s4, "S7214_FRAG:" + frag, f)

    # 核查项 4b：§7.21.5 未结算五项 + 解除条件形态（只锁原文，不预写结果）
    _require("部分账本" in s721 and "不写结论" in s721, "S721_PARTIAL_LEDGER", f)
    for frag in ("1. **top2 POS30 复测**", "2. **DF2 beatloop**",
                 "3. **x10c1 测试对齐**", "4. **CDM10A 定性**",
                 "5. **QSA 旧测试分类**",
                 "POS30 六元重复", "picked==top1",
                 "musa_sym_pp_bgen_df2_tiktok", "TODO(DF2-DUAL C3)",
                 "Ran 10 failures=3", "musa_wave_df2_beatloop_contract_test.py",
                 "不得写成双流已接线", "未结算"):
        _require(frag in s5, "S7215_FRAG:" + frag, f)
    _require(s5.count("解除条件") >= 5, "S7215_RELEASE_CONDITIONS_GE5", f)
    # 逐条分段：标题中的「解除条件」不得凑数，每条必须各自含解除条件
    for marker in ("1. **top2 POS30 复测**", "2. **DF2 beatloop**",
                   "3. **x10c1 测试对齐**", "4. **CDM10A 定性**",
                   "5. **QSA 旧测试分类**"):
        seg = _between(s5, marker, "\n2. **" if marker.startswith("1.") else
                       "\n3. **" if marker.startswith("2.") else
                       "\n4. **" if marker.startswith("3.") else
                       "\n5. **" if marker.startswith("4.") else None)
        _require("解除条件" in seg, "S7215_ITEM_RELEASE:" + marker[:12], f)

    # 核查项 5：禁语扫描仅限顶部快照 + §7.21 正文，否定语境逐行豁免
    f.extend(_forbidden_hits(snap + "\n" + s721))
    return f


class TestAgents721LedgerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_bytes = AGENTS_PATH.read_bytes()
        cls.live = cls.live_bytes.decode("utf-8")

    def test_agents_md5_pinned(self):
        self.assertEqual(hashlib.md5(self.live_bytes).hexdigest(), AGENTS_MD5_PINNED)

    def test_live_evaluator_clean(self):
        self.assertEqual(evaluate(self.live), [])

    def test_mutant_md5_one_char_killed(self):
        mutated = self.live.replace(REMOTE_BIN_CURRENT, REMOTE_BIN_CURRENT_MUTATED)
        self.assertNotEqual(mutated, self.live)
        failures = evaluate(mutated)
        self.assertTrue(failures)
        self.assertTrue(any(t.startswith(("SNAPSHOT_BIN", "SNAPSHOT_PREV_BIN")) for t in failures), failures)

    def test_mutant_priv30_to_priv0_killed(self):
        mutated = self.live.replace("PRIV 30", "PRIV 0").replace(
            "**1157** | **30**", "**1157** | **0**")
        self.assertNotEqual(mutated, self.live)
        failures = evaluate(mutated)
        self.assertTrue(failures)
        self.assertTrue(any(t.startswith("S7212_") for t in failures), failures)

    def test_mutant_delete_one_release_condition_killed(self):
        idx = self.live.find("### 7.21.5")
        self.assertGreaterEqual(idx, 0)
        head, tail = self.live[:idx], self.live[idx:]
        mutated_tail = tail.replace("解除条件：", "", 1)
        self.assertNotEqual(mutated_tail, tail)
        failures = evaluate(head + mutated_tail)
        self.assertTrue(failures)
        self.assertTrue(any(t.startswith("S7215_") for t in failures), failures)

    def test_mutant_affirmative_forbidden_claim_killed(self):
        mutated = self.live + "\n- B=2 每流达标，已完成。\n"
        failures = evaluate(mutated)
        self.assertTrue(any(t.startswith("FORBIDDEN_AFFIRMATIVE") for t in failures), failures)

    def test_strip_721_section_nonvacuous_red(self):
        idx = self.live.find(S721_START)
        self.assertGreaterEqual(idx, 0)
        failures = evaluate(self.live[:idx])
        self.assertTrue(failures)
        self.assertGreaterEqual(len(failures), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
