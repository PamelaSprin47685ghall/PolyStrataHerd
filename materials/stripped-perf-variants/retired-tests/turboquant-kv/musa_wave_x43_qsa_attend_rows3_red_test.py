#!/usr/bin/env python3
"""Wave X43：QSA attend 同 seq 三行单次发射 RED 合同（只读静态审计，RED 先行）。

目标（只读审计，禁止改实现）：
  - features/turboquant-kv/src/seams_cuda.cpp::q4rows 的 sparse/回退分支
    ``for (j...) { const int m = std::min(2, m_slot - j); ... q4apply(..., m, ...) }``
    四处主机侧切块站点；
  - attend 下游核（attention_overhaul.hip / saw4.hip / qsa_fp16_musa.hip）
    对 tokens/rows=3 的支持域。

根因分类（现场复核定论，二选一取证据侧）：
  ``HOST_SIDE_CHUNK_CAP_2`` —— 2+1 切块纯在 q4rows 主机侧（min(2)/j+=2），
  attend 内核无 2 行硬编码：三条链的 grid 均以 tokens/rows 为变量维度、
  score 的 2-row 核带 has_t1 尾块掩码（rows=3 时 gy=2 尾 CTA 只算第一行、
  第二行由 has_t1==false 跳过）。故本文件落 RED 合同而非 characterization：
  期望四处切块改为 step=3/cap=3 同步（(3,2) 步进错位会重复 attend 第三行，
  由 R8 变异体 M2 钉死），当前 min(2) 下 R3/R4/R7 为红是预期，dev 落地后转绿。

现场锚点（2026-12-17，以符号为准）：
  - seams_cuda.cpp:1808 causal_rows（上限 4、seq+连续 pos 门）；dense 主路
    经 causal_rows + attend_seqs_turbo3 / attend_fp16_seqs_musa 对同 seq
    三行已是单次 attend（R1 现绿，非缺口）。
  - seams_cuda.cpp:2254 FP16 sparse 切块、:2273 FP16 回退切块、
    :2584 SAW dense 主路 sparse 尾切块、:2608 最终回退切块（四站点同形：
    同 seq 分组 while 内层 j+=2 + min(2, m_slot-j) + q4apply(..., m, ...)）。
  - seams_cuda.cpp:1987 为 sparse 探测环（slot_sparse 判定用 min(2) 探针），
    非发射环，不在本合同四站点内；其粒度可独立于事件（逐行更细、保守无害）。
  - 内核证据：attention_overhaul.hip:4494 ov_saw_skinny_window 以
    blockIdx.z 为 token 索引、:5555 tokens<=8 守卫、:5568
    dim3(kv_heads, skinny_splits, tokens) 发射；saw4.hip:1900
    q4_qsa_score_r2_musa_kernel 的 has_t1=(t1<rows) 尾掩码（:1912 附近）、
    :2470 q4_qsa_score_musa 的 dim3(gx, unsigned(rows)) 通用行、topk
    dim3(unsigned(rows))；qsa_fp16_musa.hip:3693 attend_fp16_dense_musa 与
    :3758 attend_fp16_selected_musa 均以 first+=chunk 循环 + dim3(...,n)
    通用 tokens 发射。

需求（保序）：
  R1 [现绿] dense 单次：causal_rows 上限 4 且含 seq/pos 连续门，q4rows 内
      四处 causal_rows 调用（含 FP16 score_need 预览循环）与
      attend_seqs_turbo3/attend_fp16_seqs_musa 在位。
  R2 [现绿] attend 支持 m=3：上述内核锚点齐全，无 rows==2 写死分支
      （score r2 核须带 has_t1 掩码，window 核须以 tokens 维发射）。
  R3 [现绿] FP16 sparse 切块（站点1）step==3 && cap==3（四站点已全绿）。
  R3 [现绿] FP16 回退切块（站点2）step==3 && cap==3。
  R3 [现绿] SAW 稀疏尾切块（站点3）step==3 && cap==3。
  R4 [现绿] 最终回退切块（站点4）step==3 && cap==3。
  R5 [现绿] 分组门：四站点最近的 m_slot 同 seq 分组 while 完整在位
      （删 seq 条件即混合 seq 误合并，由变异体 M3 钉死）。
  R6 [现绿] CCT 混合 seq 三行（A,A,B）：仿真切块为组内 [2,1] 且不跨组
      合并、不重复行；与 cap 取值无关，只验分组门。
  R7 [现绿] CCT 同 seq 三行 sparse/回退：仿真期望单块 [3]；同 seq 四行
      期望 [3,1]（cap=3 精确语义，非放宽 4）。
  R8 [现绿] 变异体（自绿基线构造）：从当前四站点全绿的 live 基线出发，
      单站点回退须只翻该站点规则（M1/M5）、cap=3 但步进 2 须红且仿真检出
      重叠行（M2）、删分组门须红（M3）、cap 放宽 4 须红（M4）、全站点 (3,3)
      正控须全绿（POS）。

既有合同查重：musa_wave_qsa_prep_rows3_test.py 锁 prep 侧 host 2+1 分解
（禁区文件 grouped-moe），与本域 attend 发射切块无关；无同时断言同 seq
三行单次 attend 的既有合同（m9c 测试仅以金本镜像 min(2) 探测环形态）。
纯标准库静态审计：不编译、不连远端、不改源码。

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/turboquant-kv/tests/musa_wave_x43_qsa_attend_rows3_red_test.py
"""

from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
ATTN_HIP = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
SAW4_HIP = ROOT / "features/turboquant-kv/src/saw4.hip"
FP16_HIP = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"

# 四个 attend 切块站点（q4rows 内按文件顺序）：规则 ID 与分支归属
SITE_RULES = (
    "R3_FP16_SPARSE_CHUNK_M3",
    "R3_FP16_FALLBACK_CHUNK_M3",
    "R3_SAW_SPARSE_TAIL_CHUNK_M3",
    "R4_FINAL_FALLBACK_CHUNK_M3",
)
GROUPING_RULES = tuple(f"R5_SEQ_GROUPING@{i + 1}" for i in range(4))

# attend 发射环同形：for (j) { row_i = i+j; m = min(CAP, m_slot-j); ... q4apply(..., m, ...) }
SITE_RE = re.compile(
    r"for\s*\(\s*int j = 0; j < m_slot; j \+= (\d+)\)\s*\{\s*"
    r"const int row_i = i \+ j;\s*"
    r"const int m = std::min\((\d+), m_slot - j\);"
)
GROUP_WHILE = "while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;"
GROUP_NEEDLE = "e->rows_of_[i + m_slot].seq == r.seq"


def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                i += 2
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    raise AssertionError(f"unbalanced {open_ch}{close_ch} at {open_idx}")


def function_body(src: str, fragment: str) -> str:
    idx = src.find(fragment)
    if idx < 0:
        raise AssertionError(f"function signature not found: {fragment!r}")
    paren = src.find("(", idx)
    paren_end = matching(src, paren, "(", ")")
    brace = src.find("{", paren_end)
    semi = src.find(";", paren_end)
    if brace < 0 or (0 <= semi < brace):
        raise AssertionError(f"no function body after: {fragment!r}")
    end = matching(src, brace, "{", "}")
    return src[idx:end]


def _compact(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def _nearest_grouping_ok(body: str, anchor: int) -> bool:
    """锚点前最近的 m_slot 分组 while 须含 seq 门（窗口内更早的同形 while 不算）。"""
    window = body[max(0, anchor - 1500):anchor]
    hits = [mm.start() for mm in re.finditer(r"while\s*\(\s*i \+ m_slot < n &&", window)]
    if not hits:
        return False
    return GROUP_NEEDLE in _compact(window[hits[-1]:hits[-1] + 160])


def find_sites(body: str) -> list[dict]:
    """q4rows 内 attend 切块站点（step/cap/分组门/喂 q4apply），按文件序。"""
    sites: list[dict] = []
    for m in SITE_RE.finditer(body):
        window_after = _compact(body[m.end():m.end() + 600])
        sites.append({
            "start": m.start(),
            "step": int(m.group(1)),
            "cap": int(m.group(2)),
            "grouping_ok": _nearest_grouping_ok(body, m.start()),
            "feed_ok": "q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m," in window_after,
        })
    return sites


def evaluate(body: str) -> dict[str, bool]:
    """返回规则布尔表（True=满足合同）。供 live 源码与变异副本共用。"""
    sites = find_sites(body)
    rules: dict[str, bool] = {}
    for i, rule in enumerate(SITE_RULES):
        ok = (
            i < len(sites)
            and sites[i]["step"] == 3
            and sites[i]["cap"] == 3
            and sites[i]["feed_ok"]
        )
        rules[rule] = bool(ok)
    for i, rule in enumerate(GROUPING_RULES):
        rules[rule] = bool(i < len(sites) and sites[i]["grouping_ok"])
    return rules


def replace_site(body: str, idx: int, step: int, cap: int) -> str:
    """仅替换第 idx 个站点（1-based）的 j+=step 与 min(cap,...)（限单站点）。"""
    hits = list(SITE_RE.finditer(body))
    if idx < 1 or idx > len(hits):
        raise AssertionError(f"site {idx} out of range (hits={len(hits)})")
    m = hits[idx - 1]
    old = m.group(0)
    new = old.replace(f"j += {m.group(1)})", f"j += {step})").replace(
        f"std::min({m.group(2)}, m_slot - j)", f"std::min({cap}, m_slot - j)")
    return body[:m.start()] + new + body[m.end():]


def delete_grouping_gate(body: str, site_idx: int) -> str:
    """删除距第 site_idx 个站点最近的一个同 seq 分组 while（置 true）。"""
    sites = find_sites(body)
    anchor = sites[site_idx - 1]["start"]
    pos = body.rfind(GROUP_WHILE, 0, anchor)
    if pos < 0:
        raise AssertionError("grouping while not found before site")
    return body[:pos] + "while (i + m_slot < n && true) ++m_slot;" + body[pos + len(GROUP_WHILE):]


def simulate(seqs: list[int], step: int, cap: int):
    """镜像 q4rows 切块语义：同 seq 分组 -> 组内 j+=step/m=min(cap,剩余)。

    返回 (块大小列表, 是否行重叠/漏行)。seq 序列即 rows_of_ 的 seq 列，
    组内行按连续 pos 假定（与 causal_rows 的 pos 连续门同形）。
    """
    sizes: list[int] = []
    covered: list[int] = []
    i = 0
    n = len(seqs)
    while i < n:
        m_slot = 1
        while i + m_slot < n and seqs[i + m_slot] == seqs[i]:
            m_slot += 1
        j = 0
        while j < m_slot:
            m = min(cap, m_slot - j)
            sizes.append(m)
            covered.extend(range(i + j, i + j + m))
            j += step
        i += m_slot
    overlap_or_gap = covered != list(range(n))
    return sizes, overlap_or_gap


def live_sites(body: str) -> list[dict]:
    return find_sites(body)


class TestAttendRows3Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cuda = strip_comments(SEAMS_CUDA.read_text(encoding="utf-8", errors="replace"))
        cls.attn = strip_comments(ATTN_HIP.read_text(encoding="utf-8", errors="replace"))
        cls.saw4 = strip_comments(SAW4_HIP.read_text(encoding="utf-8", errors="replace"))
        cls.fp16 = strip_comments(FP16_HIP.read_text(encoding="utf-8", errors="replace"))
        cls.q4rows = function_body(
            cls.cuda, "void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n)")
        cls.rules = evaluate(cls.q4rows)
        cls.sites = live_sites(cls.q4rows)

    # R1 [现绿] ------------------------------------------------------------
    def test_r1_dense_causal_single_attend(self) -> None:
        body = function_body(
            self.cuda, "int causal_rows(const Engine::Row* rows, int first, int count)")
        self.assertRegex(body, r"end - first < 4",
                         "R1: causal_rows 上限须为 4（三行同 seq 不切块）")
        self.assertIn("rows[end].seq == rows[first].seq", body,
                      "R1: causal_rows 须含 seq 连续门")
        self.assertIn("rows[end].pos == rows[first].pos + (end - first)", body,
                      "R1: causal_rows 须含 pos 连续门")
        self.assertEqual(self.q4rows.count("causal_rows(e->rows_of_, i, n)"), 4,
                         "R1: q4rows 内 causal_rows 调用点须为 4（FP16 预览+FP16 dense+SAW dense+seal 循环）")
        self.assertIn("attend_seqs_turbo3(seqs,", self.q4rows,
                      "R1: SAW dense 主路须单次 attend_seqs_turbo3")
        self.assertIn("attend_fp16_seqs_musa(", self.q4rows,
                      "R1: FP16 dense 主路须单次 attend_fp16_seqs_musa")

    # R2 [现绿] ------------------------------------------------------------
    def test_r2_attend_kernels_support_m3(self) -> None:
        compact_attn = _compact(self.attn)
        self.assertRegex(self.attn, r"tokens <= 8",
                         "R2: ov_launch_split SAW4 window 守卫须容纳 tokens=3")
        self.assertIn("dim3(kv_heads, skinny_splits, tokens)", compact_attn,
                      "R2: skinny window 发射须以 tokens 为 grid.z")
        win = function_body(
            self.attn,
            "ov_saw_skinny_window(\n    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,")
        self.assertIn("blockIdx.z", win, "R2: skinny window 核须以 blockIdx.z 索引 token")
        self.assertIn("if (t >= tokens) return;", _compact(win),
                      "R2: skinny window 核须以运行时 tokens 边界裁剪")
        # score 2-row 核带尾掩码：rows=3 的 gy=2 尾 CTA 第二行跳过
        r2k = function_body(
            self.saw4,
            "q4_qsa_score_r2_musa_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,")
        self.assertIn("const bool has_t1 = (t1 < rows);", _compact(r2k),
                      "R2: score r2 核须带 has_t1 尾块掩码")
        self.assertIn("dim3(gx, unsigned(rows))", _compact(self.saw4),
                      "R2: score 通用路须以 rows 发射")
        self.assertIn("dim3(unsigned(rows))", _compact(self.saw4),
                      "R2: topk 须以 rows 发射")
        for fn in ("attend_fp16_dense_musa", "attend_fp16_selected_musa"):
            seg_idx = self.fp16.find(f"void {fn}(")
            self.assertGreaterEqual(seg_idx, 0, f"R2: {fn} 入口缺失")
            seg = self.fp16[seg_idx:seg_idx + 6000]
            self.assertIn("for (int first = 0; first < tokens; first += chunk)", _compact(seg),
                          f"R2: {fn} 须以 chunk 循环通用发射 tokens")

    # R3/R4 [现红] 四切块站点 ----------------------------------------------
    def _site_test(self, idx: int, rule: str, label: str) -> None:
        self.assertEqual(len(self.sites), 4,
                         f"{rule}: q4rows attend 切块站点须恰 4 处（实测 {len(self.sites)}）")
        site = self.sites[idx]
        self.assertTrue(site["feed_ok"],
                        f"{rule}: 站点{idx + 1} 切块须喂 q4apply(..., m, ...)")
        self.assertTrue(
            self.rules[rule],
            f"{rule} RED: {label}须 step==3 && cap==3（同 seq 三行单次 attend），"
            f"实测 step={site['step']} cap={site['cap']}",
        )

    def test_r3_fp16_sparse_chunk_m3(self) -> None:
        self._site_test(0, SITE_RULES[0], "FP16 sparse 切块")

    def test_r3_fp16_fallback_chunk_m3(self) -> None:
        self._site_test(1, SITE_RULES[1], "FP16 回退切块")

    def test_r3_saw_sparse_tail_chunk_m3(self) -> None:
        self._site_test(2, SITE_RULES[2], "SAW 稀疏尾切块")

    def test_r4_final_fallback_chunk_m3(self) -> None:
        self._site_test(3, SITE_RULES[3], "最终回退切块")

    # R5 [现绿] ------------------------------------------------------------
    def test_r5_seq_grouping_gate_all_sites(self) -> None:
        self.assertEqual(len(self.sites), 4, "R5: 切块站点须恰 4 处")
        for i, rule in enumerate(GROUPING_RULES):
            self.assertTrue(self.rules[rule],
                            f"{rule}: 站点{i + 1} 同 seq 分组 while 完整在位")
            self.assertTrue(self.sites[i]["feed_ok"],
                            f"R5: 站点{i + 1} 切块须喂 q4apply")

    # R6 [现绿] CCT 混合 seq ----------------------------------------------
    def test_r6_cct_mixed_seq_three_rows(self) -> None:
        # 混合 seq 三行（A,A,B）：分组门须产出 [2,1]、不跨组合并、不重不漏。
        # 与 cap 无关——live step/cap 与合同 (3,3) 均须满足（grouping 维度）。
        for (step, cap, tag) in [(self.sites[0]["step"], self.sites[0]["cap"], "live"),
                                 (3, 3, "contract")]:
            sizes, bad = simulate([7, 7, 9], step, cap)
            self.assertEqual(sizes, [2, 1], f"R6[{tag}]: 混合 seq 三行须 [2,1]，实测 {sizes}")
            self.assertFalse(bad, f"R6[{tag}]: 不得重叠/漏行")

    # R7 [现红] CCT 同 seq -------------------------------------------------
    def test_r7_cct_same_seq_three_rows_simulation(self) -> None:
        expect = {
            "same_seq_3": ([5, 5, 5], [3]),
            "same_seq_4": ([5, 5, 5, 5], [3, 1]),
        }
        for case, (seqs, want) in expect.items():
            for i, rule in enumerate(SITE_RULES):
                sizes, bad = simulate(seqs, self.sites[i]["step"], self.sites[i]["cap"])
                self.assertEqual(
                    sizes, want,
                    f"R7 RED [{case}@{rule}]: 期望 {want}，实测 {sizes}"
                    f"（step={self.sites[i]['step']} cap={self.sites[i]['cap']}）",
                )
                self.assertFalse(bad, f"R7 [{case}@{rule}]: 不得重叠/漏行")

    # R8 [现绿] 变异体 ------------------------------------------------------
    def test_r8_mutants_killed(self) -> None:
        body = self.q4rows
        # POS 正控：四站点全改 (3,3) -> 四规则全绿、仿真 [3]/[3,1]/[2,1] 无重叠
        pos = body
        for idx in (4, 3, 2, 1):
            pos = replace_site(pos, idx, 3, 3)
        pos_rules = evaluate(pos)
        for rule in SITE_RULES:
            self.assertTrue(pos_rules[rule], f"POS: {rule} 全改 (3,3) 须绿")
        self.assertEqual(simulate([5, 5, 5], 3, 3), ([3], False), "POS: 同 seq3 须 [3]")
        self.assertEqual(simulate([5, 5, 5, 5], 3, 3), ([3, 1], False), "POS: 同 seq4 须 [3,1]")
        # M1 自绿基线单站点回退：站点1 退回 (2,2) 须只翻站点1（区分力）
        m1_rules = evaluate(replace_site(body, 1, 2, 2))
        self.assertFalse(m1_rules[SITE_RULES[0]], "M1: 站点1 回退 (2,2) 须红")
        for rule in SITE_RULES[1:]:
            self.assertTrue(m1_rules[rule], f"M1: {rule} 未回退须仍绿")
        # M5 自绿基线单站点回退：站点4 退回 (2,2) 须只翻站点4
        m5_rules = evaluate(replace_site(body, 4, 2, 2))
        self.assertFalse(m5_rules[SITE_RULES[3]], "M5: 站点4 回退 (2,2) 须红")
        for rule in SITE_RULES[:3]:
            self.assertTrue(m5_rules[rule], f"M5: {rule} 未回退须仍绿")
        # M2 cap=3 但步进仍 2：规则红且仿真检出第三行被重复 attend
        m2_rules = evaluate(replace_site(body, 1, 2, 3))
        self.assertFalse(m2_rules[SITE_RULES[0]], "M2: (step2,cap3) 须红")
        _, bad = simulate([5, 5, 5], 2, 3)
        self.assertTrue(bad, "M2: (2,3) 仿真须检出重叠（第三行重复）")
        # M3 删站点4分组门：R5 站点4 红、其余分组门不受影响
        m3_rules = evaluate(delete_grouping_gate(body, 4))
        self.assertFalse(m3_rules[GROUPING_RULES[3]], "M3: 删分组门须红")
        self.assertTrue(m3_rules[GROUPING_RULES[0]], "M3: 站点1 分组门须不受影响")
        # M4 cap 放宽 4：精确合同须红（目标为 m==3 单发，非任意放大）
        m4_rules = evaluate(replace_site(body, 3, 4, 4))
        self.assertFalse(m4_rules[SITE_RULES[2]], "M4: (4,4) 须红")
        self.assertEqual(simulate([5, 5, 5, 5], 4, 4), ([4], False),
                         "M4 对照: (4,4) 仿真为 [4]，与合同 [3,1] 不同")


if __name__ == "__main__":
    unittest.main(verbosity=2)
