#!/usr/bin/env python3
"""Wave L5 B=2 top2 边距诊断采样静态契约测试（源码审计，不跑引擎）。

背景（512 分叉 L5 判别）：solo idx7 处 MTP 选 271、ND 选 8242，需区分
“近并列翻转”与“路径算错 logits”。双卡尾巴 sym_pp_gpu1_tail_logits 在
picks 分支只回 8B picks、不落全词表行，故诊断须在尾巴命中行另算一行。

合同：
  R1 env 默认 OFF：HERD_MUSA_B2_TOP2_DIAG 未设/""/"0" -> false；"1" -> true；
     其余具名 stderr + abort（fail-closed）。
  R2 POS 严格解析：HERD_MUSA_B2_TOP2_POS 仅严格非负十进制（strtoll+ERANGE+
     尾字符+v<0 检查），非法具名 abort；未设时 DIAG=1 仍零采样零日志。
  R3 零发射门控：采样器 host 侧先判 cfg.on/has_pos 与行位置等值，再决定发射；
     位置门行路线感知（normal_lg_ready ? !normal_lg_row : !xn_row）：normal 路
     不得再被无条件 !xn_row 挡死，位置不匹配时不得出现 e->lin。关闭路径不得
     新增同步/发射锚点先于门控。
  R4 输出格式：稳定单行 [herd-top2diag] arm=.. pos=.. row=.. top1=..:..
     top2=..:.. margin=.. logit271=.. logit8242=.. picked=..
  R5 边距在 host 端算（v1-v2 浮点减法），采样器内禁止 __shfl/__ballot/atomicAdd。
  R6 专用缓冲：diag 行写入自有 d_row（cudaMalloc），复用 e->lin(e->output_,...)
     原路径，禁止写 h_wlogits_/wlogits_ 语义缓冲。
  R7 D2H 单行同步拷回且错误检查具名 abort（normal 与 lin 两路均须）；lin 路
     同步顺序须为 synchronize(st) -> lin -> finish_logits -> 第二次
     synchronize(st) -> D2H，第二次同步必须位于 finish_logits 与 D2H 之间。
  R8 目標 token 界：nv<=8242 时 fail-closed 中止，先于 h_row[271]/[8242] 索引。
  R9 图捕获绕行：采样器 recording_ 守卫 + 五处 whole_ok 含 graph_ok 门控。
  R10 调用点锚：at 向量 x3、window 基址 x2、packed -2 哨兵 x1 齐备；
     尾巴四路挂点（split fused / U3 argmax / likeliest 回退 / 非 picks）。

变异体（内存字符串替换，须被对应评估器杀死）：
  M1 删位置门控判等（退化回无条件 !xn_row 挡死、丢 row_pos 判等）；
  M2 abort 改静默 return；M3 界限改越界逻辑；M4 图门控删除；
  M5 默认 OFF 翻转为 ON；M6 删 lin 路第二次流同步（finish_logits 后）。
"""
from __future__ import annotations

import pathlib
import re
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SEAMS_PATH = HERE.parent / "src" / "seams.cpp"


def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def diag_region(text: str) -> str:
    s = text.find("struct B2Top2DiagCfg")
    e = text.find("void sym_pp_gpu1_tail_logits(")
    if s < 0 or e <= s:
        return ""
    return text[s:e]


def cfg_region(text: str) -> str:
    s = text.find("inline const B2Top2DiagCfg& musa_b2_top2_diag_cfg")
    e = text.find("inline bool musa_b2_top2_diag_graph_ok")
    if s < 0 or e <= s:
        return ""
    return text[s:e]


def sampler_region(text: str) -> str:
    s = text.find("inline void sym_pp_b2_top2_diag_sample(")
    e = text.find("void sym_pp_gpu1_tail_logits(")
    if s < 0 or e <= s:
        return ""
    return text[s:e]


def tail_region(text: str) -> str:
    s = text.find("void sym_pp_gpu1_tail_logits(")
    e = text.find("// Wave K (Slice 5 MTP)", s + 1)
    if s < 0 or e <= s:
        return ""
    return text[s:e]


# ---------------------------------------------------------------------------
# 评估器（live 与变异体共用同一判据，防自证）
# ---------------------------------------------------------------------------

def env_default_off_ok(text: str) -> bool:
    r = diag_region(text)
    return (
        "bool on = false;" in r
        and "!d || d[0] == '\\0'" in r
        and "== '0' && d[1] == '\\0'" in r
        and "== '1' && d[1] == '\\0'" in r
        and "HERD_MUSA_B2_TOP2_DIAG" in r
    )


def env_invalid_abort_ok(text: str) -> bool:
    c = cfg_region(text)
    if "HERD_MUSA_B2_TOP2_DIAG='%s' invalid" not in c:
        return False
    # 每处 abort 前 800 字符内须有具名 [herd-top2diag] fprintf（fail-closed 具名）。
    idx = 0
    n_abort = 0
    while True:
        j = c.find("std::abort();", idx)
        if j < 0:
            break
        n_abort += 1
        if "[herd-top2diag]" not in c[max(0, j - 800):j]:
            return False
        idx = j + 1
    return n_abort >= 2


def pos_strict_ok(text: str) -> bool:
    c = cfg_region(text)
    return (
        "HERD_MUSA_B2_TOP2_POS='%s' invalid" in c
        and "std::strtoll(p, &end, 10)" in c
        and "errno == ERANGE" in c
        and "*end != '\\0'" in c
        and "v < 0" in c
        and "bool has_pos = false;" in diag_region(text)
    )


def gate_zero_emit_ok(text: str) -> bool:
    s = sampler_region(text)
    if "if (!cfg.on || !cfg.has_pos) return;" not in s:
        return False
    if "row_pos != cfg.pos" not in s or "e->lin(" not in s:
        return False
    return s.index("if (!cfg.on || !cfg.has_pos) return;") < s.index("e->lin(") and \
        s.index("row_pos != cfg.pos") < s.index("e->lin(")


def route_gate_ok(text: str) -> bool:
    """路线感知位置门：门行须含三锚 normal_lg_ready/normal_lg_row/xn_row，
    且不再出现无条件 !xn_row 前置挡死（normal 路 xn_row 恒 nullptr 须可达）。"""
    s = sampler_region(text)
    for m in re.finditer(r"if \([^;{}]*\) return;", s):
        line = m.group(0)
        if "row_pos != cfg.pos" not in line:
            continue
        if not ("normal_lg_ready" in line and "normal_lg_row" in line and "xn_row" in line):
            return False
        if re.search(r"!xn_row \|\|", line.replace("!normal_lg_row", "")):
            return False
        return line.index("normal_lg_ready") < line.index("normal_lg_row") < line.index("xn_row")
    return False


def lin_sync_order_ok(text: str) -> bool:
    """lin 路顺序：cudaStreamSynchronize(st)（lin 前）-> lin -> finish_logits
    -> 第二次 cudaStreamSynchronize(st) -> cudaMemcpy D2H。"""
    s = sampler_region(text)
    hits = [m.start() for m in re.finditer(r"cudaStreamSynchronize\(st\)", s)]
    if len(hits) < 2:
        return False
    lin_p = s.find("e->lin(")
    fin_p = s.find("finish_logits(")
    d2h_p = s.find("cudaMemcpy(", fin_p) if fin_p >= 0 else -1
    if lin_p < 0 or fin_p < 0 or d2h_p < 0:
        return False
    return hits[0] < lin_p < fin_p and hits[1] > fin_p and hits[1] < d2h_p


def off_first_no_cuda_ok(text: str) -> bool:
    """OFF 首行 return 须在所有 CUDA 调用（含同步）之前，不放宽默认路径。"""
    s = sampler_region(text)
    gate = "if (!cfg.on || !cfg.has_pos) return;"
    if gate not in s:
        return False
    return s.index(gate) < s.index("cudaStreamSynchronize")


def format_ok(text: str) -> bool:
    s = sampler_region(text)
    return (
        "[herd-top2diag] arm=%s pos=%lld row=%d top1=%d:%.9g top2=%d:%.9g margin=%.9g " in s
        and "logit271=%.9g logit8242=%.9g picked=%d" in s
    )


def margin_host_ok(text: str) -> bool:
    s = sampler_region(text)
    return (
        "const float margin = v1 - v2;" in s
        and "__shfl" not in s
        and "__ballot" not in s
        and "atomicAdd" not in s
    )


def dedicated_lin_ok(text: str) -> bool:
    s = sampler_region(text)
    return (
        "e->lin(e->output_, xn_row, buf->d_row, 1);" in s
        and "cudaMalloc(&b.d_row" in s
        and "h_wlogits_" not in s
    )


def d2h_checked_ok(text: str) -> bool:
    s = sampler_region(text)
    return (
        "diag lin D2H single row" in s
        and "diag normal-row D2H single row" in s
        and s.count("musa_b2_top2_diag_abort") >= 4
        and "cudaStreamSynchronize" in s
    )


def token_bounds_ok(text: str) -> bool:
    s = sampler_region(text)
    if "nv <= 8242" not in s or "h_row[271]" not in s or "h_row[8242]" not in s:
        return False
    return s.index("nv <= 8242") < s.index("h_row[271]") < s.index("h_row[8242]")


def graph_bypass_ok(text: str) -> bool:
    s = sampler_region(text)
    return "e->recording_" in s and text.count("musa_b2_top2_diag_graph_ok") >= 6


def callsites_ok(text: str) -> bool:
    return (
        "inline const B2Top2DiagCfg& musa_b2_top2_diag_cfg" in text
        and text.count("at.data(), -1, nullptr") >= 3
        and text.count("nullptr, e1->pos_, nullptr") >= 1
        and text.count("nullptr, e->pos_, nullptr") >= 1
        and text.count("nullptr, -2, nullptr") >= 1
    )


def hooks_ok(text: str) -> bool:
    t = tail_region(text)
    return (
        "inline const B2Top2DiagCfg& musa_b2_top2_diag_cfg" in text
        and t.count("sym_pp_b2_top2_diag_sample(") >= 4
        and t.count("if (musa_b2_top2_diag_cfg().on)") >= 4
    )


def no_log_when_off_ok(text: str) -> bool:
    s = sampler_region(text)
    if "if (!cfg.on || !cfg.has_pos) return;" not in s or "[herd-top2diag] arm=" not in s:
        return False
    return s.index("if (!cfg.on || !cfg.has_pos) return;") < s.index("[herd-top2diag] arm=")


ALL_EVALUATORS = [
    env_default_off_ok, env_invalid_abort_ok, pos_strict_ok, gate_zero_emit_ok,
    route_gate_ok, lin_sync_order_ok, off_first_no_cuda_ok,
    format_ok, margin_host_ok, dedicated_lin_ok, d2h_checked_ok, token_bounds_ok,
    graph_bypass_ok, callsites_ok, hooks_ok, no_log_when_off_ok,
]


_GATE_RE = re.compile(r"if \([^;{}]*row_pos != cfg\.pos\) return;")


def _mutate_gate(live: str) -> str:
    sampler = sampler_region(live)
    pat = _GATE_RE.search(sampler)
    if pat is None:
        return live
    old = pat.group(0)
    new = "if (!e || !xn_row || row_pos < 0) return;"
    return live.replace(old, new, 1)


def _mutate_second_sync(live: str) -> str:
    sampler = sampler_region(live)
    fin = sampler.find("finish_logits(")
    if fin < 0:
        return live
    hits = [m.start() for m in re.finditer(r"cudaStreamSynchronize\(st\)", sampler)]
    second = [h for h in hits if h > fin]
    if not second:
        return live
    offset = live.find("inline void sym_pp_b2_top2_diag_sample(")
    cut = offset + second[0]
    return live[:cut] + live[cut:].replace("cudaStreamSynchronize(st)", "(void)0", 1)


def make_mutants(live: str) -> dict:
    s = live.find("struct B2Top2DiagCfg")
    e = live.find("void sym_pp_gpu1_tail_logits(")
    region = live[s:e]
    silent_region = region.replace("std::abort();", "return;")
    return {
        # M1 门退化：回无条件 !xn_row 挡死且丢 row_pos 判等（杀 route_gate_ok）
        "M1_no_gate": (_mutate_gate(live), route_gate_ok),
        # M2 fail-closed abort 改静默
        "M2_silent": (live[:s] + silent_region + live[e:], env_invalid_abort_ok),
        # M3 目标 token 界限改越界逻辑
        "M3_oob": (live.replace("nv <= 8242", "nv <= 0", 1), token_bounds_ok),
        # M4 图捕获门控删除
        "M4_no_graph_gate": (live.replace("musa_b2_top2_diag_graph_ok()", "true"), graph_bypass_ok),
        # M5 默认 OFF 翻转
        "M5_default_on": (live[:s] + region.replace("bool on = false;", "bool on = true;", 1) + live[e:],
                          env_default_off_ok),
        # M6 删 lin 路第二次流同步（finish_logits 后、D2H 前）
        "M6_no_second_sync": (_mutate_second_sync(live), lin_sync_order_ok),
    }


class TestB2Top2Diag(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = read_text(SEAMS_PATH)

    def test_r1_env_default_off(self) -> None:
        self.assertTrue(env_default_off_ok(self.seams),
                        "R1: HERD_MUSA_B2_TOP2_DIAG 默认OFF解析缺失（seams.cpp B2Top2DiagCfg）")

    def test_r1_env_invalid_abort_named(self) -> None:
        self.assertTrue(env_invalid_abort_ok(self.seams),
                        "R1b: 非法DIAG值须具名stderr+abort fail-closed")

    def test_r2_pos_strict(self) -> None:
        self.assertTrue(pos_strict_ok(self.seams),
                        "R2: HERD_MUSA_B2_TOP2_POS 严格十进制解析缺失（strtoll/ERANGE/尾字符/负值守卫）")

    def test_r3_gate_zero_emit(self) -> None:
        self.assertTrue(gate_zero_emit_ok(self.seams),
                        "R3: host侧位置门控须先于e->lin发射（pos不匹配零发射）")

    def test_r3_no_log_when_off(self) -> None:
        self.assertTrue(no_log_when_off_ok(self.seams),
                        "R3b: 关闭/无POS时须在日志前return（不得每步打日志）")

    def test_r4_format(self) -> None:
        self.assertTrue(format_ok(self.seams),
                        "R4: [herd-top2diag] 单行格式锚点缺失（arm/pos/row/top1/top2/margin/logit271/logit8242/picked）")

    def test_r5_margin_host_no_shfl(self) -> None:
        self.assertTrue(margin_host_ok(self.seams),
                        "R5: margin须host端v1-v2且采样器内禁止__shfl/__ballot/atomicAdd")

    def test_r6_dedicated_buffer_shared_lin(self) -> None:
        self.assertTrue(dedicated_lin_ok(self.seams),
                        "R6: diag须专用d_row+既有e->lin路径，不得写h_wlogits_语义缓冲")

    def test_r7_d2h_checked(self) -> None:
        self.assertTrue(d2h_checked_ok(self.seams),
                        "R7: 单行D2H须同步+具名错误检查abort（lin/normal两路）")

    def test_r8_token_bounds(self) -> None:
        self.assertTrue(token_bounds_ok(self.seams),
                        "R8: nv<=8242守卫须先于h_row[271]/[8242]索引")

    def test_r9_graph_bypass(self) -> None:
        self.assertTrue(graph_bypass_ok(self.seams),
                        "R9: recording_守卫+五处whole_ok graph_ok门控缺失")

    def test_r10_callsites_and_hooks(self) -> None:
        self.assertTrue(callsites_ok(self.seams),
                        "R10a: 调用点位置锚缺失（at x3 / window基址 x2 / packed -2 x1）")
        self.assertTrue(hooks_ok(self.seams),
                        "R10b: 尾巴四路采样挂点缺失（须>=4处cfg().on守卫调用）")

    def test_r3_route_gate_no_unconditional_xn_block(self) -> None:
        self.assertTrue(route_gate_ok(self.seams),
                        "R3c: 位置门须路线感知 (normal_lg_ready? !normal_lg_row : !xn_row)，不得无条件 !xn_row 挡死 normal 路")
        self.assertTrue(off_first_no_cuda_ok(self.seams),
                        "R3d: cfg.on/has_pos 首行 return 须在所有 CUDA 调用之前")

    def test_r7_lin_sync_order(self) -> None:
        self.assertTrue(lin_sync_order_ok(self.seams),
                        "R7b: lin 路须 synchronize->lin->finish_logits->第二次 synchronize->D2H")

    def test_positive_control_live(self) -> None:
        for ev in ALL_EVALUATORS:
            self.assertTrue(ev(self.seams), f"正例控制失败: {ev.__name__}")

    def test_mutants_killed(self) -> None:
        for name, (mutant, ev) in make_mutants(self.seams).items():
            self.assertFalse(ev(mutant), f"变异体逃逸: {name} 未被 {ev.__name__} 杀死")

    def test_stripped_negative_control(self) -> None:
        s = self.seams.find("struct B2Top2DiagCfg")
        e = self.seams.find("void sym_pp_gpu1_tail_logits(")
        stripped = self.seams[:s] + self.seams[e:]
        for ev in ALL_EVALUATORS:
            self.assertFalse(ev(stripped), f"删诊断块后评估器仍真（空转）: {ev.__name__}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
