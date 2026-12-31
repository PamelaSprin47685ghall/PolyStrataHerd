#!/usr/bin/env python3
"""对抗性证伪：draft_input_q4 -> q4_mtp_eh_concat 同址崩溃判别式（本地只读，设计-only）。

gdb 定性事实（三崩同栈，本测试只复刻这些事实，不跑引擎、不连远端）：
  Behind -> Engine::eval -> musa_q4_draft_rows -> draft_rows -> draft_input_q4
  -> call q4_mtp_eh_concat(0x8cfca0) -> 库内 cmpsb
     (%rdi = cur_ 设备 VA 0x42b500000, %rsi = hn_ 设备 VA 0x3f1338000)
  故障 VA == hn_ 设备 VA；tok_embd_ / ev_hr_ 为宿主 VA，已排除为故障地址来源。
  设备守卫版 d5c18a74（含 musa_q4_draft_rows 的 cudaSetDevice(e->device_) 守卫）
  仍崩，故「仅缺 SetDevice」为不充分根因；上游 OnCard 本就切 split 卡。

Algorithm G 坐标轴（同一 eh_concat 调用点、不同结局的碰撞由此展开）：
  指针域 {host-mapped, pinned-host, device-VA, host-handle}
  × 寄存器 {rdi=cur_, rsi=hn_}
  × seam 路径 {直调 original, deferred 至 g_pending_eh_concat, lin_raw 融合消费}
  × 设备守卫 {在 musa_q4_draft_rows 入口已装, 未装}
  × 线程域 {Behind eval 线程写入 pending, 另一线程 flush_pending}
旧地图只有「eh_concat 调用点」一个坐标，四条路径、两个设备、两种线程全塌成一格；
本测试把指针域与寄存器分开，故障 VA 只能落在 device 域的 hn_ 上。

证伪矩阵（判定值＝活体观测到什么才算该假设成立/被杀死；未证实者不得写成已证实）：
  H1 仅缺 SetDevice
      预期观测：守卫版 d5c18a74 若为充分修复应 rc=0、不再同栈崩。
      判定值：守卫存在且仍同栈崩 -> 充分性【证伪】；保留守卫、不回滚，
              但守卫不是根因，不得把「守卫已落盘」写成已修复。
  H-A ev_hr_ 对象被解引用
      预期观测：故障 VA 应等于 ev_hr_ 宿主句柄/对象地址。
      判定值：故障 VA(0x3f1338000)==hn_ 设备 VA 且 != ev_hr_ 宿主 VA ->【地址域排除】。
  H-B tok_embd_ 宿主误读
      预期观测：故障 VA 应等于 tok_embd_ 宿主映射 VA。
      判定值：故障 VA != tok_embd_ 宿主 VA ->【地址域排除】。
  H-C eh_concat 启动路径（PushCallConfiguration/device stub/launched）宿主解引用设备指针
      预期观测（待活体断点）：eh_concat 入口打印 e/h/stream 与
              g_allow_defer_mulsig、g_pending_eh_concat.valid；
              若 deferred 路径在错误设备上下文启动内核则该假设成立。
      判定值：【未证实】，待 S3 阶梯断点打印，禁写已证实。
  H-D stream 设备错位
      预期观测（待活体打印）：stream 所属设备 != e->device_（split 卡）。
      判定值：【未证实】，待打印 st_ 所属设备，禁写已证实。
  H-E 别线程 flush_pending
      预期观测（待活体打印）：g_pending_eh_concat 为 thread_local，
              若另一线程 flush 则 valid 必为 false（空转）或读到跨线程残留。
      判定值：【未证实】，待打印 flush 线程 id 与 valid，禁写已证实。

最小真机证伪阶梯（仅设计、不执行；每阶通过/停机条件见 LADDER_STEPS 数据）：
  S0 基线复现 -> S1 MTP_DRAFT=0 -> S2 关延迟（g_allow_defer_mulsig 强制点关闭）
  -> S3 eh_concat 入口 gdb 打印 -> S4 短 GEN(8) -> S5 warmup16 -> S6 512 完整口径。
  执行阶通过条件：rc=0、DONE、P2P 双卡 14196/16335、dmesg 无新 segfault；
  任一阶停机条件触发即停、不跳阶、不放宽 ELF/512 门槛。

变异体清单（每项必须被本测试杀死，即对应断言函数抛 AssertionError）：
  M1  hn_ 误标 host 域
  M2  cur_ 误标 host 域
  M3  交换 rdi/rsi 域（故障 VA 落到 cur_ 名下）
  M4  交换 seam 形参 w_enorm/w_hnorm
  M5  stream 形参前移（不再末参）
  M6  删除 seam 内 flush_pending_eh_concat() 守卫调用
  M7  删除 deferred 存储后的 return（删 rt，落穿直调造成双执行）
  M8  删除 g_allow_defer_mulsig 延迟守卫条件
  M9  注册 mangled 符号一字篡改
  M10 把「守卫存在」当充分修复（H1 充分性断言在守卫版仍崩事实上必须 RED）
"""
import copy
import re
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO = TESTS_DIR.parents[2]
SRC = TESTS_DIR.parent / "src" / "seams.cpp"
UP_CU = REPO / "third_party/upstream/engine/src/poly/qwen4.cu"
UP_HPP = REPO / "third_party/upstream/engine/src/poly/qwen4_kernels.hpp"

FAULT_VA = 0x3F1338000
REG_RDI_VA = 0x42B500000
MANGLED = "_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv"
EXPECTED_TYPES = (
    "constfloat*", "constfloat*", "constfloat*", "constfloat*",
    "float*", "int", "int", "int", "float", "void*",
)
EXPECTED_NAMES = (
    "e", "h", "w_enorm", "w_hnorm", "eh_in",
    "n_embd", "hc", "rows", "eps", "stream",
)

# ---------------------------------------------------------------- 模型层判别

HOST_MAPPED, PINNED_HOST, DEVICE_VA, HOST_HANDLE = (
    "host-mapped", "pinned-host", "device-VA", "host-handle")


def canonical_fields() -> dict:
    """draft_input_q4 关键序列的指针域表（域, VA）。

    序列复刻（上游 qwen4.cpp draft_input_q4，非 Metal 支）：
      cudaEventSynchronize(ev_hr_) -> input(tok -> h_r_，读 tok_embd_)
      -> copy2/memcpy(h_r_ -> cur_) -> cudaEventRecord(ev_hr_, st_)
      -> q4_mtp_eh_concat(cur_, h=hn_, fp(d_enorm_), fp(d_hnorm_), gr_xn_, ..., st_)
    """
    return {
        "tok_embd_": (HOST_MAPPED, 0x7F0000100000),
        "h_r_": (PINNED_HOST, 0x7F0000200000),
        "ev_hr_": (HOST_HANDLE, 0x7F0000300000),
        "cur_": (DEVICE_VA, REG_RDI_VA),
        "hn_": (DEVICE_VA, FAULT_VA),
        "d_enorm_": (DEVICE_VA, 0x3F0200000),
        "d_hnorm_": (DEVICE_VA, 0x3F0300000),
        "gr_xn_": (DEVICE_VA, 0x3F0400000),
        "st_": (HOST_HANDLE, 0x7F0000400000),
    }


CANON_REGS = {"rdi": "cur_", "rsi": "hn_"}


def assert_model(fields: dict, regs: dict) -> None:
    """故障 VA 只能落在 device 域字段 hn_；rdi/rsi 域归属逐项对齐。"""
    assert regs.get("rdi") == "cur_" and regs.get("rsi") == "hn_", (
        f"寄存器域错位: rdi={regs.get('rdi')} rsi={regs.get('rsi')}，"
        "故障 VA 必在 rsi=hn_ 名下（交换 rdi/rsi 域应被杀死）")
    hits = [n for n, (_d, va) in fields.items() if va == FAULT_VA]
    assert hits == ["hn_"], (
        f"故障 VA 0x{FAULT_VA:x} 命中字段 {hits}，只允许 device 域 hn_")
    assert fields["hn_"][0] == DEVICE_VA, "hn_ 必须标 device-VA 域"
    assert fields["cur_"][0] == DEVICE_VA and fields["cur_"][1] != FAULT_VA, (
        "cur_ 必须标 device-VA 且其 VA 不是故障 VA（rdi 指向另一设备缓冲）")
    for host_field in ("tok_embd_", "ev_hr_"):
        dom, va = fields[host_field]
        assert va != FAULT_VA and dom != DEVICE_VA, (
            f"{host_field} 为宿主域，永不得等于故障 VA（H-A/H-B 地址域排除）")
    for arg_field in ("cur_", "hn_", "d_enorm_", "d_hnorm_", "gr_xn_"):
        assert fields[arg_field][0] == DEVICE_VA, (
            f"eh_concat 设备侧参数 {arg_field} 必须在 device-VA 域")


def assert_guard_sufficient_claim(guard_present: bool, crash_after_guard: bool) -> None:
    """M10：把已证伪守卫当充分修复的断言，在事实面前必须 RED。"""
    if guard_present and crash_after_guard:
        raise AssertionError(
            "守卫版 d5c18a74 仍同栈崩：'仅缺 SetDevice' 充分性已被证伪，"
            "守卫保留但不是根因")


# ---------------------------------------------------------------- 源码契约层

def extract_function(src: str, marker: str) -> str:
    start = src.index(marker)
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    raise AssertionError(f"花括号不平衡: {marker!r}")


def parse_params(text: str, marker: str):
    """解析 marker 后首个参数表，返回 [(type, name), ...]（无名参数 name=''）。"""
    i = text.index(marker)
    lp = text.index("(", i)
    depth, j = 0, lp
    while j < len(text):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    raw = text[lp + 1:j]
    params = []
    for piece in raw.split(","):
        piece = " ".join(piece.split())
        if not piece:
            continue
        m = re.match(r"^(.*?)\s*([A-Za-z_]\w*)$", piece)
        if m and m.group(2) not in ("const", "float", "int", "void", "unsigned"):
            typ, name = m.group(1).strip(), m.group(2)
        else:
            typ, name = piece, ""
        params.append((" ".join(typ.split()).replace(" *", "*"), name))
    return params


def type_table(params) -> tuple:
    return tuple(t.replace(" ", "") for t, _n in params)


def name_table(params) -> tuple:
    return tuple(n for _t, n in params)


def assert_named_alignment(seam_params, upstream_params) -> None:
    assert type_table(seam_params) == EXPECTED_TYPES, (
        f"seam 类型表 {type_table(seam_params)} != 期望 {EXPECTED_TYPES}")
    assert type_table(upstream_params) == EXPECTED_TYPES, (
        f"上游类型表 {type_table(upstream_params)} != 期望 {EXPECTED_TYPES}")
    assert name_table(seam_params) == EXPECTED_NAMES, (
        f"seam 形参名 {name_table(seam_params)} != 上游 {EXPECTED_NAMES}"
        "（交换 w_enorm/w_hnorm 或 stream 前移应被杀死）")
    assert name_table(upstream_params) == EXPECTED_NAMES
    assert seam_params[-1] == ("void*", "stream"), "stream 必须末参"


def assert_original_decl_types(src: str) -> None:
    m = re.search(r"\(\*original_q4_mtp_eh_concat\)\(([^;]*)\);", src)
    assert m, "original_q4_mtp_eh_concat 声明未找到"
    types = tuple("".join(p.split()) for p in m.group(1).split(","))
    assert types == EXPECTED_TYPES, (
        f"original 声明类型表 {types} 与上游 q4_mtp_eh_concat 参数表不对齐")


def assert_registration(text: str) -> None:
    lines = [ln for ln in text.splitlines() if MANGLED in ln]
    assert len(lines) == 2, f"eh_concat 注册行应为 2 行（Pad 变体+无 Pad 变体），实为 {len(lines)}"
    for ln in lines:
        assert "q4_mtp_eh_concat_seam" in ln and "original_q4_mtp_eh_concat" in ln, (
            f"注册行符号/回调不对齐: {ln.strip()}")
    assert any("Pad::compiler" in ln for ln in lines), "须有一行 Pad::compiler 变体"


def assert_seam_flush_before_defer(body: str) -> None:
    flush = body.find("flush_pending_eh_concat();")
    defer = body.find("g_pending_eh_concat = {")
    assert flush != -1, "seam 内缺少 flush_pending_eh_concat() 守卫调用"
    assert defer != -1, "seam 内缺少 deferred 存储"
    assert flush < defer, "flush 必须在 deferred 存储之前（防 pending 覆盖丢失）"


def assert_defer_guard(body: str) -> None:
    assert "g_allow_defer_mulsig && n_embd == 2048" in body, (
        "延迟守卫条件缺失（g_allow_defer_mulsig && n_embd==2048）")
    assert "rows * hc <= 32" in body, "延迟守卫 rows*hc<=32 缺失"


def assert_defer_returns(body: str) -> None:
    anchor = "g_pending_eh_concat = {e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, rows, eps, stream, true};"
    i = body.find(anchor)
    assert i != -1, "deferred 存储语句未找到"
    assert "return;" in body[i:i + 200], (
        "deferred 存储后缺少 return（删 rt 变异：落穿直调造成双执行）")


def assert_flush_call_order(flush_body: str) -> None:
    call = ("original_q4_mtp_eh_concat(p.e, p.h, p.w_enorm, p.w_hnorm, p.eh_in, "
            "p.n_embd, p.hc, p.rows, p.eps, p.stream);")
    assert call in flush_body, "flush_pending_eh_concat 的 original 调用参数序不对齐"


def assert_seam_final_call_order(body: str) -> None:
    call = ("original_q4_mtp_eh_concat(e, h, w_enorm, w_hnorm, eh_in, "
            "n_embd, hc, rows, eps, stream);")
    assert call in body, "seam 末尾直调 original 的参数序不对齐"


def assert_guard_before_original(body: str) -> None:
    """仅断言守卫在场且先于首个 original 调用——不主张充分性（见 H1/M10）。"""
    setup = re.search(r"cudaSetDevice\s*\(\s*e->device_\s*\)", body)
    first = re.search(r"original_q4_draft_rows\s*\(", body)
    assert setup and first and setup.start() < first.start(), (
        "musa_q4_draft_rows 入口设备守卫缺失或迟于首个 original 调用")


# ---------------------------------------------------------------- 证伪矩阵与阶梯（设计数据）

MATRIX = {
    "H1": {"status": "falsified_sufficient",
           "expected": "若仅缺 SetDevice 为根因，守卫版 d5c18a74 应 rc=0 不崩",
           "decision": "守卫存在且仍同栈崩 -> 充分性证伪；保留守卫不回滚"},
    "H-A": {"status": "falsified_domain",
            "expected": "ev_hr_ 被解引用则故障 VA 应为其宿主句柄地址",
            "decision": "故障 VA==hn_ 设备 VA != ev_hr_ 宿主 VA -> 地址域排除"},
    "H-B": {"status": "falsified_domain",
            "expected": "tok_embd_ 宿主误读则故障 VA 应为其宿主映射 VA",
            "decision": "故障 VA != tok_embd_ 宿主 VA -> 地址域排除"},
    "H-C": {"status": "open_await_breakpoint",
            "expected": "入口打印 e/h/stream 与 g_allow_defer_mulsig、g_pending.valid",
            "decision": "未证实，待活体断点；禁写已证实"},
    "H-D": {"status": "open_await_print",
            "expected": "打印 st_ 所属设备与 e->device_ 比对",
            "decision": "未证实，待活体打印；禁写已证实"},
    "H-E": {"status": "open_await_print",
            "expected": "打印 flush_pending 线程 id 与 thread_local valid",
            "decision": "未证实，待活体打印；禁写已证实"},
}

LADDER_EXECUTED = False  # 本域仅设计，不执行任何真机阶梯
_PASS_FULL = "rc=0、DONE、P2P 双卡 14196/16335、dmesg 无新 segfault"
LADDER_STEPS = [
    {"name": "S0-baseline-repro", "action": "同配置复现三崩同栈，记录故障 VA 与寄存器",
     "pass": "稳定复现同址崩溃（rc!=0）", "stop": "不复现则先核配置信封，停"},
    {"name": "S1-MTP_DRAFT=0", "action": "关草稿路径，确认崩溃随 draft_input_q4 消失",
     "pass": "不崩 -> 崩溃域锁定 draft 路径", "stop": "仍崩 -> 停，转向非 draft 入口"},
    {"name": "S2-close-defer", "action": "在 g_allow_defer_mulsig 强制点关延迟，强制直调 original",
     "pass": "区分 deferred 与直调两条路径", "stop": "崩溃不变 -> H-C deferred 分支降权"},
    {"name": "S3-entry-gdb-print", "action": "eh_concat 入口断点打印 e/h/stream、g_allow_defer_mulsig、g_pending.valid、st_ 设备",
     "pass": "取得 H-C/H-D/H-E 判定值", "stop": "打印值自相矛盾 -> 停，补轴不猜测"},
    {"name": "S4-short-GEN8", "action": "最小生成 8 token", "pass": _PASS_FULL,
     "stop": "任一通过条件不满足即停，不进下一阶"},
    {"name": "S5-warmup16", "action": "warmup 16 步后短生成", "pass": _PASS_FULL,
     "stop": "rc!=0 或 P2P 泄漏即停，禁放宽门槛"},
    {"name": "S6-full-512", "action": "512 token 完整口径验收", "pass": _PASS_FULL,
     "stop": "512 口径未过不得冒充通过；质量红项单独记录"},
]


class ModelDiscriminantTest(unittest.TestCase):
    def test_canonical_model_passes(self):
        assert_model(canonical_fields(), dict(CANON_REGS))

    def test_m1_hn_mislabeled_host_killed(self):
        f = copy.deepcopy(canonical_fields())
        f["hn_"] = (HOST_MAPPED, f["hn_"][1])
        with self.assertRaises(AssertionError):
            assert_model(f, dict(CANON_REGS))

    def test_m2_cur_mislabeled_host_killed(self):
        f = copy.deepcopy(canonical_fields())
        f["cur_"] = (PINNED_HOST, f["cur_"][1])
        with self.assertRaises(AssertionError):
            assert_model(f, dict(CANON_REGS))

    def test_m3_rdi_rsi_swap_killed(self):
        with self.assertRaises(AssertionError):
            assert_model(canonical_fields(), {"rdi": "hn_", "rsi": "cur_"})

    def test_m10_guard_sufficient_claim_killed(self):
        # 守卫版事实：guard_present=True 且 crash_after_guard=True -> 充分性断言必须 RED
        with self.assertRaises(AssertionError):
            assert_guard_sufficient_claim(True, True)


class SourceContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.seam = extract_function(cls.src, "void q4_mtp_eh_concat_seam(")
        cls.flush = extract_function(cls.src, "inline void flush_pending_eh_concat() {")
        cls.draft = extract_function(
            cls.src, "void musa_q4_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {")
        cls.up_hpp = UP_HPP.read_text()

    def test_original_decl_aligned_with_upstream(self):
        assert_original_decl_types(self.src)
        self.assertTrue(UP_CU.exists())

    def test_named_params_aligned_seam_vs_upstream(self):
        seam_p = parse_params(self.seam, "void q4_mtp_eh_concat_seam(")
        up_p = parse_params(self.up_hpp, "void q4_mtp_eh_concat(")
        assert_named_alignment(seam_p, up_p)

    def test_registered_twice_verbatim(self):
        assert_registration(self.src)

    def test_seam_flush_guard_and_order(self):
        assert_seam_flush_before_defer(self.seam)
        assert_defer_guard(self.seam)
        assert_defer_returns(self.seam)
        assert_seam_final_call_order(self.seam)

    def test_flush_call_order(self):
        assert_flush_call_order(self.flush)

    def test_thread_local_pending_and_linraw_stream_check(self):
        self.assertIn("thread_local PendingEhConcat g_pending_eh_concat{};", self.src)
        anchor = "void lin_raw(Engine* e, const Dev& w"
        i = self.src.index(anchor)
        window = self.src[i:i + 2000]
        self.assertIn("g_pending_eh_concat.stream == e->st_", window)
        self.assertIn("g_pending_eh_concat.valid", window)

    def test_device_guard_present_but_not_sufficient(self):
        # 只断言守卫在场（保留不回滚）；充分性由 M10 杀死，禁写根因已修
        assert_guard_before_original(self.draft)
        self.assertEqual(MATRIX["H1"]["status"], "falsified_sufficient")


class SourceMutantKillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.seam = extract_function(cls.src, "void q4_mtp_eh_concat_seam(")
        cls.flush = extract_function(cls.src, "inline void flush_pending_eh_concat() {")
        cls.up_p = parse_params(
            UP_HPP.read_text(), "void q4_mtp_eh_concat(")

    def test_m4_swap_w_enorm_w_hnorm_killed(self):
        self.assertIn("const float* w_enorm, const float* w_hnorm,", self.seam)
        mutant = self.seam.replace(
            "const float* w_enorm, const float* w_hnorm,",
            "const float* w_hnorm, const float* w_enorm,", 1)
        with self.assertRaises(AssertionError):
            assert_named_alignment(
                parse_params(mutant, "void q4_mtp_eh_concat_seam("), self.up_p)

    def test_m5_stream_moved_forward_killed(self):
        self.assertIn("float eps, void* stream)", self.seam)
        mutant = self.seam.replace(
            "float eps, void* stream)", "void* stream, float eps)", 1)
        with self.assertRaises(AssertionError):
            assert_named_alignment(
                parse_params(mutant, "void q4_mtp_eh_concat_seam("), self.up_p)

    def test_m6_delete_flush_guard_killed(self):
        self.assertIn("flush_pending_eh_concat();", self.seam)
        mutant = self.seam.replace("flush_pending_eh_concat();", "(void)0;", 1)
        with self.assertRaises(AssertionError):
            assert_seam_flush_before_defer(mutant)

    def test_m7_delete_defer_return_killed(self):
        anchor = "stream, true};"
        self.assertIn(anchor, self.seam)
        i = self.seam.index(anchor)
        j = self.seam.index("return;", i)
        mutant = self.seam[:j] + "(void)0;" + self.seam[j + len("return;"):]
        with self.assertRaises(AssertionError):
            assert_defer_returns(mutant)

    def test_m8_delete_defer_guard_killed(self):
        self.assertIn("g_allow_defer_mulsig &&", self.seam)
        mutant = self.seam.replace("g_allow_defer_mulsig && ", "", 1)
        with self.assertRaises(AssertionError):
            assert_defer_guard(mutant)

    def test_m9_mangled_typo_killed(self):
        text = "\n".join(ln for ln in self.src.splitlines() if MANGLED in ln)
        self.assertEqual(text.count(MANGLED), 2)
        mutant = text.replace("16q4_mtp_eh_concat", "16q4_mtp_eh_concaX", 1)
        with self.assertRaises(AssertionError):
            assert_registration(mutant)


class MatrixAndLadderTest(unittest.TestCase):
    def test_matrix_keys_and_statuses(self):
        self.assertEqual(set(MATRIX), {"H1", "H-A", "H-B", "H-C", "H-D", "H-E"})
        self.assertEqual(MATRIX["H1"]["status"], "falsified_sufficient")
        for k in ("H-A", "H-B"):
            self.assertEqual(MATRIX[k]["status"], "falsified_domain")
        for k in ("H-C", "H-D", "H-E"):
            self.assertTrue(MATRIX[k]["status"].startswith("open_"),
                            f"{k} 不得写成已证实")
        for k, v in MATRIX.items():
            self.assertTrue(v["expected"] and v["decision"], f"{k} 缺预期观测/判定值")

    def test_ladder_design_only_and_ordered(self):
        self.assertFalse(LADDER_EXECUTED)
        names = [s["name"] for s in LADDER_STEPS]
        self.assertEqual(names, [
            "S0-baseline-repro", "S1-MTP_DRAFT=0", "S2-close-defer",
            "S3-entry-gdb-print", "S4-short-GEN8", "S5-warmup16", "S6-full-512"])
        for s in LADDER_STEPS:
            self.assertTrue(s["action"] and s["pass"] and s["stop"], s["name"])
        for s in LADDER_STEPS[4:]:
            for token in ("rc=0", "DONE", "14196/16335", "dmesg"):
                self.assertIn(token, s["pass"], f"{s['name']} 通过条件缺 {token}")


if __name__ == "__main__":
    unittest.main()
