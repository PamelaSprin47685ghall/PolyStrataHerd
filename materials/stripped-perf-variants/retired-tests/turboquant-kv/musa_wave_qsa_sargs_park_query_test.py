#!/usr/bin/env python3
"""墓碑（superseded）：``ov_saw_regq_hottail_scan`` 不得恢复 s_args query/scale 停放。

本文件原锁停放形态本身；该合同已被 ``musa_wave_x44_qsa_sargs_unpark_test.py``
取代并反转。停放把 ``query`` 指针转 ``uint64_t`` 经 ``uintptr_t``/``inttoptr``
还原，丢失 ``addrspace(1)`` 并破坏 uniform shared-reg，远端第二轮 ELF 显示
14 个实例 ``PRIV=20..152``、``VGPR=124``（默认主核由 ``64 VGPR, priv=0``
退化）。修复形态（live 合同，本测试只锁墓碑边界，不重复 X44 的全部坐标）：

  1. 目标扫描体本体（剥离注释视图）内不得出现停放残留：
     ``uint64_t query;`` 字段、``s_args.query`` / ``s_args.scale`` 赋值、
     ``sa.query`` / ``sa.scale`` 读取、``inttoptr``、
     ``uintptr_t(sa.*)`` / ``static_cast<size_t>(sa.*)`` 指针还原；
  2. ``qh`` 必须由裸 kernel 参数 ``query`` 直接构造（参数的
     ``reinterpret_cast<const float4*>(query)`` 形式亦可），且体内全部
     ``ov_saw_q4_scaled(qh, <arg>, ...)`` 的 <arg> 必须恰为裸参数 ``scale``；
  3. 未被本轮修复触及的既有守卫保持不变：``!QrSmem`` 下 SMEM 静态断言
     六项（``smem_u/shrink/s_ts/sq/s_is_last/s_args``）按序齐全且上限
     ``<= 3072u``；五门控默认值不变（QR_SMEM/FUSE_MERGE/SPLIT_COLDHOT/
     COLD_DP4A 默认 OFF、SELECTED_COLD16 默认 ON）；
     ``OvSmemSqStorage<true>`` 的 ``data[8][256]`` 未改小；
  4. 本墓碑文件仅锚 ``ov_saw_regq_hottail_scan`` 本体，不锚同文件
     ``ov_saw_regq_scan_256t_dual`` / ``ov_saw_regq_hottail_scan_256t_dual``
     的各自 ``s_args``（其停放形态由各自合同与远端 ELF 独立审计）。

变异体在内存合成源码片段上构造（live 源码已无停放文本可供字符串变异）：
任一停放形态回潮、SMEM 高压线改 4096 须被杀；注释内出现停放文本不算命中。

静态合同只锁源码形状，最终以远端 ELF 的 priv/VGPR/SMEM 为准。
活体解停放合同见 ``musa_wave_x44_qsa_sargs_unpark_test.py``。

运行: PYTHONDONTWRITEBYTECODE=1 python3 <本文件>
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
X44_TEST = ROOT / "features" / "turboquant-kv" / "tests" / "musa_wave_x44_qsa_sargs_unpark_test.py"

TARGET_RE = (
    r"__device__\s+__forceinline__\s+void\s+ov_saw_regq_hottail_scan\s*\("
)
NEXT_FN_RE = r"\n__device__\s+__forceinline__\s+void\s+\w+"
HELPER_RE = (
    r"__device__\s+__forceinline__\s+float4\s+ov_saw_q4_scaled\s*\(\s*const\s+float4\*\s+qh\s*,"
    r"\s*float\s+scale\s*,\s*int\s+idx\s*\)"
)
Q4_CALL_RE = r"ov_saw_q4_scaled\s*\(\s*qh\s*,\s*([^,]+),"

COLD16_DEFAULT_ON_LINE = r"if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;"


def strip_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释（替换为空格，保持长度/行号不变），字符串原样保留。"""
    out = list(src)
    i, n = 0, len(src)
    state = "code"
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            elif c == "/" and nxt == "/":
                state = "line"
                out[i] = out[i + 1] = " "
                i += 2
                continue
            elif c == "/" and nxt == "*":
                state = "block"
                out[i] = out[i + 1] = " "
                i += 2
                continue
        elif state in ("str", "chr"):
            quote = '"' if state == "str" else "'"
            if c == "\\":
                i += 2
                continue
            if c == quote:
                state = "code"
        elif state == "line":
            if c == "\n":
                state = "code"
            else:
                out[i] = " "
        elif state == "block":
            if c == "*" and nxt == "/":
                out[i] = out[i + 1] = " "
                i += 2
                state = "code"
                continue
            if c != "\n":
                out[i] = " "
        i += 1
    return "".join(out)


def blank_strings(src: str) -> str:
    """把字符串/字符字面量内容抹空（保持长度），负例中的字符串文本不再命中。"""
    def _blank(m: re.Match) -> str:
        s = m.group(0)
        return s[0] + " " * (len(s) - 2) + s[-1]

    src = re.sub(r'"(?:\\.|[^"\\])*"', _blank, src)
    src = re.sub(r"'(?:\\.|[^'\\])*'", _blank, src)
    return src


def body_bounds(src: str) -> tuple[int, int]:
    m = re.search(TARGET_RE, src)
    if not m:
        raise AssertionError("未找到 ov_saw_regq_hottail_scan 本体定义")
    nxt = re.search(NEXT_FN_RE, src[m.end():])
    end = m.end() + nxt.start() if nxt else len(src)
    return m.start(), end


def gate_slice(raw: str, func: str) -> str:
    m = re.search(rf"\b{re.escape(func)}\s*\(\s*\)(?:\s+noexcept)?\s*\{{", raw)
    if not m:
        return ""
    start = raw.rfind("static inline bool", 0, m.start())
    if start < 0:
        start = m.start()
    ends = [e for e in (raw.find("\nstatic inline bool", m.end()),
                         raw.find("\n__device__", m.end())) if e > 0]
    end = min(ends) if ends else m.end() + 1200
    return raw[start:end]


def evaluate(src: str) -> list[str]:
    """在给定源码字符串上跑全部墓碑合同，返回失败码列表（空 = 全过）。"""
    fails: list[str] = []
    raw = strip_comments(src)
    code = blank_strings(raw)
    try:
        b0, b1 = body_bounds(code)
    except AssertionError:
        return ["BODY_NOT_FOUND"]
    body = code[b0:b1]

    # 1. 停放形态不得回潮（仅锚目标本体；dual 变体自有 s_args 不在此列）。
    if re.search(r"\buint64_t\s+query\s*;", body):
        fails.append("PARK_QUERY_FIELD_PRESENT")
    if re.search(r"\bs_args\.query\b", body):
        fails.append("PARK_QUERY_ASSIGN_PRESENT")
    if re.search(r"\bs_args\.scale\b", body):
        fails.append("PARK_SCALE_ASSIGN_PRESENT")
    if re.search(r"\bsa\.query\b", body):
        fails.append("PARK_SA_QUERY_PRESENT")
    if re.search(r"\bsa\.scale\b", body):
        fails.append("PARK_SA_SCALE_PRESENT")
    if re.search(r"\binttoptr\b", body):
        fails.append("PARK_INTTOPTR_PRESENT")
    if re.search(r"(?:uintptr_t|static_cast\s*<\s*size_t\s*>)\s*\(\s*sa\.query\b", body):
        fails.append("PARK_POINTER_RESTORE_PRESENT")

    # 2. 必须直接用裸 kernel 参数 query/scale。
    if not re.search(HELPER_RE, code):
        fails.append("Q4_HELPER_NOT_FOUND")
    if re.search(r"\bconst\s+auto\s+q4_scaled\b", code):
        fails.append("Q4_LAMBDA_RESIDUE")
    qh = re.search(r"const\s+float4\*\s+qh\s*=\s*(.*?);", body, re.S)
    if not qh:
        fails.append("QH_NOT_FOUND")
    else:
        expr = qh.group(1)
        if not re.search(r"(?<![\w.])query\b", expr):
            fails.append("QH_NOT_BARE_PARAM")
        if re.search(r"\bsa\.", expr):
            fails.append("QH_STILL_PARKED")
    hot_args = [a.strip() for a in re.findall(Q4_CALL_RE, body)]
    if not hot_args:
        fails.append("Q4_CALLS_MISSING")
    elif any(a != "scale" for a in hot_args):
        fails.append("Q4_NOT_BARE_SCALE")

    # 3. 既有守卫：SMEM 静态断言（仅 !QrSmem）六项按序且上限 == 3072。
    smem = re.search(
        r"if\s+constexpr\s*\(\s*!QrSmem\s*\)\s*\{\s*static_assert\((.*?)<=\s*(\d+)u\b",
        body, re.S)
    if not smem:
        fails.append("SMEM_ASSERT_MISSING")
    else:
        terms = smem.group(1)
        expect = ["sizeof(smem_u)", "sizeof(shrink)", "sizeof(s_ts)",
                  "sizeof(sq)", "sizeof(s_is_last)", "sizeof(s_args)"]
        pos = [terms.find(t) for t in expect]
        if any(p < 0 for p in pos) or pos != sorted(pos):
            fails.append("SMEM_TERMS_WRONG")
        if int(smem.group(2)) != 3072:
            fails.append(f"SMEM_LIMIT_NOT_3072:{smem.group(2)}")

    # 4. 门控默认值不变（原文锚，raw 视图保留字符串）。
    def gate(func: str, env: str, pat: str, code_: str) -> None:
        sl = gate_slice(raw, func)
        if env not in sl or not re.search(pat, sl):
            fails.append(code_)

    gate("ov_musa_qsa_qr_smem_enabled", "HERD_MUSA_QSA_QR_SMEM",
         r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;", "GATE_QR_SMEM_NOT_OFF")
    gate("ov_musa_qsa_fuse_merge_enabled", "HERD_MUSA_QSA_FUSE_MERGE",
         r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*;", "GATE_FUSE_MERGE_NOT_OFF")
    gate("ov_musa_qsa_split_coldhot_enabled", "HERD_MUSA_QSA_SPLIT_COLDHOT",
         r"if\s*\(\s*!v\s*\|\|\s*\(v\[0\]\s*==\s*'0'\s*&&\s*v\[1\]\s*==\s*'\\0'\)\s*\)\s*return\s+false\s*;",
         "GATE_SPLIT_COLDHOT_NOT_OFF")
    gate("ov_musa_qsa_selected_cold16_enabled", "HERD_MUSA_QSA_SELECTED_COLD16",
         r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\|\|\s*\(v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\)\s*\)\s*return\s+true\s*;",
         "GATE_SELECTED_COLD16_NOT_ON")
    gate("ov_musa_qsa_cold_dp4a_enabled", "HERD_MUSA_QSA_COLD_DP4A",
         r"return\s+v\s*&&\s*v\[0\]\s*==\s*'1'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*;",
         "GATE_COLD_DP4A_NOT_OFF")

    sq = re.search(
        r"struct\s+OvSmemSqStorage<true>\s*\{\s*alignas\(16\)\s+float\s+data\[(\d+)\]\[(\d+)\]\s*;",
        raw)
    if not sq or (sq.group(1), sq.group(2)) != ("8", "256"):
        fails.append("SQ_STORAGE_SHRUNK")

    return fails


# ---- 内存合成片段（live 源码已无停放文本，变异只能在副本上构造） ----

def _wrap(body_text: str) -> str:
    return (
        "__device__ __forceinline__ float4 ov_saw_q4_scaled(const float4* qh, float scale, int idx) { return qh[idx]; }\n"
        "__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float* query, float scale) {\n"
        + body_text
        + "\n}\n"
        "__device__ __forceinline__ void ov_saw_next_dummy() {}\n"
    )


GOOD_BODY = """
    __shared__ struct { uint64_t kc; int end; } s_args;
    if (tid == 0) { s_args.end = 0; }
    __syncthreads();
    const float4* qh = reinterpret_cast<const float4*>(query) + 0;
    float4 v = ov_saw_q4_scaled(qh, scale, 0);
    if constexpr (!QrSmem) { static_assert(sizeof(smem_u)+sizeof(shrink)+sizeof(s_ts)+sizeof(sq)+sizeof(s_is_last)+sizeof(s_args) <= 3072u, "cliff"); }
"""


def _park_codes(fails: list[str]) -> list[str]:
    return [f for f in fails if f.startswith("PARK_")]


class QsaSargsTombstoneContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.src = SRC.read_text(encoding="utf-8")

    def test_live_contract_all_green(self) -> None:
        self.assertEqual([], evaluate(self.src))
        # COLD16 整行字面锚：raw 原文须恰出现 1 次，漂移时此处先红。
        self.assertEqual(1, self.src.count(COLD16_DEFAULT_ON_LINE),
                         "COLD16_DEFAULT_ON_LINE 整行字面锚命中次数须为 1")

    def test_live_superseded_pointer_present(self) -> None:
        # 墓碑须指向活体解停放合同，且本文件 docstring 必须点名该文件。
        self.assertTrue(X44_TEST.exists(), f"X44 活体合同缺失: {X44_TEST}")
        x44 = X44_TEST.read_text(encoding="utf-8")
        self.assertIn("SA_POINTER_RESTORE_PRESENT", x44)
        self.assertIn("musa_wave_x44_qsa_sargs_unpark_test.py", __doc__ or "")

    def test_good_bare_param_shape_passes(self) -> None:
        fails = evaluate(_wrap(GOOD_BODY))
        bad = [f for f in fails if f.startswith(("PARK_", "QH_", "Q4_", "SMEM_"))]
        self.assertEqual([], bad, fails)

    def test_mutant_park_query_field_killed(self) -> None:
        mut = _wrap(GOOD_BODY.replace("uint64_t kc;", "uint64_t query;"))
        self.assertIn("PARK_QUERY_FIELD_PRESENT", evaluate(mut))

    def test_mutant_sa_query_restore_killed(self) -> None:
        mut = _wrap(GOOD_BODY.replace(
            "reinterpret_cast<const float4*>(query)",
            "reinterpret_cast<const float4*>(uintptr_t(sa.query))"))
        fails = evaluate(mut)
        self.assertIn("PARK_SA_QUERY_PRESENT", fails)
        self.assertIn("PARK_POINTER_RESTORE_PRESENT", fails)

    def test_mutant_sa_scale_killed(self) -> None:
        mut = _wrap(GOOD_BODY.replace(
            "ov_saw_q4_scaled(qh, scale, 0)", "ov_saw_q4_scaled(qh, sa.scale, 0)"))
        fails = evaluate(mut)
        self.assertIn("PARK_SA_SCALE_PRESENT", fails)
        self.assertIn("Q4_NOT_BARE_SCALE", fails)

    def test_mutant_smem_limit_4096_killed(self) -> None:
        mut = _wrap(GOOD_BODY.replace("<= 3072u", "<= 4096u"))
        fails = evaluate(mut)
        self.assertTrue(any(f.startswith("SMEM_LIMIT_NOT_3072") for f in fails), fails)

    def test_negative_comment_only_park_text_ignored(self) -> None:
        mut = _wrap(GOOD_BODY + "\n    /* uint64_t query; sa.query sa.scale s_args.query */\n")
        self.assertEqual([], _park_codes(evaluate(mut)), evaluate(mut))


if __name__ == "__main__":
    unittest.main(verbosity=2)
