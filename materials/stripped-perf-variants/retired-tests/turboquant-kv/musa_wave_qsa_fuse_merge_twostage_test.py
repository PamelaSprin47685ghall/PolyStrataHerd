#!/usr/bin/env python3
"""QSA 两段式合并（kFusedMulti + ov_saw_skinny_fuse_merge）静态合同测试。

被测源码: features/turboquant-kv/src/attention_overhaul.hip（只读，不改）。

本测试是静态合同：只锁源码形状（扫描体不再有 done_cnt 原子末班车、
两个独立合并核的定义/`__launch_bounds__` 原文、预热符号保留且为 no-op、
HERD_MUSA_QSA_FUSE_MERGE 门控原文），不证明任何数值正确性。

数值正确性以远端 OFF 对照为准：当前记录在案的事实是远端
FUSE_MERGE=1 短门 tokens 与 OFF 不一致（仅记录，未裁决根因），
因此该路径默认保持 OFF。本测试不声称该路径数值正确、不声称已验
真机一致、更不声称可默认开启；若远端对照将来转绿，需另行裁决后
才可改默认值，且须同步更新本测试。

门控差异具名说明（与任务描述不符、按现场原文锁）:
现场 ov_musa_qsa_fuse_merge_enabled() 对非法值（如 "2"、"yes"、"10"）
是静默返回 false（OFF），并不 abort —— 这与相邻
ov_musa_qsa_split_coldhot_enabled() 的非法值 abort 模式不同。
本测试锁现场原文 `return v && v[0] == '1';`：非法值唯一效果是
"不开启"，不会误开。若将来把门控改成 abort 模式，本测试须同步改。

同理，任务描述称"两合并核均有 __launch_bounds__(128, 8)"，现场原文
是：kh 为 __device__ __forceinline__ 内联函数（无 launch_bounds，
继承调用核的 bound），仅 window 核带 __launch_bounds__(128, 8)。
本测试按现场等价原文锁：kh 定义行含 __forceinline__ 且无
launch_bounds，window 定义行含 __launch_bounds__(128, 8)。

运行: PYTHONDONTWRITEBYTECODE=1 python3 <本文件>
"""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src" / "attention_overhaul.hip"

KH_DEF = "__device__ __forceinline__ void ov_saw_skinny_fuse_merge_kh("
WIN_DEF = "__global__ void __launch_bounds__(128, 8) ov_saw_skinny_fuse_merge_window("
PREWARM_DEF = (
    'extern "C" __attribute__((visibility("default"))) '
    "void herd_musa_prewarm_qsa_done_cnt(void* stream) noexcept {"
)
BRANCH_ANCHOR = "if constexpr (FuseMode == QsaFuseMode::kFusedMulti)"
BRANCH_BODY_ANCHOR = "(void)done_cnt;\n        (void)slot;\n        return;"
GATE_ANCHOR = (
    'const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");\n'
    "        return v && v[0] == '1';"
)
FORBIDDEN = ("atomicAdd", "__shfl", "__ballot")


def extract_slice(src: str, start: int) -> str:
    """从 start 处的第一个 '{' 起做括号平衡，返回到匹配 '}' 为止的切片。"""
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    return ""


def find_slice(src: str, marker: str) -> str:
    idx = src.find(marker)
    if idx < 0:
        return ""
    return extract_slice(src, idx)


def delete_slice(src: str, marker: str) -> str:
    idx = src.find(marker)
    if idx < 0:
        return src
    sl = extract_slice(src, idx)
    return src[:idx] + src[idx + len(sl) :]


def strip_line_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        cut = line.find("//")
        if cut >= 0:
            line = line[:cut]
        out.append(line)
    return "\n".join(out)


def evaluate(src: str) -> list[str]:
    """返回失败项名列表；live 源码上必须为空。每个变异体替换后必须非空。"""
    fails: list[str] = []

    # R1: kFusedMulti 分支只写 rec 并 return，不得再有 done_cnt 原子末班车。
    branch = find_slice(src, BRANCH_ANCHOR)
    if not branch:
        fails.append("R1_branch_missing")
    else:
        if "(void)done_cnt;" not in branch:
            fails.append("R1_branch_no_done_cnt_void")
        if "return;" not in branch:
            fails.append("R1_branch_no_return")
        if "atomicAdd" in branch:
            fails.append("R1_branch_has_atomicAdd")
        if "done_cnt[" in branch:
            fails.append("R1_branch_indexes_done_cnt")
    if "atomicAdd(&done_cnt" in src or "atomicAdd(done_cnt" in src:
        fails.append("R1_global_done_cnt_atomic")

    # R2: 两合并核定义行原文 + launch_bounds 现场等价形 + 体内三禁计数为 0。
    if KH_DEF not in src:
        fails.append("R2_kh_def_missing")
    if WIN_DEF not in src:
        fails.append("R2_window_def_or_bounds_missing")
    kh = find_slice(src, KH_DEF)
    if kh:
        for bad in FORBIDDEN:
            if bad in kh:
                fails.append(f"R2_kh_body_has_{bad}")
        if "__launch_bounds__" in kh:
            fails.append("R2_kh_unexpected_launch_bounds")
        if "float smem_v[2][256];" not in kh:
            fails.append("R2_kh_smem_union_not_2048B")
        if "static_assert(sizeof(smem_u) == sizeof(smem_u.smem_v)" not in kh:
            fails.append("R2_kh_smem_alias_assert_missing")
        if "<= 3072u" not in kh:
            fails.append("R2_kh_smem_cliff_assert_missing")
    else:
        fails.append("R2_kh_slice_empty")
    win = find_slice(src, WIN_DEF)
    if win:
        for bad in FORBIDDEN:
            if bad in win:
                fails.append(f"R2_window_body_has_{bad}")
        if "ov_saw_skinny_fuse_merge_kh(" not in win:
            fails.append("R2_window_no_kh_call")
    elif WIN_DEF in src:
        fails.append("R2_window_slice_empty")

    # R3: 预热符号保留且体为 no-op（剥注释后仅 (void)stream;）。
    pre = find_slice(src, PREWARM_DEF)
    if not pre:
        fails.append("R3_prewarm_symbol_missing")
    else:
        body = strip_line_comments(pre)
        body = body[body.index("{") + 1 : body.rindex("}")].strip()
        if body != "(void)stream;":
            fails.append("R3_prewarm_not_noop")
        if "hipMalloc" in pre or "ov_musa_qsa_done_cnt(" in pre:
            fails.append("R3_prewarm_allocates")

    # R4: 门控原文（仅 "1" 为真；非法值现场为静默 OFF，不 abort，见 docstring）。
    gate = find_slice(src, "static inline bool ov_musa_qsa_fuse_merge_enabled()")
    if not gate:
        fails.append("R4_gate_fn_missing")
    else:
        if 'std::getenv("HERD_MUSA_QSA_FUSE_MERGE")' not in gate:
            fails.append("R4_gate_env_missing")
        if "return v && v[0] == '1';" not in gate:
            fails.append("R4_gate_not_only_1")
        if "return true" in gate:
            fails.append("R4_gate_default_on")
        if "std::abort" in gate:
            fails.append("R4_gate_abort_mode_changed")

    # R5: 两段式接线锚（窗口与单 token 两处发射点至少其一，用总数锁）。
    if src.count("ov_saw_skinny_fuse_merge_window<<<") < 1:
        fails.append("R5_merge_launch_missing")

    return fails


def mutants(src: str):
    """产出 (名称, 变异源码, 期望失败项下限)。每例先断言替换确实生效防空转。"""
    out = []

    m1 = src.replace(
        BRANCH_BODY_ANCHOR,
        "(void)done_cnt;\n        atomicAdd(&done_cnt[slot], 1u);\n        (void)slot;\n        return;",
        1,
    )
    assert m1 != src, "M1 替换未生效（锚失效）"
    out.append(("M1_branch_atomic_readded", m1, 1))

    m2 = delete_slice(src, WIN_DEF)
    assert m2 != src, "M2 删除未生效"
    out.append(("M2_delete_window_kernel", m2, 1))

    m3 = src.replace(
        "__launch_bounds__(128, 8) ov_saw_skinny_fuse_merge_window",
        "__launch_bounds__(128, 4) ov_saw_skinny_fuse_merge_window",
        1,
    )
    assert m3 != src, "M3 替换未生效（锚失效）"
    out.append(("M3_launch_bounds_changed", m3, 1))

    m4 = delete_slice(src, PREWARM_DEF)
    assert m4 != src, "M4 删除未生效"
    out.append(("M4_delete_prewarm_symbol", m4, 1))

    # 剥离负例：两合并核全删后评估器须红且至少两项失败（非空转）。
    m5 = delete_slice(delete_slice(src, WIN_DEF), KH_DEF)
    assert m5 != src, "M5 删除未生效"
    out.append(("M5_strip_both_kernels", m5, 2))

    m6 = src.replace(
        GATE_ANCHOR,
        'const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");\n'
        "        return v && v[0] == '0';",
        1,
    )
    assert m6 != src, "M6 替换未生效（锚失效）"
    out.append(("M6_gate_flip", m6, 1))

    m7 = src.replace(
        "(void)stream;  // No-op now: two-stage merge allocates no arrival pool;"
        " symbol kept for callers.",
        "(void)hipMalloc(nullptr, 0);  // No-op now: two-stage merge allocates no arrival pool;"
        " symbol kept for callers.",
        1,
    )
    assert m7 != src, "M7 替换未生效（锚失效）"
    out.append(("M7_prewarm_allocates", m7, 1))

    m8 = src.replace("float smem_v[2][256];", "float smem_v[2][384];", 1)
    assert m8 != src, "M8 替换未生效（锚失效）"
    out.append(("M8_smem_union_grown", m8, 1))

    return out


def main() -> int:
    src = SRC.read_text(encoding="utf-8")
    live = evaluate(src)
    if live:
        print(f"FAIL live-source contract violated: {live}")
        return 1
    print("live: evaluate() == [] OK")

    killed = 0
    total = 0
    for name, msrc, min_fails in mutants(src):
        total += 1
        got = evaluate(msrc)
        ok = len(got) >= min_fails
        status = "KILLED" if ok else "SURVIVED"
        print(f"{status} {name}: fails={got}")
        if ok:
            killed += 1

    # 剥离负例专断言：失败项须具名指向两核缺失，证明评估器不是恒红/恒绿空转。
    strip_fails = evaluate(delete_slice(delete_slice(src, WIN_DEF), KH_DEF))
    assert any("kh" in f for f in strip_fails), strip_fails
    assert any("window" in f for f in strip_fails), strip_fails
    print(f"strip-negative OK: {strip_fails}")

    if killed != total:
        print(f"FAIL mutants killed {killed}/{total}")
        return 1
    print(
        f"PASS qsa_fuse_merge_twostage contract: live green, mutants killed {killed}/{total}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
