#!/usr/bin/env python3
"""Wave X43 RED contract: HERD_MUSA_LMHEAD_FUSED_ARGMAX fail-closed + likeliest fallback lock.

背景锚复核结论（2026-12-17 现场以符号为准，推翻任务背景三猜想）:
  * 开关不是"不存在": `musa_lmhead_fused_argmax_enabled()` 已在
    features/grouped-moe/src/seams.cpp:5774 解析 `HERD_MUSA_LMHEAD_FUSED_ARGMAX`
    (未设 -> true, 首字符 '0' -> false), 且被 20+ 处调用点门控。
  * 回退不是"不可达": PP 尾巴 `sym_pp_gpu1_tail_logits` (seams.cpp:6140) 在融合
    分支未命中时走 `e1->lin(...)` (:6196) + `e1->finish_logits(lg,n)` (:6197) +
    `gm::likeliest_rows_musa(...)` (:6198) / upstream `likeliest_rows(...)` (:6200);
    ND(!picks) 臂在 :6218+ 同样 lin+finish_logits 后整表 D2H。
    TP2 单流臂 `want_fast_picks` (:7983/:8922 等) 亦以本开关门控, 关时
    `musa_most_likely` (:5867) 回落 `original_most_likely`。
    batch-copy-draft/src/seams.cpp 无 likeliest 本地实现, 经
    `e.eval_picks()`/`e.step_picks()`/`e.picked()` 消费上游 picks, 回退由本文件保证。
  * `UNIT` / `fast_picks_unit_custody` 在 features/grouped-moe/src 全仓不存在
    (grep 0 命中), 非"未解弱符号"缺口。
  * 真红因分类: 非法值 fail-open —— 现实现 `return !(v && v[0] == '0')` 使
    "00"/"2"/"bogus" 全部静默当"开", 与本仓 fail-closed 铁律 (未知值具名拒绝+abort)
    相悖; 且 "" 空串语义未钉。本测试即为该红因的合同, 开发落地前保持红是预期。

Ordered requirements (N=6) + CCT axes:
  轴1 env 值 {未设, "", "0", "1", "00", "2", "bogus"} x 轴2 路由臂
  {PP 融合尾巴, PP likeliest 回退, ND 整表, TP2 fast_picks, blk.40 draft fused}。
  R1_ENV_EXISTS        env 解析函数存在且读 HERD_MUSA_LMHEAD_FUSED_ARGMAX。
  R2_ENV_SEMANTICS     未设/"" -> 开, "0" -> 关, "1" -> 开 (静态+进程探针双证)。
  R3_FUSED_GATE        融合调用点被 enabled() 门控 (尾巴 &&is_qwen4/!dump, draft 守卫 return false)。
  R4_LIKELIEST_FALLBACK 尾巴函数内 lin -> finish_logits -> likeliest_rows_musa -> likeliest_rows 顺序完整可达。
  R5_INVALID_FAILCLOSED 非法值 ("00"/"2"/"bogus"/"0x") 必须 stderr 具名 + std::abort() (当前红)。
  R6_NO_UNIT_DANGLE    seams.cpp 无 UNIT / fast_picks_unit_custody 悬挂引用。
  MUTATION             4 变异体 (删目标函数内 abort (全文首 abort 在 seams.cpp:126 无关区段, 须切片定位) /
                       翻默认'0'->'1' / 删 likeliest 回退调 / 删融合门控) 各须被精确规则 ID 杀死。

尾行约定: 全部通过打印 `PASS ...`; 未达标具名打印 `FAILED: <规则ID> ...` 并以 1 退出。
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_LMHEAD_FUSED_ARGMAX"
FN = "musa_lmhead_fused_argmax_enabled"


def strip_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt); i += 2; continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt); i += 2; continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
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


def slice_fn(src: str, name: str):
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        return None, None, None
    brace = src.find("{", m.end())
    if brace == -1:
        return None, None, None
    depth, i, n = 0, brace, len(src)
    in_str = in_chr = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\":
                i += 2; continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\":
                i += 2; continue
            if ch == "'":
                in_chr = False
        elif ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                t_start = src.rfind("\n", 0, m.start()) + 1
                return src[t_start:brace], src[t_start:i + 1], src[brace + 1:i]
        i += 1
    return None, None, None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def audit(seams_clean: str):
    errs = []

    def add(code, msg):
        errs.append((code, msg))

    # ---- R1/R2/R5: env 解析函数 ----
    _, env_full, env_body = slice_fn(seams_clean, FN)
    if env_full is None or f'std::getenv("{ENV_NAME}")' not in env_full and f'getenv("{ENV_NAME}")' not in env_full:
        add("R1_ENV_EXISTS", f"{FN} missing or does not read {ENV_NAME}")
        en = ""
    else:
        en = norm(env_full)
    if en:
        compact = en.replace(" ", "")
        form_a = "!(v&&v[0]=='0')" in compact or "!(v&&v[0]==0x30)" in compact or \
            ("v[0]=='0'" in compact and "return!(v&&" in compact.replace(" ", ""))
        form_b = bool(re.search(
            r"v\[0\]==''0''\s*&&\s*v\[1\]==''\\0''\s*\)\s*return\s+false|"
            r"v\[0\]==''0''\s*&&\s*!v\[1\]\s*\)\s*return\s+false", compact))
        if not (form_a or form_b):
            add("R2_ENV_SEMANTICS", "env fn must encode: unset/empty->on, exact \"0\"->off")
        if re.search(r"return\s+false\s*;\s*\}\s*\(\s*\)", en) and not form_b:
            add("R2_ENV_SEMANTICS", "env fn must not default OFF for unset/empty")
        # R5 (当前红): 非法值必须具名 stderr + abort
        if not re.search(r"\babort\s*\(\s*\)", en):
            add("R5_INVALID_FAILCLOSED",
                f"{FN} must std::abort() on invalid {ENV_NAME} value (\"00\"/\"2\"/\"bogus\" currently fail-open as ON)")
        elif "stderr" not in en or ENV_NAME not in en.split("stderr", 1)[-1]:
            add("R5_INVALID_FAILCLOSED", f"{FN} abort message must name {ENV_NAME} on stderr")

    # ---- R3: 融合门控 ----
    sites = len(re.findall(rf"\b{FN}\s*\(\s*\)", seams_clean))
    if sites < 9:  # 定义 1 处 + 调用点须 >=8 (尾巴/TP2 fast_picks/draft 多臂)
        add("R3_FUSED_GATE", f"{FN}() call sites too few ({sites}), fused arms must all be gated")
    if not re.search(rf"{FN}\s*\(\s*\)\s*&&\s*is_qwen4", seams_clean):
        add("R3_FUSED_GATE", "PP tail fused arm must gate on enabled() && is_qwen4")
    if not re.search(rf"!\s*{FN}\s*\(\s*\)[^\n;]*return\s+false", seams_clean):
        add("R3_FUSED_GATE", "blk.40 draft fused arm must early-return false when disabled")

    # ---- R4: likeliest 回退在尾巴函数内顺序完整 ----
    _, tail_full, _ = slice_fn(seams_clean, "sym_pp_gpu1_tail_logits")
    if tail_full is None:
        add("R4_LIKELIEST_FALLBACK", "sym_pp_gpu1_tail_logits missing")
    else:
        tn = norm(tail_full)
        marks = [tn.find(p) for p in (
            "e1->lin(e1->output_", "e1->finish_logits(lg, n)",
            "gm::likeliest_rows_musa(lg", "\nlikeliest_rows(lg", "likeliest_rows(lg, e1->n_vocab_")]
        # upstream likeliest_rows 调用在 likeliest_rows_musa 之后
        p_lin = tn.find("e1->lin(e1->output_")
        p_fin = tn.find("e1->finish_logits(lg, n)")
        p_musa = tn.find("gm::likeliest_rows_musa(lg")
        p_up = tn.find("likeliest_rows(lg, e1->n_vocab_")
        if not (0 <= p_lin < p_fin < p_musa < p_up):
            add("R4_LIKELIEST_FALLBACK",
                "tail must keep lin -> finish_logits -> likeliest_rows_musa -> likeliest_rows order "
                f"(got lin={p_lin} fin={p_fin} musa={p_musa} up={p_up})")
        if "imma_u3_lmhead_argmax" not in tn:
            add("R4_LIKELIEST_FALLBACK", "tail fused arm (imma_u3_lmhead_argmax) missing")
        if f"{FN}() && is_qwen4" not in tn:
            add("R3_FUSED_GATE", "tail fused arm must gate on enabled() && is_qwen4")

    # ---- R6: 无悬挂 UNIT ----
    if re.search(r"\bfast_picks_unit_custody\b", seams_clean):
        add("R6_NO_UNIT_DANGLE", "seams.cpp references undefined fast_picks_unit_custody")
    if re.search(r"(?<![A-Za-z0-9_])UNIT(?![A-Za-z0-9_])", seams_clean):
        add("R6_NO_UNIT_DANGLE", "seams.cpp contains dangling bare UNIT token")

    return errs


PROBE_TMPL = r'''
#include <cstdio>
#include <cstdlib>
@FN@

int main() {
    std::printf("on=%d\n", musa_lmhead_fused_argmax_enabled() ? 1 : 0);
    return 0;
}
'''


def probe_matrix(env_full: str):
    """进程级探针: 每值一个子进程 (静态初始化只跑一次)。返回 errs。"""
    errs = []
    src = PROBE_TMPL.replace("@FN@", env_full)
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "probe"
        cxx = subprocess.run(
            ["c++", "-std=c++20", "-O1", "-x", "c++", "-", "-o", str(exe)],
            input=src, text=True, capture_output=True, timeout=120)
        if cxx.returncode != 0:
            return [("R2_ENV_SEMANTICS", f"probe compile failed (env fn must stay self-contained): {cxx.stderr[:400]}")]
        # (values, expect_on, expect_abort)
        cases = [
            (None, True, False), ("", True, False), ("1", True, False),
            ("0", False, False),
            ("00", False, True), ("2", False, True), ("bogus", False, True), ("0x", False, True),
        ]
        for val, expect_on, expect_abort in cases:
            env = dict(os.environ)
            env.pop(ENV_NAME, None)
            if val is not None:
                env[ENV_NAME] = val
            r = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=30)
            tag = "R5_INVALID_FAILCLOSED" if expect_abort else "R2_ENV_SEMANTICS"
            if expect_abort:
                aborted = r.returncode in (-6, 134) or "Abort" in r.stderr or "abort" in r.stderr.lower()
                named = ENV_NAME in r.stderr
                if not (aborted and named):
                    errs.append((tag, f"{ENV_NAME}={val!r}: expected named stderr+abort, "
                                      f"got rc={r.returncode} stdout={r.stdout.strip()!r} stderr={r.stderr.strip()[:160]!r}"))
            else:
                got_on = r.stdout.strip() == "on=1"
                if r.returncode != 0 or got_on != expect_on:
                    errs.append((tag, f"{ENV_NAME}={val!r}: expected on={int(expect_on)}, "
                                      f"got rc={r.returncode} stdout={r.stdout.strip()!r} stderr={r.stderr.strip()[:160]!r}"))
    return errs


def mutants(seams_clean: str):
    """4 变异体: 每体须被精确规则 ID 杀死。返回 (killed_ids, errs)。"""
    killed, errs = [], []

    def run(tag, mut, expect_id):
        ids = {c for c, _ in audit(mut)}
        if expect_id in ids:
            killed.append(tag)
        else:
            errs.append(("MUTATION", f"{tag} survived: expected rule {expect_id}, audit ids={sorted(ids)}"))

    # M1: 删目标函数内 abort (全文首 abort 在 seams.cpp:126 无关区段, 全文 count=1 会删错位使变异存活;
    #     须切片定位目标函数后在切片内删, 保留同行 fprintf 仅删 abort 调用 -> 具名报错后回落变异)。
    _, env_full_m1, _ = slice_fn(seams_clean, FN)
    if env_full_m1 is None or not re.search(r"\babort\s*\(\s*\)", env_full_m1):
        # 切片内无 abort: 审计本身已红 R5 -> 视为已杀
        if any(c == "R5_INVALID_FAILCLOSED" for c, _ in audit(seams_clean)):
            killed.append("M1_DELETE_ABORT")
        else:
            errs.append(("MUTATION", "M1_DELETE_ABORT: no abort anchor in target fn and audit unexpectedly green"))
    else:
        mut_slice = re.sub(r"(?:std::)?\babort\s*\(\s*\)\s*;", "", env_full_m1, count=1)
        pos = seams_clean.find(env_full_m1)
        if pos < 0:
            errs.append(("MUTATION", "M1_DELETE_ABORT: target fn slice not found in full text"))
        else:
            run("M1_DELETE_ABORT",
                seams_clean[:pos] + mut_slice + seams_clean[pos + len(env_full_m1):],
                "R5_INVALID_FAILCLOSED")

    # M2: 翻转关断字符 '0' -> '1' (缺省语义翻转) —— 只改目标函数域内首处
    # (fast_picks 开关在其之前有同形 v[0]=='0', 全局 replace 会错位)。
    start = seams_clean.find(f"bool {FN}(")
    if start >= 0 and "v[0] == '0'" in seams_clean[start:start + 400]:
        mut_sub = seams_clean[start:start + 400].replace("v[0] == '0'", "v[0] == '1'", 1)
        run("M2_FLIP_DEFAULT",
            seams_clean[:start] + mut_sub + seams_clean[start + 400:], "R2_ENV_SEMANTICS")
    else:
        errs.append(("MUTATION", "M2_FLIP_DEFAULT: anchor v[0]=='0' not found in target fn (update mutant)"))

    # M3: 删 upstream likeliest_rows 回退调用
    anchor = "likeliest_rows(lg, e1->n_vocab_, n, e1->d_picks_ + out_row_off, e1->st_);"
    if anchor in seams_clean:
        run("M3_DELETE_FALLBACK", seams_clean.replace(anchor, "/*mut*/;", 1), "R4_LIKELIEST_FALLBACK")
    else:
        errs.append(("MUTATION", "M3_DELETE_FALLBACK: likeliest_rows anchor not found"))

    # M4: 删融合门控 (尾巴两臂 enabled() && is_qwen4 -> is_qwen4, 全删)
    pat = f"{FN}() && is_qwen4"
    if pat in seams_clean:
        run("M4_DELETE_GATE", seams_clean.replace(pat, "is_qwen4"), "R3_FUSED_GATE")
    else:
        errs.append(("MUTATION", "M4_DELETE_GATE: enabled()&&is_qwen4 anchor not found"))

    return killed, errs


def main() -> int:
    if not SEAMS.exists():
        print(f"FAILED: R1_ENV_EXISTS seams.cpp not found: {SEAMS}")
        return 1
    seams_clean = strip_comments(SEAMS.read_text(encoding="utf-8", errors="replace"))
    errs = audit(seams_clean)

    _, env_full, _ = slice_fn(seams_clean, FN)
    probe_errs = probe_matrix(env_full) if env_full else [("R1_ENV_EXISTS", f"{FN} not extractable")]
    errs += probe_errs

    killed, mut_errs = mutants(seams_clean)
    errs += mut_errs

    if errs:
        seen = set()
        for code, msg in errs:
            if (code, msg) in seen:
                continue
            seen.add((code, msg))
            print(f"FAILED: {code} {msg}")
        print(f"FAILED: {len(seen)} rule(s) red; mutants killed={killed}")
        return 1
    print(f"PASS: HERD_MUSA_LMHEAD_FUSED_ARGMAX contract green (mutants killed={killed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
