#!/usr/bin/env python3
"""Adversarial contract tests for MUSA __activemask() cleanup and run_bgen warmup isolation."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def preprocess_conditional(text: str, defines: set[str]) -> str:
    """Evaluate #if/#elif/#else/#endif blocks for __CUDACC__/__HIPCC__/__MUSA_BUILD__."""
    out: list[str] = []
    # Stack entries: (parent_active, this_branch_active, any_branch_taken)
    stack: list[tuple[bool, bool, bool]] = []

    def eval_expr(expr: str) -> bool:
        e = expr.strip()
        # Strip inline comments
        e = re.sub(r"//.*", "", e)
        e = re.sub(r"/\*.*?\*/", "", e)
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if (m.group(1) or m.group(2)) in defines else "False",
            e,
        )
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        # Replace remaining known identifiers with True/False
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__"):
            e = re.sub(rf"\b{sym}\b", "True" if sym in defines else "False", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            # Unknown condition (e.g. __MUSA_ARCH__): keep active conservatively
            return True

    for line in text.splitlines():
        s = line.strip()
        parent_active = all(a for _, a, _ in stack)
        if s.startswith("#ifdef "):
            sym = s.split()[1]
            cond = sym in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#ifndef "):
            sym = s.split()[1]
            cond = sym not in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#if "):
            cond = eval_expr(s[4:])
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#elif "):
            p_act, _, taken = stack.pop()
            cond = (not taken) and eval_expr(s[6:])
            stack.append((p_act, p_act and cond, taken or cond))
        elif s.startswith("#else"):
            p_act, _, taken = stack.pop()
            stack.append((p_act, p_act and (not taken), True))
        elif s.startswith("#endif"):
            stack.pop()
        elif parent_active:
            out.append(line)
    require(not stack, "unbalanced preprocessor directives")
    return "\n".join(out)


def test_musa_activemask_audit() -> None:
    targets = [
        (
            ROOT / "features/leapquant-v3/src/cuda_compat.hpp",
            ("__shfl_xor", "__shfl_down", "__shfl"),
        ),
        (
            ROOT / "features/kv-runtime/include/herd_gpu/runtime.hpp",
            ("__shfl_xor", "__shfl_down", "__shfl"),
        ),
        (
            ROOT / "features/turboquant-kv/src/bfla_prefill.hip",
            ("__ballot_sync",),
        ),
    ]
    for path, symbols in targets:
        require(path.is_file(), f"missing target file: {path}")
        raw = path.read_text(encoding="utf-8")

        # 1. Under MUSA build (__CUDACC__ + __MUSA_BUILD__): ZERO __activemask() in non-comment code, all symbols use 0xffffffffu
        musa_text = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__"})
        musa_code = re.sub(r"/\*.*?\*/", "", musa_text, flags=re.S)
        musa_code = re.sub(r"//.*", "", musa_code)
        require("__activemask" not in musa_code,
                f"MUSA build branch of {path} still contains __activemask()!")
        for sym in symbols:
            lines = [l for l in musa_text.splitlines() if sym in l and not l.strip().startswith("//")]
            require(lines, f"MUSA build branch of {path} missing {sym}")
            require(any("0xffffffffu" in l or "0xffffffff" in l for l in lines),
                    f"MUSA build branch of {path} {sym} does not use 0xffffffffu: {lines}")

        # 2. Under pure CUDA build (__CUDACC__ without __MUSA_BUILD__): original __activemask() preserved
        cuda_text = preprocess_conditional(raw, {"__CUDACC__"})
        for sym in symbols:
            lines = [l for l in cuda_text.splitlines() if sym in l and not l.strip().startswith("//")]
            require(any("__activemask()" in l for l in lines),
                    f"pure CUDA branch of {path} lost __activemask() for {sym}: {lines}")
    print("PASS: MUSA __activemask() static/conditional preprocessor audit (3/3 files)")


def load_matrix_module():
    path = ROOT / "features/grouped-moe/tests/cross_model_matrix_test.py"
    spec = importlib.util.spec_from_file_location("cross_model_matrix_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cross_model_matrix_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def make_mock_exe(tmpdir: Path, name: str, script_body: str) -> Path:
    exe = tmpdir / name
    exe.write_text("#!/usr/bin/env python3\n" + script_body, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def test_run_bgen_warmup_contracts() -> None:
    m = load_matrix_module()
    fake_model = m.models()[0]
    pa = tuple(range(16, 48))
    pb = tuple(range(48, 80))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # Case 1: warmup=True isolates cold-start timings & tokens while preserving full stderr trace
        mock1 = make_mock_exe(tmp, "mock_warmup_ok.py", """
import sys
print("READY 2048 stop", flush=True)
sys.stderr.write("[herd] init_trace=ok\\n"); sys.stderr.flush()
round_idx = 0
pending_bgen = []
for line in sys.stdin:
    s = line.strip()
    if s == "QUIT":
        break
    if s.startswith("BCO "):
        continue
    if s.startswith("BGEN "):
        parts = s.split()
        slot = int(parts[1])
        n_new = int(parts[2])
        toks_str = parts[-1]
        pending_bgen.append((slot, n_new, toks_str))
        if len(pending_bgen) == 2:
            round_idx += 1
            if round_idx == 1:
                # Warmup round: deliberately poisoned timings & tokens
                sys.stderr.write("[herd] warmup_round_seen\\n"); sys.stderr.flush()
                assert all(n <= 2 for _, n, _ in pending_bgen), f"warmup max_new too large: {pending_bgen}"
                warm_firsts = [t.split(",")[0] for _, _, t in pending_bgen]
                print("DONE 1 32 9999.0 1.6 length", flush=True)
                print("DONE 1 32 0.0 0.0 length", flush=True)
                print("T 901", flush=True)
                print("BADM 0 1", flush=True)
                print("T 902", flush=True)
                print("BADM 1 1", flush=True)
                print("BT 0 903", flush=True)
                print("BT 1 904", flush=True)
                print("BDONE 0 2 length 8888.0", flush=True)
                print("BDONE 1 2 length 7777.0", flush=True)
            else:
                # Timed round: must NOT share leading token with warmup round (prevents prefix cache hit)
                timed_firsts = [t.split(",")[0] for _, _, t in pending_bgen]
                assert all(w != t for w, t in zip(warm_firsts, timed_firsts)), (
                    f"warmup shared leading token with timed round: {warm_firsts} vs {timed_firsts}"
                )
                sys.stderr.write("[herd] timed_round_seen\\n"); sys.stderr.flush()
                print("DONE 1 32 100.0 1.6 length", flush=True)
                print("DONE 1 32 0.0 0.0 length", flush=True)
                print("T 11", flush=True)
                print("BADM 0 1", flush=True)
                print("T 12", flush=True)
                print("BADM 1 1", flush=True)
                for step in range(3):
                    print(f"BT 0 {20 + step}", flush=True)
                    print(f"BT 1 {30 + step}", flush=True)
                print("BDONE 0 4 length 200.0", flush=True)
                print("BDONE 1 4 length 190.0", flush=True)
            pending_bgen.clear()
""")
        res = m.run_bgen(mock1, fake_model, "none", pa, pb, max_new=4, batch=2, warmup=True)
        toks = m.parse_bgen(res.stdout, expected=4, batch=2)
        require(toks == {0: [11, 20, 21, 22], 1: [12, 30, 31, 32]},
                f"warmup tokens leaked into timed output: {toks}")
        p_ms, b_ms = m.parse_bgen_metrics(res.stdout, batch=2)
        require(abs(p_ms - 100.0) < 1e-6 and abs(b_ms - 200.0) < 1e-6,
                f"warmup timings polluted timed metrics: {(p_ms, b_ms)}")
        require("init_trace=ok" in res.stderr and "warmup_round_seen" in res.stderr and "timed_round_seen" in res.stderr,
                f"stderr trace truncated across warmup: {res.stderr!r}")

        # Case 2: Non-coalesced timed round + batch=4 with warmup=True
        mock2 = make_mock_exe(tmp, "mock_b4.py", """
import sys
print("READY 2048 stop", flush=True)
round_idx = 0
pending = []
for line in sys.stdin:
    s = line.strip()
    if s == "QUIT": break
    if s.startswith("BGEN "):
        parts = s.split()
        pending.append((int(parts[1]), int(parts[2])))
        if len(pending) == 4:
            round_idx += 1
            if round_idx == 1:
                print("DONE 1 32 5000.0 1.0 length", flush=True)
                for sl in range(4):
                    print(f"T {800+sl}\\nBADM {sl} 1\\nBT {sl} {810+sl}\\nBDONE {sl} 2 length 4000.0", flush=True)
            else:
                for sl in range(4):
                    print(f"DONE 1 32 {100.0 + sl*10:.1f} 1.0 length", flush=True)
                for sl in range(4):
                    print(f"T {100+sl}\\nBADM {sl} 1\\nBT {sl} {200+sl}\\nBT {sl} {300+sl}\\nBDONE {sl} 3 length {600.0 - sl*100:.1f}", flush=True)
            pending.clear()
""")
        res2 = m.run_bgen(mock2, fake_model, "none", pa, pb, max_new=3, batch=4, warmup=True)
        toks2 = m.parse_bgen(res2.stdout, expected=3, batch=4)
        require(toks2[3] == [103, 203, 303], f"batch=4 timed tokens mismatch: {toks2}")
        p2, b2 = m.parse_bgen_metrics(res2.stdout, batch=4)
        # sum DONE = 100+110+120+130 = 460; net decode: s0=600-(110+120+130)=240, s1=500-(120+130)=250, s2=400-130=270, s3=300 -> max=300
        require(abs(p2 - 460.0) < 1e-6 and abs(b2 - 300.0) < 1e-6,
                f"batch=4 non-coalesced warmup metrics mismatch: {(p2, b2)}")

        # Case 3: Default warmup=False sends ONLY 1 round
        mock3 = make_mock_exe(tmp, "mock_nowarm.py", """
import sys
print("READY 2048 stop", flush=True)
rounds = 0
pending = 0
for line in sys.stdin:
    s = line.strip()
    if s == "QUIT": break
    if s.startswith("BGEN "):
        pending += 1
        if pending == 2:
            rounds += 1
            if rounds > 1:
                sys.stderr.write("UNEXPECTED_SECOND_ROUND\\n")
                sys.exit(42)
            print("DONE 1 32 50.0 1.0 length", flush=True)
            print("DONE 1 32 0.0 0.0 length", flush=True)
            print("T 1\\nBADM 0 1\\nT 2\\nBADM 1 1\\nBT 0 3\\nBT 1 4\\nBDONE 0 2 length 40.0\\nBDONE 1 2 length 35.0", flush=True)
            pending = 0
""")
        res3 = m.run_bgen(mock3, fake_model, "none", pa, pb, max_new=2, batch=2)
        require(m.parse_bgen(res3.stdout, expected=2, batch=2) == {0: [1, 3], 1: [2, 4]},
                "warmup=False compatibility broken")

        # Case 4a: Warmup engine ERR fails closed
        mock4a = make_mock_exe(tmp, "mock_warm_err.py", """
import sys
print("READY 2048 stop", flush=True)
for line in sys.stdin:
    if line.startswith("BGEN "):
        print("ERR out of memory during warmup", flush=True)
        break
""")
        failed = False
        try:
            m.run_bgen(mock4a, fake_model, "none", pa, pb, max_new=4, batch=2, warmup=True)
        except m.CheckError:
            failed = True
        require(failed, "run_bgen(warmup=True) did not fail-closed on warmup ERR!")

        # Case 4b: Warmup premature exit fails closed
        mock4b = make_mock_exe(tmp, "mock_warm_crash.py", """
import sys
print("READY 2048 stop", flush=True)
for line in sys.stdin:
    if line.startswith("BGEN "):
        sys.stderr.write("simulated crash\\n")
        sys.exit(139)
""")
        failed = False
        try:
            m.run_bgen(mock4b, fake_model, "none", pa, pb, max_new=4, batch=2, warmup=True)
        except m.CheckError:
            failed = True
        require(failed, "run_bgen(warmup=True) did not fail-closed on warmup crash!")

    print("PASS: run_bgen(warmup=True/False) isolation & fail-closed contracts (5/5 cases)")


if __name__ == "__main__":
    test_musa_activemask_audit()
    test_run_bgen_warmup_contracts()
    print("ALL MUSA SHUFFLE AND BGEN WARMUP AUDIT TESTS PASSED")
