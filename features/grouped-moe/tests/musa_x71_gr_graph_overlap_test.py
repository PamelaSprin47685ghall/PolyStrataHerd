#!/usr/bin/env python3
"""Wave X71 (Item 2b) local unit test for 2xGR Graph horizontal overlap schedule."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from subprocess import run as run_cmd

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
ENV_NAME = "HERD_MUSA_GR_GRAPH_OVERLAP"

STAGES = (
    "imma_gr_prep_norm_quant_kernel",
    "imma_gr_down_prequant_rN_kernel",
    "imma_gr_finish_lo_quant_kernel",
    "imma_gr_up_gate_mean_128cta_rN_kernel",
)

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src

def extract_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx >= 0, f"missing marker: {marker}"
    brace = text.find("{", idx)
    assert brace >= 0, f"missing '{{' after {marker}"
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                if end < len(text) and text[end] == ";":
                    end += 1
                return text[idx:end]
    raise AssertionError(f"unmatched brace for {marker}")

def test_source_invariants() -> None:
    hip = HIP.read_text(encoding="utf-8")
    hpp = HPP.read_text(encoding="utf-8")
    hip_nc = strip_comments(hip)
    hpp_nc = strip_comments(hpp)

    assert "imma_gr_graph_overlap_enabled()" in hpp_nc
    assert "struct ImmaGrOverlapSchedule" in hpp_nc
    assert "imma_gr_build_overlap_schedule(" in hpp_nc
    assert "imma_gr_dispatch_overlap_schedule(" in hpp_nc
    assert ENV_NAME in hip_nc

    assert "invalid URL" not in hip
    assert "google.com" not in hip
    assert "invalid URL" not in hpp
    assert "google.com" not in hpp

    # Verify 4 distinct kernel definitions exist (no register-file merge)
    for kname in STAGES:
        assert kname in hpp_nc, f"stage missing in header schedule: {kname}"
        assert re.search(
            rf"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?{re.escape(kname)}\s*\(",
            hip_nc,
        ), (
            f"distinct __global__ kernel missing for {kname}"
        )

    env_fn = extract_block(hip_nc, "bool imma_gr_graph_overlap_enabled()")
    assert "std::fprintf(stderr" in env_fn
    assert "std::abort()" in env_fn

    build_fn = extract_block(hip_nc, "ImmaGrOverlapSchedule imma_gr_build_overlap_schedule(")
    disp_fn = extract_block(hip_nc, "bool imma_gr_dispatch_overlap_schedule(")
    combined = env_fn + "\n" + build_fn + "\n" + disp_fn

    assert not re.search(r"\batomic[A-Z]\w*", combined), "overlap helpers must be 0-atomic"
    assert "cudaEventRecord" in disp_fn
    assert "cudaStreamWaitEvent" in disp_fn

def test_env_and_schedule_runtime() -> None:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ required to run overlap schedule tests"
    hip_nc = strip_comments(HIP.read_text(encoding="utf-8"))
    hpp_nc = strip_comments(HPP.read_text(encoding="utf-8"))

    sched_decl = extract_block(hpp_nc, "struct ImmaGrOverlapSchedule")
    env_fn = extract_block(hip_nc, "bool imma_gr_graph_overlap_enabled()")
    build_fn = extract_block(hip_nc, "ImmaGrOverlapSchedule imma_gr_build_overlap_schedule(")
    disp_fn = extract_block(hip_nc, "bool imma_gr_dispatch_overlap_schedule(")

    harness = f"""
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef void* cudaStream_t;
typedef void* cudaEvent_t;

struct TraceEntry {{
    const char* op;
    void* target;
    void* arg;
}};

static std::vector<TraceEntry> g_trace;

static void cudaEventRecord(cudaEvent_t ev, cudaStream_t st) {{
    g_trace.push_back({{"event_record", st, ev}});
}}

static void cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned int) {{
    g_trace.push_back({{"wait_event", st, ev}});
}}

{sched_decl}
typedef void (*ImmaGrStageFn)(void* stream, void* ctx);
{env_fn}
{build_fn}
{disp_fn}

static void fn_prep(void* s, void*)   {{ g_trace.push_back({{"prep", s, nullptr}}); }}
static void fn_down(void* s, void*)   {{ g_trace.push_back({{"down", s, nullptr}}); }}
static void fn_finish(void* s, void*) {{ g_trace.push_back({{"finish", s, nullptr}}); }}
static void fn_up(void* s, void*)     {{ g_trace.push_back({{"up", s, nullptr}}); }}
static void fn_side(void* s, void*)   {{ g_trace.push_back({{"side", s, nullptr}}); }}

static int find_op(const char* op) {{
    for (int i = 0; i < (int)g_trace.size(); ++i) {{
        if (std::strcmp(g_trace[i].op, op) == 0) return i;
    }}
    return -1;
}}

int main(int argc, char** argv) {{
    const bool env_only = (argc > 1 && std::strcmp(argv[1], "env") == 0);
    bool en = imma_gr_graph_overlap_enabled();
    if (env_only) {{
        std::printf("%d\\n", en ? 1 : 0);
        return 0;
    }}

    int m_tok = 1, a_tok = 2, f_tok = 3, j_tok = 4;
    void* ms = &m_tok;
    void* as = &a_tok;
    void* fe = &f_tok;
    void* je = &j_tok;

    // 1. Null-handle and aliasing fail-closed safety
    auto s_null_aux = imma_gr_build_overlap_schedule(ms, nullptr, fe, je);
    assert(!s_null_aux.use_aux_overlap && s_null_aux.serial_fallback);
    auto s_null_fe = imma_gr_build_overlap_schedule(ms, as, nullptr, je);
    assert(!s_null_fe.use_aux_overlap && s_null_fe.serial_fallback);
    auto s_null_je = imma_gr_build_overlap_schedule(ms, as, fe, nullptr);
    assert(!s_null_je.use_aux_overlap && s_null_je.serial_fallback);
    auto s_same_s = imma_gr_build_overlap_schedule(ms, ms, fe, je);
    assert(!s_same_s.use_aux_overlap && s_same_s.serial_fallback);
    auto s_same_e = imma_gr_build_overlap_schedule(ms, as, fe, fe);
    assert(!s_same_e.use_aux_overlap && s_same_e.serial_fallback);

    // 2. Dispatch returns false on missing required handles/fns
    auto s_null_main = imma_gr_build_overlap_schedule(nullptr, as, fe, je);
    assert(!imma_gr_dispatch_overlap_schedule(s_null_main, fn_prep, fn_down, fn_finish, fn_up, fn_side, nullptr));
    assert(!imma_gr_dispatch_overlap_schedule(s_null_aux, nullptr, fn_down, fn_finish, fn_up, fn_side, nullptr));

    // 3. Full schedule check
    auto sched = imma_gr_build_overlap_schedule(ms, as, fe, je);
    assert(std::strcmp(sched.stages[0], "imma_gr_prep_norm_quant_kernel") == 0);
    assert(std::strcmp(sched.stages[1], "imma_gr_down_prequant_rN_kernel") == 0);
    assert(std::strcmp(sched.stages[2], "imma_gr_finish_lo_quant_kernel") == 0);
    assert(std::strcmp(sched.stages[3], "imma_gr_up_gate_mean_128cta_rN_kernel") == 0);

    g_trace.clear();
    assert(imma_gr_dispatch_overlap_schedule(sched, fn_prep, fn_down, fn_finish, fn_up, fn_side, nullptr));

    int i_prep = find_op("prep");
    int i_down = find_op("down");
    int i_finish = find_op("finish");
    int i_up = find_op("up");
    int i_side = find_op("side");
    assert(i_prep >= 0 && i_down > i_prep && i_finish > i_down && i_up > i_finish);
    assert(i_side >= 0);

    if (en) {{
        assert(sched.use_aux_overlap && !sched.serial_fallback);
        assert(g_trace[i_side].target == as);
        assert(g_trace[i_prep].target == ms && g_trace[i_down].target == ms &&
               g_trace[i_finish].target == ms && g_trace[i_up].target == ms);

        int i_fork_rec = -1, i_fork_wait = -1, i_join_rec = -1, i_join_wait = -1;
        for (int i = 0; i < (int)g_trace.size(); ++i) {{
            if (std::strcmp(g_trace[i].op, "event_record") == 0 && g_trace[i].arg == fe && g_trace[i].target == ms) i_fork_rec = i;
            if (std::strcmp(g_trace[i].op, "wait_event") == 0 && g_trace[i].arg == fe && g_trace[i].target == as) i_fork_wait = i;
            if (std::strcmp(g_trace[i].op, "event_record") == 0 && g_trace[i].arg == je && g_trace[i].target == as) i_join_rec = i;
            if (std::strcmp(g_trace[i].op, "wait_event") == 0 && g_trace[i].arg == je && g_trace[i].target == ms) i_join_wait = i;
        }}
        assert(i_fork_rec >= 0 && i_fork_wait > i_fork_rec && i_side > i_fork_wait);
        assert(i_join_rec > i_side && i_join_wait > i_join_rec && i_up > i_join_wait);
    }} else {{
        assert(!sched.use_aux_overlap && sched.serial_fallback);
        for (const auto& e : g_trace) {{
            assert(e.target == ms);
        }}
    }}

    // 4. Null-handle serial fallback even when env=1
    g_trace.clear();
    assert(imma_gr_dispatch_overlap_schedule(s_null_aux, fn_prep, fn_down, fn_finish, fn_up, fn_side, nullptr));
    assert(find_op("prep") == 0 && find_op("down") == 1 && find_op("finish") == 2 && find_op("up") == 3 && find_op("side") == 4);
    for (const auto& e : g_trace) {{
        assert(e.target == ms);
    }}

    std::printf("OK:%d\\n", en ? 1 : 0);
    return 0;
}}
"""

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "overlap_test.cpp"
        exe = Path(td) / "overlap_test"
        src.write_text(harness, encoding="utf-8")
        run_cmd([gxx, "-std=c++20", str(src), "-o", str(exe)], check=True)

        for val, exp in [(None, "0"), ("", "0"), ("0", "0"), ("1", "1")]:
            env = dict(os.environ)
            if val is None:
                env.pop(ENV_NAME, None)
            else:
                env[ENV_NAME] = val
            res = run_cmd([str(exe), "env"], env=env, text=True, capture_output=True)
            assert res.returncode == 0, f"val={val!r} failed: {res.stderr}"
            assert res.stdout.strip() == exp, f"val={val!r} got {res.stdout!r}, expected {exp!r}"

            res2 = run_cmd([str(exe)], env=env, text=True, capture_output=True)
            assert res2.returncode == 0, f"schedule val={val!r} failed: {res2.stderr}"
            assert res2.stdout.strip() == f"OK:{exp}"

        for bad in ("2", "true", "01", "yes", " 1"):
            env = dict(os.environ)
            env[ENV_NAME] = bad
            res = run_cmd([str(exe), "env"], env=env, text=True, capture_output=True)
            assert res.returncode != 0, f"invalid val={bad!r} must abort"
            assert ENV_NAME in res.stderr, f"stderr missing {ENV_NAME} for val={bad!r}"

def main() -> int:
    test_source_invariants()
    test_env_and_schedule_runtime()
    print("PASS: musa_x71_gr_graph_overlap_test")
    return 0

if __name__ == "__main__":
    sys.exit(main())
