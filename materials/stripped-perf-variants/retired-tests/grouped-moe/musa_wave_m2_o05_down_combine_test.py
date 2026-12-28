#!/usr/bin/env python3
"""Exercise the O-05 residual owner, window planner and handoff on the host.

The companion O5 warp test checks the actual DOWN arithmetic. Here, GPU launches
are recorded so a double update, a lost tap or a stale deferred write is observable.
"""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / 'src'
MODE = 'HERD_MUSA_MOE_DOWN_COMBINE'


def program():
    parser = runpy.run_path(str(Path(__file__).with_name('musa_wave_m10n3_drwb_and_ring4_test.py')))
    code = parser['strip_cpp_comments']((SRC / 'seams.cpp').read_text())
    repack = (SRC / 'imma_repack.hpp').read_text()

    def block(signature, source=code):
        found = parser['extract_named_block'](source, '^' + signature + r'\b')
        if not found:
            raise AssertionError(f'No definition of {signature}')
        return ''.join(found)

    # Include the producer's actual shape/tap eligibility expression, not a
    # model of it. Engine::moe_card below supplies just its external inputs.
    start = code.index('auto* q4_dc = dynamic_cast<Qwen4*>')
    end = code.index('const gm::ImmaU4DownCombine dc_desc', start)
    return '\n'.join((
        HOST,
        'namespace gm {', block('struct ImmaCompactX', repack), '; }',
        block('struct MoePreQuantXn'), ';',
        block('struct PendingMoeCombine'), ';',
        block('struct MoeCombineAlreadyDone'), ';',
        STATE,
        block('static bool musa_down_combine_enabled'),
        block('inline void flush_pending_moe_combine'),
        block('void q4_moe_combine_gr_write_seam'),
        WINDOW.replace('@ELIGIBLE@', code[start:end]),
        block('void sym_pp_window_moe_layer'),
        CHECKS,
    ))


HOST = r'''
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

struct Engine;
struct Layer {};
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Record all pointers, dimensions and auxiliary outputs at each dispatch.
struct Call {
    float r, fo, sg, d, w, scale, injection, tap;
    int32_t ids;
    int rows = 2, width = 2048, used = 8, hc = 4;
    void* stream = &w;
    bool scaled = false, tapped = false;

    auto args(bool pending = false) {
        return std::make_tuple(&r, &fo, &sg, &d, &w, scaled ? &scale : nullptr,
                               pending ? nullptr : &ids, &injection, tapped ? &tap : nullptr,
                               int64_t(tapped ? 4096 : 0), width, used, hc, rows, stream);
    }
};
using Args = std::tuple<float*, const float*, const float*, const float*, const float*,
                        const float*, const int32_t*, const float*, float*, int64_t,
                        int, int, int, int, void*>;
static std::vector<std::pair<char, Args>> events;
static bool accepted = true;
namespace gm {
    struct SymTp2EngineInfo { int rank = 0; };
    inline const SymTp2EngineInfo* sym_tp2_lookup_stream(const void*) { return nullptr; }
    inline const SymTp2EngineInfo* sym_tp2_lookup_engine(const void*) { return nullptr; }
    template<class... T> bool sym_tp2_moe_combine_allreduce_gr_write(T...) { return false; }
    template<class... T> bool q4_moe_combine_gr_write_musa(T... args) {
        events.emplace_back('G', Args{args...});
        return accepted;
    }
}
template<class... T> void original_q4_moe_combine_gr_write(T... args) {
    events.emplace_back('U', Args{args...});
}
'''

STATE = r'''
static MoePreQuantXn g_moe_xn_cache;
static PendingMoeCombine g_pending_moe_combine;
static MoeCombineAlreadyDone g_moe_combine_already_done;
static bool g_allow_defer_moe_combine;
'''

WINDOW = r'''
static void tail(Call& c) { std::apply(q4_moe_combine_gr_write_seam, c.args()); }
struct Engine {
    virtual ~Engine() = default;
    Call data{};
    const float* xn_ = &data.fo;
    float* d_wts_ = &data.w;
    int n_used_ = 8, capacity = 32, offset = 0;
    bool shared = true, later = true;
    struct { bool dump = false; } opt_;
    std::string owners;
    int card_rows() const { return capacity; }
    void shift_rows(int n) { offset += n; }
    bool moe_sum_later(int) const { return later; }
    void moe_shared(Layer&, int, int) {}
    void moe_card(Layer&, int, int, bool, int, int, bool);
    void layer_tail(Layer&, int, int) {
        tail(data);
        if (g_pending_moe_combine.valid) owners += 'D';
        else if (!events.empty()) owners += 'G';
        else owners += 'F';
        require(!g_moe_combine_already_done.valid, "completion marker leaked");
        events.clear();
    }
};
struct Qwen4 : Engine {
    int n_embd_ = 2048, hc_ = 4;
    bool df2_ = false, rows_of_ = false, in_step_ = false;
    std::array<int, 2> df2_tap_slot_ = {-1, 0};
    float* r_ = &data.r;
    const float* sg_ = &data.sg;
    const float* gr_inj_ffn_ = &data.injection;
};
void Engine::moe_card(Layer&, int index, int rows, bool, int, int, bool) {
    Engine* e = this;
    const auto* sh_app = shared ? this : nullptr;
    const gm::SymTp2EngineInfo* tp2_eng_mc = nullptr;
    (void)tp2_eng_mc;
    @ELIGIBLE@
    data.rows = rows;
    if (can_down_combine)
        g_moe_combine_already_done = {e, &data.r, rows, data.stream, true};
}
'''

CHECKS = r'''
static void check_window(bool forced, bool terminal) {
    Layer layer;
    auto submit = [&](Engine& e, bool defer, int rows, std::string expected) {
        e.owners.clear();
        sym_pp_window_moe_layer(&e, layer, 1, rows, defer);
        require(e.owners == expected, "wrong residual owner in window");
        require(!g_allow_defer_moe_combine && !e.offset, "window leaked policy or row offset");
        flush_pending_moe_combine();
        require(events.size() == (expected == "D" ? 1u : 0u), "window double or missing commit");
        events.clear();
    };
    Qwen4 q;
    // Alternate in the same process so a cached *decision* cannot substitute
    // for caching the environment mode and honoring each consumer separately.
    for (int rows : {2, 1}) {
        submit(q, true, rows, forced ? "F" : "D");
        submit(q, false, rows, terminal ? "F" : "G");
    }
    submit(q, false, 3, "G");
    q.capacity = 16;
    submit(q, true, 5, terminal ? "FFF" : "GGG");
    for (int fault = 0; fault < 10; ++fault) {
        Qwen4 bad;
        switch (fault) {
            case 0: bad.shared = false; break;
            case 1: bad.df2_ = bad.data.tapped = true; break;
            case 2: bad.opt_.dump = true; break;
            case 3: bad.hc_ = 3; break;
            case 4: bad.n_embd_ = 1024; break;
            case 5: bad.n_used_ = 6; break;
            case 6: bad.later = false; break;
            case 7: bad.gr_inj_ffn_ = nullptr; break;
            case 8: bad.d_wts_ = nullptr; break;
            case 9: bad.sg_ = nullptr; break;
        }
        submit(bad, false, 2, "G");
    }
    Engine other;
    submit(other, false, 1, "G");
}

static void check_lifetime() {
    Qwen4 owner;
    Call a{}, b{};
    auto done = [&] { g_moe_combine_already_done = {&owner, &a.r, a.rows, a.stream, true}; };
    auto expect = [](char kind, Args args) {
        require(!events.empty() && events.front() == std::make_pair(kind, args),
                "lost, reordered or misaddressed residual write");
        events.erase(events.begin());
    };
    for (bool defer : {false, true}) {
        g_allow_defer_moe_combine = defer;
        done();
        tail(a);
        require(events.empty() && !g_pending_moe_combine.valid, "reapplied completed DOWN");
        tail(a);
        if (defer) require(events.empty(), "consumer was not allowed to own combine");
        flush_pending_moe_combine();
        flush_pending_moe_combine();
        expect('G', a.args(defer));
        require(events.empty(), "replayed combine twice");
    }
    // A replacement must flush the preceding layer with its original pointers,
    // even when a backend refuses the write and the upstream fallback runs.
    accepted = false;
    tail(a);
    tail(b);
    expect('G', a.args(true)); expect('U', a.args(true));
    require(events.empty(), "replacement not deferred");
    a.tapped = a.scaled = true;
    tail(a);
    expect('G', b.args(true)); expect('U', b.args(true));
    expect('G', a.args()); expect('U', a.args());
    a.tapped = a.scaled = false;
    accepted = true;
    for (int fault = 0; fault < 6; ++fault) {
        done();
        switch (fault) {
            case 0: g_moe_combine_already_done.r = &b.r; break;
            case 1: g_moe_combine_already_done.rows = 1; break;
            case 2: g_moe_combine_already_done.stream = b.stream; break;
            case 3: a.tapped = true; break;
            case 4: a.scaled = true; break;
            case 5: flush_pending_moe_combine(); break;
        }
        tail(a);
        require(!g_moe_combine_already_done.valid, "unmatched marker leaked");
        const bool pending = !a.tapped && !a.scaled;
        require(g_pending_moe_combine.valid == pending, "tap/scale ownership lost");
        flush_pending_moe_combine();
        expect('G', a.args(pending));
        a.tapped = a.scaled = false;
    }
    for (int rows : {0, 1, 31, 32}) {
        a.rows = rows;
        tail(a);
        const bool pending = rows == 1 || rows == 31;
        require(g_pending_moe_combine.valid == pending, "bad deferred row boundary");
        flush_pending_moe_combine();
        expect('G', a.args(pending));
    }
    require(events.empty() && !g_pending_moe_combine.valid, "stale write at teardown");
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "missing expected policy");
        const std::string mode = argv[1];
        check_window(mode == "all", mode != "none");
        check_lifetime();
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''


class DownCombineTest(unittest.TestCase):
    def test_owner_and_handoff(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / 'combine'
            build = subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-x', 'c++', '-', '-o', exe],
                                   input=program(), capture_output=True, text=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stderr)
            # Legitimate settings run the witness ('auto'/'all'/'none' are the
            # harness's internal mode labels, not the env values). Anything
            # outside unset/empty/auto/1/0 is now refused by name (abort)
            # instead of silently degrading to 'none'.
            cases = ((None, 'auto', False), ('', 'auto', False), ('auto', 'auto', False),
                     ('1', 'all', False), ('0', 'none', False),
                     ('10', 'none', True), ('1 ', 'none', True), ('auto1', 'none', True))
            for setting, expected, rejected in cases:
                with self.subTest(setting=setting):
                    env = os.environ.copy()
                    env.pop(MODE, None)
                    if setting is not None:
                        env[MODE] = setting
                    run = subprocess.run([exe, expected], env=env, capture_output=True, text=True, timeout=5)
                    if rejected:
                        self.assertEqual(run.returncode, -6, run.stderr)
                        self.assertIn('invalid HERD_MUSA_MOE_DOWN_COMBINE', run.stderr)
                    else:
                        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == '__main__':
    unittest.main()
