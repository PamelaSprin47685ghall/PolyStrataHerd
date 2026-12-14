#!/usr/bin/env python3
"""Execute the GPU1 verification graph and the row-by-row r8 epilogue on a host.

The graph witness retains kernel and copy arguments across replay, including their
output addresses. The epilogue witness executes the production lane code and
models full-warp exchanges and CTA barriers. Neither witness measures MUSA.
"""

import pathlib
import re
import subprocess
import tempfile
import unittest


SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def delimited(text, start, opening, closing):
    depth = 1
    for end in range(start + 1, len(text)):
        depth += (text[end] == opening) - (text[end] == closing)
        if depth == 0:
            return text[start:end + 1]
    raise AssertionError(f"Unclosed {opening!r} in production source")


def function(text, name, return_type):
    match = re.search(rf"\b{return_type}\s+{name}\s*\(", text)
    if match is None:
        raise AssertionError(f"Missing {name}")
    signature = delimited(text, match.end() - 1, "(", ")")
    start = match.end() - 1 + len(signature)
    brace = text.index("{", start)
    return text[match.start():brace] + delimited(text, brace, "{", "}")


def replace_once(text, pattern, replacement):
    result, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise AssertionError(f"Cannot build witness for {pattern}")
    return result


def render(template, **parts):
    return re.sub(r"@([A-Z][A-Z_0-9]*)@", lambda m: parts[m.group(1)], template)


HEADERS = r'''
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
'''

GRAPH = r'''
struct Qwen4 {
    struct { int max_context = 512; bool graphs = true, dump = false; } opt_;
    int n_vocab_ = 1000000, rows_ = 8, n_embd_ = 2, hc_ = 2;
    bool prompt_scratch_ = false, prompt_lent_ = false, work_lent_ = false;
    bool whole_rec_ = false, recording_ = false;
    int limit = 64;
    int staged = -1, fingerprint = -1;
    void* st_ = this;
    long long at_data[4]{};
    float r_data[8]{}, xn_data[4]{}, inj_data[4]{};
    long long* at_ = at_data;
    float* r_ = r_data;
    float* xn_ = xn_data;
    float* gr_inj_attn_ = inj_data;
    void hold(int) {}
    void cover(int64_t) {}
    int room(int) const { return limit; }
    bool can_record(int) const { return true; }
    int qsa_dense_limit(int) const { return 64; }
};

using Job = std::function<void()>;
using Graph = std::vector<Job>;
static std::map<std::vector<int>, Graph> recordings;
static Graph* capture = nullptr;
static int replays;

static void enqueue(Job job) {
    if (capture) capture->push_back(std::move(job));
    else job();
}

template <class Work>
static void sym_pp_exec_graph(Qwen4* e, const std::vector<int>& key, bool allowed, Work work) {
    require(allowed, "the graph witness must exercise capture");
    auto [it, first] = recordings.try_emplace(key);
    if (first) {
        capture = &it->second;
        e->recording_ = true;
        work();
        e->recording_ = false;
        capture = nullptr;
    } else {
        ++replays;
    }
    // Do not call work on a hit. It contains the current caller's addresses.
    for (auto& job : it->second) job();
}

using cudaStream_t = void*;
static int cudaSetDevice(int) { return 0; }
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, void*) {
    enqueue([=] { std::memcpy(dst, src, bytes); });
    return 0;
}
struct DeferMoeCombineGuard {};

// GPU1 retains both rollback and output destinations, not just the input sequence.
namespace gm {
    static long long* sym_pp_host_at(int, int, size_t) { static long long at[4]; return at; }
    static void sym_pp_wait_h2d_done(int, int) {}
    static void sym_pp_mark_h2d_done(int, int, void*) {}
    static bool sym_pp_recv_r_async(int, float*, size_t, void*) { return true; }
}
namespace window {
    constexpr int cudaSuccess = 0, cudaMemcpyHostToDevice = 3, cudaMemcpyDeviceToDevice = 2;
    struct Layer { bool fixed = true, moe = false; int card = 1; };
    struct Engine : ::Qwen4 {
        Layer layers_[1];
        struct Block { bool has_ple = false; };
        std::array<Block, 1> blocks_;
        struct { int64_t gpu_experts = 0; } stats_;
        int lo_ = 0, hi_ = 1, n_used_ = 0, pos_ = 10, bound_ = 1, n_rows_of_ = 0, win_ = 0;
        bool picks_, step_picks_, moe_left_, bell_, bell_defer_, windowed_, draft_ = true, df2_ = false;
        float rollback = -1, *snap_ = &rollback, *snap_at_ = nullptr, *hn_ = nullptr;
        void *moe_left_scale_ = nullptr, *rows_of_ = nullptr;
        unsigned snap_bits_ = 0;
        const int32_t* tok_ = nullptr;
        int32_t win_tok_[2];
        std::array<int, 4> picks{};
        void end_read() {}
        void reset_call() {}
        int streams() const { return 1; }
        int turn(int pos) const { return pos; }
        int bound() const { return bound_; }
        int snap_tokens(int t) const { return t - 1; }
        int head_key(int, int) const { return 64; }
        bool batched(const Layer&, int) const { return false; }
        int next_layer(int i) const { return i + 1; }
        bool draft_h_from_residual() const { return false; }
        int draft_h_floats() const { return 0; }
        void begin_step(const int32_t* tokens, int) { staged = tokens[0]; }
        void output_rows(int, int, float*) {}
        void layer_head(Layer&, int, int) {
            enqueue([this, dst = snap_at_] { *dst = float(staged); });
        }
    };
    using Qwen4 = Engine;
    static int cudaGetLastError() { return 0; }
    static void flush_pending_moe_combine() {}
    static void sym_pp_window_moe_layer(Engine*, Layer&, int, int, bool) {}
    static void herd_q4_hot_tail_mark_hot_ahead(Engine*, int) {}
    static void sym_pp_gpu1_tail_logits(Engine* e, int n, bool, bool, void*, int offset, bool) {
        enqueue([=] { for (int i = 0; i < n; ++i) e->picks.at(offset + i) = e->staged + i; });
    }

    @STAGE1@

    static void run_snapshots() {
        Engine q;
        recordings.clear();
        replays = 0;
        std::array<float, 2> snapshots{};
        auto issue = [&](int bank, int offset, int token, bool replay) {
            const int32_t tokens[] = {token, token + 1};
            auto expected = snapshots;
            expected[bank] = float(token);
            auto picks = q.picks;
            picks[offset] = token;
            picks[offset + 1] = token + 1;
            const int before = replays;
            require(sym_pp_window_stage1(&q, tokens, 2, true, 0, offset, &snapshots[bank],
                                         bank ? 0x201 : 0x101), "GPU1 rejected window");
            require(snapshots == expected, "GPU1 graph wrote another rollback snapshot");
            require(q.picks == picks, "GPU1 graph wrote another output row");
            require(replays - before == int(replay), "wrong GPU1 capture or replay");
        };
        issue(0, 0, 11, false);
        issue(1, 0, 21, false);
        issue(0, 2, 31, false);
        issue(1, 0, 41, true);
        issue(0, 0, 51, true);
        issue(0, 2, 61, true);
    }
}
'''

EPILOGUE = r'''
constexpr int kThreads = 256, kWarp = 32, kRowStride = @ROW_STRIDE@;
#define __shared__
@LAYOUT@
#undef __shared__
static_assert(sizeof(u) + sizeof(sxs) == 2240, "r8 shared storage grew");
constexpr int kLogitsCapacity = sizeof(u.sm) / sizeof(float);
constexpr int kBlocks = 3, kBlock = 2, kRowBase = 8, kCanaries = (kRowBase + 9) * kBlocks;
constexpr float kPoison = -12345.0f;
using Logits = std::array<std::array<float, 64>, 8>;

struct Inputs {
    int rem, limit;
    Logits logits{};
};

enum class Wait { ready, block, shuffle, done };
struct Lane {
    ucontext_t context{};
    alignas(std::max_align_t) char stack[16384];
    Wait wait = Wait::ready;
    int off = 0;
    uint32_t sent = 0, result = 0;
};
struct Cta {
    const Inputs& in;
    void (*epilogue)(int);
    std::unique_ptr<Lane[]> lanes{new Lane[kThreads]};
    ucontext_t host{};
    std::exception_ptr error;
    int tid = 0, barriers = 0;
    std::array<float, kLogitsCapacity> shared{};
    std::array<int, kLogitsCapacity> writes{}, reads{};
    std::array<float, kCanaries> max, sum;
    std::array<int32_t, kCanaries> idx;
    Cta(const Inputs& data, void (*fn)(int)) : in(data), epilogue(fn) {
        max.fill(kPoison);
        sum.fill(kPoison);
        idx.fill(-999);
    }
};
static Cta* active;

struct Cell {
    int i;
    void operator=(float v) {
        require(i >= 0 && i < kLogitsCapacity, "write outside shared tile");
        const int row = active->writes[i];
        require(row < active->in.rem, "inactive row write");
        require(active->barriers == 2 * row + 1 && active->reads[i] == row,
                "activation or previous row overwritten before WAR barrier");
        active->shared[i] = v;
        ++active->writes[i];
    }
    operator float() const {
        require(i >= 0 && i < kLogitsCapacity, "read outside shared tile");
        const int row = active->reads[i]++;
        require(active->writes[i] == row + 1 && active->barriers == 2 * (row + 1),
                "logit read without a published producer");
        return active->shared[i];
    }
};
struct SharedOutput {
    struct { Cell operator[](int i) const { return {i}; } } sm;
};

static void pause(Wait wait) {
    Lane& lane = active->lanes[active->tid];
    lane.wait = wait;
    require(swapcontext(&lane.context, &active->host) == 0, "cannot pause lane");
}
static void __syncthreads() { pause(Wait::block); }
static float host_exp(float v) { return std::exp(v); }
#define __expf host_exp
using std::isnan;
template <class T>
static T __shfl_xor_sync(uint32_t mask, T v, int off) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require(mask == 0xffffffffu && off > 0 && off < kWarp, "invalid warp exchange");
    Lane& lane = active->lanes[active->tid];
    lane.off = off;
    std::memcpy(&lane.sent, &v, sizeof(v));
    pause(Wait::shuffle);
    std::memcpy(&v, &lane.result, sizeof(v));
    return v;
}

static float row_scale(int i) { return std::ldexp(1.0f, i % 3 - 1); }
constexpr float kOutputScale = 0.5f;

@RUN_VARIANTS@
#undef __expf

static void lane_entry() {
    try { active->epilogue(active->tid); }
    catch (...) { active->error = std::current_exception(); }
    active->lanes[active->tid].wait = Wait::done;
}

static uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(v));
    return b;
}

static void execute(const Inputs& in, void (*fn)(int)) {
    Cta c(in, fn);
    active = &c;
    for (int t = 0; t < kThreads; ++t) {
        auto& lane = c.lanes[t];
        require(getcontext(&lane.context) == 0, "cannot initialize lane");
        lane.context.uc_stack.ss_sp = lane.stack;
        lane.context.uc_stack.ss_size = sizeof(lane.stack);
        lane.context.uc_link = &c.host;
        makecontext(&lane.context, lane_entry, 0);
    }
    for (;;) {
        int blocked = 0, done = 0;
        // Run warp 0 first so an omitted RAW barrier can race the last writer.
        for (int t = 0; t < kThreads; ++t) {
            auto& lane = c.lanes[t];
            if (lane.wait == Wait::ready) {
                c.tid = t;
                require(swapcontext(&c.host, &lane.context) == 0, "cannot resume lane");
                if (c.error) std::rethrow_exception(c.error);
            }
            blocked += lane.wait == Wait::block;
            done += lane.wait == Wait::done;
        }
        if (done == kThreads) break;
        if (blocked == kThreads) {
            ++c.barriers;
            for (int t = 0; t < kThreads; ++t) c.lanes[t].wait = Wait::ready;
            continue;
        }
        bool progressed = false;
        for (int base = 0; base < kThreads; base += kWarp) {
            const auto* warp = c.lanes.get() + base;
            if (warp[0].wait != Wait::shuffle) continue;
            for (int k = 0; k < kWarp; ++k) {
                require(warp[k].wait == Wait::shuffle && warp[k].off == warp[0].off, "divergent full-warp exchange");
                auto& lane = c.lanes[base + k];
                lane.result = warp[k ^ lane.off].sent;
                lane.wait = Wait::ready;
            }
            progressed = true;
        }
        require(progressed, "divergent CTA barrier");
    }
    require(c.barriers == 2 * in.rem, "r8 epilogue did not protect each live row");
    for (int i = 0; i < kLogitsCapacity; ++i) {
        require(c.writes[i] == in.rem && c.reads[i] == in.rem, "logit lost or reused across rows");
    }

    for (int o = 0; o < kCanaries; ++o) {
        const int r = o / kBlocks - kRowBase;
        if (o % kBlocks != kBlock || r < 0 || r >= in.rem) {
            require(c.idx[o] == -999 && c.max[o] == kPoison && c.sum[o] == kPoison, "argmax wrote outside its row/block");
            continue;
        }
        std::array<float, 64> masked;
        float m = -INFINITY;
        int idx = in.limit;
        for (int col = 0; col < 64; ++col) {
            const int id = kBlock * 64 + col;
            const float v = in.logits[r][col];
            masked[col] = id < in.limit && !isnan(v) ? v : -INFINITY;
            if (masked[col] > m) { m = masked[col]; idx = id; }
        }
        // Independent legacy oracle: first pair the two 32-wide halves, then fold 16/8/4/2/1.
        float part[kWarp]{};
        for (int col = 0; col < 64; ++col) {
            const float v = masked[col];
            if (m > -INFINITY && v > m - 20.0f) part[col % kWarp] += std::exp(v - m);
        }
        for (int stride = 16; stride > 0; stride /= 2) {
            for (int k = 0; k < stride; ++k) part[k] += part[k + stride];
        }
        require(c.idx[o] == idx && bits(c.max[o]) == bits(m) && bits(c.sum[o]) == bits(part[0]),
                "r8 output differs from the original pair and binary32 reduction");
    }
}

static Inputs case_data(int rem, bool tail, int profile) {
    Inputs in{rem, kBlock * 64 + (tail ? 41 : 64)};
    for (int r = 0; r < 8; ++r) {
        auto& logits = in.logits[r];
        for (int c = 0; c < 64; ++c) logits[c] = -float((c * 19 + r * 13 + c * c) % 103) / 11.0f + float(r);
        if (profile == 1) logits[(r * 7) % 41] = std::numeric_limits<float>::quiet_NaN();
        if (profile == 2 && r % 2 == 0) logits.fill(-INFINITY);
        if (profile == 3) { logits[2] = 100.0f; logits[38] = 100.0f; }
        if (profile == 4) {
            logits.fill(std::nextafter(-20.0f, INFINITY));
            logits[3] = 0.0f;
            logits[37] = -20.0f;
        }
        if (tail) logits[62] = 200.0f;
    }
    return in;
}

static void run_epilogues() {
    for (int rem = 1; rem <= 8; ++rem) for (bool tail : {false, true}) for (int profile = 0; profile < 5; ++profile) {
        execute(case_data(rem, tail, profile), epilogue);
    }
}

static void check_r8_faults() {
    struct Fault { void (*fn)(int); int profile; const char* reason; };
    for (const Fault& fault : {Fault{no_war, 0, "WAR barrier"}, Fault{no_publish, 0, "published producer"},
                               Fault{no_row_fence, 0, "WAR barrier"}, Fault{wrong_pair, 0, "differs"},
                               Fault{bad_tail, 0, "argmax wrote outside"}, Fault{reverse_tie, 3, "differs"}}) {
        bool rejected = false;
        try { execute(case_data(5, true, fault.profile), fault.fn); }
        catch (const std::runtime_error& err) { rejected = std::string(err.what()).find(fault.reason) != std::string::npos; }
        require(rejected, fault.reason);
    }
}
'''

LANE_BODY = r'''
static void @NAME@(int tid) {
    const int r = tid >> 2, k4 = tid & 3;
    const int rem = active->in.rem, logical_n_out = active->in.limit;
    const int b64 = kBlock, row_base = kRowBase, num_blocks = kBlocks;
    SharedOutput u;
    auto* bmax = active->max.data();
    auto* bidx = active->idx.data();
    auto* bsum = active->sum.data();
    struct Scales {
        float operator[](int i) const {
            require(kRowBase <= i && i < kRowBase + active->in.rem, "inactive row scale");
            return row_scale(i);
        }
    } x_scales;
    const float out_scale = kOutputScale;
    auto partial = [&](int row) {
        return k4 == 0 ? active->in.logits[row][r] / (row_scale(kRowBase + row) * kOutputScale) : 0.0f;
    };
    float acc0 = partial(0), acc1 = partial(1), acc2 = partial(2), acc3 = partial(3);
    float acc4 = partial(4), acc5 = partial(5), acc6 = partial(6), acc7 = partial(7);
    @BODY@
}
'''

MAIN = r'''
int main(int argc, char** argv) {
    try {
        require(argc == 2, "missing witness name");
        const std::string name = argv[1];
        if (name == "snapshots") window::run_snapshots();
        else if (name == "r8") run_epilogues();
        else if (name == "r8-faults") check_r8_faults();
        else require(false, "unknown witness");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def graph_witness(seams):
    return render(GRAPH, STAGE1=function(seams, "sym_pp_window_stage1", "bool"))


def epilogue_witness(source):
    fn = function(source, "imma_u3_g256_dense_r8_argmax_kernel", "__launch_bounds__\\(256,\\s*[24]\\)")
    stride = re.search(r"\bkRowStride\s*=\s*(\d+)", fn).group(1)
    layout = re.search(r"__shared__\s+union\s*\{[^}]+\}\s*u;\s*__shared__\s+uint32_t\s+sxs\[[^]]+\];", fn).group()
    body = fn[fn.index("acc0 += __shfl_xor_sync"):fn.rfind("}")]
    # O-06a: the r8 kernel grew a last-arriver tail after emit_row; the
    # epilogue witness pins the off-path (flags==nullptr) reduction only,
    # so cut the body at the tail guard. On-path merge semantics are
    # pinned by musa_wave_o06_lmhead_last_arriver_test + remote A/B.
    cut = body.find("if (flags)")
    if cut >= 0:
        body = body[:cut]
    cases = (
        ("epilogue", body),
        ("no_war", replace_once(body, r"\b__syncthreads\(\);", "")),
        ("no_publish", replace_once(body, r"__syncthreads\(\);(?=\s+if \(tid < 32\))", "")),
        ("no_row_fence", replace_once(body, r"if \(need_end_sync\) __syncthreads\(\);", "")),
        ("wrong_pair", replace_once(body, r"u\.sm\[tid \+ 32\]", "u.sm[32 + (tid ^ 1)]")),
        ("bad_tail", replace_once(body, r"bidx\[o\] = idx;", "bidx[o] = idx; if (ri == rem - 1) bidx[o + num_blocks] = idx;")),
        ("reverse_tie", replace_once(body, r"om == m && oi < idx", "om == m && oi > idx")),
    )
    variants = "\n".join(render(LANE_BODY, NAME=name, BODY=fragment) for name, fragment in cases)
    return render(EPILOGUE, ROW_STRIDE=stride, LAYOUT=layout, RUN_VARIANTS=variants)


class MusaWaveN8Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def source(name):
            return re.sub(r"//[^\n]*|/\*.*?\*/", "", (SRC / name).read_text(encoding="utf-8"), flags=re.S)

        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.exe = pathlib.Path(work.name) / "n8-host-witness"
        code = HEADERS + graph_witness(source("seams.cpp")) + epilogue_witness(source("imma_u4_experts.hip")) + MAIN
        build = subprocess.run(
            ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", "-x", "c++", "-", "-o", str(cls.exe)],
            input=code, capture_output=True, text=True, timeout=20,
        )
        if build.returncode != 0:
            raise AssertionError(build.stderr)

    def run_witness(self, name):
        result = subprocess.run([self.exe, name], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_verify_replay_writes_only_the_chosen_snapshot_and_output_rows(self):
        self.run_witness("snapshots")

    def test_r8_epilogue_matches_the_original_bitwise_reduction(self):
        self.run_witness("r8")

    def test_r8_witness_rejects_missing_war_wrong_pairs_and_tail_writes(self):
        self.run_witness("r8-faults")


if __name__ == "__main__":
    unittest.main()
