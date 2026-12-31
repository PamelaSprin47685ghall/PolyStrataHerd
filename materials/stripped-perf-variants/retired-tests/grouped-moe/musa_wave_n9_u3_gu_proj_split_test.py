#!/usr/bin/env python3
"""Execute the routed U3 GU kernels with a host CTA scheduler and a scalar oracle."""

import pathlib
import re
import signal
import subprocess
import tempfile
import unittest


SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hip"
R1 = "imma_u3_moe_decode_gu_sk2_256_kernel"
RN = "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel"
STREAMS = ("u3_stream128_u4", "u3_stream128_u4_rN")


def definition(text, name):
    start = re.search(
        rf"(?m)^(?:template <[^\n]+>\n)?(?:__global__|__device__)[^{{;]*?\b{name}\s*\(",
        text,
    )
    if start is None:
        raise AssertionError(f"Missing device definition: {name}")
    brace = text.index("{", start.end())
    depth = 1
    for end in range(brace + 1, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start.start():end + 1]
    raise AssertionError(f"Unclosed device definition: {name}")


def change_one(source, pattern, replacement):
    result, count = re.subn(pattern, replacement, source, count=1)
    if count != 1:
        return None
    return result


HARNESS = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __expf host_exp
using std::min;
static float host_exp(float x) { return std::exp(x); }
using __half = uint16_t;
static float __half2float(__half v) {
    const int e = int(v >> 10) & 31;
    float f = std::ldexp(float((v & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return v & 32768 ? -f : f;
}
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct Index { int x = 0, y = 0; };
static Index threadIdx, blockIdx;
static uint32_t __dp4a(uint32_t x, uint32_t y, uint32_t r) {
    for (int k = 0; k < 32; k += 8) r += ((x >> k) & 255) * ((y >> k) & 255);
    return r;
}
// Required by the unselected inline-router template path.
static uint32_t u4_route_float_to_sortable_u32(float x) {
    uint32_t q;
    std::memcpy(&q, &x, sizeof(q));
    return q ^ ((q >> 31) ? 0xffffffffu : 0x80000000u);
}

static void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
constexpr int kThreads = 256, kWarp = 32, kTiles = 2, kBlock = 1, kWords = 512;
constexpr size_t kTileVectors = 12 * 128, kTileMeta = 256;
struct Projection {
    std::array<uint4, kTiles * kTileVectors> codes;
    std::array<uint32_t, kTiles * kTileMeta> meta;
};
struct Expert { Projection gate, up; };

// A legal adversarial schedule: run each warp as far as it can go independently.
// A missing CTA fence then permits a producer to overwrite live data in another warp.
enum class State { ready, block, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[16384];
    State state;
    int off;
    uint32_t send, recv;
    int32_t first_dot;
    uint16_t first_scale;
    bool saved_dot;
};
struct Cta {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    const Expert* experts = nullptr;
    void (*run_lane)() = nullptr;
    std::exception_ptr error;
    int trace_reads = 0;
    bool crossed_projection = false;
};
static Cta* cta;
static void suspend(State state) {
    auto& lane = cta->lanes[threadIdx.x];
    lane.state = state;
    require(swapcontext(&lane.ctx, &cta->host) == 0, "cannot suspend a lane");
}
static void __syncthreads() { suspend(State::block); }
template <class T>
static T __shfl_xor_sync(uint32_t mask, T v, int off) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require(mask == 0xffffffffu && off > 0 && off < kWarp, "invalid warp exchange");
    auto& lane = cta->lanes[threadIdx.x];
    lane.off = off;
    std::memcpy(&lane.send, &v, sizeof(v));
    suspend(State::shuffle);
    std::memcpy(&v, &lane.recv, sizeof(v));
    return v;
}
static void lane_entry() {
    try { cta->run_lane(); }
    catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].state = State::done;
}
static void execute(void (*lane_code)()) {
    cta->run_lane = lane_code;
    cta->error = {};
    for (auto& lane : cta->lanes) {
        require(getcontext(&lane.ctx) == 0, "cannot initialize lanes");
        lane.ctx.uc_stack.ss_sp = lane.stack;
        lane.ctx.uc_stack.ss_size = sizeof(lane.stack);
        lane.ctx.uc_link = &cta->host;
        makecontext(&lane.ctx, lane_entry, 0);
        lane.state = State::ready;
        lane.saved_dot = false;
    }
    while (true) {
        bool progressed = false;
        for (int base = 0; base < kThreads && !progressed; base += kWarp) {
            auto* lanes = cta->lanes.data() + base;
            for (int l = 0; l < kWarp; ++l) {
                if (lanes[l].state != State::ready) continue;
                threadIdx.x = base + l;
                require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "cannot run a lane");
                if (cta->error) std::rethrow_exception(cta->error);
                progressed = true;
            }
            if (lanes[0].state == State::shuffle) {
                const int off = lanes[0].off;
                for (int l = 0; l < kWarp; ++l) {
                    require(lanes[l].state == State::shuffle && lanes[l].off == off, "divergent warp exchange");
                    lanes[l].recv = lanes[l ^ off].send;
                }
                for (int l = 0; l < kWarp; ++l) lanes[l].state = State::ready;
                progressed = true;
            }
        }
        if (progressed) continue;
        if (std::all_of(cta->lanes.begin(), cta->lanes.end(), [](const Lane& l) { return l.state == State::done; })) return;
        for (const Lane& l : cta->lanes) require(l.state == State::block, "divergent CTA barrier");
        for (Lane& l : cta->lanes) l.state = State::ready;
    }
}

static void trace_stream(const uint4* wp) {
    std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(wp);
    for (int expert = 0; expert < 2; ++expert) {
        for (int proj = 0; proj < 2; ++proj) {
            const Projection& p = proj == 0 ? cta->experts[expert].gate : cta->experts[expert].up;
            const auto begin = reinterpret_cast<std::uintptr_t>(p.codes.data());
            if (addr >= begin && addr < begin + sizeof(p.codes)) {
                cta->crossed_projection |= (threadIdx.x >> 7) != proj;
                ++cta->trace_reads;
                return;
            }
        }
    }
    throw std::runtime_error("read outside packed weight codes");
}

// Invalid variant: combine the two corrected integers, then apply one scale.
static float merged_half_sum(uint32_t acc, uint32_t meta, uint32_t xsum) {
    auto& lane = cta->lanes[threadIdx.x];
    const int32_t dot = int32_t((acc << 1) - ((meta >> 16) << 8) - xsum * 7u + 256u * 896u);
    if (!lane.saved_dot) {
        lane.first_dot = dot;
        lane.first_scale = uint16_t(meta);
        lane.saved_dot = true;
        return 0.0f;
    }
    float f = float(lane.first_dot + dot) * __half2float(lane.first_scale);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    return f;
}

@DEVICE@

constexpr float kCanary = -7777.25f;
struct Route { int slot = -1; int expert = 0; };
struct Case {
    int width, tokens, profile, repeat;
    float clamp;
    bool guard, shared_grid;
    std::array<Route, 6> routes{};
    bool missing_expert = false;
};

// The fifth owner destination lives in the high word of the packed route list.
constexpr Case kFive{8, 8, 2, 0, 0.25f, false, true,
                     {{{1, 0}, {13, 0}, {21, 0}, {39, 0}, {62, 0}, {50, 1}}}};
constexpr Case kChunkCases[] = {
    {2, 2, 0, 0, 0, false, true, {{{1, 0}, {14, 1}}}},
    {2, 2, 1, 0, 0.25f, false, true, {{{1, 0}, {6, 0}, {11, 0}, {13, 0}}}},
    {2, 2, 2, 0, 0, false, true, {{{1, 1}, {6, 0}, {11, 1}}}, true},
    {4, 3, 0, 0, 0, false, false, {{{3, 0}, {14, 0}, {23, 0}}}},
    kFive,
};
// The two experts, projections, halves, and scales differ. The cancellation profile
// makes opposite half dots without making their FP16 scales equal.
static unsigned weight_code(const Case& c, int e, int p, int col, int g, int j) {
    const int g4 = g & 3;
    const unsigned mix = unsigned((e + 1) * 5179 + p * 1237 + col * 307 + g4 * 71 + j * 143);
    const unsigned v = (mix ^ (mix >> 5) ^ (mix >> 11)) & 7;
    if (c.profile == 1) return v < 4 ? 0 : 7;
    if (c.profile == 2) return g >= 4 ? 7 - v : v;
    return (v + unsigned(g >> 2) * 3) & 7;
}
static unsigned activation(const Case& c, int tok, int g, int j) {
    if (c.profile == 2) g &= 3;
    const unsigned x = unsigned((tok + 3) * 331 + g * 911 + (j + 3) * 37);
    return 1 + ((x ^ (x >> 7) ^ (x >> 12)) % 255);
}
static uint16_t group_scale(int e, int p, int col, int g) {
    return uint16_t(0x1740 + ((e * 17 + p * 38 + col * 7 + g * 209) & 0x3ff));
}
static float input_scale(int tok) { return float(tok + 3) * 0.00390625f; }
static void pack(const Case& c, Projection& pr, int expert, int p) {
    for (int col = 32; col < 64; ++col) for (int g = 0; g < 8; ++g) {
        const int half = g / 4, local = (col % 32) * 4 + g % 4;
        uint32_t weight_sum = 0;
        for (int seg = 0; seg < 2; ++seg) {
            std::array<uint32_t, 12> words{};
            for (int chunk = 0; chunk < 4; ++chunk) for (int byte = 0; byte < 4; ++byte) {
                uint32_t bits = 0;
                for (int j = 0; j < 8; ++j) {
                    unsigned v = weight_code(c, expert, p, col, g, seg * 128 + chunk * 32 + j * 4 + byte);
                    weight_sum += v;
                    bits |= v << (j * 3);
                }
                for (int w = 0; w < 3; ++w) words[chunk * 3 + w] |= ((bits >> (w * 8)) & 255) << (byte * 8);
            }
            for (int i = 0; i < 3; ++i) {
                const size_t idx = kBlock * kTileVectors + (half * 6 + seg * 3 + i) * 128 + local;
                pr.codes[idx] = {words[i * 4], words[i * 4 + 1], words[i * 4 + 2], words[i * 4 + 3]};
            }
        }
        pr.meta[kBlock * kTileMeta + half * 128 + local] = (weight_sum << 16) | group_scale(expert, p, col, g);
    }
}

static float oracle(const Case& c, int e, int tok, int col) {
    float proj[2];
    for (int p = 0; p < 2; ++p) {
        float dot[8];
        for (int g = 0; g < 8; ++g) {
            int d = 0;
            // Direct centered scalar dot, independent of the word packing and bias correction.
            for (int j = 0; j < 256; ++j) {
                d += (2 * int(weight_code(c, e, p, col, g, j)) - 7) * (int(activation(c, tok, g, j)) - 128);
            }
            dot[g] = float(d) * __half2float(group_scale(e, p, col, g));
        }
        const float h0 = (dot[0] + dot[1]) + (dot[2] + dot[3]);
        const float h1 = (dot[4] + dot[5]) + (dot[6] + dot[7]);
        proj[p] = (h0 + h1) * input_scale(tok);
    }
    if (c.clamp > 0) {
        proj[0] = fminf(proj[0], c.clamp);
        proj[1] = fminf(fmaxf(proj[1], -c.clamp), c.clamp);
    }
    return (proj[0] / (1.0f + host_exp(-proj[0]))) * proj[1];
}

struct GuardedPages {
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    void* map = MAP_FAILED;
    void* writable() const { return static_cast<char*>(map) + page; }
    void arm() {
        require(page >= kWords * sizeof(uint32_t), "page cannot hold guard row");
        map = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(map != MAP_FAILED, "cannot create guard page");
        require(mprotect(map, page, PROT_NONE) == 0, "cannot protect inactive input row");
    }
    ~GuardedPages() { if (map != MAP_FAILED) munmap(map, 2 * page); }
};
struct Batch {
    const Case& c;
    const void* const* weights;
    const uint32_t* x;
    const float* scales;
    std::array<int32_t, 8 * 8> ids;
    std::vector<float> out;
};
static Batch* batch;

static bool has_route(const Batch& b, int dest) {
    const int eid = b.ids[dest];
    return eid >= 0 && b.weights[eid] != nullptr;
}

static void run_r1() {
    auto& b = *batch;
    @R1@<false, false>(b.weights, nullptr, 2, b.ids.data(), nullptr, b.x, b.scales, nullptr, b.out.data(),
                      offsetof(Expert, gate), offsetof(Expert, up), offsetof(Projection, meta),
                      8, b.c.clamp, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 1, 1);
}
template <auto Fn>
static void run_rn() {
    auto& b = *batch;
    Fn(b.weights, b.ids.data(), b.x, b.scales, nullptr, b.out.data(),
       offsetof(Expert, gate), offsetof(Expert, up), offsetof(Projection, meta), b.c.tokens, b.c.tokens * 8,
       b.c.clamp, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 1, 1);
}
static void r2() { run_rn<&@RN@<2, true>>(); }
static void r4() { run_rn<&@RN@<4, false>>(); }
static void r8() { run_rn<&@RN@<8, true>>(); }
@MUTANT_ENTRIES@

static int route_owner(const Batch& b, int dest) {
    if (b.c.width == 1) return dest;
    const int first = dest & ~7;
    const int expert = b.ids[dest];
    // Same-token duplicates keep private destinations. Across tokens, only
    // each token's first matching slot belongs to the earliest matching CTA.
    for (int i = first; i < dest; ++i) if (b.ids[i] == expert) return dest;
    for (int i = 0; i < first; ++i) if (b.ids[i] == expert) return i;
    return dest;
}

static void trial(const Case& c, bool require_split, void (*override_lane)() = nullptr) {
    auto weights = std::make_unique<std::array<Expert, 2>>();
    for (int e = 0; e < 2; ++e) {
        pack(c, (*weights)[e].gate, e, 0);
        pack(c, (*weights)[e].up, e, 1);
    }
    cta->experts = weights->data();
    std::vector<uint32_t> x(c.guard ? 0 : c.tokens * kWords);
    GuardedPages protected_x;
    if (c.guard) protected_x.arm();
    uint32_t* const xp = c.guard ? static_cast<uint32_t*>(protected_x.writable()) - kWords : x.data();
    std::array<float, 8> scales{};
    for (int t = c.guard ? 1 : 0; t < c.tokens; ++t) {
        scales[t] = input_scale(t);
        for (int g = 0; g < 8; ++g) for (int i = 0; i < 64; ++i) {
            uint32_t bits = 0;
            for (int b = 0; b < 4; ++b) bits |= activation(c, t, g, 4 * i + b) << (8 * b);
            xp[t * kWords + g * 64 + i] = bits;
        }
    }
    const int rr = c.tokens * 8;
    using Slots = std::array<const void*, 2>;
    const Slots slots{&(*weights)[0], c.missing_expert ? nullptr : &(*weights)[1]};
    const Slots* slot_table = &slots;
    GuardedPages protected_slots;
    if (c.missing_expert) {
        // A routed block must reject a negative expert ID before indexing the table.
        protected_slots.arm();
        slot_table = new (protected_slots.writable()) Slots(slots);
    }
    Batch b{c, slot_table->data(), xp, scales.data(), {}, std::vector<float>(rr * 512)};
    batch = &b;
    b.ids.fill(-1);
    if (c.routes.front().slot >= 0) {
        for (const Route& route : c.routes) if (route.slot >= 0) b.ids[route.slot] = route.expert;
    } else if (c.width == 1) {
        b.ids[3] = 0;
        b.ids[6] = 1;
    } else if (c.guard) {
        b.ids[11] = 0; // token 0 is invalid to read, including at a speculative second-row load.
    } else {
        for (int t = 0; t < c.tokens; ++t) {
            b.ids[8 * t + ((3 * t + 1) % 5)] = 0;
            if (c.repeat && t % 2 == 0) b.ids[8 * t + 6] = 0;
            b.ids[8 * t + 7] = 1;
        }
    }
    std::vector<float> expect(b.out.size(), kCanary);
    std::vector<int> owners(rr, 0);
    for (int a = 0; a < rr; ++a) if (has_route(b, a)) {
        for (int col = 32; col < 64; ++col) expect[a * 512 + col] = oracle(c, b.ids[a], a / 8, col);
    }
    int total_stream = 0;
    bool crossed_projection = false;
    for (int a = 0; a < rr; ++a) {
        if (b.ids[a] < 0 && (c.guard || c.width == 1)) continue;
        blockIdx = {kBlock, a + (c.shared_grid ? (c.tokens + 1) / 2 : 0)};
        std::fill(b.out.begin(), b.out.end(), kCanary);
        cta->trace_reads = 0;
        cta->crossed_projection = false;
        execute(override_lane ? override_lane : c.width == 1 ? run_r1 : c.width == 2 ? r2 : c.width == 4 ? r4 : r8);
        if (!has_route(b, a)) require(cta->trace_reads == 0, "inactive route read packed weights");
        total_stream += cta->trace_reads;
        crossed_projection |= cta->crossed_projection;
        for (int dest = 0; dest < rr; ++dest) {
            const float* row = b.out.data() + dest * 512;
            if (std::all_of(row, row + 512, [](float v) { return v == kCanary; })) continue;
            require(has_route(b, dest), "inactive route written");
            require(a == route_owner(b, dest), "route assigned to the wrong CTA");
            require(++owners[dest] == 1, "route computed by more than one CTA");
            require(std::memcmp(row, expect.data() + dest * 512, 512 * sizeof(float)) == 0,
                    "routed GU differs from the per-half binary32 oracle or overwrote a tile canary");
        }
    }
    for (int a = 0; a < rr; ++a) require(owners[a] == int(has_route(b, a)), "route lost by deduplication");
    require(total_stream > 0, "routed GU did not execute its packed weight stream");
    if (require_split) require(!crossed_projection, "a lane read weights from the other projection");
}

static void cases(bool check_split) {
    for (const Case c : {
        Case{1, 1, 0, 0, 0, false, false}, Case{1, 1, 1, 0, 0.25f, false, false},
        Case{1, 1, 2, 0, 0, false, false}, Case{2, 2, 0, 1, 0, false, true},
        Case{2, 2, 1, 0, 0.25f, false, true}, Case{2, 2, 2, 0, 0, true, true},
        Case{4, 3, 0, 1, 0, false, false}, Case{4, 4, 2, 0, 0.25f, false, false},
        Case{8, 7, 2, 1, 0, false, true}, Case{8, 8, 1, 0, 0.25f, false, true},
    }) trial(c, check_split);
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected one QA witness name");
        const rlimit no_core{0, 0};
        require(setrlimit(RLIMIT_CORE, &no_core) == 0, "cannot disable core dumps");
        auto ctx = std::make_unique<Cta>();
        cta = ctx.get();
        const std::string name = argv[1];
        if (name == "oracle") cases(false);
        else if (name == "projection") cases(true);
        else if (name == "chunk_edges") {
            for (const Case& c : kChunkCases) trial(c, true);
        }
        @RUN_MUTANTS@
        else require(false, "unknown witness");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def build_witness(source):
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    source = re.sub(r'asm volatile\(""[^;]*\);', "", source)
    helpers = [definition(source, name) for name in ("u3_dp12_u4", "u3_dp12_u4_rN", *STREAMS)]
    for i in (2, 3):
        body = helpers[i].index("{") + 1
        helpers[i] = helpers[i][:body] + "\n    trace_stream(wp);" + helpers[i][body:]
    r1, rn = (definition(source, name) for name in (R1, RN))
    if re.search(r"\bu3_gu_half_sum\s*\(", r1 + rn):
        helpers.append(definition(source, "u3_gu_half_sum"))
    scale = change_one(r1, r"\bu3_gu_half_sum(?=\s*\()", "merged_half_sum")
    war = change_one(rn, r"if\s*\(\s*h\s*==\s*0\s*\)\s*(?:\{\s*__syncthreads\(\s*\)\s*;\s*\}|__syncthreads\(\s*\)\s*;)", "")
    route = change_one(rn, r"\bdst_idx\s*>>\s*3\b", "(dst_idx & 7)")
    tail = change_one(rn, r"\bload_row\s*<\s*m_sub\b", "load_row < 2")
    chunk = change_one(rn, r"\boff\s*<\s*tot_cnt\b", "off == 0")
    chunk_war = change_one(rn, r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*tot_cnt\s*\)\s*__syncthreads\(\s*\)\s*;", "")
    mutants = [("scale", scale, R1, "Case{1, 1, 0, 0, 0, false, false}", ""),
               ("war", war, RN, "Case{4, 3, 0, 1, 0, false, false}", "<4, false>"),
               ("route", route, RN, "Case{8, 8, 0, 1, 0, false, true}", "<8, true>"),
               ("tail", tail, RN, "Case{2, 2, 2, 0, 0, true, true}", "<2, true>"),
               ("chunk", chunk, RN, "kFive", "<8, true>"),
               ("chunk_war", chunk_war, RN, "kFive", "<8, true>")]
    entries, calls, built = [], [], set()
    kernels = [*helpers, r1, rn]
    for name, body, original, case, spec in mutants:
        if body is None:
            continue
        alt = f"fault_{name}"
        kernels.append(body.replace(original, alt, 1))
        if original == R1:
            first = HARNESS.index("static void run_r1() {")
            last = HARNESS.index("\n}\n", first) + 2
            entries.append(HARNESS[first:last].replace("run_r1", "run_scale").replace("@R1@", alt))
        else:
            entries.append(f"static void run_{name}() {{ run_rn<&{alt}{spec}>(); }}")
        calls.append(f'else if (name == "{name}") trial({case}, false, run_{name});')
        built.add(name)
    code = (HARNESS.replace("@MUTANT_ENTRIES@", "\n".join(entries))
            .replace("@RUN_MUTANTS@", "\n        ".join(calls))
            .replace("@DEVICE@", "\n\n".join(kernels))
            .replace("@R1@", R1).replace("@RN@", RN))
    return code, built


class MusaWaveN9ProjectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.exe = pathlib.Path(work.name) / "gu-cta-witness"
        code, cls.built_mutants = build_witness(SRC.read_text(encoding="utf-8"))
        result = subprocess.run(
            ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", "-x", "c++", "-", "-o", str(cls.exe)],
            input=code, capture_output=True, text=True, timeout=22,
        )
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_witness(self, mode):
        return subprocess.run([self.exe, mode], capture_output=True, text=True, timeout=15)

    def test_routed_r1_r2_r4_r8_match_scalar_oracle_and_route_ownership(self):
        result = self.run_witness("oracle")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_each_half_cta_streams_only_its_projection(self):
        result = self.run_witness("projection")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_chunk_boundaries_preserve_materialized_route_ownership(self):
        result = self.run_witness("chunk_edges")
        self.assertEqual(result.returncode, 0, result.stderr)
        faults = (
            ("chunk", "route lost by deduplication"),
            ("chunk_war", "routed GU differs from the per-half binary32 oracle"),
        )
        for fault, diagnostic in faults:
            with self.subTest(fault=fault):
                self.assertIn(fault, self.built_mutants, "missing multi-chunk mutation anchor")
                result = self.run_witness(fault)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(diagnostic, result.stderr)

    def test_rejects_bad_scale_missing_war_wrong_token_and_inactive_input_read(self):
        for name in ("scale", "war", "route", "tail"):
            with self.subTest(fault=name):
                self.assertIn(name, self.built_mutants, "missing mutation anchor in the routed split")
                result = self.run_witness(name)
                if name == "tail":
                    self.assertEqual(result.returncode, -signal.SIGSEGV, result.stderr)
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("routed GU differs from the per-half binary32 oracle", result.stderr)


if __name__ == "__main__":
    unittest.main()
