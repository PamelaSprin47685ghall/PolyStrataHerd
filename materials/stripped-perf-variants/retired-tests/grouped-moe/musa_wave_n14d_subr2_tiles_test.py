#!/usr/bin/env python3
"""Run both production SUBR2 layouts with exact output and memory witnesses."""

import hashlib
import importlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest


def peer(name):
    return importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)


CTA = peer("musa_wave_n9b_down_single_tile_test")
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
EXPERTS = SRC / "imma_u4_experts.hip"
GU = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
DOWN = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
R64 = "imma_u4_moe_decode_down_r64_dedup_rN_inline_q512_kernel"
DISPATCH = "imma_launch_moe_dedup_subr2_compute"
QUANT = "u4_quant_h512_256t"
LAYOUT = "HERD_MUSA_MOE_SUBR2_LAYOUT"
R64_ENV = "HERD_MUSA_MOE_DEDUP_DOWN_R64"


DEVICE_HOST = r'''
#define __expf expf

constexpr int input_width = 2048, hidden_width = 512, outputs = 2048;
constexpr size_t code_words = size_t(input_width) * hidden_width / 32u;
// Extra addressable storage makes a bad tail prefetch observable before a host read.
constexpr size_t metadata_step = 2 * outputs * sizeof(uint32_t) + sizeof(uint4);
constexpr size_t stride = code_words + 6 * metadata_step / sizeof(uint4) + 16 * 256u;
constexpr float gate_os = 0.317f, up_os = 1.073f, down_os = 0.629f;
enum Mat { gate, up, down, shared_gate, shared_up, shared_down };
enum Role { routed, duplicate, suppressed, shared, vacant, unregistered };
struct Case {
    int r, n, count, bx;
    Role role;
    bool append, zeros, clamp;
};

static unsigned hash(unsigned v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
static int code(int mat, int c, int j) {
    return int(hash(unsigned(j + 2048 * c) ^ (0x9e3779b9u * unsigned(mat + 1))) & 15u);
}
static float weight_scale(int mat, int c) {
    return float(int(hash(unsigned(c + 8192 * mat)) % 109u) + 1) * 0.00013791f;
}
static constexpr size_t scale_off(int mat) {
    // Routed GU has one relative offset for both planes. Their bases differ.
    const int bank = (mat == up) ? gate : mat;
    return code_words * sizeof(uint4) + size_t(bank + 1) * metadata_step;
}
static constexpr size_t sum_off(int mat) {
    return scale_off(mat) + size_t(mat % 3 == down ? outputs : hidden_width) * sizeof(float);
}
struct Weights {
    std::vector<uint4> words;
    Weights() : words(6 * stride, make_uint4(0x7fc000a5u, 0x7fc000a5u, 0x7fc000a5u, 0x7fc000a5u)) {
        for (int mat = 0; mat < 6; ++mat) {
            const bool d = mat % 3 == down;
            const int k = d ? hidden_width : input_width;
            const int cols = d ? outputs : hidden_width;
            auto* p = words.data() + mat * stride;
            auto* bytes = reinterpret_cast<uint8_t*>(p);
            auto* sc = reinterpret_cast<float*>(bytes + scale_off(mat));
            auto* su = reinterpret_cast<uint32_t*>(bytes + sum_off(mat));
            for (int c = 0; c < cols; ++c) {
                sc[c] = weight_scale(mat, c);
                su[c] = 0;
                for (int kt = 0; kt < k / 128; ++kt) for (int lane = 0; lane < 4; ++lane) {
                    uint32_t w[4]{};
                    for (int q = 0; q < 4; ++q) for (int i = 0; i < 4; ++i) {
                        const int j = kt * 128 + q * 32 + lane * 4 + i;
                        const unsigned lo = unsigned(code(mat, c, j));
                        const unsigned hi = unsigned(code(mat, c, j + 16));
                        w[q] |= (lo | (hi << 4)) << (i * 8);
                        su[c] += lo + hi;
                    }
                    const size_t idx = (size_t(c / 64) * (k / 128) + kt) * 256 + (c % 64) * 4 + lane;
                    p[idx] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }
        }
    }
    const uint8_t* bytes(Mat m) const { return reinterpret_cast<const uint8_t*>(words.data() + m * stride); }
};

struct Inputs {
    Case c;
    const Weights& w;
    int by = 0;
    int sh_slots;
    int rr;
    std::array<int32_t, 64> ids;
    std::array<const void*, 4> slots;
    std::vector<int> dest;
    std::vector<uint32_t> x, xsum;
    std::vector<float> xsc, route_h, sh_h;
    std::vector<float> route_gu, shared_gu, route_down, shared_dn;
    Inputs(Case c_, const Weights& w_)
        : c(c_), w(w_), sh_slots(c.append ? (c.n + 1) / 2 : 0), rr(c.n * 8),
          x(c.n * 512), xsum(c.n), xsc(c.n), route_h(rr * hidden_width), sh_h(c.n * hidden_width),
          route_gu(rr * hidden_width + 16, canary), shared_gu(c.n * hidden_width + 16, canary),
          route_down(rr * outputs + 16, canary), shared_dn(c.n * outputs + 16, canary) {
        ids.fill(-1);
        slots = {nullptr, w.bytes(gate), nullptr, nullptr};
        if (c.role == shared) {
            require(sh_slots > 0, "bad shared test geometry");
            by = sh_slots - 1;
            for (int t = by * 2; t < c.n; ++t) dest.push_back(t);
        } else if (c.role == routed) {
            require(c.count <= c.n, "bad routed test geometry");
            for (int t = 0; t < c.count; ++t) {
                const int d = t * 8 + (t == 7 ? 7 : ((3 + 5 * t) % 7));
                ids[d] = 1;
                if (d % 8 != 7) ids[t * 8 + 7] = 1;
                dest.push_back(d);
            }
            by = sh_slots + dest.front();
        } else {
            const int d = rr - 1;
            by = sh_slots + d;
            if (c.role == duplicate) {
                ids[0] = ids[d - 7] = ids[d] = 1;
                dest.push_back(d);
            } else if (c.role == suppressed) {
                ids[3] = ids[d - 7] = 1;
                by = sh_slots + d - 7;
            } else if (c.role == unregistered) {
                ids[d] = 2;
            }
        }
        const int zero_tok = dest.empty() ? 0 : (c.role == shared ? dest.front() : dest.front() / 8);
        for (int t = 0; t < c.n; ++t) {
            const bool zero = c.zeros && t == zero_tok;
            xsc[t] = zero ? 0.0f : float(t + 1) * 0.007013f;
            for (int j = 0; j < input_width; ++j) {
                const int q = zero ? 0 : int(hash(unsigned(t * input_width + j + 9)) % 255u) - 127;
                x[t * 512 + j / 4] |= unsigned(q + 128) << ((j % 4) * 8);
                xsum[t] += unsigned(q + 128);
            }
        }
        auto fill_h = [&](std::vector<float>& hs, int salt) {
            for (int j = 0; j < int(hs.size()); ++j) {
                hs[j] = float(int(hash(unsigned(j + salt)) % 2003u) - 1001) * 0.007319f;
            }
            if (c.zeros && !dest.empty() && (c.role == shared) == (salt == 71)) {
                std::fill_n(hs.begin() + dest.front() * hidden_width, hidden_width, 0.0f);
            }
        };
        fill_h(route_h, 49);
        fill_h(sh_h, 71);
    }
    bool is_sh() const { return c.role == shared; }
    int k_tile() const { return is_sh() ? shared_gate : gate; }
    int chunk_count() const { return (int(dest.size()) + 1) / 2; }
};

static Inputs* input;
static bool active, doing_down, candidate;
static std::vector<size_t> weights_read;
static std::vector<int> x_read, h_quant;
static std::array<int, 256> slot_reads;

static const void* read_slot(const void* const* table, int eid) {
    const int want = input->c.role == unregistered ? 2 : 1;
    require(table == input->slots.data() && eid == want, "expert slot read used a stale route ID");
    ++slot_reads[threadIdx.x];
    return table[eid];
}

[[maybe_unused]] static void record_publish() {
    if (!input->is_sh()) {
        require(std::all_of(slot_reads.begin(), slot_reads.end(), [](int n) { return n == 1; }),
                "selected overwrote route IDs before all lanes selected their expert");
    }
}

static const uint4* checked_weight(const uint4* src) {
    if (!active) return src;
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto base = reinterpret_cast<uintptr_t>(input->w.words.data());
    const auto bytes = input->w.words.size() * sizeof(uint4);
    if (addr < base || addr - base >= bytes) return src;
    require((addr - base) % sizeof(uint4) == 0, "unaligned vector read");
    const size_t index = (addr - base) / sizeof(uint4);
    const int mat = int(index / stride);
    const size_t off = index % stride;
    const int bank = input->k_tile();
    const int tid = threadIdx.x;
    const int iteration = cta->loads[tid]++;
    require(doing_down ? mat == bank + 2 : (mat == bank || mat == bank + 1), "weight read used wrong projection");
    require(off < code_words, "weight read beyond codes");
    if (candidate && !doing_down) {
        const int tile = iteration % 16;
        const size_t expected = size_t(input->c.bx / 2 * 16 + tile) * 256u
                              + size_t(input->c.bx % 2 * 128 + (tid & 127));
        require(mat == bank + (tid >> 7), "GU half used wrong projection");
        require(off == expected, "GU pass address differs");
    }
    if (candidate && doing_down) {
        const int step = iteration % 8;
        const size_t expected = size_t((input->c.bx * 2 + step / 4) * 4 + step % 4) * 256u + tid;
        require(off == expected, "DOWN tile address differs");
    }
    weights_read.push_back(size_t(mat) * stride + off);
    return src;
}

static uint32_t read_x(const uint32_t* src) {
    const auto addr = reinterpret_cast<uintptr_t>(src), base = reinterpret_cast<uintptr_t>(input->x.data());
    require(addr >= base && addr - base < input->x.size() * sizeof(uint32_t), "GU read inactive X row");
    ++x_read[(addr - base) / sizeof(uint32_t)];
    return *src;
}

static void record_quant(const float* ptr, int tid) {
    const auto& buf = input->is_sh() ? input->sh_h : input->route_h;
    const auto addr = reinterpret_cast<uintptr_t>(ptr), base = reinterpret_cast<uintptr_t>(buf.data());
    const size_t pitch = hidden_width * sizeof(float);
    require(addr >= base && addr - base < buf.size() * sizeof(float) && (addr - base) % pitch == 0,
            "DOWN quantized inactive H512 row");
    if (tid == 0) ++h_quant[(addr - base) / pitch];
}

@DEVICE@

static void equal_output(const std::vector<float>& got, const std::vector<float>& want, const char* field) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            std::cerr << field << " at " << i << ": " << got[i] << " != " << want[i] << '\n';
            require(false, field);
        }
    }
}

static void check_reads() {
    std::vector<size_t> want;
    const auto& a = *input;
    const int bank = a.k_tile();
    for (int pass = 0; pass < a.chunk_count(); ++pass) {
        if (doing_down) {
            for (int col = a.c.bx * 128; col < (a.c.bx + 1) * 128; ++col) {
                for (int kt = 0; kt < 4; ++kt) for (int l = 0; l < 4; ++l) {
                    want.push_back(size_t(bank + 2) * stride + (size_t(col / 64) * 4 + kt) * 256 + (col % 64) * 4 + l);
                }
            }
        } else {
            for (int m : {bank, bank + 1}) for (int col = a.c.bx * 32; col < (a.c.bx + 1) * 32; ++col) {
                for (int kt = 0; kt < 16; ++kt) for (int l = 0; l < 4; ++l) {
                    want.push_back(size_t(m) * stride + (size_t(col / 64) * 16 + kt) * 256 + (col % 64) * 4 + l);
                }
            }
        }
    }
    std::sort(want.begin(), want.end());
    std::sort(weights_read.begin(), weights_read.end());
    require(weights_read == want, "weight address multiset differs");
    if (candidate) {
        const int expected = !a.is_sh() && (!a.dest.empty() || a.c.role == unregistered) ? 1 : 0;
        require(std::all_of(slot_reads.begin(), slot_reads.end(), [=](int n) { return n == expected; }),
                "candidate resolved the expert slot more than once or read an inactive slot");
    }
    if (doing_down) {
        std::vector<int> rows(h_quant.size());
        for (int d : a.dest) ++rows[d];
        require(rows == h_quant, "DOWN quantized a row more or less than once");
    } else {
        std::vector<int> words(x_read.size());
        for (int d : a.dest) {
            const int tok = a.is_sh() ? d : d / 8;
            for (int j = 0; j < 512; ++j) ++words[tok * 512 + j];
        }
        require(words == x_read, "GU activation read multiset differs");
    }
}

static void check_gu() {
    const auto& a = *input;
    std::vector<float> route(a.route_gu.size(), canary), shared(a.shared_gu.size(), canary);
    auto& out = a.is_sh() ? shared : route;
    const int m = a.k_tile();
    const float clamp = a.is_sh() ? (a.c.clamp ? 1.27f : 0.0f) : (a.c.clamp ? 0.17f : 0.0f);
    for (int d : a.dest) {
        const int t = a.is_sh() ? d : d / 8;
        for (int c = a.c.bx * 32; c < (a.c.bx + 1) * 32; ++c) {
            int g = 0, u = 0;
            for (int j = 0; j < input_width; ++j) {
                const int v = int((a.x[t * 512 + j / 4] >> (j % 4 * 8)) & 255u) - 128;
                g += (code(m, c, j) - 8) * v;
                u += (code(m + 1, c, j) - 8) * v;
            }
            float gv = float(g) * ((weight_scale(m, c) * (a.is_sh() ? gate_os : 1.0f)) * a.xsc[t]);
            float uv = float(u) * ((weight_scale(m + 1, c) * (a.is_sh() ? up_os : 1.0f)) * a.xsc[t]);
            if (clamp > 0) { gv = fminf(gv, clamp); uv = fminf(fmaxf(uv, -clamp), clamp); }
            out[d * hidden_width + c] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
    equal_output(a.route_gu, route, "GU output bits differ");
    equal_output(a.shared_gu, shared, "GU output bits differ");
}

static void check_down() {
    const auto& a = *input;
    std::vector<float> route(a.route_down.size(), canary), shared(a.shared_dn.size(), canary);
    auto& out = a.is_sh() ? shared : route;
    const auto& h = a.is_sh() ? a.sh_h : a.route_h;
    const int m = a.k_tile() + 2;
    for (int d : a.dest) {
        const float* p = h.data() + d * hidden_width;
        float am = 0.0f;
        for (int j = 0; j < hidden_width; ++j) am = std::max(am, std::abs(p[j]));
        const float sc = am > 0.0f ? am * (1.0f / 127.0f) : 0.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int q[hidden_width];
        for (int j = 0; j < hidden_width; ++j) q[j] = std::clamp(int(std::nearbyint(p[j] * inv)), -127, 127);
        for (int c = a.c.bx * 128; c < (a.c.bx + 1) * 128; ++c) {
            int acc = 0;
            for (int j = 0; j < hidden_width; ++j) acc += (code(m, c, j) - 8) * q[j];
            out[d * outputs + c] = float(acc) * ((weight_scale(m, c) * (a.is_sh() ? down_os : 1.0f)) * sc);
        }
    }
    equal_output(a.route_down, route, "DOWN output bits differ");
    equal_output(a.shared_dn, shared, "DOWN output bits differ");
}

template <auto Kernel> static void run_gu() {
    auto& a = *input;
    Kernel(a.slots.data(), a.ids.data(), a.x.data(), a.xsc.data(), a.xsum.data(), a.route_gu.data(),
           0, stride * sizeof(uint4), scale_off(gate), sum_off(gate), a.c.n, a.rr, a.c.clamp ? 0.17f : 0.0f,
           a.w.bytes(shared_gate), scale_off(shared_gate), sum_off(shared_gate),
           a.w.bytes(shared_up), scale_off(shared_up), sum_off(shared_up),
           a.shared_gu.data(), a.c.clamp ? 1.27f : 0.0f, gate_os, up_os);
}

template <auto Kernel> static void run_down() {
    auto& a = *input;
    Kernel(a.slots.data(), a.ids.data(), a.route_h.data(), a.route_down.data(),
           stride * sizeof(uint4) * 2u, scale_off(down), sum_off(down), outputs, a.c.n, a.rr,
           a.w.bytes(shared_down), scale_off(shared_down), sum_off(shared_down),
           a.sh_h.data(), a.shared_dn.data(), down_os,
           nullptr, nullptr, nullptr);
}

static void run(const Case& c, const Weights& w, bool is_down, bool use_candidate, void (*step)(),
                void (*prepare)(Inputs&) = nullptr) {
    Inputs a(c, w);
    if (prepare) prepare(a);
    input = &a;
    doing_down = is_down;
    candidate = use_candidate;
    weights_read.clear();
    weights_read.reserve(a.chunk_count() * 2048u);
    x_read.assign(a.x.size(), 0);
    slot_reads.fill(0);
    h_quant.assign((a.is_sh() ? a.sh_h : a.route_h).size() / hidden_width, 0);
    blockIdx = {c.bx, a.by};
    active = true;
    execute(step);
    active = false;
    check_reads();
    if (is_down) check_down(); else check_gu();
}

template <int R, bool Shared> static void compare(const Case& c, const Weights& w, bool next) {
    if (next) {
        run(c, w, false, true, run_gu<&@GU@<R, Shared, true>>);
        run(c, w, true, true, run_down<&@DOWN@<R, Shared, true>>);
    } else {
        run(c, w, false, false, run_gu<&@GU@<R, Shared, false>>);
        run(c, w, true, false, run_down<&@DOWN@<R, Shared, false>>);
    }
}

static void matrix(bool next, const Weights& w) {
    // Same requirement subset, different hazards: route ownership, chunk tail, or shared tail.
    static constexpr Case cases[] = {
        {4, 3, 1, 0, routed, false, true, false},
        {4, 4, 2, 15, routed, true, false, true},
        {4, 4, 3, 15, routed, false, true, true},
        {4, 4, 3, 0, routed, true, false, true},
        {8, 8, 5, 15, routed, true, false, false},
        {8, 7, 7, 15, routed, false, true, false},
        {8, 8, 8, 0, routed, true, false, true},
        {8, 8, 8, 15, routed, false, false, false},
        {8, 8, 8, 15, routed, true, false, true},
        {8, 8, 0, 15, duplicate, true, false, true},
        {4, 4, 0, 1, suppressed, false, false, false},
        {4, 3, 0, 15, shared, true, true, true},
        {4, 4, 0, 0, shared, true, false, true},
        {8, 7, 0, 15, shared, true, false, true},
        {8, 8, 0, 15, shared, true, true, false},
        {4, 3, 0, 15, vacant, false, false, false},
        {8, 7, 0, 1, unregistered, true, false, false},
    };
    for (const auto& c : cases) {
        try {
            if (c.r == 4 && c.append) compare<4, true>(c, w, next);
            if (c.r == 4 && !c.append) compare<4, false>(c, w, next);
            if (c.r == 8 && c.append) compare<8, true>(c, w, next);
            if (c.r == 8 && !c.append) compare<8, false>(c, w, next);
        } catch (const std::exception&) {
            std::cerr << "R=" << c.r << " n=" << c.n << " count=" << c.count << " bx=" << c.bx
                      << " role=" << c.role << " append=" << c.append << '\n';
            throw;
        }
    }
}

@DISPATCH_HOST@

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    try {
        if (mode == "dispatch") { dispatch_cases(); return 0; }
        const auto sim = std::make_unique<Cta>();
        cta = sim.get();
        const Weights w;
        if (mode == "legacy") matrix(false, w);
        else if (mode == "candidate") matrix(true, w);
        @RUN_FAULTS@
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''

DISPATCH_HOST = r'''
using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
static int cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
static size_t imma_align16(size_t n) { return (n + 15u) & ~size_t(15u); }
static uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept { return nullptr; }
struct dim3 {
    int x, y;
    explicit dim3(int a, int b) : x(a), y(b) {}
};
@METADATA@

template <int R, bool Shared, bool New = false, class... Arg>
static void submit_gu(dim3 g, int threads, int smem, void* stream, Arg...) {
    require(threads == 256 && smem == 0 && stream != nullptr, "GU launch geometry");
    std::cout << "gu " << R << ' ' << Shared << ' ' << New << ' ' << g.x << ' ' << g.y << '\n';
}
template <int R, bool Shared, bool New = false, bool Preq = false, class... Arg>
static void submit_down(dim3 g, int threads, int smem, void* stream, Arg...) {
    require(threads == 256 && smem == 0 && stream != nullptr, "DOWN launch geometry");
    std::cout << "down " << R << ' ' << Shared << ' ' << New << ' ' << g.x << ' ' << g.y << '\n';
}
template <int R, bool Shared, class... Arg>
static void submit_r64(dim3 g, int threads, int smem, void* stream, Arg...) {
    require(threads == 256 && smem == 0 && stream != nullptr, "R64 launch geometry");
    std::cout << "r64 " << R << ' ' << Shared << " 0 " << g.x << ' ' << g.y << '\n';
}
template <class... Arg>
static void submit_quant(unsigned, int, int, void*, Arg...) {}
@DISPATCH@

template <int R> static void dispatch_rows(int n) {
    ImmaU4ExpertLayer info;
    info.n_embd = 2048;
    ImmaCompactX cx{};
    ImmaU4DenseMeta weight;
    ImmaU4SharedAppend shared;
    shared.w_down = &weight;
    void* stream = &info;
    const int rr = n * 8;
    for (int role = 0; role < 3; ++role) {
        @DISPATCH_NAME@<R>(nullptr, info, cx, nullptr, &shared, role != 0, role == 2,
            nullptr, nullptr, n, rr, rr + int(role == 2), rr + int(role != 0), 0.0f,
            nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, stream);
    }
}
static void dispatch_cases() { dispatch_rows<4>(3); dispatch_rows<8>(8); }
'''


def plain_source(source):
    # The host compiler does not implement mp_21's +R register lifetime constraint.
    return re.sub(r'asm volatile\(""[^;]*\);', "", re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S))


def host_fn(src, name):
    src, count = re.subn(rf"(?m)^static inline (?=[^\n]*\b{re.escape(name)}\()", "__device__ static inline ", src, count=1)
    if count != 1:
        raise AssertionError(f"missing dispatch function {name}")
    return CTA.definition(src, name)


def read_probe(body):
    # Preserve the production address expression, instrument only its global load.
    return re.sub(r"\b(x_u32|x[01])\[([^\[\]\n]+)\]", r"read_x(\1 + (\2))", body)


PUBLISH = re.compile(r"\bs_ti_u\.selected\s*=\s*\{[^{}]*\};")


def trace_routes(body):
    # Observe the actual table reads and the handoff from the retired route IDs.
    body = re.sub(r"\bd_slots_layer\[([^\[\]\n]+)\]", r"read_slot(d_slots_layer, \1)", body)
    return PUBLISH.sub(lambda m: "record_publish();\n            " + m[0], body)


def selected_mutant(body, old, new):
    return PUBLISH.sub(lambda m: CTA.mutate(m[0], old, new), body, count=1)


def without_retirement_barrier(body):
    publish = PUBLISH.search(body)
    assert publish is not None, "no selected descriptor to publish"
    barrier = "__syncthreads();"
    at = body.rfind(barrier, 0, publish.start())
    assert at >= 0, "no route retirement barrier"
    return body[:at] + body[at + len(barrier):]


def trace_vector_reads():
    prelude, marker, _ = CTA.HOST.partition("static void record_u4(const uint4* src) {")
    assert marker, "host CTA harness no longer exposes the vector-load boundary"
    prelude = CTA.mutate(prelude, r"record_u4\(&v\);\s*x = v\.x; y = v\.y; z = v\.z; w = v\.w;",
                         "const uint4* p = checked_weight(&v);\n        x = p->x; y = p->y; z = p->z; w = p->w;")
    return (prelude.replace("#include <iostream>", "#include <iostream>\n#include <cstdlib>\n#include <type_traits>")
                   .replace("static void record_u4(const uint4* src);", "static const uint4* checked_weight(const uint4* src);")
                   + "static uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }\n")


def dispatch_code(src):
    blob = "\n".join(host_fn(src, name) for name in (
        "imma_musa_moe_layout_value", "imma_musa_moe_subr2_layout", "imma_musa_moe_down_prequant_enabled",
        "imma_musa_moe_dedup_down_r64_enabled", "imma_launch_moe_dedup_down_r64", DISPATCH,
    ))
    for name, mock in ((GU, "submit_gu"), (DOWN, "submit_down"), (R64, "submit_r64")):
        pat = rf"\b{re.escape(name)}\s*(<[^;]*?>)\s*<<<\s*(.*?)\s*>>>\s*\("
        blob, count = re.subn(pat, lambda m: f"{mock}{m[1]}({m[2]}, ", blob, flags=re.S)
        if count == 0:
            raise AssertionError(f"no production launch for {name}")
    blob = re.sub(
        r"\bimma_u4_quant_h512_batch_kernel\s*<<<\s*(.*?)\s*>>>\s*\(",
        r"submit_quant(\1, ",
        blob,
        flags=re.S,
    )
    repack = (SRC / "imma_repack.hpp").read_text(encoding="utf-8")
    experts = (SRC / "imma_u4_experts.hpp").read_text(encoding="utf-8")
    metadata = [CTA.definition(repack, "ImmaCompactX")]
    metadata.extend(CTA.definition(experts, sym) for sym in ("ImmaU4DenseMeta", "ImmaU4ExpertLayer", "ImmaU4SharedAppend"))
    return (DISPATCH_HOST.replace("@METADATA@", "\n\n".join(metadata)).replace("@DISPATCH@", blob)
                         .replace("@DISPATCH_NAME@", DISPATCH))


def build_witness():
    src = plain_source(EXPERTS.read_text(encoding="utf-8"))
    gu = read_probe(CTA.definition(src, GU))
    down = CTA.definition(src, DOWN)
    q = CTA.definition(src, QUANT)
    at = q.index("{") + 1
    quant = q[:at] + "\n    record_quant(h_row_ptr, tid);" + q[at:]
    kernels = [CTA.definition(src, sym) for sym in ("u4_block_max_256_shfl", "u4_block_sum_256_shfl")]
    kernels += [quant, gu, down]
    pass_jump = CTA.mutate(gu, r"\(9u\s*-\s*kTiles\)\s*\*\s*256u", "5u * 256u")
    tail = CTA.mutate(gu, r"else\s+if\s*\(\s*pass\s*==\s*0\s*\)(?=\s*\{\s*wg_it)", "else")
    war = CTA.mutate(gu, r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\(\)\s*;", "")
    tile = CTA.mutate(down, r"wp0\s*\+\s*size_t\(tile\)\s*\*\s*4u\s*\*\s*256u", "wp0")
    double_q = CTA.mutate(down, rf"{QUANT}\([^;]+;", lambda m: f"{m[0]}\n{m[0]}")
    clauses = []
    def fault(tag, mutated, orig, role="routed", append=False):
        launch = "down" if orig == DOWN else "gu"
        name = "mut_" + tag.replace("-", "_")
        kernels.append(mutated.replace(orig, name, 1))
        shared = str(append).lower()
        coords = f"{{8,8,7,15,{role},{shared},false,true}}"
        clauses.append(f'else if (mode == "{tag}") run({coords}, w, '
                       f'{str(launch == "down").lower()}, true, run_{launch}<&{name}<8, {shared}, true>>);')

    for tag, mutated, orig in (("pass_jump", pass_jump, GU), ("last_prefetch", tail, GU),
                               ("war", war, GU), ("tile", tile, DOWN), ("repeat-quant", double_q, DOWN)):
        fault(tag, mutated, orig)
    if PUBLISH.search(gu):
        fault("gu-retire", without_retirement_barrier(gu), GU, append=True)
        fault("gu-offset", selected_mutant(gu, r"\bsh_g_sc_off\b", "gu_scales_off"), GU, "shared", append=True)
        fault("gu-high-pack", selected_mutant(gu, r"\bdst_pack\b", "uint32_t(dst_pack)"), GU, append=True)
    if PUBLISH.search(down):
        fault("down-retire", without_retirement_barrier(down), DOWN, append=True)
        fault("down-offset", selected_mutant(down, r"\bsh_d_su_off\b", "d_wsums_off"), DOWN, "shared", append=True)
        fault("down-high-pack", selected_mutant(down, r"\bdst_pack\b", "uint32_t(dst_pack)"), DOWN, append=True)
    device = "\n\n".join(trace_routes(kernel) for kernel in kernels)
    cpp = (DEVICE_HOST.replace("@DISPATCH_HOST@", dispatch_code(src)).replace("@DEVICE@", device)
                      .replace("@RUN_FAULTS@", "\n        ".join(clauses)).replace("@GU@", GU).replace("@DOWN@", DOWN))
    return trace_vector_reads() + cpp


class Subr2TilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.witness = pathlib.Path(temp.name) / "subr2"
        built = subprocess.run(["c++", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
                                "-x", "c++", "-", "-o", str(cls.witness)],
                               input=build_witness(), text=True, capture_output=True, timeout=30)
        if built.returncode:
            raise AssertionError(built.stderr)

    def run_witness(self, mode, setting=None, r64=False):
        env = {k: v for k, v in os.environ.items() if k not in (LAYOUT, R64_ENV)}
        if setting is not None:
            env[LAYOUT] = setting
        if r64:
            env[R64_ENV] = "1"
        return subprocess.run([str(self.witness), mode], env=env, text=True, capture_output=True, timeout=15)

    def test_baseline_against_independent_integer_and_float_oracle(self):
        result = self.run_witness("legacy")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_candidate_preserves_bits_and_all_read_sets(self):
        result = self.run_witness("candidate")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dispatch_selects_independent_variants_without_displacing_r64(self):
        settings = [(None, False, 1, 1), ("0", False, 0, 0),
                    ("gu", False, 1, 0), ("down", False, 0, 1), ("both", False, 1, 1),
                    ("both", True, 1, 0)]
        for setting, r64, gu, down in settings:
            with self.subTest(setting=setting, r64=r64):
                result = self.run_witness("dispatch", setting, r64)
                self.assertEqual(result.returncode, 0, result.stderr)
                want = []
                for r, n in ((4, 3), (8, 8)):
                    rr, shared = n * 8, (n + 1) // 2
                    for ga, da in ((0, 0), (0, 1), (1, 1)):
                        want.append(f"gu {r} {ga} {gu} 16 {rr + ga * shared}")
                        want.append(f"{'r64' if r64 else 'down'} {r} {da} {down} {32 if r64 else 16} {rr + da * shared}")
                self.assertEqual(result.stdout.splitlines(), want)

    def test_bad_pass_tail_tile_quantization_and_war_are_rejected(self):
        faults = (("pass_jump", "GU pass address differs"), ("last_prefetch", "weight read beyond codes"),
                  ("war", "GU output bits differ"), ("tile", "DOWN tile address differs"),
                  ("repeat-quant", "DOWN quantized a row more or less than once"),
                  ("gu-retire", "selected overwrote route IDs before all lanes selected their expert"),
                  ("down-retire", "selected overwrote route IDs before all lanes selected their expert"),
                  ("gu-offset", "GU output bits differ"), ("down-offset", "DOWN output bits differ"),
                  ("gu-high-pack", "GU output bits differ"),
                  ("down-high-pack", "DOWN quantized a row more or less than once"))
        for mode, message in faults:
            with self.subTest(fault=mode):
                result = self.run_witness(mode)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)


class Subr2ElfTest(unittest.TestCase):
    def test_mp21_resources_if_source_matched(self):
        data_file = os.environ.get("HERD_WAVE_N14D_ELF_JSON")
        if not data_file:
            self.skipTest("no source-matched mp_21 ELF audit supplied")
        data = json.loads(pathlib.Path(data_file).read_text(encoding="utf-8"))
        for file in (EXPERTS, SRC / "decode.cu", SRC / "imma_repack.hip"):
            rel = file.relative_to(SRC.parents[2]).as_posix()
            self.assertEqual(data.get("source_sha256", {}).get(rel), hashlib.sha256(file.read_bytes()).hexdigest(),
                             f"ELF source digest missing or stale: {rel}")
        names = {f"{kernel}<{r},{sh},{arm}>" for kernel in (GU, DOWN) for r in (4, 8)
                 for sh in ("true", "false") for arm in ("true", "false")}
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(names))) + r")(?=\(|$)")
        resources = {}
        num = peer("musa_wave_n5a_o08_qsa_prep_vgpr64_test")._elf_num
        for row in data["decode"]["kernels"]:
            hit = pattern.search(re.sub(r"\s+", "", row["name"]))
            if hit is None:
                continue
            name = hit[0]
            self.assertNotIn(name, resources, "ambiguous ELF resources")
            resources[name] = num(row, ("vgpr", "temp_reg_count", "vgprs"))
            with self.subTest(kernel=name):
                self.assertGreater(resources[name], 0)
                self.assertEqual(num(row, ("priv", "private_memory_size")), 0)
                self.assertEqual(num(row, ("atom", "global_atomic_count", "atomics")), 0)
                self.assertLessEqual(num(row, ("smem", "shared_memory_size", "shared_mem")), 3072)
        self.assertEqual(set(resources), names)
        for name in sorted(name for name in names if name.endswith(",true>")):
            prior = name.removesuffix(",true>") + ",false>"
            print(f"N14-D {prior}: {resources[prior]} -> {resources[name]} VGPR (target <=64)")


if __name__ == "__main__":
    unittest.main()
