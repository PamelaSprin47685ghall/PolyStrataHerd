#!/usr/bin/env python3
"""Run the production U3 DOWN entry points, including their U4 Shared path, on a host CTA."""

import pathlib
import re
import subprocess
import tempfile
import unittest


SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hip"
R1 = "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel"
RN = "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
TILES = "u4_down_two_tiles"


def definition(text, name):
    start = re.search(
        rf"(?m)^(?:template <[^\n]+>\n)?(?:__device__|__global__|struct)[^{{;]*?\b{name}\b[^{{;]*?\{{",
        text,
    )
    if start is None:
        raise AssertionError(f"Missing definition: {name}")
    depth = 1
    for end in range(start.end(), len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start.start():end + 1] + (";" if start.group().startswith("struct") else "")
    raise AssertionError(f"Unclosed definition: {name}")


def mutate(body, pattern, replacement):
    out, count = re.subn(pattern, replacement, body, count=1)
    if count != 1:
        raise AssertionError(f"Missing mutation location: {pattern}")
    return out


HOST = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
using std::max;
using std::min;

constexpr int threads = 256, warp_size = 32, k = 512, cols = 256, bx = 1, tile_cols = 64;
constexpr size_t tile_u3 = 6 * 128, tile_u4 = 4 * 256;
constexpr float canary = -712345.25f, dscale = 0.137f;
struct Index { int x, y; } threadIdx{}, blockIdx{};
struct alignas(8) float2 { float x, y; };
struct uint4;
static void record_u4(const uint4* src);
struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
    uint4(const uint4& v) { *this = v; }
    uint4& operator=(const uint4& v) {
        record_u4(&v);
        x = v.x; y = v.y; z = v.z; w = v.w;
        return *this;
    }
};
static_assert(sizeof(uint4) == 16);
using __half = uint16_t;
static float __half2float(__half v) {
    const int e = int(v >> 10) & 31;
    const float f = std::ldexp(float((v & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return v & 32768 ? -f : f;
}
static int __float2int_rn(float v) { return int(std::nearbyint(v)); }
static uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t sum) {
    for (int i = 0; i < 32; i += 8) sum += ((a >> i) & 255) * ((b >> i) & 255);
    return sum;
}
static void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

// A warp can run ahead of any other warp until the next CTA barrier.
enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[16384];
    Phase phase;
    uint32_t sent, recv;
    int key;
};
struct Cta {
    std::array<Lane, threads> lanes;
    ucontext_t host{};
    void (*step)();
    std::exception_ptr error;
    const uint4* u4 = nullptr;
    bool serial = false;
    std::array<int, threads> loads{};
    const float* h;
    int rows;
    std::array<int, 64> quantized{};
};
static Cta* cta;
static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "cannot suspend lane");
}
#define __syncthreads() suspend(Phase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == sizeof(uint32_t));
    require(mask == 0xffffffffu && off > 0 && off < warp_size, "invalid shuffle");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, sizeof(value));
    suspend(Phase::shuffle, off);
    std::memcpy(&value, &l.recv, sizeof(value));
    return value;
}
static void entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
}
static void execute(void (*step)()) {
    cta->step = step;
    cta->error = {};
    cta->loads.fill(0);
    cta->quantized.fill(0);
    for (auto& l : cta->lanes) {
        require(getcontext(&l.ctx) == 0, "cannot initialize lane");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, entry, 0);
    }
    for (;;) {
        bool work = false;
        for (int base = threads - warp_size; base >= 0 && !work; base -= warp_size) {
            auto* lanes = cta->lanes.data() + base;
            for (int l = 0; l < warp_size; ++l) {
                if (lanes[l].phase != Phase::ready) continue;
                threadIdx.x = base + l;
                require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "cannot resume lane");
                if (cta->error) std::rethrow_exception(cta->error);
                work = true;
            }
            if (lanes[0].phase != Phase::shuffle) continue;
            const int off = lanes[0].key;
            for (int l = 0; l < warp_size; ++l) {
                require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
                lanes[l].recv = lanes[l ^ off].sent;
            }
            for (int l = 0; l < warp_size; ++l) lanes[l].phase = Phase::ready;
            work = true;
        }
        if (work) continue;
        auto& lanes = cta->lanes;
        if (std::all_of(lanes.begin(), lanes.end(), [](const Lane& l) { return l.phase == Phase::done; })) return;
        const int barrier = lanes[0].key;
        for (auto& l : lanes) require(l.phase == Phase::barrier && l.key == barrier, "divergent CTA barrier");
        for (auto& l : lanes) l.phase = Phase::ready;
    }
}

static void record_u4(const uint4* src) {
    if (!cta || !cta->u4) return;
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    const auto base = reinterpret_cast<std::uintptr_t>(cta->u4);
    if (addr < base || addr - base >= (cols / tile_cols) * tile_u4 * sizeof(uint4)) return;
    const size_t i = (addr - base) / sizeof(uint4);
    const int count = cta->loads[threadIdx.x]++;
    if (cta->serial) {
        const size_t expected = (2 * bx + count / 4) * tile_u4 + (count % 4) * threads + threadIdx.x;
        require(count < 8 && i == expected, "U4 Shared weight tiles interleaved or reread");
    }
}
static void record_quant(const float* ptr, int tid) {
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const auto base = reinterpret_cast<std::uintptr_t>(cta->h);
    constexpr size_t stride = k * sizeof(float);
    require(addr >= base && addr - base < cta->rows * stride && (addr - base) % stride == 0,
            "quantized an inactive H512 row");
    if (tid == 0) ++cta->quantized[(addr - base) / stride];
}

@DEVICE@

struct U3 { std::array<uint4, cols / tile_cols * tile_u3> w; std::array<uint32_t, cols * 2> meta; };
struct U4 { std::array<uint4, cols / tile_cols * tile_u4> w; std::array<float, cols> scale;
            std::array<uint32_t, cols> sum; };
static unsigned code(int bits, int expert, int col, int j) {
    const unsigned x = unsigned((expert + 1) * 973 + col * 257 + j * 131 + (j / 128) * 381);
    const unsigned v = x ^ (x >> 5) ^ (x >> 11);
    if (bits == 4) return v & 15u;
    return expert == 1 ? ((v & 1u) ? 7u : 0u) : (v & 7u);
}
static uint16_t scale3(int e, int c, int g) { return uint16_t(0x2001 + (e * 53 + c * 71 + g * 511) % 909); }
static float scale4(int c) { return 0.00207f * float(1 + (c * 19) % 23); }
static void pack(U3& w, int e) {
    for (int col = 0; col < cols; ++col) for (int g = 0; g < 2; ++g) {
        const size_t lane = (col % tile_cols) * 2 + g;
        const size_t base = col / tile_cols * tile_u3 + lane;
        uint32_t sum = 0;
        for (int seg = 0; seg < 2; ++seg) {
            uint32_t words[12]{};
            for (int c = 0; c < 4; ++c) for (int b = 0; b < 4; ++b) {
                uint32_t packed = 0;
                for (int j = 0; j < 8; ++j) {
                    const unsigned q = code(3, e, col, g * 256 + seg * 128 + c * 32 + j * 4 + b);
                    packed |= q << (3 * j);
                    sum += q;
                }
                for (int i = 0; i < 3; ++i) words[3 * c + i] |= ((packed >> (8 * i)) & 255u) << (8 * b);
            }
            for (int v = 0; v < 3; ++v) {
                w.w[base + (seg * 3 + v) * 128] = {words[v * 4], words[v * 4 + 1], words[v * 4 + 2], words[v * 4 + 3]};
            }
        }
        w.meta[col * 2 + g] = (sum << 16) | scale3(e, col, g);
    }
}
static void pack(U4& w) {
    for (int col = 0; col < cols; ++col) {
        uint32_t sum = 0;
        for (int kt = 0; kt < 4; ++kt) for (int lane = 0; lane < 4; ++lane) {
            const int base = kt * 32 + lane;
            auto nibble_word = [&](int p) {
                uint32_t word = 0;
                for (int b = 0; b < 4; ++b) {
                    const unsigned lo = code(4, 0, col, (base + p * 8) * 4 + b);
                    const unsigned hi = code(4, 0, col, (base + p * 8 + 4) * 4 + b);
                    sum += lo + hi;
                    word |= (lo | (hi << 4)) << (8 * b);
                }
                return word;
            };
            w.w[col / tile_cols * tile_u4 + kt * threads + (col % tile_cols) * 4 + lane] =
                {nibble_word(0), nibble_word(1), nibble_word(2), nibble_word(3)};
        }
        w.scale[col] = scale4(col);
        w.sum[col] = sum;
    }
}
struct Quantized {
    std::array<int, k> q;
    float scale;
    explicit Quantized(const float* h) {
        float am = 0;
        for (int j = 0; j < k; ++j) am = std::max(am, std::abs(h[j]));
        scale = am * (1.0f / 127.0f);
        const float inv = am == 0 ? 0 : 127.0f / am;
        for (int j = 0; j < k; ++j) q[j] = std::clamp(int(std::nearbyint(h[j] * inv)), -127, 127);
    }
};
static float expected(const Quantized& x, bool shared, int e, int col) {
    int sums[2]{};
    for (int j = 0; j < k; ++j) {
        const int w = int(code(shared ? 4 : 3, e, col, j));
        sums[j / 256] += (shared ? w - 8 : 2 * w - 7) * x.q[j];
    }
    if (shared) return float(sums[0] + sums[1]) * ((scale4(col) * dscale) * x.scale);
    return (float(sums[0]) * __half2float(scale3(e, col, 0)) +
            float(sums[1]) * __half2float(scale3(e, col, 1))) * x.scale;
}

struct Case { int width, n; bool shared, both, duplicate, zero; };
struct Batch {
    Case c;
    int rr;
    std::array<int32_t, 64> ids;
    const void* slots[2];
    const U4* shared;
    std::vector<float> h, hs, out, os;
};
static Batch* batch;
static void r1() {
    auto& b = *batch;
    @R1@<true>(b.slots, b.ids.data(), b.h.data(), b.out.data(), 0, offsetof(U3, meta), cols, b.rr,
                reinterpret_cast<const uint8_t*>(b.shared), offsetof(U4, scale), offsetof(U4, sum), b.hs.data(), b.os.data(), dscale);
}
template <auto Fn> static void dedup() {
    auto& b = *batch;
    Fn(b.slots, b.ids.data(), b.h.data(), b.out.data(), 0, offsetof(U3, meta), cols, b.c.n, b.rr,
       reinterpret_cast<const uint8_t*>(b.shared), offsetof(U4, scale), offsetof(U4, sum), b.hs.data(), b.os.data(), dscale);
}
@MUTANT_ENTRIES@

static int owner(const Batch& b, int a) {
    if (b.c.width == 1) return a;
    const int first = a & ~7;
    const int e = b.ids[a];
    for (int j = first; j < a; ++j) if (b.ids[j] == e) return a;
    for (int j = 0; j < first; ++j) if (b.ids[j] == e) return j;
    return a;
}
static void input(std::vector<float>& h, int seed, bool zero) {
    for (size_t j = 0; j < h.size(); ++j) {
        const size_t row = j / k;
        const int a = int((j * 73 + row * 103 + (j / 128) * 61 + seed) % 251) - 125;
        h[j] = zero && row == 0 ? 0 : float(a) * (0.000317f * (1 + (row * 3 + seed) % 13));
    }
}
static void verify(Case c, bool serial, void (*override_fn)() = nullptr) {
    auto weights = std::make_unique<std::array<U3, 2>>();
    auto shared = std::make_unique<U4>();
    pack((*weights)[0], 0); pack((*weights)[1], 1); pack(*shared);
    const int rr = c.n * 8;
    Batch b{c, rr, {}, {&(*weights)[0], &(*weights)[1]}, shared.get(),
            std::vector<float>(rr * k), std::vector<float>(c.n * k),
            std::vector<float>(rr * cols), std::vector<float>((c.n + 1) * cols)};
    batch = &b;
    b.ids.fill(-1);
    for (int t = 0; t < c.n; ++t) {
        b.ids[8 * t + (3 * t + 2) % 5] = 0;
        if (c.duplicate && t % 2 == 0) b.ids[8 * t + 6] = 0;
        if (t % 2 != 0 || c.width == 1) b.ids[8 * t + 7] = 1;
    }
    input(b.h, 1, false); input(b.hs, 8, c.zero);
    const int sh_slots = c.shared ? (c.n + 1) / 2 : 0;
    auto* fn = c.width == 1 ? r1 : c.width == 2 ? dedup<&@RN@<2, true>> :
               c.width == 4 ? dedup<&@RN@<4, true>> : dedup<&@RN@<8, true>>;
    const int start = c.shared && !c.both ? 0 : -rr;
    for (int task = start; task < sh_slots; ++task) {
        const bool sh = task >= 0;
        const int a = task + rr;
        if (!sh && b.ids[a] < 0 && a != 0) continue;
        blockIdx = {bx, sh ? (c.width == 1 ? rr : task) : (c.width == 1 ? a : a + (c.n + 1) / 2)};
        cta->u4 = sh ? shared->w.data() : nullptr;
        cta->serial = serial;
        cta->h = sh ? b.hs.data() : b.h.data();
        cta->rows = sh ? c.n : rr;
        auto& out = sh ? b.os : b.out;
        std::fill(out.begin(), out.end(), canary);
        std::fill((sh ? b.out : b.os).begin(), (sh ? b.out : b.os).end(), canary);
        execute(override_fn ? override_fn : fn);
        if (sh && serial) {
            for (int reads : cta->loads) require(reads == 8, "U4 Shared must load every tile word exactly once");
        }
        int expected_rows = 0;
        for (int j = 0; j < int(out.size()) / cols; ++j) {
            const bool writes = sh ? (j < c.n && j / 2 == task) : (b.ids[j] >= 0 && a == owner(b, j));
            if (writes) ++expected_rows;
            require(!writes || cta->quantized[j] == 1, "H512 row not quantized exactly once");
            const Quantized q(writes ? cta->h + j * k : cta->h);
            for (int col = 0; col < cols; ++col) {
                const bool valid = writes && col >= bx * 128 && col < (bx + 1) * 128;
                const float v = valid ? expected(q, sh, sh ? 0 : b.ids[j], col) : canary;
                const char* problem = valid ? "DOWN differs from the centered binary32 reference" : "write outside authorized row or tile";
                require(std::memcmp(&v, &out[j * cols + col], sizeof(v)) == 0, problem);
            }
        }
        const auto& other = sh ? b.out : b.os;
        require(std::all_of(other.begin(), other.end(), [](float v) { return v == canary; }), "used the other output buffer");
        int got_rows = 0;
        for (int count : cta->quantized) got_rows += count;
        require(got_rows == expected_rows, "quantized an unowned H512 row");
    }
    cta->u4 = nullptr;
}
int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected witness case");
        auto storage = std::make_unique<Cta>();
        cta = storage.get();
        const std::string mode = argv[1];
        if (mode == "baseline" || mode == "serial") {
            for (const Case c : {
                Case{1, 1, false, false, false, false}, Case{1, 1, true, false, false, true},
                Case{2, 2, true, true, true, false}, Case{4, 3, true, true, true, false},
                Case{8, 5, true, true, false, true}, Case{8, 7, true, true, true, false},
                Case{8, 8, false, false, true, false},
            }) verify(c, mode == "serial");
        }
        @RUN_MUTANTS@
        else require(false, "unknown witness case");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''


def build_witness(text):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r'asm volatile\(""[^;]*\);', "", text)
    names = ("u4_block_max_256_shfl", "u3_quant_h512_256t", "u3_dp12_u4", "u3_dp12_u4_rN",
             "u3_stream128_u4", "u3_stream128_u4_rN", "U4DownRow", TILES, R1, RN)
    symbols = {name: definition(text, name) for name in names}
    q = symbols["u3_quant_h512_256t"]
    begin = q.index("{") + 1
    symbols["u3_quant_h512_256t"] = q[:begin] + "\n    record_quant(h_row_ptr, tid);" + q[begin:]
    mutants = [
        ("tile", TILES, r"\bfirst_tile\s*\+\s*tile\b", "first_tile", "{1,1,true,false,false,false}"),
        ("scale", RN,
         r"float\(int32_t\(a0\s*-\s*bias\s*-\s*\(sm\.w\.shs\[0\]\s*<<\s*3\)\s*\+\s*\(512u\s*<<\s*10\)\)\)\s*\*\s*\(scale\s*\*\s*sm\.w\.hsc\[0\]\)",
         "(float(int32_t(a0 - bias - (sm.w.shs[0] << 3) + (512u << 10))) * scale) * sm.w.hsc[0]",
         "{2,2,true,false,false,false}"),
        ("segment", R1, r"\bseg\s*<\s*2\b", "seg < 1", "{1,1,false,false,false,false}"),
        ("tail", RN, r"\bconst\s+bool\s+has1\s*=\s*\(\s*m_sub\s*>=\s*2\s*\)\s*;",
         "const bool has1 = true;", "{8,7,true,false,false,false}"),
        ("war", RN, r"\bif\s*\(\s*off\s*\+\s*kSubR\s*<\s*tot_cnt\s*\)\s*__syncthreads\(\)\s*;",
         "if (k2 == 0 && off + kSubR < tot_cnt) __syncthreads();", "{8,5,false,false,false,false}"),
    ]
    variants, entries, calls = [], [], []
    for name, sym, pattern, replacement, case in mutants:
        alt = f"fault_{name}"
        variant = mutate(symbols[sym], pattern, replacement).replace(sym, alt, 1)
        variants.append(variant)
        if sym == TILES:
            entry = RN if name == "scale" else R1
            variants.append(symbols[entry].replace(entry, f"launch_{name}", 1).replace(TILES, alt))
            alt = f"launch_{name}"
        else:
            entry = sym
        if entry == RN:
            width = 2 if name == "scale" else 8
            fn = f"dedup<&{alt}<{width}, true>>"
        else:
            base = HOST[HOST.index("static void r1() {"):].split("\ntemplate <auto", 1)[0]
            entries.append(base.replace("void r1()", f"void invoke_{name}()").replace("@R1@", alt))
            fn = f"invoke_{name}"
        calls.append(f'else if (mode == "{name}") verify({case}, false, {fn});')
    return (HOST.replace("@MUTANT_ENTRIES@", "\n".join(entries))
                .replace("@RUN_MUTANTS@", "\n        ".join(calls))
                .replace("@DEVICE@", "\n\n".join((*symbols.values(), *variants)))
                .replace("@R1@", R1).replace("@RN@", RN))


class MusaWaveN9bDownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.bin = pathlib.Path(work.name) / "down-cta-witness"
        build = subprocess.run(
            ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
             "-x", "c++", "-", "-o", str(cls.bin)],
            input=build_witness(SRC.read_text(encoding="utf-8")), capture_output=True, text=True, timeout=25,
        )
        if build.returncode:
            raise AssertionError(build.stderr)

    def run_case(self, mode):
        return subprocess.run([self.bin, mode], capture_output=True, text=True, timeout=15)

    def test_down_values_ownership_and_quantization_match_reference(self):
        run = self.run_case("baseline")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_shared_advances_only_after_finishing_each_weight_tile(self):
        run = self.run_case("serial")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_detects_tile_scale_segment_tail_and_barrier_faults(self):
        for mode, why in (
            ("tile", "DOWN differs"), ("scale", "DOWN differs"), ("segment", "DOWN differs"),
            ("tail", "write outside authorized row"), ("war", "divergent CTA barrier"),
        ):
            with self.subTest(fault=mode):
                run = self.run_case(mode)
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertIn(why, run.stderr)


if __name__ == "__main__":
    unittest.main()
