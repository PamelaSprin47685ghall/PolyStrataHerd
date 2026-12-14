#!/usr/bin/env python3
"""Exercise the two-row MoE kernels with the real weight layout and launch selector."""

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


BASE = peer("musa_wave_n14d_subr2_tiles_test")
CTA = BASE.CTA
SRC = BASE.SRC
EXPERTS = BASE.EXPERTS
GU = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
DOWN = "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
DISPATCH = "imma_launch_moe_dedup_rN"
ROUTE = "imma_u4_route_top8_batch_kernel"
R64 = BASE.R64
ENV = "HERD_MUSA_MOE_R2_LAYOUT"
INLINE_ENV = "HERD_MUSA_MOE_DEDUP_INLINE_ROUTE"
SUBR2_ENV = "HERD_MUSA_MOE_DEDUP_SUBR2"


SUPPORT = r'''
#define __MUSA_BUILD__
#include "imma_u4_experts.hpp"
static uint32_t __float_as_uint(float f) { uint32_t v; std::memcpy(&v, &f, 4); return v; }
static uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
using herd::grouped_moe::ImmaU4InlineRoute;
using herd::grouped_moe::ImmaU4SharedAppend;
using herd::grouped_moe::ImmaU4ExpertLayer;
using herd::grouped_moe::ImmaU4DenseMeta;
using herd::grouped_moe::ImmaCompactX;
using herd::grouped_moe::imma_align16;

// Inline routing has a separate numerical witness. These old primitives may
// be parsed by a host compiler, but must never execute in the pre-routed CTA.
[[maybe_unused]] static int __ffs(int) { throw std::runtime_error("unexpected inline route"); }
[[maybe_unused]] static uint32_t __ballot_sync(uint32_t, bool) { throw std::runtime_error("unexpected inline route"); }
template <class T> static T __shfl_sync(uint32_t, T, int) { throw std::runtime_error("unexpected inline route"); }

enum class Fault { none, wrong_up, wrong_down_tile, stale_stripe, past_codes, swap_stripes };
static Fault fault;
static std::array<unsigned, 256> stripe_order;
'''


GU_DOT = r'''
static std::array<int, threads> gu_dots;
static uint32_t gu_dot(uint32_t a, uint32_t b, uint32_t sum) {
    // Count work, not the distance between loading and consuming a stripe.
    if (candidate) ++gu_dots[threadIdx.x];
    return __dp4a(a, b, sum);
}
'''


GU_CALL = r'''
template <auto Kernel> static void run_gu() {
    auto& a = *input;
    const int tid = threadIdx.x;
    gu_dots[tid] = 0;
    Kernel(a.slots.data(), nullptr, 0,
           a.ids.data(), nullptr,
           a.x.data(), a.xsc.data(), a.xsum.data(), a.route_gu.data(),
           0, stride * sizeof(uint4), scale_off(gate), sum_off(gate), a.c.n, a.rr, a.c.clamp ? 0.17f : 0.0f,
           a.w.bytes(shared_gate), scale_off(shared_gate), sum_off(shared_gate),
           a.w.bytes(shared_up), scale_off(shared_up), sum_off(shared_up),
           a.shared_gu.data(), a.c.clamp ? 1.27f : 0.0f, gate_os, up_os);
    if (candidate) {
        require(gu_dots[tid] == int(a.dest.size()) * 16 * 8, "wrong number of split GU dots");
        require(cta->loads[tid] == (a.dest.empty() ? 0 : 16), "split GU did not drain exactly 16 stripes");
    }
}
'''


MATRIX = r'''
template <bool Shared> static void run_case(const Case& c, const Weights& w, bool use_candidate) {
    if (fault != Fault::wrong_down_tile) {
        run(c, w, false, use_candidate, use_candidate
            ? run_gu<&@GU@<2, Shared, false, true>> : run_gu<&@GU@<2, Shared, false>>);
    }
    if (fault != Fault::wrong_up) {
        run(c, w, true, use_candidate, use_candidate
            ? run_down<&@DOWN@<2, Shared, true>> : run_down<&@DOWN@<2, Shared>>);
        if (!use_candidate && c.role == routed) {
            require(std::all_of(slot_reads.begin(), slot_reads.end(), [](int n) { return n == 1; }),
                    "interleaved DOWN re-read the expert slot after quantization");
        }
    }
}

static void gu_edge(const Weights& w) {
    auto prepare = [](Inputs& a) {
        a.ids.fill(-1);
        a.dest = a.c.count == 1 ? std::vector<int>{15} : std::vector<int>{7, 15};
        a.by = a.sh_slots + a.dest.front();
        std::fill(a.x.begin(), a.x.end(), 0x80808080u);
        std::fill(a.xsum.begin(), a.xsum.end(), input_width * 128u);
        if (a.c.count == 1) {
            // Only row 1 owns the expert. A stray row-0 read must not look like padding.
            std::fill_n(a.x.begin(), input_width / 4, 0xffffffffu);
            a.xsum[0] = input_width * 255u;
        }
        for (int d : a.dest) {
            a.ids[d] = 1;
            const int t = d / 8;
            // Use opposite signs across rows at the pass boundary and the very last byte.
            for (int ch : {0, 7*128, 1023, 1024, 9*128, 14*128, 2047}) {
                const int delta = (t ? -1 : 1) * (1 + ch % 127);
                a.x[t * 512 + ch / 4] += uint32_t(delta) << ((ch % 4) * 8);
                a.xsum[t] += delta;
            }
        }
    };
    for (int count : {1, 2}) for (int bx : {0, 15})
        run({2, 2, count, bx, routed, true, false, false}, w, false, true,
            run_gu<&@GU@<2, true, false, true>>, prepare);
}

// Isolate each parity after zero-point correction. Opposite full-scale rows
// keep a leaked accumulator observable even when both rows use the same expert.
template <unsigned Row0, unsigned Row1 = Row0> static void gu_stripes(Inputs& a) {
    for (int t = 0; t < 2; ++t) {
        a.xsum[t] = 0;
        const unsigned mask = t ? Row1 : Row0;
        for (int stripe = 0; stripe < 16; ++stripe) {
            const unsigned v = (mask & (1u << stripe)) ? (t ? 1u : 255u) : 128u;
            std::fill_n(a.x.begin() + t * 512 + stripe * 32, 32, v * 0x01010101u);
            a.xsum[t] += v * 128;
        }
    }
}

static void gu_parity(const Weights& w) {
    // Isolate each boundary, then give the rows disjoint work across the page swap.
    for (auto fill : {gu_stripes<1u << 7>, gu_stripes<1u << 8>, gu_stripes<1u << 15>,
                      gu_stripes<0x5555>, gu_stripes<0xaaaa>, gu_stripes<0xffff>,
                      gu_stripes<1u << 7, 1u << 8>, gu_stripes<0x5555, 0xaaaa>}) {
        run({2, 2, 2, 15, routed, true, false, false}, w, false, true,
            run_gu<&@GU@<2, true, false, true>>, fill);
    }
}

static void down_edge(const Weights& w, bool serial) {
    // No duplicate route can rescue a wrong destination. Only the last K
    // stripe contributes, even when the sole active slot is token 1, rank 7.
    auto prepare = [](Inputs& a) {
        a.ids.fill(-1);
        a.dest = a.c.count == 1 ? std::vector<int>{15} : std::vector<int>{7, 8};
        for (int d : a.dest) a.ids[d] = 1;
        a.by = a.sh_slots + a.dest.front();
        std::fill(a.route_h.begin(), a.route_h.end(), 0.f);
        if (a.c.count == 2) a.route_h[7 * hidden_width + 384] = -1.375f;
        a.route_h[a.dest.back() * hidden_width + 511] = 4.25f;
    };
    for (int count : {2, 1}) {
        stripe_order.fill(0);
        run({2, 2, count, 15, routed, true, false, false}, w, true, serial,
            serial ? run_down<&@DOWN@<2, true, true>> : run_down<&@DOWN@<2, true>>, prepare);
        for (int lane = 0; lane < threads; ++lane) {
            require(cta->loads[lane] == 8, "DOWN lane did not read both four-stripe tiles exactly once");
            require(slot_reads[lane] == 1, "DOWN lane did not resolve exactly one expert");
            require(stripe_order[lane] == (serial ? 0x01234567u : 0x04152637u), "DOWN stripe order differs");
        }
    }
}

static void matrix(bool use_candidate, const Weights& w) {
    // Shared layout, row ownership, first/last stripe and early-return state
    // intersect here. Every case asserts all output bytes and actual reads.
    static constexpr Case cases[] = {
        {2, 2, 2, 15, routed, false, false, true},
        {2, 2, 2, 0, routed, true, true, false},
        {2, 2, 1, 0, routed, true, false, true},
        {2, 2, 0, 15, duplicate, true, false, true},
        {2, 2, 0, 1, suppressed, false, false, false},
        {2, 2, 0, 0, shared, true, true, false},
        {2, 2, 0, 15, shared, true, false, true},
        {2, 2, 0, 15, vacant, false, false, false},
        {2, 2, 0, 1, unregistered, true, false, false},
    };
    for (const auto& c : cases) {
        try {
            if (c.append) run_case<true>(c, w, use_candidate);
            else run_case<false>(c, w, use_candidate);
        } catch (const std::exception&) {
            std::cerr << "role=" << c.role << " count=" << c.count << " bx=" << c.bx
                      << " shared=" << c.append << '\n';
            throw;
        }
    }
}
'''


DISPATCH_HOST = r'''
using cudaStream_t = void*;
static constexpr int cudaSuccess = 0;
static int cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
static uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept { return nullptr; }
struct dim3 {
    unsigned x, y;
    dim3(unsigned a, unsigned b = 1) : x(a), y(b) {}
};
static int stream_id;
static void record(const char* op, int r, bool sh, dim3 g, int threads, int smem, void* stream,
                   bool inl = false, bool tile = false, bool layout = false) {
    require(threads == 256 && smem == 0 && stream == &stream_id, "launch geometry or stream changed");
    std::cout << op << ' ' << r << ' ' << sh << ' ' << g.x << ' ' << g.y
              << ' ' << inl << ' ' << tile << ' ' << layout << '\n';
}

template <int R, bool Shared, bool Inline, bool Split = false, class... Arg>
static void submit_gu(dim3 g, int threads, int smem, void* stream, Arg...) {
    record("gu", R, Shared, g, threads, smem, stream, Inline, false, Split);
}
template <int R, bool Shared, bool Serial = false, bool Preq = false, class... Arg>
static void submit_down(dim3 g, int threads, int smem, void* stream, Arg...) {
    record("down", R, Shared, g, threads, smem, stream, false, false, Serial);
}
template <int R, bool Shared, class... Arg>
static void submit_r64(dim3 g, int threads, int smem, void* stream, Arg...) {
    record("r64", R, Shared, g, threads, smem, stream);
}
template <class... Arg>
static void submit_route(dim3 g, int threads, int smem, void* stream, Arg...) {
    record("route", 0, false, g, threads, smem, stream);
}
template <class... Arg>
static void submit_quant(dim3 g, int threads, int smem, void* stream, Arg...) {
    record("quant", 0, false, g, threads, smem, stream);
}
template <int R, class... Arg>
static void imma_launch_moe_dedup_subr2_compute(Arg...) {
    throw std::runtime_error("unexpected SUBR2 arm");
}
@DISPATCH@

struct Geometry {int n, rr, dim, ff;};
template <int R> static void dispatch_rows(const Geometry& g, bool append, bool gu, int route) {
    ImmaU4ExpertLayer info;
    info.n_embd = g.dim;
    info.n_ff = g.ff;
    ImmaCompactX cx{};
    ImmaU4DenseMeta weight;
    ImmaU4SharedAppend shared;
    shared.w_down = &weight;
    float rl = 0.f, wt = 0.f;
    int32_t id = 1;
    const ImmaU4InlineRoute rt{&rl, 256, &id, &wt};
    @LAUNCHER@<R>(nullptr, info, cx, &id, route ? &rt : nullptr, route != 0, &shared, append, gu,
        nullptr, nullptr, g.n, g.rr, 0.f, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.f, 1.f, 1.f, &stream_id);
}
static void dispatch_cases() {
    for (auto g : {Geometry{2, 16, 2048, 512}, Geometry{1, 8, 2048, 512}, Geometry{2, 14, 2048, 512},
                   Geometry{2, 16, 2304, 512}, Geometry{2, 16, 2048, 1024}}) {
        for (int role = 0; role < 3; ++role) {
            for (int route = 0; route <= 1; ++route) {
                dispatch_rows<2>(g, role != 0, role == 2, route);
            }
        }
    }
    dispatch_rows<4>(Geometry{3, 24, 2048, 512}, true, true, 0);
    // Reject a partial 64-column tile at the R64 boundary itself. Such a
    // shape does not satisfy the outer dispatcher's 128-column contract.
    ImmaU4ExpertLayer info;
    info.n_embd = 2080;
    require(!imma_launch_moe_dedup_down_r64<2>(nullptr, info, nullptr, nullptr, false, nullptr,
                                               nullptr, 2, 16, &stream_id), "R64 accepted a partial tile");
}
'''


MAIN = r'''
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    try {
        if (mode == "dispatch") { dispatch_cases(); return 0; }
        if (mode == "bad-up") fault = Fault::wrong_up;
        if (mode == "bad-down") fault = Fault::wrong_down_tile;
        const auto sim = std::make_unique<Cta>();
        cta = sim.get();
        const Weights w;
        if (mode == "gu-parity") {
            gu_parity(w);
        } else if (mode == "gu-edge") {
            gu_edge(w);
        } else if (mode.rfind("edge-", 0) == 0) {
            if (mode.find("-stale") != std::string::npos) fault = Fault::stale_stripe;
            if (mode.find("-overrun") != std::string::npos) fault = Fault::past_codes;
            if (mode.find("-swap") != std::string::npos) fault = Fault::swap_stripes;
            down_edge(w, mode.find("-serial") != std::string::npos);
        } else matrix(mode != "legacy", w);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


def dispatch_code(src):
    # Keep the actual helper closure, including any shared env parser. Replace
    # only GPU launch syntax with a recorder of the launch selected by it.
    names = set(re.findall(r"(?m)^static inline [^;\n]+?\b(\w+)\(", src))
    emitted = {"imma_launch_moe_dedup_subr2_compute"}
    functions = []

    def collect(name):
        if name in emitted:
            return
        emitted.add(name)
        fn = BASE.host_fn(src, name)
        for called in re.findall(r"\b(\w+)\s*(?:<[^<>;]*>)?\s*\(", fn):
            if called in names:
                collect(called)
        functions.append(fn)

    collect(DISPATCH)
    ops = {
        GU: "submit_gu",
        DOWN: "submit_down",
        R64: "submit_r64",
        ROUTE: "submit_route",
        "imma_u4_quant_h512_batch_kernel": "submit_quant",
    }
    launch = re.compile(r"\b(\w+)\s*(<[^;<>]*>)?\s*<<<\s*(.*?)\s*>>>\s*\(", re.S)
    unit = launch.sub(lambda m: f"{ops[m[1]]}{m[2] or ''}({m[3]}, ", "\n".join(functions))
    return DISPATCH_HOST.replace("@DISPATCH@", unit).replace("@LAUNCHER@", DISPATCH)


def build_witness():
    src = BASE.plain_source(EXPERTS.read_text(encoding="utf-8"))
    src = re.sub(r"(?m)^template\s*<([^<>]+)>[ \t]*\n", lambda m: "template <" + " ".join(m[1].split()) + ">\n", src)
    gu = BASE.read_probe(CTA.definition(src, GU))
    gu = GU_DOT + re.sub(r"\b__dp4a\b", "gu_dot", gu)
    down = CTA.definition(src, DOWN)
    quant = CTA.mutate(CTA.definition(src, BASE.QUANT), r"\{", "{\n    record_quant(h_row_ptr, tid);")
    kernels = [CTA.definition(src, name) for name in (
        "u4_shfl_xor_u64", "u4_block_max_256_shfl", "u4_block_sum_256_shfl",
    )]
    kernels.extend([quant, gu, down])
    # Reuse the independent packed-weight/integer oracle and the full-canary
    # checks from SUBR2. Its per-lane candidate addresses also apply to R2.
    fixture, _, old_calls = BASE.DEVICE_HOST.partition("template <auto Kernel> static void run_gu() {")
    saved_calls = old_calls[old_calls.index("template <auto Kernel> static void run_down() {"):
                            old_calls.index("template <int R, bool Shared> static void compare")]
    # Redirect the actual final vector read *before* observing its address.
    # The extra padding in Weights keeps the invalid prefetch in host storage.
    fixture = CTA.mutate(fixture, r"if \(!active\) return src;", r'''\g<0>
        // Swap two reads in lane 0 with identical zero activations. This keeps
        // the address multiset, output bits and load counts intact.
        if (doing_down && fault == Fault::swap_stripes) {
            const auto* first = input->w.words.data() + down * stride + code_words - 8 * 256;
            if (src == first) src += 256;
            else if (src == first + 256) src -= 256;
        }
        if (doing_down && src == input->w.words.data() + down * stride + code_words - 1) {
            if (fault == Fault::stale_stripe) src -= 256;
            if (fault == Fault::past_codes) src += 1024;
        }''')
    fixture = CTA.mutate(fixture, r"(weights_read\.push_back\(size_t\(mat\) \* stride \+ off\);\s*)return src;", r"\1" + r'''
        if (doing_down) {
            require(off % 256 == size_t(tid), "DOWN lane read another lane's weights");
            stripe_order[tid] = (stripe_order[tid] << 4) | unsigned((off / 256) % 8);
        }
        if (fault == Fault::wrong_up && !doing_down && mat == bank + 1) return src - stride;
        if (fault == Fault::wrong_down_tile && doing_down && off / (4u * 256u) == unsigned(input->c.bx * 2 + 1))
            return src - 4u * 256u;
        return src;''')
    matrix = MATRIX.replace("@GU@", GU).replace("@DOWN@", DOWN)
    fixtures = fixture.replace("@DEVICE@", "\n\n".join(BASE.trace_routes(fn) for fn in kernels))
    return BASE.trace_vector_reads() + SUPPORT + fixtures + GU_CALL + saved_calls + matrix + dispatch_code(src) + MAIN


def expected_launches(setting, legacy, r64):
    gu_on = setting in (None, "gu", "both")
    down_on = setting in ("down", "both")
    for n, rr, dim, ff in ((2, 16, 2048, 512), (1, 8, 2048, 512), (2, 14, 2048, 512),
                           (2, 16, 2304, 512), (2, 16, 2048, 1024)):
        eligible = (n, rr, dim, ff) == (2, 16, 2048, 512)
        for shared_gu, shared_down in ((0, 0), (0, 1), (1, 1)):
            for route in range(2):
                inline = bool(route) and legacy
                if route and not inline:
                    yield f"route 0 0 {n} 1 0 0 0"
                yield f"gu 2 {shared_gu} 16 {rr + shared_gu} {int(inline)} 0 {int(eligible and gu_on)}"
                use_r64 = r64 and dim % 64 == 0
                yield (f"{'r64' if use_r64 else 'down'} 2 {shared_down} {dim // (64 if use_r64 else 128)} "
                       f"{rr + shared_down} 0 0 {int(eligible and down_on and not use_r64)}")
    yield "gu 4 1 16 25 0 0 0"
    yield "r64 4 1 32 26 0 0 0" if r64 else "down 4 1 16 25 0 0 0"


class MoeR2LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = pathlib.Path(tmp.name) / "r2-layout"
        built = subprocess.run([os.environ.get("CXX", "c++"), "-I", str(SRC), "-std=c++17", "-O2", "-Werror",
                                "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
                                "-x", "c++", "-", "-o", str(cls.exe)], input=build_witness(), text=True,
                               capture_output=True, timeout=30)
        if built.returncode:
            raise AssertionError(built.stderr)

    def run_witness(self, mode, setting=None, *, inline=False, r64=False):
        env = os.environ.copy()
        env.pop(ENV, None)
        if setting is not None:
            env[ENV] = setting
        env[INLINE_ENV] = str(int(inline))
        env[BASE.R64_ENV] = str(int(r64))
        env[SUBR2_ENV] = "0"
        return subprocess.run([self.exe, mode], env=env, text=True, capture_output=True, timeout=10)

    def test_existing_entries_match_output_and_read_oracle(self):
        result = self.run_witness("legacy")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_new_layouts_preserve_bits_and_do_not_repeat_loads(self):
        result = self.run_witness("candidate")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gu_last_rank_preserves_row_ownership_across_pages(self):
        result = self.run_witness("gu-edge")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gu_full_scale_opposite_rows_isolate_even_odd_and_page_edges(self):
        result = self.run_witness("gu-parity")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_down_last_tile_reversed_ranks_and_tail_reads(self):
        for layout, stale_error in (("interleaved", "weight address multiset differs"),
                                    ("serial", "DOWN tile address differs")):
            swap_error = "DOWN stripe order differs" if layout == "interleaved" else "DOWN tile address differs"
            for suffix, error in (("", None), ("-stale", stale_error), ("-overrun", "weight read beyond codes"),
                                  ("-swap", swap_error)):
                with self.subTest(layout=layout, fault=suffix):
                    result = self.run_witness(f"edge-{layout}{suffix}")
                    self.assertEqual(result.returncode, int(error is not None), result.stderr)
                    if error:
                        self.assertIn(error, result.stderr)

    def test_bad_up_plane_and_reused_down_tile_fail_the_output_oracle(self):
        for mode, message in (("bad-up", "GU output bits differ"), ("bad-down", "DOWN output bits differ")):
            with self.subTest(mode=mode):
                result = self.run_witness(mode)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)

    def test_layout_flags_are_independent_and_preserve_route_and_r64_precedence(self):
        cases = [(setting, False, False) for setting in (None, "", "off", "1", "gu", "down", "both")]
        cases.extend([("both", True, False), ("both", False, True), ("both", True, True)])
        for setting, inline, r64 in cases:
            with self.subTest(setting=setting, inline=inline, r64=r64):
                result = self.run_witness("dispatch", setting, inline=inline, r64=r64)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines(), list(expected_launches(setting, inline, r64)))


class MoeR2LayoutElfTest(unittest.TestCase):
    def test_source_matched_mp21_resources(self):
        path = os.getenv("HERD_WAVE_N18A1_ELF_JSON")
        if not path:
            self.skipTest("no source-matched mp_21 ELF supplied")
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        for source in (SRC / "decode.cu", EXPERTS, SRC / "imma_repack.hip"):
            rel = source.relative_to(SRC.parents[2]).as_posix()
            self.assertEqual(data["source_sha256"].get(rel), hashlib.sha256(source.read_bytes()).hexdigest(),
                             f"stale or absent build input {rel}")
        # The tile-head routing specialization no longer exists. Check both
        # shared-expert variants of the split GU and both DOWN layouts.
        caps = {f"{GU}<2,{sh},false,true>": 2648 for sh in ("true", "false")}
        caps.update({f"{DOWN}<2,{sh},{serial}>": 1700
                     for sh in ("true", "false") for serial in ("true", "false")})
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, caps)) + r")(?=\()")
        found = set()
        resource = peer("musa_wave_n5a_o08_qsa_prep_vgpr64_test")._elf_num
        for row in data["decode"]["kernels"]:
            match = pattern.search(re.sub(r"\s+", "", row["name"]))
            if not match:
                continue
            name = match[0]
            self.assertNotIn(name, found, f"ambiguous ELF entry {name}")
            found.add(name)
            with self.subTest(kernel=name):
                vgpr = resource(row, ("vgpr", "temp_reg_count"))
                smem = resource(row, ("smem", "shared_memory_size"))
                priv = resource(row, ("priv", "private_memory_size"))
                atom = resource(row, ("atom", "global_atomic_count"))
                print(f"N18-A1 {name}: {vgpr} VGPR, {smem} B SMEM, {priv} B private, {atom} atomics")
                self.assertTrue(0 < vgpr <= 48, "candidate misses the 256-thread register gate")
                self.assertTrue(0 < smem <= caps[name], "candidate increased shared memory")
                self.assertEqual((priv, atom), (0, 0))
        self.assertEqual(found, set(caps), "missing four-resource proof for a candidate specialization")


if __name__ == "__main__":
    unittest.main()
