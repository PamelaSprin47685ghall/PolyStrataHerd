#!/usr/bin/env python3
"""Run the GR finish/up and legacy U3 DOWN CTAs against scalar references."""

import hashlib
import importlib
import itertools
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
RESOURCES = peer("musa_wave_m8a2_repack_vgpr64_and_m6c_weak_test")
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
UP = "imma_gr_finish_up_gate_mean_32x256_rN_kernel"
DOWN = "imma_u3_moe_decode_down_fw512_inline_q512_kernel"
COMBINE = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel"
REPACK = "imma_repack.hip"
EXPERTS = "imma_u4_experts.hip"
UP_HELPERS = ("imma_block_max_256_shfl", "imma_block_sum_u_256_shfl")
DOWN_HELPERS = ("u4_block_max_512_shfl", "u4_pack4_u8", "u3_dp12_u4", "u3_stream128_u4")
ROWS = (2, 4, 8)
BOOLS = (False, True)


def host_cta():
    scheduler, _, fixtures = CTA.HOST.partition("static void record_u4(const uint4* src) {")
    weights = fixtures[fixtures.index("struct U3 {"):fixtures.index("struct Case {")]
    # The 256 in the original fixture is also the U4 weight-tile stride. Do not
    # change it when adding a 512-lane launch.
    changes = (
        ("cols = 256", "cols = 2048"),
        ("std::array<Lane, threads> lanes;", "std::array<Lane, 512> lanes;"),
        ("int key;", "int key;\n    uint32_t mask;"),
        ('require(mask == 0xffffffffu && off > 0 && off < warp_size, "invalid shuffle");',
         '''const int lane = threadIdx.x % warp_size;
    require(off > 0 && off < warp_size && ((mask >> lane) & 1u) && ((mask >> (lane ^ off)) & 1u),
            "invalid shuffle participant");'''),
        ("std::memcpy(&l.sent, &value, sizeof(value));", "l.mask = mask;\n    std::memcpy(&l.sent, &value, sizeof(value));"),
        ("static void execute(void (*step)()) {", "static void execute(void (*step)(), int lane_count) {"),
        ("for (auto& l : cta->lanes) {", "for (int i = 0; i < lane_count; ++i) {\n        auto& l = cta->lanes[i];"),
        ("base = threads - warp_size", "base = lane_count - warp_size"),
        ("""            if (lanes[0].phase != Phase::shuffle) continue;
            const int off = lanes[0].key;
            for (int l = 0; l < warp_size; ++l) {
                require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
                lanes[l].recv = lanes[l ^ off].sent;
            }
            for (int l = 0; l < warp_size; ++l) lanes[l].phase = Phase::ready;
            work = true;""",
         """            for (int lane = 0; lane < warp_size; ++lane) {
                if (lanes[lane].phase != Phase::shuffle) continue;
                const int off = lanes[lane].key;
                const uint32_t mask = lanes[lane].mask;
                for (int l = 0; l < warp_size; ++l) {
                    if (!((mask >> l) & 1u)) continue;
                    require(lanes[l].phase == Phase::shuffle && lanes[l].key == off && lanes[l].mask == mask,
                            "divergent warp shuffle");
                    lanes[l].recv = lanes[l ^ off].sent;
                }
                for (int l = 0; l < warp_size; ++l)
                    if ((mask >> l) & 1u) lanes[l].phase = Phase::ready;
                work = true;
            }"""),
        ("lanes.begin(), lanes.end()", "lanes.begin(), lanes.begin() + lane_count"),
        ('''        for (auto& l : lanes) require(l.phase == Phase::barrier && l.key == barrier, "divergent CTA barrier");
        for (auto& l : lanes) l.phase = Phase::ready;''',
         '''        for (int i = 0; i < lane_count; ++i) {
            require(lanes[i].phase == Phase::barrier && lanes[i].key == barrier, "divergent CTA barrier");
            lanes[i].phase = Phase::ready;
        }'''),
    )
    for old, new in changes:
        scheduler = CTA.mutate(scheduler, re.escape(old), lambda _: new)
    return scheduler + "static void record_u4(const uint4*) {}\n" + weights


HOST = r'''
struct alignas(16) float4 { float x, y, z, w; };

struct ResidualReads {
    int first, end, column;
    std::array<int, 8 * 4> gates{};
    std::array<int, 8 * 32> values{};
};
static ResidualReads* residual_reads;

static float read_up_residual(const float* src, size_t offset, size_t stride) {
    auto& reads = *residual_reads;
    const size_t row = offset / stride;
    require(row >= size_t(reads.first) && row < size_t(reads.end), "residual read outside active CTA rows");
    const size_t rel = row - size_t(reads.first);
    const size_t col = offset % stride;
    if (stride == 4) {
        ++reads.gates[rel * 4 + col];
    } else {
        require(col >= size_t(reads.column) && col < size_t(reads.column + 32), "residual read outside tile columns");
        ++reads.values[rel * 32 + col - size_t(reads.column)];
    }
    return src[offset];
}

#define __expf expf
@DEVICE@
#undef __expf

using Floats = std::vector<float>;
constexpr int guard = 16, hc = 4, widest = 256;

static void same(const Floats& actual, const Floats& wanted, const char* field, size_t start = 0) {
    for (size_t i = start; i < wanted.size(); ++i) {
        if (std::memcmp(&actual[i], &wanted[i], sizeof(float)) != 0) {
            uint32_t a, b;
            std::memcpy(&a, &actual[i], sizeof(a));
            std::memcpy(&b, &wanted[i], sizeof(b));
            std::cerr << field << " differs at " << i << ": 0x" << std::hex << a << " vs 0x" << b << '\n';
            throw std::runtime_error(field);
        }
    }
}

static float signal(int i, int salt) {
    const unsigned u = unsigned(i + 11) * 0x9e3779b9u + unsigned(salt) * 0x85ebca6bu;
    return float(int((u ^ (u >> 14)) % 509u) - 254) * (0.0010137f * float(1 + salt % 7));
}

static unsigned up_code(bool u4, int out, int j) {
    const unsigned u = unsigned(out + 1) * 0x85ebca6bu ^ unsigned(j + 17) * 0xc2b2ae35u;
    return (u ^ (u >> 13) ^ (u >> 23)) & (u4 ? 15u : 255u);
}

struct UpWeights {
    int inputs;
    std::vector<uint4> words;
    Floats scales;
    std::vector<uint32_t> sums;
    UpWeights(bool u4, int n) : inputs(n), words(hc * cols * n / (u4 ? 32 : 16)),
                               scales(hc * cols), sums(hc * cols) {
        const int run = u4 ? 128 : 64;
        for (int col = 0; col < hc * cols; ++col) {
            scales[col] = 0.000937f * float(1 + col % 23);
            for (int kt = 0; kt < n / run; ++kt) for (int lane = 0; lane < 4; ++lane) {
                uint32_t packed[4]{};
                for (int p = 0; p < 4; ++p) for (int b = 0; b < 4; ++b) {
                    const int j = kt * run + (p * (u4 ? 8 : 4) + lane) * 4 + b;
                    const unsigned low = up_code(u4, col, j);
                    const unsigned high = u4 ? up_code(true, col, j + 16) : 0u;
                    packed[p] |= (low | (high << 4)) << (b * 8);
                    sums[col] += low + high;
                }
                words[(col / 64 * (n / run) + kt) * 256 + (col % 64) * 4 + lane] =
                    {packed[0], packed[1], packed[2], packed[3]};
            }
        }
    }
};

// Ordered contracts: down finish/injection, residual ownership and FMA,
// quantize/mix, then preserve every inactive row and other column tile.
struct UpCase {
    int rows, tile;
    bool u4, update, zero_last, fused = true, outputs = true;
    int group = 0;
};
struct UpData {
    UpCase c;
    int width, stride;
    const UpWeights& w;
    Floats partials, wd_sc, xn, ao, inj, r, mixed, lo, out_inj;
};
static UpData* up;
constexpr float down_scale = 0.87319f, up_scale = 0.38713f;

template <auto Kernel> static void launch_up() {
    auto& a = *up;
    Kernel(a.partials.data(), a.wd_sc.data(), down_scale, a.stride,
           a.c.outputs ? a.lo.data() + guard : nullptr, a.c.outputs ? a.out_inj.data() + guard : nullptr,
           a.c.fused, a.w.words.data(), a.w.scales.data(), a.w.sums.data(), a.xn.data(),
           a.mixed.data() + guard, a.r.data() + guard, a.c.update ? a.ao.data() : nullptr,
           a.c.update ? a.inj.data() : nullptr, up_scale, a.width, a.c.rows);
}

static float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

static void verify_up(UpCase c, const UpWeights& w, void (*kernel)(), int tile_rows) {
    const int width = w.inputs, stride = width + 64;
    const int first = c.group * tile_rows;
    const int end = std::min(c.rows, first + tile_rows);
    constexpr int row_cap = 8;
    UpData a{c, width, stride, w, Floats(row_cap * hc * stride), Floats(stride), Floats(row_cap * hc * cols),
             Floats(row_cap * cols), Floats(row_cap * hc), Floats(2 * guard + row_cap * hc * cols, canary),
             Floats(2 * guard + row_cap * cols, canary), Floats(2 * guard + row_cap * width, canary),
             Floats(2 * guard + row_cap * hc, canary)};
    for (int i = 0; i < int(a.partials.size()); ++i) a.partials[i] = signal(i, 2);
    for (int j = 0; j < stride; ++j) a.wd_sc[j] = 0.083071f * float(1 + j % 19);
    for (int i = 0; i < int(a.xn.size()); ++i) a.xn[i] = signal(i, 3);
    for (int i = 0; i < int(a.ao.size()); ++i) a.ao[i] = signal(i, 4);
    for (int i = 0; i < int(a.inj.size()); ++i) a.inj[i] = signal(i, 5);
    for (int i = 0; i < c.rows * hc * cols; ++i) a.r[guard + i] = signal(i, 6);
    if (c.zero_last) {
        for (int s = 0; s < hc; ++s) std::fill_n(a.partials.begin() + ((c.rows - 1) * hc + s) * stride, width, 0.0f);
    }
    Floats r = a.r, mixed = a.mixed, lo = a.lo, out_inj = a.out_inj;
    for (int row = first; row < end; ++row) {
        const auto down = [&](int j) {
            float p = a.partials[(row * hc) * stride + j];
            for (int s = 1; s < hc; ++s) p += a.partials[(row * hc + s) * stride + j];
            return p * (a.wd_sc[j] * down_scale);
        };
        std::array<float, widest> y;
        float am = 0.0f;
        for (int j = 0; j < width; ++j) {
            const float v = down(j) * 0.25f;
            y[j] = v / (1.0f + std::exp(-v));
            am = std::max(am, std::abs(y[j]));
        }
        if (c.tile == 0 && c.outputs) {
            std::copy_n(y.begin(), width, lo.begin() + guard + row * width);
            if (c.fused) for (int j = 0; j < hc; ++j) out_inj[guard + row * hc + j] = down(width + j);
        }
        std::array<int, widest> q;
        const float inv = am == 0.0f ? 0.0f : 127.0f / am;
        const float scale = (am * (1.0f / 127.0f)) * up_scale;
        for (int j = 0; j < width; ++j) q[j] = std::clamp(int(std::nearbyint(y[j] * inv)), -127, 127);
        for (int d = c.tile * 32; d < c.tile * 32 + 32; ++d) {
            float halves[2]{};
            for (int s = 0; s < hc; ++s) {
                const int col = s * cols + d;
                const int off = row * hc * cols + col;
                int dot = 0;
                for (int j = 0; j < width; ++j) dot += (int(up_code(c.u4, col, j)) - (c.u4 ? 8 : 128)) * q[j];
                halves[s / 2] = std::fma(a.xn[off], sigmoid(float(dot) * (w.scales[col] * scale)), halves[s / 2]);
                if (c.update) r[guard + off] = std::fma(a.ao[row * cols + d],
                                                       2.0f * sigmoid(a.inj[row * hc + s] * 0.25f), r[guard + off]);
            }
            mixed[guard + row * cols + d] = (halves[0] + halves[1]) * 0.25f;
        }
    }
    up = &a;
    ResidualReads reads{first, end, c.tile * 32};
    residual_reads = &reads;
    blockIdx = {c.tile, c.group};
    execute(kernel, 256);
    residual_reads = nullptr;
    same(a.r, r, "r_io tail", guard + c.rows * hc * cols);
    same(a.r, r, "r_io");
    same(a.lo, lo, "gr_lo");
    same(a.out_inj, out_inj, "out_inj");
    same(a.mixed, mixed, "out_mixed");
    for (int i = 0; i < (end - first) * 4; ++i)
        require(reads.gates[i] == int(c.update), "expected one load per live residual gate");
    for (int i = 0; i < (end - first) * 32; ++i)
        require(reads.values[i] == int(c.update), "expected one load per live residual column");
}

// The caller dispatches R=2 only for 2 rows, R=4 for 3/4, R=8 for 5..8.
// A zero last row follows a nonzero row in the same CTA, to expose stale LDS.
template <int R, bool U4Format> static void run_up() {
    const UpWeights w(U4Format, widest);
    constexpr int first = R == 2 ? 2 : R == 4 ? 3 : 5;
    for (int n = first; n <= R; ++n) {
        for (int tile : {0, 63}) for (bool zero_last : {false, true}) {
            verify_up({n, tile, U4Format, false, zero_last}, w, launch_up<@UP@<R, U4Format, false>>, R);
            verify_up({n, tile, U4Format, true, zero_last}, w, launch_up<@UP@<R, U4Format, true>>, R);
        }
    }
}

// The second CTA must use its own rows. For three rows, its second row is outside the input.
template <bool U4Format> static void run_up_r2_edges() {
    for (int width : {128, 256}) {
        const UpWeights w(U4Format, width);
        for (int rows : {3, 4}) for (int tile : {0, 63}) {
            for (bool update : {false, true}) {
                const UpCase c{rows, tile, U4Format, update, rows == 3, true, true, 1};
                verify_up(c, w, update ? launch_up<@UP@<2, U4Format, true>>
                                       : launch_up<@UP@<2, U4Format, false>>, 2);
            }
        }
    }
}

struct DownCase { bool appended, shared, zero; int tile; bool missing = false; };
struct DownData {
    DownCase c;
    const void* slots[2];
    std::array<int32_t, 16> ids;
    const U4& shared;
    Floats h, sh, out, shared_out;
};
static DownData* down;

template <auto Kernel> static void launch_down() {
    auto& a = *down;
    Kernel(a.slots, a.ids.data(), a.h.data(), a.out.data() + guard, 0, offsetof(U3, meta), cols, a.ids.size(),
           a.c.appended ? reinterpret_cast<const uint8_t*>(&a.shared) : nullptr,
           offsetof(U4, scale), offsetof(U4, sum), a.c.appended ? a.sh.data() : nullptr,
           a.c.appended ? a.shared_out.data() + guard : nullptr, dscale);
}

// Shared U4 belongs to a separate buffer indexed by token, not routed slot.
static void verify_down(DownCase c, const std::array<U3, 2>& w, const U4& shared, void (*kernel)()) {
    constexpr int routed_slot = 11, shared_token = 1, rr = 16;
    DownData a{c, {&w[0], c.missing ? nullptr : &w[1]}, {}, shared, Floats(rr * k), Floats(2 * k),
               Floats(2 * guard + rr * cols, canary), Floats(2 * guard + 2 * cols, canary)};
    a.ids[routed_slot] = 1;
    for (int i = 0; i < rr * k; ++i) a.h[i] = signal(i, 7);
    for (int i = 0; i < 2 * k; ++i) a.sh[i] = signal(i, 8);
    float* src = c.shared ? a.sh.data() + shared_token * k : a.h.data() + routed_slot * k;
    if (c.zero) std::fill_n(src, k, 0.0f);
    Floats out = a.out, sh = a.shared_out;
    if (!c.missing) {
        const Quantized q(src);
        const int token = c.shared ? shared_token : routed_slot;
        Floats& written = c.shared ? sh : out;
        for (int col = c.tile * 256; col < c.tile * 256 + 256; ++col)
            written[guard + token * cols + col] = expected(q, c.shared, c.shared ? 0 : 1, col);
    }
    down = &a;
    blockIdx = {c.tile, c.shared ? rr + shared_token : routed_slot};
    execute(kernel, 512);
    same(a.out, out, "routed DOWN");
    same(a.shared_out, sh, "Shared DOWN");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string mode = argv[1];
    const auto state = std::make_unique<Cta>();
    cta = state.get();
    try {
        if (mode == "up") {
            @UP_CASES@
            const UpWeights u8(false, 128), u4(true, 128);
            verify_up({6, 0, false, true, true, false}, u8, launch_up<@UP@<8, false, true>>, 8);
            verify_up({7, 0, true, false, false, true, false}, u4, launch_up<@UP@<8, true, false>>, 8);
            run_up_r2_edges<false>();
            run_up_r2_edges<true>();
        }
        @UP_MUTANTS@
        else {
            auto w = std::make_unique<std::array<U3, 2>>();
            auto sh = std::make_unique<U4>();
            pack((*w)[0], 0); pack((*w)[1], 1); pack(*sh);
            if (mode == "down") {
                for (int tile : {0, cols / 256 - 1}) for (bool zero : {false, true}) {
                    verify_down({false, false, zero, tile}, *w, *sh, launch_down<@DOWN@<false>>);
                    verify_down({true, false, zero, tile}, *w, *sh, launch_down<@DOWN@<true>>);
                    verify_down({true, true, zero, tile}, *w, *sh, launch_down<@DOWN@<true>>);
                }
                verify_down({true, false, false, cols / 256 - 1, true}, *w, *sh, launch_down<@DOWN@<true>>);
            }
            @DOWN_MUTANTS@
            else return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << mode << ": CTA(" << blockIdx.x << ',' << blockIdx.y << "): " << e.what() << '\n';
        return 1;
    }
}
'''


# The same negative principles apply before and after the liveness rewrite.
FMA = r"r_io\[r_off\]\s*=\s*fmaf\(([^,\n]+),\s*([^,\n]+),\s*r_io\[r_off\]\);"
MUTANTS = (
    ("no_residual", UP, FMA, "(void)r_off;", "2, false, true", "{2,63,false,true,false}", "r_io differs"),
    ("round_twice", UP, FMA, r"r_io[r_off] += (\1) * (\2);",
     "4, true, true", "{4,0,true,true,false}", "r_io differs"),
    ("tail_residual", UP, r"(const size_t r_off\s*=\s*\()size_t\(row\)",
     r"\1size_t(row + (m_rows < R && r == m_rows - 1))", "8, false, true", "{5,63,false,true,true}", "r_io tail differs"),
    ("pack_lane", UP, r"b0 \| \(b1 << 8\)", "b0 | (b2 << 8)",
     "4, true, false", "{3,0,true,false,true}", "out_mixed differs"),
    ("overwrite_live_lo", UP, r"__syncthreads\(\);(?=\s+const int (?:k_row_base = s_ep\[1\]|row32 = l128 >> 2);)", "",
     "8, false, true", "{8,63,false,true,false}", "out_mixed differs"),
    ("reuse_first_gate", UP, None, "", "2, true, true", "{4,63,true,true,false,true,true,1}", "r_io differs"),
    ("read_inactive_row", UP, None, "", "2, false, true", "{3,63,false,true,false,true,true,1}",
     "residual read outside active CTA rows"),
    ("missing_segment", DOWN, None, "", "false", "{false,false,false,7}", "routed DOWN differs"),
    ("repeat_activation_half", DOWN, r"(sh\s*\+\s*k2\s*\*\s*65)\s*\+\s*(?:seg\s*\*\s*)?32\b", r"\1",
     "true", "{true,false,false,0}", "routed DOWN differs"),
    ("shared_tile_alias", DOWN, r"b64_1 = b64_0 \+ 1", "b64_1 = b64_0",
     "true", "{true,true,false,7}", "Shared DOWN differs"),
)


def kernels():
    out = {}
    for file, names in ((REPACK, (*UP_HELPERS, UP)), (EXPERTS, (*DOWN_HELPERS, DOWN))):
        clean = RESOURCES.strip_cpp_comments((SRC / file).read_text(encoding="utf-8"))
        out.update((name, CTA.definition(clean, name)) for name in names)
    return out


def trace_residual_reads(source, fault=None):
    def tap(match):
        buf, offset = match.groups()
        stride = 4 if buf == "prev_inj" else 2048
        if fault == "reuse_first_gate" and buf == "prev_inj":
            offset = f"size_t(row_base)*{stride}u + ({offset})%{stride}u"
        if fault == "read_inactive_row" and buf == "prev_ao":
            offset = f"({offset}) + {stride}u"
        return f"read_up_residual({buf}, {offset}, {stride}u)"

    return re.sub(r"\b(prev_ao|prev_inj)\s*\[([^\[\]]+)\]", tap, source)


def build_witness(device):
    functions = {name: re.sub(r'asm volatile\(""[^;]*\);', "", code) for name, code in device.items()}
    variants, up_modes, down_modes = [], [], []
    for mode, kernel, old, new, template, case, _ in MUTANTS:
        source = functions[kernel]
        if mode == "missing_segment":
            if re.search(r"\bseg\s*<\s*2\b", source):
                old, new = r"\bseg\s*<\s*2\b", "seg < 1"
            else:
                old = r"(?m)^\s*acc\s*=\s*u3_stream128_u4\(wp\s*\+\s*3u\s*\*\s*128u,[^;]*;"
        variant = f"fault_{mode}"
        if old is not None:
            source = CTA.mutate(source, old, new)
        if kernel == UP:
            source = trace_residual_reads(source, fault=mode)
            rows_per_cta = template.split(",", 1)[0]
            up_modes.append(f'else if (mode == "{mode}") {{ const UpCase c{case}; '
                            f'verify_up(c, UpWeights(c.u4, widest), launch_up<{variant}<{template}>>, {rows_per_cta}); }}')
        else:
            down_modes.append(f'else if (mode == "{mode}") verify_down({case}, *w, *sh, launch_down<{variant}<{template}>>);')
        variants.append(source.replace(kernel, variant, 1))
    functions[UP] = trace_residual_reads(functions[UP])
    up_cases = "\n".join(f"run_up<{r}, {str(u4).lower()}>();" for r, u4 in itertools.product(ROWS, BOOLS))
    return host_cta() + (HOST.replace("@DEVICE@", "\n".join((*functions.values(), *variants)))
                         .replace("@UP_CASES@", up_cases).replace("@UP@", UP).replace("@DOWN@", DOWN)
                         .replace("@UP_MUTANTS@", "\n".join(up_modes)).replace("@DOWN_MUTANTS@", "\n".join(down_modes)))


class WaveN11ExactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = kernels()
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = pathlib.Path(temp.name) / "wave-n11-cta"
        build = subprocess.run(
            ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
             "-x", "c++", "-", "-o", str(cls.binary)],
            input=build_witness(cls.device), capture_output=True, text=True, timeout=25,
        )
        if build.returncode:
            raise AssertionError(build.stderr)

    def run_case(self, mode):
        return subprocess.run([self.binary, mode], capture_output=True, text=True, timeout=15)

    def test_up_matches_scalar_and_preserves_unowned_outputs(self):
        result = self.run_case("up")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_down_matches_scalar_for_routed_and_shared_tiles(self):
        result = self.run_case("down")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_controlled_faults_change_observable_results(self):
        for mode, _, _, _, _, _, diagnostic in MUTANTS:
            with self.subTest(fault=mode):
                result = self.run_case(mode)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(diagnostic, result.stderr)

    def test_static_shared_budget_and_operations(self):
        up_envs = [{"R": r, "kPrepRows": 2 if r == 2 and update else 1}
                   for r, update in itertools.product(ROWS, BOOLS)]
        for name, helpers, envs in ((UP, UP_HELPERS, up_envs), (DOWN, DOWN_HELPERS, [{}])):
            source = "\n".join(self.device[symbol] for symbol in (*helpers, name))
            for env in envs:
                with self.subTest(kernel=name, geometry=env):
                    # Fold constant array extents first. The shared estimator
                    # otherwise reads the '*' in [R * 64] as a pointer type.
                    concrete = re.sub(r"\[\s*R\s*\*\s*(\d+)\s*\]",
                                      lambda m: f"[{env['R'] * int(m[1])}]", source) if env else source
                    smem, entries = RESOURCES.compute_static_smem_bytes(concrete, env)
                    self.assertGreater(smem, 0, entries)
                    self.assertLessEqual(smem, RESOURCES.MP21_STATIC_SMEM_BUDGET, entries)
                    self.assertNotRegex(source, r'\b__shfl_down_sync\s*\(|"\+r"|\batomic\w*\s*\(')

    def test_mp21_elf_budget_if_provided(self):
        path = os.environ.get("HERD_WAVE_N11_ELF_JSON")
        if not path:
            self.skipTest("no source-matched mp_21 ELF audit supplied")
        elf_num = peer("musa_wave_n5a_o08_qsa_prep_vgpr64_test")._elf_num
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        # The compiler audit records these digests before compiling the inputs.
        for file in (REPACK, EXPERTS):
            source = SRC / file
            rel = source.relative_to(SRC.parents[2]).as_posix()
            self.assertEqual(data.get("source_sha256", {}).get(rel), hashlib.sha256(source.read_bytes()).hexdigest(),
                             f"ELF source digest missing or stale: {rel}")

        b = {False: "false", True: "true"}
        want = {f"{UP}<{r},{b[u]},{b[w]}>" for r, u, w in itertools.product(ROWS, BOOLS, BOOLS)}
        want.update(f"{k}<{b[s]}>" for k in (COMBINE, DOWN) for s in BOOLS)
        targets = {f"{UP}<2,false,true>", f"{COMBINE}<false>", *(f"{DOWN}<{b[s]}>" for s in BOOLS)}
        seen = {}
        for row in data["decode"]["kernels"]:
            match = re.search(rf"\b(?:{UP}|{COMBINE}|{DOWN})<[^>]+>", row["name"])
            if match is None:
                continue
            name = re.sub(r"\s+", "", match[0])
            with self.subTest(kernel=name):
                self.assertNotIn(name, seen, "ambiguous ELF resources")
                smem = elf_num(row, ("smem", "shared_memory_size", "shared_mem"))
                self.assertTrue(0 < smem <= 3072, f"{name}: ELF shared memory {smem} B")
                self.assertEqual(elf_num(row, ("priv", "private_memory_size")), 0)
                self.assertEqual(elf_num(row, ("atom", "global_atomic_count", "atomics")), 0)
                seen[name] = elf_num(row, ("vgpr", "temp_reg_count", "vgprs"))
        self.assertEqual(want, seen.keys(), "ELF audit must cover each instantiated variant")
        for name in sorted(targets):
            vgpr = seen[name]
            print(f"N11 {name}: {vgpr} VGPR ({'meets' if vgpr <= 64 else 'exceeds'} 64-register target)")


if __name__ == "__main__":
    unittest.main()
