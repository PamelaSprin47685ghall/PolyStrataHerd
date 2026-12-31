#!/usr/bin/env python3
"""Compare the production CompactX launcher and 256 lanes to a scalar byte oracle."""

import importlib
import pathlib
import re
import subprocess
import tempfile
import unittest


PEER = "musa_wave_n9b_down_single_tile_test"
CTA = importlib.import_module(f".{PEER}", __package__) if __package__ else importlib.import_module(PEER)
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
REPACK = SRC / "imma_repack.hip"
KERNEL = "fast_quant_compact_u8_kernel"


def bool_definition(src, name):
    return CTA.definition(src.replace(f"\nbool {name}(", f"\n__device__ bool {name}("), name)


def launch_as_call(body, kernel, wrapper):
    pat = re.compile(rf"\b{re.escape(kernel)}\s*<<<\s*(.*?)\s*>>>\s*\(", re.S)
    out, n = pat.subn(rf"{wrapper}({kernel}, \1, ", body)
    assert n >= 1, f"missing launch of {kernel}"
    return out


def witness():
    src = REPACK.read_text(encoding="utf-8")
    scheduler, sep, _ = CTA.HOST.partition("static void record_u4(const uint4* src) {")
    assert sep
    launcher = bool_definition(src, "imma_quant_compact_u8")
    for tag in ("true", "false"):
        launcher = launch_as_call(launcher, f"{KERNEL}<{tag}>", "submit")
    helpers = ("imma_block_max_256_shfl", "imma_block_sum_u_256_shfl", "pack4_u8_from_f4",
               "load_q81_f4", "imma_apply_smooth_f4", KERNEL)
    return "\n".join([scheduler, HOST, *(CTA.definition(src, name) for name in helpers), launcher, DRIVER])


HOST = r'''
#include "imma_repack.hpp"
#include <functional>
using namespace herd::grouped_moe;
using cudaStream_t = void*;
static void record_u4(const uint4*) {}
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
constexpr int QK8_1 = 32;
struct block_q8_1 { uint32_t ds; int8_t qs[QK8_1]; };
static __half __low2half(uint32_t ds) { return __half(ds); }

static int launches;
static bool forbidden;
static std::function<void()> step;
template<class Kernel, class... Args>
static void submit(Kernel fn, int grid, int block, int, cudaStream_t stream, Args... args) {
    require(!forbidden, "invalid input reached the launch queue");
    require(stream == cta && block == threads, "bad stream or incomplete CTA");
    ++launches;
    step = [&] { fn(args...); };
    for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x) execute(+[] { step(); });
    step = {};
}
'''


DRIVER = r'''
static void check(int width, bool q8, bool smooth, bool short_buffer = false) {
    constexpr int rows = 3;
    const int count = rows * width;
    std::vector<float> fp(count), expected(count);
    std::vector<block_q8_1> blocks((count + 31) / 32);
    std::vector<uint16_t> factors(width);
    for (int i = 0; i < count; ++i) {
        const int row = i / width, col = i % width;
        // Peak in warp zero, then at the final channel, then a zero row after a live row.
        const bool peak = (row == 0 && col == 3) || (row == 1 && col == width - 1);
        const int value = row == 2 ? 0 : peak ? (row ? -127 : 127) : (i * 13 + 5) % 29 - 14;
        auto& b = blocks[i / 32];
        b.ds = 0x55550000u | ((i / 32) % 2 ? 0x3800u : 0x3c00u);
        b.qs[i % 32] = int8_t(value);
        factors[col] = col % 3 ? 0x3800u : 0x4000u;
        fp[i] = q8 ? 711.f : value * (peak ? 1.f : 0.5f);
        const float input = q8 ? value * ((i / 32) % 2 ? 0.5f : 1.f) : fp[i];
        expected[i] = input * (!smooth ? 1.f : col % 3 ? 0.5f : 2.f);
    }
    const size_t codes = count, sums = codes + 16, need = sums + 16;
    constexpr uint8_t poison = 0xa5;
    std::vector<uint8_t> arena(need + 32, poison), reference = arena;
    auto* out = arena.data() + 16;
    ImmaCompactX view{};
    forbidden = short_buffer || (q8 && width % 32 != 0);
    launches = 0;
    const bool ok = imma_quant_compact_u8(q8 && smooth ? nullptr : fp.data(), q8 ? blocks.data() : nullptr,
        width, rows, out, need - short_buffer, cta, &view, smooth ? factors.data() : nullptr);
    if (forbidden) {
        require(!ok && launches == 0 && arena == reference, "partial Q8_1 block or short scratch admitted");
        return;
    }
    require(ok && launches == 1 && view.rows == rows && view.n_in == width, "missing CompactX rows");
    require(view.x_u32 == (void*)out && view.x_scales == (void*)(out + codes) &&
            view.x_sums == (void*)(out + sums), "misaligned CompactX planes");
    auto* ref = reference.data() + 16;
    for (int r = 0; r < rows; ++r) {
        const float* x = expected.data() + r * width;
        float peak = 0;
        for (int j = 0; j < width; ++j) peak = std::max(peak, std::abs(x[j]));
        const float inv = peak ? 127.f / peak : 0.f, scale = peak * (1.f / 127.f);
        uint32_t sum = 0;
        for (int j = 0; j < width; ++j) {
            int code = 128 + std::clamp(int(std::nearbyint(x[j] * inv)), -127, 127);
            ref[r * width + j] = uint8_t(code);
            sum += code;
        }
        std::memcpy(ref + codes + 4 * r, &scale, 4);
        std::memcpy(ref + sums + 4 * r, &sum, 4);
    }
    if (arena != reference) {
        auto i = std::mismatch(arena.begin(), arena.end(), reference.begin()).first - arena.begin();
        std::cerr << "width=" << width << " Q8_1=" << q8 << " smooth=" << smooth << " byte=" << i-16
                  << " expected=" << int(reference[i]) << " got=" << int(arena[i]) << '\n';
        throw std::runtime_error("incorrect codes, scales, sums or scratch guard");
    }
}

int main(int argc, char** argv) try {
    auto state = std::make_unique<Cta>();
    cta = state.get();
    const int width = std::stoi(argv[1]);
    const bool q8 = std::stoi(argv[2]);
    check(width, q8, false);
    check(width, q8, true);
    check(width, q8, false, true);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
'''


class CompactU8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.probe = pathlib.Path(temp.name) / "compact"
        build = subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                                "-I", str(SRC), "-x", "c++", "-", "-o", str(cls.probe)],
                               input=witness(), text=True, capture_output=True, timeout=25)
        if build.returncode:
            raise AssertionError(build.stderr)

    def test_compact_rows(self):
        for width in (16, 48, 512, 1024, 1056, 2048, 4096, 8192):
            for q8 in (False, True):
                with self.subTest(width=width, q8=q8):
                    result = subprocess.run([self.probe, str(width), str(int(q8))], text=True,
                                            capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
