#!/usr/bin/env python3
"""Run the packed U4 residual path against signed scalar projections."""

import pathlib
import re
import runpy
import subprocess
import tempfile
import unittest


CTA = runpy.run_path(str(pathlib.Path(__file__).with_name('musa_wave_n9b_down_single_tile_test.py')))
KERNEL = 'imma_u4_moe_decode_down_zerosync_combine_kernel'

HOST = r'''
struct alignas(16) float4 { float x, y, z, w; };
static void record_u4(const uint4*) {}
static uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
'''

DRIVER = r'''
constexpr int width = 2048, depth = 512;
constexpr size_t code_bytes = width * depth / 2;
constexpr size_t prefix = 64;
constexpr size_t table_bytes = width * sizeof(uint32_t);
constexpr size_t r_scale = code_bytes, r_sum = r_scale + table_bytes;
constexpr size_t s_sum = code_bytes, s_scale = s_sum + table_bytes;
constexpr float sh_scale = 1.125f;
static int weight(int e, int col, int i) {
    uint32_t u = uint32_t(e + 1) * 0x85ebca6bu + col * 371u + i * 0xc13fa9a9u;
    u ^= u >> 16;
    return int((u * 0x9e3779b9u) >> 28) - 8;
}
static float scale(int e, int col) { return (.0167f + e * .0049f) * (1 + (col % 7) * .137f); }
static void pack(uint8_t* base, int e, bool shared) {
    auto* scales = reinterpret_cast<float*>(base + (shared ? s_scale : r_scale));
    auto* sums = reinterpret_cast<uint32_t*>(base + (shared ? s_sum : r_sum));
    // Build the packed words from mathematical (column, input feature) pairs.
    for (int c = 0; c < width; ++c) {
        scales[c] = scale(e, c);
        sums[c] = 0;
        for (int i = 0; i < depth; ++i) {
            int code = weight(e, c, i) + 8;
            const int tile = (c / 64) * 4 + i / 128;
            const int lane = (i / 4) % 4;
            const int index = ((tile * 64 + c % 64) * 4 + lane) * 16 + (i % 128) / 32 * 4 + i % 4;
            base[index] |= uint8_t(code << ((i / 16 % 2) * 4));
            sums[c] += code;
        }
    }
}

static std::array<std::vector<uint8_t>, 10> data;
static const void* experts[10];
static uint8_t* shared;
static int32_t ids[16];
static float wm[16], sg[2] = {.7319f, -1.4137f}, inj[8] = {.42f, -.31f, 1.15f, -.88f, -.64f, .93f, -1.07f, .55f};
static float routed_h[16 * depth], shared_h[2 * depth], scales[18];
alignas(16) static uint32_t words[18 * depth / 4], sums[18];
static int q[18][depth];
static std::vector<float> r;
static void quantize() {
    imma_u4_quant_h512_batch_kernel(shared_h, routed_h, words, scales, sums);
}
template<int Rows, auto Fn> static void run() {
    Fn(experts, ids, words, scales, sums, prefix, r_scale, r_sum, shared, s_scale, s_sum,
       sh_scale, r.data() + 8, sg, wm, inj);
}
static void quant_oracle(int slot) {
    const int row = slot / 9, e = slot % 9;
    const float* h = e ? routed_h + (row * 8 + e - 1) * depth : shared_h + row * depth;
    float amax = 0;
    for (int i = 0; i < depth; ++i) amax = fmaxf(amax, fabsf(h[i]));
    uint32_t sum = 0;
    for (int i = 0; i < depth; ++i) {
        q[slot][i] = amax ? int(std::nearbyint(h[i] * (127.f / amax))) : 0;
        const int word = i / 4;
        const int wp = (word / 32 * 4 + word % 4) * 8 + word / 4 % 8;
        const int got = (words[slot * 128 + wp] >> ((i % 4) * 8)) & 255;
        require(got == q[slot][i] + 128, "packed activation differs");
        sum += got;
    }
    require(sums[slot] == sum && bits(scales[slot]) == bits(amax * (1.f / 127.f)), "quant metadata differs");
}
static float project(int e, int slot, int col, float factor) {
    int dot = 0;
    for (int i = 0; i < depth; ++i) dot += weight(e, col, i) * q[slot][i];
    return float(dot) * (scale(e, col) * factor * scales[slot]);
}
static void check(int rows, void (*launch)(), bool sparse) {
    for (int i = 0; i < 16; ++i) {
        ids[i] = sparse ? (i < 8 ? i % 4 : i % 4 + 4) : (i * 3 + (i >= 8)) % 8;
        wm[i] = ((i & 1) ? -1.75319f : 1.85731f) * (0.6137f + i / 127.0f);
    }
    if (sparse) { ids[3] = -1; ids[8] = 8; ids[11] = -1; }
    else {
        ids[11] = ids[8];
        std::copy_n(routed_h + 8 * depth, depth, routed_h + 11 * depth);
        wm[8] = 0x1p27f; wm[11] = -0x1p27f;
    }
    std::fill_n(words, 18 * 128, 0xaaaaaaaa);
    cta->lanes.resize(128);
    for (int i = 0; i < 9 * rows; ++i) {
        blockIdx = {i, 0}; execute(quantize); quant_oracle(i);
    }
    if (rows == 1) require(words[9 * 128] == 0xaaaaaaaa, "quant wrote outside active slots");
    r.resize(8 * width + 16);
    for (size_t j = 0; j < r.size(); ++j) r[j] = float(int(j % 177) - 90) * .01867f;
    auto ref = r;
    cta->lanes.resize(256);
    for (int b = 0; b < 128; ++b) {
        blockIdx = {b, 0}; execute(launch);
        for (int col = b * 16; col < (b + 1) * 16; ++col) {
            for (int row = 0; row < rows; ++row) {
                float acc = (1.f / (1.f + expf(-sg[row]))) * project(9, row * 9, col, sh_scale);
                for (int k = 0; k < 8; ++k) {
                    const int idx = row * 8 + k;
                    if (ids[idx] < 0 || !experts[ids[idx]]) continue;
                    acc = fmaf(wm[idx], project(ids[idx], row * 9 + k + 1, col, 1.f), acc);
                }
                for (int c = row * 4; c < row * 4 + 4; ++c) {
                    const int idx = 8 + c * width + col;
                    const float gate = 2.f * (1.f / (1.f + expf(-inj[c] * .25f)));
                    ref[idx] = fmaf(acc, gate, ref[idx]);
                    require(bits(r[idx]) == bits(ref[idx]), "HC residual differs");
                }
            }
        }
    }
    require(!std::memcmp(r.data(), ref.data(), r.size() * sizeof(float)), "inactive residual modified");
}
int main(int argc, char** argv) {
    try {
        auto ctx = std::make_unique<Cta>(); cta = ctx.get();
        for (int e = 0; e < 10; ++e) {
            if (e == 8) continue;
            data[e].resize(prefix + code_bytes + 2 * table_bytes);
            pack(data[e].data() + prefix, e, e == 9);
            experts[e] = data[e].data();
        }
        shared = data[9].data() + prefix;
        for (int i = 0; i < 16 * depth; ++i) routed_h[i] = float(i * 73 % 991 - 480) * .0321f;
        for (int i = 0; i < 2 * depth; ++i) shared_h[i] = float(i * 37 % 733 - 311) * .0173f;
        std::fill_n(routed_h + 4 * depth, depth, 0.f);
        std::fill_n(routed_h + 2 * depth, depth, 0x1p-90f);
        routed_h[0] = 127.f; routed_h[1] = -2.5f; routed_h[2] = 3.5f;
        const std::string mode = argv[1];
        if (mode == "order") check(2, run<2, wrong_order<2>>, false);
        else if (mode == "bias") check(1, run<1, wrong_bias<1>>, true);
        else for (bool sparse : {false,true}) {
            check(1, run<1, @K@<1>>, sparse);
            check(2, run<2, @K@<2>>, sparse);
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''


def witness():
    host = CTA['HOST'].split('\nstatic void record_u4(const uint4* src) {', 1)[0]
    host = host.replace('std::array<Lane, threads> lanes;', 'std::vector<Lane> lanes;')
    host = host.replace('int base = threads - warp_size', 'int base = int(cta->lanes.size()) - warp_size')
    src = re.sub(r'//[^\n]*|/\*.*?\*/', '', CTA['SRC'].read_text(), flags=re.S)
    m_red = re.search(r'union\s+U4Red128Smem\s*\{[^}]*\};', src)
    red_decl = [m_red.group(0)] if m_red else []
    code = red_decl + [CTA['definition'](src, name) for name in (
        'u4_block_max_128_shfl', 'u4_block_sum_128_shfl',
        'u4_block_max_128_smem', 'u4_block_sum_128_smem', 'u4_pack4_u8',
        'imma_u4_quant_h512_batch_kernel', 'u4_down_warp_dot', KERNEL)]
    order = CTA['mutate'](code[-1], r'int k = 0; k < Rows \* 8; \+\+k\) \{',
                          'int j = 0; j < Rows * 8; ++j) { const int k = j < 8 ? j : 23 - j;')
    bias = CTA['mutate'](code[-1], r'512u << 10', '512u << 9')
    return '\n'.join([host, HOST, *code, order.replace(KERNEL, 'wrong_order'),
                      bias.replace(KERNEL, 'wrong_bias'), DRIVER.replace('@K@', KERNEL)])


class WarpResidualTest(unittest.TestCase):
    def test_signed_projection_and_ordered_accumulation(self):
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / 'residual'
            build = subprocess.run(['c++', '-std=c++17', '-O2', '-ffp-contract=off', '-fno-strict-aliasing',
                                    '-x', 'c++', '-', '-o', str(exe)], input=witness(), text=True,
                                   capture_output=True, timeout=25)
            self.assertEqual(build.returncode, 0, build.stderr)
            for mode in ('production', 'order', 'bias'):
                with self.subTest(mode=mode):
                    p = subprocess.run([exe, mode], text=True, capture_output=True, timeout=15)
                    self.assertEqual(p.returncode, int(mode != 'production'), p.stderr)
                    if mode != 'production':
                        self.assertIn('HC residual differs', p.stderr)


if __name__ == '__main__':
    unittest.main()
