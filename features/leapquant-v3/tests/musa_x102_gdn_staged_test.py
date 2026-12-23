#!/usr/bin/env python3
"""Run the staged two-token head32 kernel against a logical FP16 recurrence.

The host supplies the same reciprocal square root to both paths. This checks
operation order, state layout and snapshot packing, not the device SFU or ELF.
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import musa_wave_n12a_gdn_fp16_liveness_test as host
else:
    import musa_wave_n12a_gdn_fp16_liveness_test as host


def witness():
    src = re.sub(r"//[^\n]*|/\*.*?\*/", "", host.GDN.read_text(), flags=re.S)
    helpers = ("leap_snap_hit", "leap_snap_off", "raw_fp16_dot8_decay", "raw_fp16_update8_dotq")
    lanes, exchange, scheduler = host.scheduler_source()
    return "\n".join((
        host.between(host.PROBE, "#include <ucontext.h>", "constexpr int kHeadDim"),
        "constexpr int kHeadDim = 128, kThreads = 256, kWarp = 32, kRawFp16HeadFloats = 8192;",
        host.between(host.PROBE, "using std::fmaf;", "struct SeqBatch"),
        lanes, CTA, exchange, host.between(host.PROBE, "static void enter_lane()", "@SCHEDULER@"),
        scheduler, "#define __MUSA_BUILD__ 1", *(host.function(src, name) for name in helpers),
        ORACLE,
    ))


CTA = r'''
struct Cta {
    std::function<void()> run;
    std::unique_ptr<Lane[]> lanes{new Lane[kThreads]};
    ucontext_t host{};
    std::exception_ptr error;
    int tid = 0;
};
static Cta* active;
'''

ORACLE = r'''
#include <bit>
static void __syncthreads() { pause(Wait::block); }
#define __musa_syncthreads_lm __syncthreads
namespace herd::musa_math {
static float rsqrtf_fast(float x) { return host_rsqrtf(x); }
}
// ucontext resumes a lane after another lane has changed the global threadIdx.
#define threadIdx (decltype(threadIdx){unsigned(active->tid), 0})
#include "gdn_head32_staged.cuh"
#undef threadIdx

constexpr int heads = 32, dim = 128, pad = 16;
constexpr size_t stride = heads * kRawFp16HeadFloats + 36;
using Buffer = std::vector<float>;
struct Image {
    Buffer state = Buffer(heads * kRawFp16HeadFloats + 2 * pad, -91.f);
    Buffer snaps = Buffer(2 * stride + 2 * pad, -92.f);
    Buffer output = Buffer(2 * heads * dim + 2 * pad, -93.f);
    Buffer squares = Buffer(2 * heads * 4 + 2 * pad, -94.f);
};

// The active head32 kernel reduces the 32 values in each segment independently.
static float square_sum(const float* x) {
    float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = x[i] * x[i];
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < step; ++i) tmp[i] += tmp[i + step];
    return tmp[0];
}
static void normalize(float* dst, const float* src, bool query, float eps) {
    const float ss = (square_sum(src) + square_sum(src + 32)) +
                     (square_sum(src + 64) + square_sum(src + 96));
    for (int i = 0; i < dim; ++i) {
        dst[i] = src[i] * (1.f / std::sqrt(ss + eps));
        if (query) dst[i] *= 1.f / std::sqrt(float(dim));
    }
}

static void reference(Image& image, const Buffer& qkv, const Buffer& decay, const Buffer& share,
                      int keys, unsigned mask, float eps) {
    int slot = 0;
    for (int t = 0; t < 2; ++t) {
        const float* input = qkv.data() + t * (2 * keys + heads) * dim;
        for (int h = 0; h < heads; ++h) {
            float q[dim], k[dim];
            normalize(q, input + (h % keys) * dim, true, eps);
            normalize(k, input + (keys + h % keys) * dim, false, eps);
            const int th = t * heads + h;
            const float dc = decay[th];
            float* output = image.output.data() + pad + th * dim;
            for (int row = 0; row < dim; ++row) {
                __half state[dim];
                float* packed = image.state.data() + pad + (h * dim + row) * (dim / 2);
                std::memcpy(state, packed, sizeof(state));
                float pred[4]{}, dot[4]{};
                for (int j = 0; j < dim; j += 8) {
                    float part = (float(state[j]) * dc) * k[j];
                    for (int i = j + 1; i < j + 8; ++i)
                        part = std::fma(float(state[i]) * dc, k[i], part);
                    pred[(j / 8) % 4] += part;
                }
                const float v = input[(2 * keys + h) * dim + row];
                const float delta = (v - ((pred[0] + pred[1]) + (pred[2] + pred[3]))) * share[th];
                for (int j = 0; j < dim; ++j) {
                    const float updated = std::fma(delta, k[j], float(state[j]) * dc);
                    float& accum = dot[(j / 8) % 4];
                    accum = std::fma(updated, q[j], accum); // before the FP16 store
                    state[j] = __half(updated);
                }
                std::memcpy(packed, state, sizeof(state));
                output[row] = (dot[0] + dot[1]) + (dot[2] + dot[3]);
            }
            for (int segment = 0; segment < 4; ++segment)
                image.squares[pad + th * 4 + segment] = square_sum(output + segment * 32);
        }
        if (mask & (1u << t)) {
            std::memcpy(image.snaps.data() + pad + slot * stride, image.state.data() + pad,
                        heads * dim * dim * sizeof(__half));
            ++slot;
        }
    }
}

static float sample(unsigned i) {
    const unsigned u = (i * 2654435761u) ^ (i * 65537u + 71u);
    return float(int(u >> 21) - 1024) * 0x1p-10f;
}
static void compare(const Buffer& got, const Buffer& want, const char* field) {
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(want[i])) {
            std::cerr << field << " differs at word " << i << '\n';
            std::exit(1);
        }
    }
}

static void run(int keys, unsigned mask, bool reverse, bool null_snap) {
    std::cerr << "keys=" << keys << " mask=" << mask << " reverse=" << reverse << '\n';
    Image got;
    Buffer qkv(2 * (2 * keys + heads) * dim), decay(2 * heads), share(2 * heads);
    for (unsigned i = 0; i < qkv.size(); ++i) qkv[i] = sample(i + 100);
    for (int i = 0; i < 2 * heads; ++i) {
        decay[i] = 0.64f + sample(i) * 0.25f;
        share[i] = 0.5f + sample(i + 99) * 0.25f;
    }
    for (int i = 0; i < heads * dim * dim; ++i) {
        const __half value = __half(i % 41 ? sample(i) : 0x1p-23f);
        std::memcpy(reinterpret_cast<char*>(got.state.data() + pad) + i * sizeof(value), &value, sizeof(value));
    }
    if (!mask) std::fill_n(qkv.begin(), 2 * keys * dim, 0.f);
    const float eps = reverse ? 1e-5f : 0x1p-20f;
    Image expected = got;
    reference(expected, qkv, decay, share, keys, mask, eps);
    Cta cta;
    cta.run = [&] {
        leap_q4_gdn_raw_fp16_head32_staged_r2_kernel(
            qkv.data(), decay.data(), share.data(), got.state.data() + pad,
            got.output.data() + pad, got.squares.data() + pad, keys, eps,
            null_snap ? nullptr : got.snaps.data() + pad, stride, mask);
    };
    for (int b = 0; b < heads * 2; ++b) {
        blockIdx.x = reverse ? heads * 2 - 1 - b : b;
        for (int i = 0; i < kThreads; ++i) cta.lanes[i].wait = Wait::ready;
        simulate(cta);
    }
    compare(got.state, expected.state, "FP16 state");
    compare(got.snaps, expected.snaps, "packed snapshots and padding");
    compare(got.output, expected.output, "raw output");
    compare(got.squares, expected.squares, "o_sq segments");
}
int main() {
    run(16, 3, false, false);  // both snapshots, production shape
    run(1, 2, true, false);    // token 1 alone must use slot 0
    run(32, 1, false, false);  // token 0 must survive the second update
    run(8, 0, true, false);    // zero Q/K, non-null no-write buffer
    run(16, 0, false, true);   // no snapshot storage
}
'''


class StagedHead32Test(unittest.TestCase):
    def test_two_token_recurrence(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "head32"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffp-contract=off",
                "-fno-strict-aliasing", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-I", str(host.GDN.parent), "-x", "c++", "-", "-o", str(exe),
            ], input=witness(), text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
