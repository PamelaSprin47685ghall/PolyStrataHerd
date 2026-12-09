// Adversarial GPU contract test for K-quant (Q4_K=12, Q5_K=13, Q6_K=14) paths in prefill_i8.
// Compiles cleanly on MUSA (musa-nvcc -D__MUSA_BUILD__) and HIP (hipcc).
// Verifies:
//   1. Strong non-zero DC activation bias against Q4_K / Q5_K dmin*m*xs subtraction;
//   2. Q5_K qh 5th-bit extraction across all 8 sub-blocks (including zero low-nibble cases);
//   3. Q6_K 210-byte odd-row 2B alignment, signed int8 per-16-element split scales, and SWAR (q - 32);
//   4. Dense (bounds=nullptr, Rows<=32 & Rows>32, odd n & ld) and grouped (empty experts, ids=-1, from, offsets);
//   5. Sentinel guard pages around output buffer + fail-closed invalid parameter checks;
//   6. Optional --bench timing on real Qwen4 K-quant shapes.

#include "prefill.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GGML_COMMON_DECL_HIP
#define GPU_ERR hipError_t
#define GPU_OK hipSuccess
#define GPU_STR hipGetErrorString
#define GPU_MALLOC hipMalloc
#define GPU_FREE hipFree
#define GPU_MEMCPY hipMemcpy
#define GPU_MEMSET hipMemset
#define GPU_H2D hipMemcpyHostToDevice
#define GPU_D2H hipMemcpyDeviceToHost
#define GPU_STREAM hipStream_t
#define GPU_STREAM_CREATE hipStreamCreate
#define GPU_STREAM_DESTROY hipStreamDestroy
#define GPU_STREAM_SYNC hipStreamSynchronize
#define GPU_EVENT hipEvent_t
#define GPU_EVENT_CREATE hipEventCreate
#define GPU_EVENT_DESTROY hipEventDestroy
#define GPU_EVENT_RECORD hipEventRecord
#define GPU_EVENT_SYNC hipEventSynchronize
#define GPU_EVENT_ELAPSED hipEventElapsedTime
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CUDA
#define GPU_ERR cudaError_t
#define GPU_OK cudaSuccess
#define GPU_STR cudaGetErrorString
#define GPU_MALLOC cudaMalloc
#define GPU_FREE cudaFree
#define GPU_MEMCPY cudaMemcpy
#define GPU_MEMSET cudaMemset
#define GPU_H2D cudaMemcpyHostToDevice
#define GPU_D2H cudaMemcpyDeviceToHost
#define GPU_STREAM cudaStream_t
#define GPU_STREAM_CREATE cudaStreamCreate
#define GPU_STREAM_DESTROY cudaStreamDestroy
#define GPU_STREAM_SYNC cudaStreamSynchronize
#define GPU_EVENT cudaEvent_t
#define GPU_EVENT_CREATE cudaEventCreate
#define GPU_EVENT_DESTROY cudaEventDestroy
#define GPU_EVENT_RECORD cudaEventRecord
#define GPU_EVENT_SYNC cudaEventSynchronize
#define GPU_EVENT_ELAPSED cudaEventElapsedTime
#endif

#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void ck(GPU_ERR err, const char* what) {
    if (err == GPU_OK) return;
    std::fprintf(stderr, "FAIL %s: %s\n", what, GPU_STR(err));
    std::exit(1);
}

void need(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL assertion: %s\n", msg);
        std::exit(1);
    }
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * (float(lcg(s) >> 8) * (1.0f / 16777216.0f));
}

// Pure-host IEEE-754 float <-> half helpers (portable across gcc/clang/mcc/hipcc).
uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half_m += 1u;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7bffu);
    uint32_t round_m = mant + 0x1000u;
    if (round_m & 0x800000u) {
        round_m = 0;
        ++exp;
        if (exp >= 31) return uint16_t(sign | 0x7bffu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (round_m >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            u = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

void write_half(void* dst, float v) {
    const uint16_t h = f32_to_f16(v);
    std::memcpy(dst, &h, 2);
}

void write_dm(void* dst, float d, float dmin) {
    uint16_t h[2] = {f32_to_f16(d), f32_to_f16(dmin)};
    std::memcpy(dst, h, 4);
}

void read_dm(const void* src, double& d, double& dmin) {
    uint16_t h[2] = {};
    std::memcpy(h, src, 4);
    d = f16_to_f32(h[0]);
    dmin = f16_to_f32(h[1]);
}

uint16_t read_half_bits(const void* src) {
    uint16_t h = 0;
    std::memcpy(&h, src, 2);
    return h;
}

// Planar INT8 buffer matching upstream gemm_iq_i8_quantize:
// [rows][k] int8_t codes, then [rows][k/32] float xd, then [rows][k/32] float xs (= xd * sum(codes)).
struct PlanarAct {
    std::vector<uint8_t> bytes;
    std::vector<int8_t> codes;
    std::vector<float> xd;
    std::vector<float> xs;
};

PlanarAct make_planar_act(const std::vector<float>& x, int rows, int k) {
    PlanarAct p;
    const int nb = k / 32;
    p.codes.resize(size_t(rows) * k);
    p.xd.resize(size_t(rows) * nb);
    p.xs.resize(size_t(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, std::fabs(x[size_t(r) * k + b * 32 + j]));
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                int c = amax == 0.0f ? 0 : int(std::round(x[size_t(r) * k + b * 32 + j] * d_inv));
                c = std::max(-127, std::min(127, c));
                p.codes[size_t(r) * k + b * 32 + j] = int8_t(c);
                sum += c;
            }
            p.xd[size_t(r) * nb + b] = scale;
            p.xs[size_t(r) * nb + b] = scale * float(sum);
        }
    }
    const size_t code_bytes = size_t(rows) * k;
    const size_t scale_bytes = size_t(rows) * nb * sizeof(float);
    p.bytes.resize(code_bytes + 2 * scale_bytes);
    std::memcpy(p.bytes.data(), p.codes.data(), code_bytes);
    std::memcpy(p.bytes.data() + code_bytes, p.xd.data(), scale_bytes);
    std::memcpy(p.bytes.data() + code_bytes + scale_bytes, p.xs.data(), scale_bytes);
    return p;
}

void get_scale_min_k4_host(int part, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (part < 4) {
        sc = scales[part] & 63u;
        m = scales[part + 4] & 63u;
    } else {
        sc = uint8_t((scales[part + 4] & 15u) | ((scales[part - 4] >> 6) << 4));
        m = uint8_t((scales[part + 4] >> 4) | ((scales[part] >> 6) << 4));
    }
}

void pack_scales_k4(uint8_t scales[12], const uint8_t sc[8], const uint8_t m[8]) {
    std::memset(scales, 0, 12);
    for (int i = 0; i < 4; ++i) {
        scales[i] = uint8_t((sc[i] & 63u) | ((sc[i + 4] >> 4) << 6));
        scales[i + 4] = uint8_t((m[i] & 63u) | ((m[i + 4] >> 4) << 6));
        scales[i + 8] = uint8_t((sc[i + 4] & 15u) | ((m[i + 4] & 15u) << 4));
    }
}

double dot_row_q4k_fp64(const block_q4_K* wrow, int nb256, const PlanarAct& act, int act_row, int k) {
    const int nb32 = k / 32;
    double acc = 0.0;
    for (int b256 = 0; b256 < nb256; ++b256) {
        const block_q4_K& blk = wrow[b256];
        double d = 0.0, dmin = 0.0;
        read_dm(&blk.dm, d, dmin);
        for (int part = 0; part < 8; ++part) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4_host(part, blk.scales, sc, m);
            const uint8_t* qs = blk.qs + 32 * (part >> 1);
            const int shift = 4 * (part & 1);
            const int sb = b256 * 8 + part;
            int64_t dot_i = 0;
            for (int j = 0; j < 32; ++j) {
                const int wq = (qs[j] >> shift) & 0x0f;
                const int xq = act.codes[size_t(act_row) * k + sb * 32 + j];
                dot_i += int64_t(wq) * int64_t(xq);
            }
            const double xd = act.xd[size_t(act_row) * nb32 + sb];
            const double xs = act.xs[size_t(act_row) * nb32 + sb];
            acc += double(dot_i) * (d * double(sc) * xd) - (dmin * double(m) * xs);
        }
    }
    return acc;
}

double dot_row_q5k_fp64(const block_q5_K* wrow, int nb256, const PlanarAct& act, int act_row, int k) {
    const int nb32 = k / 32;
    double acc = 0.0;
    for (int b256 = 0; b256 < nb256; ++b256) {
        const block_q5_K& blk = wrow[b256];
        double d = 0.0, dmin = 0.0;
        read_dm(&blk.dm, d, dmin);
        for (int part = 0; part < 8; ++part) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4_host(part, blk.scales, sc, m);
            const uint8_t* qs = blk.qs + 32 * (part >> 1);
            const int shift = 4 * (part & 1);
            const int sb = b256 * 8 + part;
            int64_t dot_i = 0;
            for (int j = 0; j < 32; ++j) {
                const int lo = (qs[j] >> shift) & 0x0f;
                const int hi = ((blk.qh[j] >> part) & 1) << 4;
                const int wq = lo | hi;
                const int xq = act.codes[size_t(act_row) * k + sb * 32 + j];
                dot_i += int64_t(wq) * int64_t(xq);
            }
            const double xd = act.xd[size_t(act_row) * nb32 + sb];
            const double xs = act.xs[size_t(act_row) * nb32 + sb];
            acc += double(dot_i) * (d * double(sc) * xd) - (dmin * double(m) * xs);
        }
    }
    return acc;
}

double dot_row_q6k_fp64(const block_q6_K* wrow, int nb256, const PlanarAct& act, int act_row, int k) {
    const int nb32 = k / 32;
    double acc = 0.0;
    for (int b256 = 0; b256 < nb256; ++b256) {
        const block_q6_K& blk = wrow[b256];
        const double dw = f16_to_f32(read_half_bits(&blk.d));
        for (int part = 0; part < 8; ++part) {
            const int h = part >> 2;
            const int k4 = part & 3;
            const uint8_t* ql = blk.ql + 64 * h + 32 * (k4 & 1);
            const uint8_t* qh = blk.qh + 32 * h;
            const int lshift = 4 * (k4 >> 1);
            const int hshift = 2 * k4;
            const int sb = b256 * 8 + part;
            const double xd = act.xd[size_t(act_row) * nb32 + sb];
            for (int half = 0; half < 2; ++half) {
                const double sc = dw * double(blk.scales[2 * part + half]);
                int64_t dot_i = 0;
                for (int j = 0; j < 16; ++j) {
                    const int idx = half * 16 + j;
                    const int lo = (ql[idx] >> lshift) & 0x0f;
                    const int hi = ((qh[idx] >> hshift) & 0x03) << 4;
                    const int wq = (lo | hi) - 32;
                    const int xq = act.codes[size_t(act_row) * k + sb * 32 + idx];
                    dot_i += int64_t(wq) * int64_t(xq);
                }
                acc += double(dot_i) * (sc * xd);
            }
        }
    }
    return acc;
}

template <class Block>
void fill_adversarial_blocks(std::vector<Block>& dst, uint32_t& seed);

template <>
void fill_adversarial_blocks<block_q4_K>(std::vector<block_q4_K>& dst, uint32_t& seed) {
    for (size_t i = 0; i < dst.size(); ++i) {
        auto& b = dst[i];
        // Large dmin deliberately amplifies any bug in xs / -dmin*m handling.
        write_dm(&b.dm, rand_f(seed, 0.02f, 0.08f), rand_f(seed, 0.15f, 0.45f));
        uint8_t sc[8], m[8];
        for (int p = 0; p < 8; ++p) {
            // Exercise high 2 bits (>15, up to 63) for parts 4..7 as well as 0..3.
            sc[p] = uint8_t((p >= 4 ? 32 : 1) + (lcg(seed) % 31u));
            m[p] = uint8_t((p >= 4 ? 36 : 7) + (lcg(seed) % 27u));
        }
        pack_scales_k4(b.scales, sc, m);
        for (int j = 0; j < 128; ++j) {
            // Asymmetric low vs high nibbles to catch even/odd shift mistakes.
            const uint8_t lo = uint8_t((lcg(seed) + i + j) & 0x0fu);
            const uint8_t hi = uint8_t(((lcg(seed) >> 4) ^ 0x0au) & 0x0fu);
            b.qs[j] = uint8_t(lo | (hi << 4));
        }
    }
}

template <>
void fill_adversarial_blocks<block_q5_K>(std::vector<block_q5_K>& dst, uint32_t& seed) {
    for (size_t i = 0; i < dst.size(); ++i) {
        auto& b = dst[i];
        write_dm(&b.dm, rand_f(seed, 0.02f, 0.07f), rand_f(seed, 0.18f, 0.50f));
        uint8_t sc[8], m[8];
        for (int p = 0; p < 8; ++p) {
            sc[p] = uint8_t((p >= 4 ? 40 : 5) + (lcg(seed) % 23u));
            m[p] = uint8_t((p >= 4 ? 33 : 9) + (lcg(seed) % 30u));
        }
        pack_scales_k4(b.scales, sc, m);
        if (i % 5 == 0) {
            // Adversarial zero low nibbles, all 5th-bit qh active -> catches missing/mis-shifted qh!
            std::memset(b.qs, 0x00, sizeof(b.qs));
            for (int j = 0; j < 32; ++j) b.qh[j] = uint8_t(0x55u ^ ((j & 1) ? 0xffu : 0x00u));
        } else if (i % 5 == 1) {
            // Adversarial max 5-bit value (31) on odd sub-blocks.
            std::memset(b.qs, 0xf0, sizeof(b.qs));
            std::memset(b.qh, 0xaa, sizeof(b.qh));
        } else {
            for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(lcg(seed) & 0xffu);
            for (int j = 0; j < 32; ++j) b.qh[j] = uint8_t(lcg(seed) & 0xffu);
        }
    }
}

template <>
void fill_adversarial_blocks<block_q6_K>(std::vector<block_q6_K>& dst, uint32_t& seed) {
    for (size_t i = 0; i < dst.size(); ++i) {
        auto& b = dst[i];
        write_half(&b.d, rand_f(seed, 0.015f, 0.06f));
        for (int s = 0; s < 16; ++s) {
            // Alternating opposite signs between half 0 and half 1 of every 32-value sub-block!
            const int mag = 7 + int(lcg(seed) % 45u);
            b.scales[s] = int8_t((s & 1) ? -mag : mag);
        }
        if (i % 4 == 0) {
            // Boundary 6-bit codes: 0 (-32), 31 (-1), 32 (0), 63 (+31) to catch SWAR borrow/sign bugs!
            static constexpr uint8_t vals[4] = {0, 31, 32, 63};
            std::memset(b.ql, 0, sizeof(b.ql));
            std::memset(b.qh, 0, sizeof(b.qh));
            for (int part = 0; part < 8; ++part) {
                const int h = part >> 2, k4 = part & 3;
                uint8_t* ql = b.ql + 64 * h + 32 * (k4 & 1);
                uint8_t* qh = b.qh + 32 * h;
                const int lshift = 4 * (k4 >> 1);
                const int hshift = 2 * k4;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t v = vals[(j + part + i) & 3];
                    ql[j] |= uint8_t((v & 0x0fu) << lshift);
                    qh[j] |= uint8_t(((v >> 4) & 0x03u) << hshift);
                }
            }
        } else {
            for (int j = 0; j < 128; ++j) b.ql[j] = uint8_t(lcg(seed) & 0xffu);
            for (int j = 0; j < 64; ++j) b.qh[j] = uint8_t(lcg(seed) & 0xffu);
        }
    }
}

template <int Type, class Block>
void run_case(const char* name, int n, int k, int rows, bool grouped, GPU_STREAM stream, uint32_t& seed) {
    const int nb256 = k / 256;
    const size_t row_bytes = size_t(nb256) * sizeof(Block);
    // Keep stride unpadded multiple of 2B for Q6_K when single matrix, 16B aligned for grouped offsets.
    const size_t mat_bytes = grouped ? ((size_t(n) * row_bytes + 15) / 16 * 16) : (size_t(n) * row_bytes);
    const int matrices = grouped ? 5 : 1;
    const int ld = n + 7; // non-aligned ld catches stride bugs

    std::vector<int32_t> bounds;
    int placed = rows;
    int max_rows = rows;
    if (grouped) {
        // Include an empty expert (count=0) and varied sizes.
        const int counts[5] = {7, 0, 19, 3, 13};
        bounds.push_back(0);
        max_rows = 0;
        for (int e = 0; e < matrices; ++e) {
            bounds.push_back(bounds.back() + counts[e]);
            max_rows = std::max(max_rows, counts[e]);
        }
        placed = bounds.back();
    }

    const int act_rows = grouped ? (placed + 11) : rows;
    std::vector<float> x_raw(size_t(act_rows) * k);
    for (int r = 0; r < act_rows; ++r) {
        // Strong alternating DC bias (+3.9 / -4.3) to heavily stress dmin * m * xs.
        const float bias = (r & 1) ? -4.3f : 3.9f;
        for (int j = 0; j < k; ++j) x_raw[size_t(r) * k + j] = bias + rand_f(seed, -1.2f, 1.2f);
    }
    const PlanarAct act = make_planar_act(x_raw, act_rows, k);

    std::vector<uint8_t> h_w(mat_bytes * matrices, 0);
    std::vector<int64_t> offsets(matrices);
    for (int e = 0; e < matrices; ++e) {
        std::vector<Block> blocks(size_t(n) * nb256);
        fill_adversarial_blocks<Block>(blocks, seed);
        std::memcpy(h_w.data() + size_t(e) * mat_bytes, blocks.data(), size_t(n) * row_bytes);
        offsets[e] = int64_t(matrices - 1 - e) * int64_t(mat_bytes);
    }

    std::vector<int32_t> ids(placed), from(placed);
    for (int i = 0; i < placed; ++i) {
        // Test negative id skip on every 9th placed row in grouped mode.
        ids[i] = (grouped && i % 9 == 0) ? -1 : (placed - 1 - i);
        from[i] = (i * 7 + 3) % act_rows;
    }

    constexpr size_t guard_elems = 1024;
    constexpr float sentinel = -12345.75f;
    const size_t y_elems = size_t(placed) * ld;
    std::vector<float> h_y(guard_elems + y_elems + guard_elems, sentinel);

    void* d_w = nullptr;
    void* d_x = nullptr;
    float* d_y_all = nullptr;
    int32_t *d_bounds = nullptr, *d_ids = nullptr, *d_from = nullptr;
    int64_t* d_offsets = nullptr;
    ck(GPU_MALLOC(&d_w, h_w.size()), "malloc w");
    ck(GPU_MALLOC(&d_x, act.bytes.size()), "malloc x");
    ck(GPU_MALLOC(&d_y_all, h_y.size() * sizeof(float)), "malloc y");
    ck(GPU_MEMCPY(d_w, h_w.data(), h_w.size(), GPU_H2D), "h2d w");
    ck(GPU_MEMCPY(d_x, act.bytes.data(), act.bytes.size(), GPU_H2D), "h2d x");
    ck(GPU_MEMCPY(d_y_all, h_y.data(), h_y.size() * sizeof(float), GPU_H2D), "h2d y sentinel");
    if (grouped) {
        ck(GPU_MALLOC(&d_bounds, bounds.size() * sizeof(int32_t)), "malloc bounds");
        ck(GPU_MALLOC(&d_ids, ids.size() * sizeof(int32_t)), "malloc ids");
        ck(GPU_MALLOC(&d_from, from.size() * sizeof(int32_t)), "malloc from");
        ck(GPU_MALLOC(&d_offsets, offsets.size() * sizeof(int64_t)), "malloc offsets");
        ck(GPU_MEMCPY(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), GPU_H2D), "h2d bounds");
        ck(GPU_MEMCPY(d_ids, ids.data(), ids.size() * sizeof(int32_t), GPU_H2D), "h2d ids");
        ck(GPU_MEMCPY(d_from, from.data(), from.size() * sizeof(int32_t), GPU_H2D), "h2d from");
        ck(GPU_MEMCPY(d_offsets, offsets.data(), offsets.size() * sizeof(int64_t), GPU_H2D), "h2d offsets");
    }

    float* d_y = d_y_all + guard_elems;
    const bool ok = herd::grouped_moe::prefill_i8(
        Type, d_w, mat_bytes, n, k, d_x, act_rows,
        grouped ? d_bounds : nullptr, matrices, max_rows,
        grouped ? d_ids : nullptr, d_y, ld, stream,
        grouped ? d_from : nullptr, grouped ? d_offsets : nullptr);
    need(ok, "prefill_i8 returned false on valid K-quant input");
    ck(GPU_STREAM_SYNC(stream), "sync");
    ck(GPU_MEMCPY(h_y.data(), d_y_all, h_y.size() * sizeof(float), GPU_D2H), "d2h y");

    // Check front & back guard pages untouched.
    for (size_t i = 0; i < guard_elems; ++i) {
        need(h_y[i] == sentinel, "front sentinel overwritten");
        need(h_y[guard_elems + y_elems + i] == sentinel, "back sentinel overwritten");
    }

    // Build CPU FP64 reference initialized to sentinel so unwritten (-1 id or padding cols) are verified too.
    std::vector<double> ref_y(y_elems, double(sentinel));
    for (int e = 0; e < matrices; ++e) {
        const int first = grouped ? bounds[e] : 0;
        const int last = grouped ? bounds[e + 1] : rows;
        const size_t mat_off = grouped ? size_t(offsets[e]) : size_t(e) * mat_bytes;
        const auto* mat = reinterpret_cast<const Block*>(h_w.data() + mat_off);
        for (int pos = first; pos < last; ++pos) {
            const int out_id = grouped ? ids[pos] : pos;
            if (out_id < 0) continue;
            const int in_row = grouped ? from[pos] : pos;
            for (int col = 0; col < n; ++col) {
                const Block* wrow = mat + size_t(col) * nb256;
                double v = 0.0;
                if constexpr (Type == 12) v = dot_row_q4k_fp64(wrow, nb256, act, in_row, k);
                else if constexpr (Type == 13) v = dot_row_q5k_fp64(wrow, nb256, act, in_row, k);
                else v = dot_row_q6k_fp64(wrow, nb256, act, in_row, k);
                ref_y[size_t(out_id) * ld + col] = v;
            }
        }
    }

    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < y_elems; ++i) {
        const float got = h_y[guard_elems + i];
        need(std::isfinite(got), "non-finite GPU output");
        if (ref_y[i] == double(sentinel)) {
            need(got == sentinel, "unwritten padding or ids=-1 row was clobbered");
            continue;
        }
        const double d = double(got) - ref_y[i];
        err2 += d * d;
        ref2 += ref_y[i] * ref_y[i];
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    std::printf("PASS %-28s type=%2d n=%3d k=%3d rows=%2d rel_l2=%.3e max_abs=%.3e\n",
                name, Type, n, k, placed, rel_l2, max_abs);
    need(rel_l2 <= 1e-4, "rel_l2 exceeded 1e-4 contract");

    if (d_bounds) ck(GPU_FREE(d_bounds), "free bounds");
    if (d_ids) ck(GPU_FREE(d_ids), "free ids");
    if (d_from) ck(GPU_FREE(d_from), "free from");
    if (d_offsets) ck(GPU_FREE(d_offsets), "free offsets");
    ck(GPU_FREE(d_w), "free w");
    ck(GPU_FREE(d_x), "free x");
    ck(GPU_FREE(d_y_all), "free y");
}

void test_fail_closed(GPU_STREAM stream) {
    char dummy[256]{};
    float y[64]{};
    int32_t b[2]{0, 1};
    // Invalid k (not multiple of 256 for K-quants), k<=0, n<=0, rows<=0, matrices<=0, null bounds mismatch, unknown type.
    need(!herd::grouped_moe::prefill_i8(12, dummy, 0, 64, 128, dummy, 1, nullptr, 1, 1, nullptr, y, 64, stream), "reject k%256!=0 Q4_K");
    need(!herd::grouped_moe::prefill_i8(13, dummy, 0, 64, 224, dummy, 1, nullptr, 1, 1, nullptr, y, 64, stream), "reject k%256!=0 Q5_K");
    need(!herd::grouped_moe::prefill_i8(14, dummy, 0, 64, 32,  dummy, 1, nullptr, 1, 1, nullptr, y, 64, stream), "reject k%256!=0 Q6_K");
    need(!herd::grouped_moe::prefill_i8(12, dummy, 0, 64, 0,   dummy, 1, nullptr, 1, 1, nullptr, y, 64, stream), "reject k==0");
    need(!herd::grouped_moe::prefill_i8(13, dummy, 0, 0,  256, dummy, 1, nullptr, 1, 1, nullptr, y, 64, stream), "reject n==0");
    need(!herd::grouped_moe::prefill_i8(14, dummy, 0, 64, 256, dummy, 0, nullptr, 1, 1, nullptr, y, 64, stream), "reject rows==0");
    need(!herd::grouped_moe::prefill_i8(14, dummy, 0, 64, 256, dummy, 4, nullptr, 2, 4, nullptr, y, 64, stream), "reject null bounds matrices!=1");
    need(!herd::grouped_moe::prefill_i8(14, dummy, 0, 64, 256, dummy, 4, nullptr, 1, 2, nullptr, y, 64, stream), "reject null bounds rows!=max_rows");
    need(!herd::grouped_moe::prefill_i8(99, dummy, 0, 64, 256, dummy, 1, b,       1, 1, nullptr, y, 64, stream), "reject unknown type=99");
    std::puts("PASS fail-closed invalid parameter checks");
}

template <int Type, class Block>
void bench_shape(const char* label, int n, int k, int rows, GPU_STREAM stream) {
    const size_t w_bytes = size_t(n) * (k / 256) * sizeof(Block);
    const size_t x_bytes = size_t(rows) * k + 2 * size_t(rows) * (k / 32) * sizeof(float);
    const size_t y_bytes = size_t(rows) * n * sizeof(float);
    void *d_w = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    ck(GPU_MALLOC(&d_w, w_bytes), "bench malloc w");
    ck(GPU_MALLOC(&d_x, x_bytes), "bench malloc x");
    ck(GPU_MALLOC(&d_y, y_bytes), "bench malloc y");
    ck(GPU_MEMSET(d_w, 0x33, w_bytes), "bench memset w");
    ck(GPU_MEMSET(d_x, 0x11, x_bytes), "bench memset x");
    for (int i = 0; i < 10; ++i)
        need(herd::grouped_moe::prefill_i8(Type, d_w, 0, n, k, d_x, rows, nullptr, 1, rows, nullptr, d_y, n, stream), "bench warmup");
    ck(GPU_STREAM_SYNC(stream), "bench warmup sync");
    GPU_EVENT e0, e1;
    ck(GPU_EVENT_CREATE(&e0), "e0");
    ck(GPU_EVENT_CREATE(&e1), "e1");
    constexpr int iters = 100;
    ck(GPU_EVENT_RECORD(e0, stream), "rec0");
    for (int i = 0; i < iters; ++i)
        need(herd::grouped_moe::prefill_i8(Type, d_w, 0, n, k, d_x, rows, nullptr, 1, rows, nullptr, d_y, n, stream), "bench iter");
    ck(GPU_EVENT_RECORD(e1, stream), "rec1");
    ck(GPU_EVENT_SYNC(e1), "sync1");
    float ms = 0.0f;
    ck(GPU_EVENT_ELAPSED(&ms, e0, e1), "elapsed");
    const double us = double(ms) * 1000.0 / iters;
    const double gbps = double(w_bytes + x_bytes + y_bytes) / (us * 1e3);
    std::printf("BENCH %-26s type=%2d [%4dx%4d] rows=%3d : %7.1f us (%.1f GB/s)\n", label, Type, n, k, rows, us, gbps);
    ck(GPU_EVENT_DESTROY(e0), "d0");
    ck(GPU_EVENT_DESTROY(e1), "d1");
    ck(GPU_FREE(d_w), "bw");
    ck(GPU_FREE(d_x), "bx");
    ck(GPU_FREE(d_y), "by");
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    GPU_STREAM stream;
    ck(GPU_STREAM_CREATE(&stream), "stream create");

    uint32_t seed = 0x51a7beefu;
    test_fail_closed(stream);
    // Dense Rows<=32 and Rows>32 with odd n (catches 64-col boundary and Q6_K odd-row 210B alignment!).
    run_case<12, block_q4_K>("Q4_K dense r17 odd-n", 71, 512, 17, false, stream, seed);
    run_case<12, block_q4_K>("Q4_K dense r45 odd-n", 67, 768, 45, false, stream, seed);
    run_case<12, block_q4_K>("Q4_K grouped indirect", 131, 512, 0, true, stream, seed);

    run_case<13, block_q5_K>("Q5_K dense r19 qh-adv", 73, 512, 19, false, stream, seed);
    run_case<13, block_q5_K>("Q5_K dense r51 qh-adv", 69, 768, 51, false, stream, seed);
    run_case<13, block_q5_K>("Q5_K grouped indirect", 129, 512, 0, true, stream, seed);

    run_case<14, block_q6_K>("Q6_K dense r17 odd-210B", 71, 512, 17, false, stream, seed);
    run_case<14, block_q6_K>("Q6_K dense r47 odd-210B", 67, 768, 47, false, stream, seed);
    run_case<14, block_q6_K>("Q6_K grouped indirect", 131, 512, 0, true, stream, seed);

    if (do_bench) {
        bench_shape<12, block_q4_K>("Qwen4 attn_qkv_gate", 4096, 2048, 128, stream);
        bench_shape<13, block_q5_K>("Qwen4 ffn_down_shexp", 2048, 512, 128, stream);
        bench_shape<14, block_q6_K>("Qwen4 hc_up", 8192, 256, 128, stream);
        bench_shape<14, block_q6_K>("Qwen4 ssm_out", 2048, 2048, 128, stream);
    }

    ck(GPU_STREAM_DESTROY(stream), "stream destroy");
    std::puts("ALL KQUANT PREFILL CONTRACT TESTS PASSED");
    return 0;
}
