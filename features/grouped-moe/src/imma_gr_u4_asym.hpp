#pragma once

#include "imma_repack.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace herd::grouped_moe {

// Wave CDM-12C: Lossless Asymmetric Group-Quantized U4 (asym_g64 / asym_g128) + U8 Inject Tail
// for 40-layer 2xGR Hyper-Connection matrices (hc_down_inject [8192, 260] & hc_up [256, 8192]).
//
// Mathematical contract (1-cycle unsigned __dp4a, zero wsum DP4A, zero FP32 cancellation):
//   Weight group g (G in {64, 128}): w_i = m_g + s_g * u_i,  u_i in [0, 15].
//   Group metadata: 4 B packed IEEE-754 half2: lo16 = s_g, hi16 = m_g.
//   Unsigned offset activation: q_{x,i} in [-127, +127], x_{u,i} = q_{x,i} + 128 in [1, 255].
//   Pre-scaled group sum: gsum_q4 = 0.25f * sum_{i in g} q_{x,i}.
//   4-lane k4=0..3 1-cycle unsigned __dp4a(u_nibble, x_u8, uacc) with centered constant C_G = 8*128*(G/4):
//     d'_k4   = int32_t(udot_k4) - C_G          (zero-mean -> eliminates FP32 DC cancellation!)
//     facc_k4 = fmaf(s_g, float(d'_k4), fmaf(m_g, gsum_q4, facc_k4))
//   Terminal shfl4 + single offline centered bias subtraction B'_{seg,r} = 128 * sum_{g in seg} s_g * sum(u_i - 8):
//     sum_g [s_g * (dot(u, x_u) - 8*128*G) + m_g * sum(qx)] - B'_{seg,r} == sum_g [s_g * dot(u, qx) + m_g * sum(qx)].
//   Inject tail rows (up to 4): unsigned U8 w_{u,i} = q_{w,i} + 128 in [1, 255], exact 0-ULP 32-bit recovery:
//     sdot = int32_t(udot - (tail_u8_sum << 7) - (uint32_t(xsum_s32) << 7)).
//
// Buffer byte layout (all offsets 16-byte aligned):
//   [0 .. u4_bytes):                     Contig64 U4 nibbles for rows [0 .. u4_rows-1]
//   [meta_off .. tail_off):              FP16 half2(s_g, m_g) metadata:
//                                          meta_rowmajor == true  (n_in == 256):
//                                            G=64:  uint4[u4_rows] (4 groups per row, 1x 128-bit load)
//                                            G=128: uint2[u4_rows] (2 groups per row, 1x 64-bit load)
//                                          meta_rowmajor == false (n_in > 256):
//                                            G=64:  uint2[b64][k128][sub=4][r16=16] (128 B coalesced)
//                                            G=128: uint32_t[b64][k128][sub=4][r16=16] (64 B coalesced)
//   [tail_off .. tail_scales_off):       Unsigned-offset U8 tail for rows [u4_rows .. n_out-1],
//                                        packed as uint4[k64][tail_rows][k4=4] matching SMEM sx layout
//   [tail_scales_off .. u4_bias_off):    float[tail_rows] scales (padded to 16 B alignment)
//   [u4_bias_off .. tail_bias_off):      float[n_bias_segs][u4_rows] centered U4 biases (16 B aligned)
//   [tail_bias_off .. total_bytes):      uint32_t[n_bias_segs][tail_rows] tail U8 sums (16 B aligned)

struct ImmaGrAsymLayout {
    int n_in = 0;
    int n_out = 0;
    int group_size = 0;
    int u4_rows = 0;
    int tail_rows = 0;
    int n_bias_segs = 0;
    bool meta_rowmajor = false;
    size_t u4_bytes = 0;
    size_t meta_off = 0;
    size_t meta_bytes = 0;
    size_t tail_off = 0;
    size_t tail_bytes = 0;
    size_t tail_scales_off = 0;
    size_t tail_scales_bytes = 0;
    size_t u4_bias_off = 0;
    size_t u4_bias_bytes = 0;
    size_t tail_bias_off = 0;
    size_t tail_bias_bytes = 0;
    size_t total_bytes = 0;
};

struct ImmaGrAsymDesc {
    const void* base = nullptr;
    size_t meta_off = 0;
    size_t tail_off = 0;
    size_t tail_scales_off = 0;
    size_t u4_bias_off = 0;
    size_t tail_bias_off = 0;
    int n_in = 0;
    int n_out = 0;
    int u4_rows = 0;
    int tail_rows = 0;
    int n_bias_segs = 0;
    int group_size = 0; // 64 or 128
    float out_scale = 1.0f;
};

inline ImmaGrAsymLayout imma_gr_asym_layout(int n_in, int n_out, int group_size) noexcept {
    ImmaGrAsymLayout lay{};
    if (n_in <= 0 || (n_in & 127) != 0 || n_out <= 0) return lay;
    if (group_size != 64 && group_size != 128) return lay;

    const int u4_rows = (n_out / 64) * 64;
    const int tail_rows = n_out - u4_rows;
    const int n_bias_segs = (n_in == 8192) ? 4 : 1;
    const int k128 = n_in >> 7;
    const int n_groups = n_in / group_size;

    const size_t u4_bytes = (size_t(u4_rows) >> 6) * size_t(k128) * 4u * 64u * 16u;
    const size_t meta_off = u4_bytes;
    const size_t meta_bytes = size_t(u4_rows) * size_t(n_groups) * sizeof(uint32_t);
    const size_t tail_off = meta_off + meta_bytes;
    const size_t tail_bytes = size_t(tail_rows) * size_t(n_in);
    const size_t tail_scales_off = tail_off + tail_bytes;
    const size_t tail_scales_bytes =
        (tail_rows > 0) ? imma_align16(size_t(tail_rows) * sizeof(float)) : 0u;
    const size_t u4_bias_off = tail_scales_off + tail_scales_bytes;
    const size_t u4_bias_bytes =
        (u4_rows > 0) ? imma_align16(size_t(n_bias_segs) * size_t(u4_rows) * sizeof(float)) : 0u;
    const size_t tail_bias_off = u4_bias_off + u4_bias_bytes;
    const size_t tail_bias_bytes =
        (tail_rows > 0) ? imma_align16(size_t(n_bias_segs) * size_t(tail_rows) * sizeof(uint32_t)) : 0u;
    const size_t total_bytes = tail_bias_off + tail_bias_bytes;

    lay.n_in = n_in;
    lay.n_out = n_out;
    lay.group_size = group_size;
    lay.u4_rows = u4_rows;
    lay.tail_rows = tail_rows;
    lay.n_bias_segs = n_bias_segs;
    lay.meta_rowmajor = (n_in == 256);
    lay.u4_bytes = u4_bytes;
    lay.meta_off = meta_off;
    lay.meta_bytes = meta_bytes;
    lay.tail_off = tail_off;
    lay.tail_bytes = tail_bytes;
    lay.tail_scales_off = tail_scales_off;
    lay.tail_scales_bytes = tail_scales_bytes;
    lay.u4_bias_off = u4_bias_off;
    lay.u4_bias_bytes = u4_bias_bytes;
    lay.tail_bias_off = tail_bias_off;
    lay.tail_bias_bytes = tail_bias_bytes;
    lay.total_bytes = total_bytes;
    return lay;
}

inline ImmaGrAsymDesc imma_gr_asym_make_desc(const void* base, const ImmaGrAsymLayout& lay,
                                             float out_scale = 1.0f) noexcept {
    ImmaGrAsymDesc d{};
    d.base = base;
    d.meta_off = lay.meta_off;
    d.tail_off = lay.tail_off;
    d.tail_scales_off = lay.tail_scales_off;
    d.u4_bias_off = lay.u4_bias_off;
    d.tail_bias_off = lay.tail_bias_off;
    d.n_in = lay.n_in;
    d.n_out = lay.n_out;
    d.u4_rows = lay.u4_rows;
    d.tail_rows = lay.tail_rows;
    d.n_bias_segs = lay.n_bias_segs;
    d.group_size = lay.group_size;
    d.out_scale = out_scale;
    return d;
}

// Signed IEEE-754 FP32 -> FP16 (round-to-nearest-even, finite clamp to +/-65504.0, NaN -> 0).
inline uint16_t gr_asym_f32_to_f16_bits(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return 0u; // NaN -> 0
    const uint32_t exp = (abs_bits >> 23) & 0xffu;
    const uint32_t mant = abs_bits & 0x7fffffu;
    if (exp > 142u) return uint16_t(sign | 0x7bffu); // clamp Inf / overflow to +/-65504.0
    if (exp <= 101u) return uint16_t(sign);          // underflow to +/-0.0
    if (exp < 113u) {
        // Subnormal FP16 range (exp in 102..112): RNE rounding with implicit leading 1.
        const uint32_t shift = 113u - exp; // 1..11
        const uint32_t rshift = shift + 13u; // 14..24
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t round_bit = 1u << (rshift - 1u);
        const uint32_t lsb = (sig >> rshift) & 1u;
        const uint32_t sub = (sig + (round_bit - 1u) + lsb) >> rshift;
        return uint16_t(sign | sub);
    }
    const uint32_t hexp = exp - 112u;
    const uint32_t r = mant + 0x0fffu + ((mant >> 13) & 1u);
    if (r >= 0x00800000u) {
        return (hexp + 1u >= 31u) ? uint16_t(sign | 0x7bffu)
                                  : uint16_t(sign | ((hexp + 1u) << 10));
    }
    return uint16_t(sign | (hexp << 10) | (r >> 13));
}

// Signed IEEE-754 FP16 -> FP32 exact decode.
inline float gr_asym_f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t gr_asym_pack_h2(float s_g, float m_g) noexcept {
    const uint16_t s_bits = gr_asym_f32_to_f16_bits(s_g);
    const uint16_t m_bits = gr_asym_f32_to_f16_bits(m_g);
    return uint32_t(s_bits) | (uint32_t(m_bits) << 16);
}

inline void gr_asym_unpack_h2_host(uint32_t h2_bits, float& s_out, float& m_out) noexcept {
    s_out = gr_asym_f16_bits_to_f32(uint16_t(h2_bits & 0xffffu));
    m_out = gr_asym_f16_bits_to_f32(uint16_t(h2_bits >> 16));
}

namespace detail {

inline uint32_t gr_asym_quantize_group_host(const float* w, int G, uint8_t* q_out) noexcept {
    float w_min = w[0];
    float w_max = w[0];
    for (int i = 1; i < G; ++i) {
        if (w[i] < w_min) w_min = w[i];
        if (w[i] > w_max) w_max = w[i];
    }

    const float span = w_max - w_min;
    if (!(span > 1e-12f) || !std::isfinite(span)) {
        const float m_const = std::isfinite(w_min) ? w_min : 0.0f;
        const uint32_t h2 = gr_asym_pack_h2(0.0f, m_const);
        for (int i = 0; i < G; ++i) q_out[i] = 0u;
        return h2;
    }

    const float s0 = span * (1.0f / 15.0f);
    const float m0 = w_min;
    float s = s0;
    float m = m0;

    // 2-step closed-form 2x2 least-squares refinement of (s*, m*)
    for (int iter = 0; iter < 2; ++iter) {
        const float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
        double sum_u = 0.0;
        double sum_u2 = 0.0;
        double sum_w = 0.0;
        double sum_uw = 0.0;
        for (int i = 0; i < G; ++i) {
            const float uf = std::round((w[i] - m) * inv_s);
            const int ui = (uf < 0.0f) ? 0 : ((uf > 15.0f) ? 15 : int(uf));
            const double du = double(ui);
            const double dw = double(w[i]);
            sum_u += du;
            sum_u2 += du * du;
            sum_w += dw;
            sum_uw += du * dw;
        }
        const double det = double(G) * sum_u2 - sum_u * sum_u;
        if (det > 1e-6) {
            const double s_new = (double(G) * sum_uw - sum_u * sum_w) / det;
            const double m_new = (sum_u2 * sum_w - sum_u * sum_uw) / det;
            if (s_new > 1e-12 && std::isfinite(s_new) && std::isfinite(m_new)) {
                s = float(s_new);
                m = float(m_new);
            }
        }
    }

    auto eval_fp16_candidate = [&](float s_in, float m_in, uint32_t& h2_out,
                                   uint8_t* q_buf) -> double {
        const uint32_t h2 = gr_asym_pack_h2(s_in, m_in);
        float s_q = 0.0f;
        float m_q = 0.0f;
        gr_asym_unpack_h2_host(h2, s_q, m_q);
        h2_out = h2;
        double mse = 0.0;
        if (s_q > 0.0f) {
            const float inv_sq = 1.0f / s_q;
            for (int i = 0; i < G; ++i) {
                const float uf = std::round((w[i] - m_q) * inv_sq);
                const int ui = (uf < 0.0f) ? 0 : ((uf > 15.0f) ? 15 : int(uf));
                q_buf[i] = uint8_t(ui);
                const double err = double(m_q + s_q * float(ui)) - double(w[i]);
                mse += err * err;
            }
        } else {
            for (int i = 0; i < G; ++i) {
                q_buf[i] = 0u;
                const double err = double(m_q) - double(w[i]);
                mse += err * err;
            }
        }
        return mse;
    };

    uint8_t q_ls[128];
    uint8_t q_mm[128];
    uint32_t h2_ls = 0u;
    uint32_t h2_mm = 0u;
    const double mse_ls = eval_fp16_candidate(s, m, h2_ls, q_ls);
    const double mse_mm = eval_fp16_candidate(s0, m0, h2_mm, q_mm);
    if (mse_ls <= mse_mm) {
        std::memcpy(q_out, q_ls, size_t(G));
        return h2_ls;
    }
    std::memcpy(q_out, q_mm, size_t(G));
    return h2_mm;
}

} // namespace detail

// Multi-threaded (up to 16 threads) host packer for Wave CDM-12 Asymmetric Group-U4 + S8 Tail.
// Output buffer `dst_buf` must have at least `imma_gr_asym_layout(n_in, n_out, group_size).total_bytes` bytes.
inline bool imma_gr_asym_pack_host(const float* src_f32_rowmajor, int n_in, int n_out,
                                   int group_size, uint8_t* dst_buf) noexcept {
    const ImmaGrAsymLayout lay = imma_gr_asym_layout(n_in, n_out, group_size);
    if (!src_f32_rowmajor || !dst_buf || lay.total_bytes == 0u) return false;

    auto* dst_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    auto* meta_u32 = reinterpret_cast<uint32_t*>(dst_buf + lay.meta_off);
    auto* u4_bias = reinterpret_cast<float*>(dst_buf + lay.u4_bias_off);
    const int k128 = n_in >> 7;
    const int n_groups = n_in / group_size;
    const int seg_groups = n_groups / lay.n_bias_segs;

    if (lay.u4_bias_bytes > size_t(lay.n_bias_segs) * size_t(lay.u4_rows) * sizeof(float)) {
        std::memset(dst_buf + lay.u4_bias_off + size_t(lay.n_bias_segs) * size_t(lay.u4_rows) * sizeof(float),
                    0, lay.u4_bias_bytes - size_t(lay.n_bias_segs) * size_t(lay.u4_rows) * sizeof(float));
    }

    // 1. Pack U4 rows [0 .. lay.u4_rows - 1] in parallel across up to 16 host threads.
    if (lay.u4_rows > 0) {
        auto pack_row_range = [&](int r_begin, int r_end) {
            std::vector<uint8_t> q(static_cast<size_t>(n_in), 0u);
            std::vector<uint32_t> h2_row(static_cast<size_t>(n_groups), 0u);
            for (int r = r_begin; r < r_end; ++r) {
                const float* w_row = src_f32_rowmajor + size_t(r) * size_t(n_in);
                for (int g = 0; g < n_groups; ++g) {
                    h2_row[size_t(g)] = detail::gr_asym_quantize_group_host(
                        w_row + size_t(g) * size_t(group_size), group_size,
                        q.data() + size_t(g) * size_t(group_size));
                }

                // Offline centered U4 bias per segment: B'_{seg,r} = 128 * sum_{g in seg} s_q * sum(u_i - 8)
                for (int seg = 0; seg < lay.n_bias_segs; ++seg) {
                    double b_acc = 0.0;
                    for (int lg = 0; lg < seg_groups; ++lg) {
                        const int g = seg * seg_groups + lg;
                        float s_q = 0.0f;
                        float m_q = 0.0f;
                        gr_asym_unpack_h2_host(h2_row[size_t(g)], s_q, m_q);
                        int sum_u_centered = 0;
                        const uint8_t* qg = q.data() + size_t(g) * size_t(group_size);
                        for (int i = 0; i < group_size; ++i) {
                            sum_u_centered += int(qg[i]) - 8;
                        }
                        b_acc += 128.0 * double(s_q) * double(sum_u_centered);
                    }
                    u4_bias[size_t(seg) * size_t(lay.u4_rows) + size_t(r)] = float(b_acc);
                }

                const int b64 = r >> 6;
                const int sub = (r >> 4) & 3;
                const int r16 = r & 15;

                // Store group metadata
                if (lay.meta_rowmajor) {
                    // n_in == 256: row-major uint4 (G=64, 4 groups) or uint2 (G=128, 2 groups)
                    uint32_t* m_dst = meta_u32 + size_t(r) * size_t(n_groups);
                    for (int g = 0; g < n_groups; ++g) {
                        m_dst[g] = h2_row[size_t(g)];
                    }
                } else if (group_size == 64) {
                    // Tile-major uint2[b64][k128][sub=4][r16=16]: lo=g0 (2*kt), hi=g1 (2*kt+1)
                    for (int kt = 0; kt < k128; ++kt) {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 16u +
                            size_t(r16);
                        meta_u32[m_idx * 2u + 0u] = h2_row[size_t(kt * 2 + 0)];
                        meta_u32[m_idx * 2u + 1u] = h2_row[size_t(kt * 2 + 1)];
                    }
                } else {
                    // group_size == 128: tile-major uint32_t[b64][k128][sub=4][r16=16]
                    for (int kt = 0; kt < k128; ++kt) {
                        const size_t m_idx =
                            ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 16u +
                            size_t(r16);
                        meta_u32[m_idx] = h2_row[size_t(kt)];
                    }
                }

                // Pack Contig64 U4 nibbles matching imma_u4_experts layout exactly
                const uint8_t* qp = q.data();
                for (int kt = 0; kt < k128; ++kt) {
                    const int kbase = kt * 128;
                    const size_t tile_u4_base =
                        ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int lane = (r16 << 2) | k4;
                        uint32_t* out_p = dst_u32 + (tile_u4_base + size_t(lane)) * 4u;
                        for (int p = 0; p < 4; ++p) {
                            const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                            const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                            const uint32_t b0 = (uint32_t(qp[off_e + 0]) & 0xFu) |
                                                ((uint32_t(qp[off_o + 0]) & 0xFu) << 4);
                            const uint32_t b1 = (uint32_t(qp[off_e + 1]) & 0xFu) |
                                                ((uint32_t(qp[off_o + 1]) & 0xFu) << 4);
                            const uint32_t b2 = (uint32_t(qp[off_e + 2]) & 0xFu) |
                                                ((uint32_t(qp[off_o + 2]) & 0xFu) << 4);
                            const uint32_t b3 = (uint32_t(qp[off_e + 3]) & 0xFu) |
                                                ((uint32_t(qp[off_o + 3]) & 0xFu) << 4);
                            out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        }
                    }
                }
            }
        };

        const unsigned hw = std::thread::hardware_concurrency();
        unsigned n_threads = std::min(16u, (hw > 0u) ? hw : 1u);
        n_threads = std::min(n_threads, unsigned(lay.u4_rows));
        if (n_threads <= 1u || lay.u4_rows < 64) {
            pack_row_range(0, lay.u4_rows);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_threads - 1u);
            const int chunk = (lay.u4_rows + int(n_threads) - 1) / int(n_threads);
            for (unsigned t = 1u; t < n_threads; ++t) {
                const int beg = int(t) * chunk;
                const int end = std::min(lay.u4_rows, beg + chunk);
                if (beg < end) {
                    workers.emplace_back(pack_row_range, beg, end);
                }
            }
            pack_row_range(0, std::min(lay.u4_rows, chunk));
            for (auto& th : workers) th.join();
        }
    }

    // 2. Pack unsigned-offset U8 tail rows [lay.u4_rows .. n_out - 1]
    //    q_s8 in [-127, +127], stored as w_u8 = uint8_t(q_s8 + 128) in [1, 255].
    //    Layout: uint4[k64 = n_in / 64][tail_rows][k4 = 4] (16 B per lane, aligned to SMEM sx).
    if (lay.tail_rows > 0) {
        auto* tail_u32 = reinterpret_cast<uint32_t*>(dst_buf + lay.tail_off);
        auto* tail_sc = reinterpret_cast<float*>(dst_buf + lay.tail_scales_off);
        auto* tail_bias = reinterpret_cast<uint32_t*>(dst_buf + lay.tail_bias_off);
        if (lay.tail_scales_bytes > size_t(lay.tail_rows) * sizeof(float)) {
            std::memset(dst_buf + lay.tail_scales_off + size_t(lay.tail_rows) * sizeof(float), 0,
                        lay.tail_scales_bytes - size_t(lay.tail_rows) * sizeof(float));
        }
        if (lay.tail_bias_bytes > size_t(lay.n_bias_segs) * size_t(lay.tail_rows) * sizeof(uint32_t)) {
            std::memset(dst_buf + lay.tail_bias_off + size_t(lay.n_bias_segs) * size_t(lay.tail_rows) * sizeof(uint32_t),
                        0, lay.tail_bias_bytes - size_t(lay.n_bias_segs) * size_t(lay.tail_rows) * sizeof(uint32_t));
        }
        const int k64 = n_in >> 6;
        const int seg_elems = n_in / lay.n_bias_segs;
        std::vector<uint8_t> qu(static_cast<size_t>(n_in), 128u);
        for (int tr = 0; tr < lay.tail_rows; ++tr) {
            const float* w_row = src_f32_rowmajor + size_t(lay.u4_rows + tr) * size_t(n_in);
            float amax = 0.0f;
            for (int i = 0; i < n_in; ++i) {
                const float a = std::fabs(w_row[i]);
                if (a > amax) amax = a;
            }
            const float scale = (amax > 0.0f && std::isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
            tail_sc[tr] = scale;
            if (scale > 0.0f) {
                for (int i = 0; i < n_in; ++i) {
                    const float qf = std::round(w_row[i] * inv);
                    const int qi = (qf < -127.0f) ? -127 : ((qf > 127.0f) ? 127 : int(qf));
                    qu[size_t(i)] = uint8_t(qi + 128);
                }
            } else {
                std::memset(qu.data(), 128, size_t(n_in));
            }
            for (int seg = 0; seg < lay.n_bias_segs; ++seg) {
                uint32_t sum_u8 = 0u;
                const uint8_t* qseg = qu.data() + size_t(seg) * size_t(seg_elems);
                for (int i = 0; i < seg_elems; ++i) {
                    sum_u8 += uint32_t(qseg[i]);
                }
                tail_bias[size_t(seg) * size_t(lay.tail_rows) + size_t(tr)] = sum_u8;
            }
            for (int kt64 = 0; kt64 < k64; ++kt64) {
                const int kbase = kt64 * 64;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const size_t u4_idx =
                        (size_t(kt64) * size_t(lay.tail_rows) + size_t(tr)) * 4u + size_t(k4);
                    uint32_t* out_p = tail_u32 + u4_idx * 4u;
                    for (int p = 0; p < 4; ++p) {
                        const int off = kbase + p * 16 + k4 * 4;
                        const uint32_t b0 = uint32_t(qu[size_t(off + 0)]);
                        const uint32_t b1 = uint32_t(qu[size_t(off + 1)]);
                        const uint32_t b2 = uint32_t(qu[size_t(off + 2)]);
                        const uint32_t b3 = uint32_t(qu[size_t(off + 3)]);
                        out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    }
                }
            }
        }
    }

    return true;
}

// Wave CDM-12B: Opt-in toggle for 2-launch full fusion on rows in {1, 2} (and 3-launch finish+up on rows in {3, 4}).
// Real 2x MTT S80 A/B (UD-Q4_K_XL): 0-ULP exact vs 4-launch, but 68-CTA 17x redundant d_exp/r_io reads
// cost +2.37 ms/beat vs 4-launch (17.84 vs 15.47 ms); keep default OFF (false), opt-in via =1 only.
inline bool imma_gr_u4_asym_fused2_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_FUSED2");
        if (!v || !*v) return false;
        return (v[0] == '1' && v[1] == '\0');
    }();
    return enabled;
}

struct ImmaGrAsymStage1Ptrs {
    uint32_t* seg_u32 = nullptr;
    float* seg_sc = nullptr;
    float* seg_gsum = nullptr;
    int32_t* seg_xsum = nullptr;
    size_t need_bytes = 0u;
};

// Wave R15-A: Single source of truth for Stage-1 scratch offsets shared between
// dispatch_gr_fused_g (inplace_r=true, comb_b_stage=0) and fused AR+GR-Prep producers.
inline bool imma_gr_asym_compute_stage1_ptrs(void* work_scratch, size_t work_bytes,
                                             int hc_lr, int rows, int group_size,
                                             bool fused_inj,
                                             ImmaGrAsymStage1Ptrs* out) noexcept {
    if (!out) return false;
    *out = {};
    if (!work_scratch || rows < 1 || rows > 16 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0)
        return false;
    if (group_size != 64 && group_size != 128) return false;
    const int kSegGroups = 2048 / group_size;
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int part_stride = (n_act + 15) & ~15;
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(part_stride) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * size_t(rows) * 512u * sizeof(uint32_t));
    const size_t seg_sc_b = imma_align16(4u * size_t(rows) * sizeof(float));
    const size_t seg_gsum_b = imma_align16(4u * size_t(rows) * size_t(kSegGroups) * sizeof(float));
    const size_t seg_xsum_b = imma_align16(4u * size_t(rows) * sizeof(int32_t));
    const size_t need_b = part_b + seg_u32_b + seg_sc_b + seg_gsum_b + seg_xsum_b;
    if (need_b > work_bytes) return false;
    auto* stage_ptr = static_cast<uint8_t*>(work_scratch) + part_b;
    out->seg_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    out->seg_sc = reinterpret_cast<float*>(stage_ptr + seg_u32_b);
    out->seg_gsum = reinterpret_cast<float*>(stage_ptr + seg_u32_b + seg_sc_b);
    out->seg_xsum = reinterpret_cast<int32_t*>(stage_ptr + seg_u32_b + seg_sc_b + seg_gsum_b);
    out->need_bytes = need_b;
    return true;
}

// Wave R15-A: Poka-yoke pre-flight validator mirroring imma_gr_u4_asym_fused_norm_down_and_up_gate_mean
// so callers NEVER fire a BAR2 AllReduce+GR-Prep kernel unless the downstream skip_prep=true call is
// guaranteed to accept the descriptors and scratch layout.
inline bool imma_gr_asym_validate_skip_prep(
    const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
    const float* r_io, const float* w_norm, const float* gr_xn, const float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, bool fused_inj,
    void* work_scratch, size_t work_bytes, const void* stream,
    ImmaGrAsymStage1Ptrs* out) noexcept {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 16) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192 || w_up.u4_rows != 8192 || w_up.tail_rows != 0)
        return false;
    const bool same_g = (w_down.group_size == w_up.group_size) &&
                        (w_down.group_size == 64 || w_down.group_size == 128);
    const bool d128u64 = (w_down.group_size == 128 && w_up.group_size == 64);
    if (!same_g && !d128u64) return false;
    if (w_down.u4_rows != hc_lr) return false;
    if (w_down.u4_bias_off == 0u || w_up.u4_bias_off == 0u) return false;
    if (fused_inj) {
        if (w_down.tail_rows != 4 || w_down.n_out < hc_lr + 4 || w_down.tail_bias_off == 0u) return false;
    } else {
        if (w_down.n_out < hc_lr || w_down.tail_rows > 4) return false;
    }
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u)
        return false;
    return imma_gr_asym_compute_stage1_ptrs(work_scratch, work_bytes, hc_lr, rows,
                                            w_down.group_size, fused_inj, out);
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Fused Hyper-Connection GR (2-launch on rows in {1,2}, 3-launch on rows in {3,4}, or 4-launch fallback) for rows in 1..8 (1..16 on HIP).
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
    float* r_io, const float* block_out, const float* prev_inj,
    const float* w_norm, float* gr_xn, float* gr_lo,
    float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps,
    bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine,
    void* work_scratch, size_t work_bytes, void* stream,
    bool skip_prep = false) noexcept;

// General asymmetric U4 + S8 tail GEMV/GEMM decode (rows >= 1, auto-chunked to work_bytes).
bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                               void* work_scratch, size_t work_bytes, void* stream,
                               float out_scale = 1.0f) noexcept;

// General asymmetric U4 + S8 tail GEMM prefill (arbitrary rows >= 1, auto-chunked to work_bytes).
bool imma_u4_asym_dense_prefill(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                                void* work_scratch, size_t work_bytes, void* stream,
                                float out_scale = 1.0f) noexcept;

#else

struct ImmaGrFusedMoeCombine;

inline bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
    float* r_io, const float* block_out, const float* prev_inj,
    const float* w_norm, float* gr_xn, float* gr_lo,
    float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps,
    bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine,
    void* work_scratch, size_t work_bytes, void* stream,
    bool skip_prep = false) noexcept {
    (void)w_down; (void)w_up; (void)r_io; (void)block_out; (void)prev_inj;
    (void)w_norm; (void)gr_xn; (void)gr_lo; (void)out_inj; (void)out_mixed;
    (void)hc_lr; (void)n_embd; (void)hc; (void)rows; (void)eps;
    (void)write_prev; (void)fused_inj; (void)moe_combine;
    (void)work_scratch; (void)work_bytes; (void)stream; (void)skip_prep;
    return false;
}

inline bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                                      void* work_scratch, size_t work_bytes, void* stream,
                                      float out_scale = 1.0f) noexcept {
    (void)w; (void)x; (void)y; (void)rows;
    (void)work_scratch; (void)work_bytes; (void)stream; (void)out_scale;
    return false;
}

inline bool imma_u4_asym_dense_prefill(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                                       void* work_scratch, size_t work_bytes, void* stream,
                                       float out_scale = 1.0f) noexcept {
    (void)w; (void)x; (void)y; (void)rows;
    (void)work_scratch; (void)work_bytes; (void)stream; (void)out_scale;
    return false;
}

#endif

} // namespace herd::grouped_moe
