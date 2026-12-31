// ============================================================================
// Public Host API implementations
// ============================================================================

namespace {

template <int NClip>
inline void imma_pack_u4_rows_grid(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                                   int row_begin, int row_end, const float (&clips)[NClip]) {
    if (!src_f32 || !dst_buf || !imma_u4_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    const int k128 = n_in / 128;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    float* scales = reinterpret_cast<float*>(dst_buf + imma_u4_scales_off(n_in, n_out));
    uint32_t* wsums = reinterpret_cast<uint32_t*>(dst_buf + imma_u4_wsums_off(n_in, n_out));

    const size_t n_in_sz = static_cast<size_t>(n_in);
    std::vector<uint8_t> q(n_in_sz);
    std::vector<uint8_t> cand_q(n_in_sz);

    for (int r = row_begin; r < row_end; ++r) {
        const float* row_f = src_f32 + size_t(r - row_begin) * size_t(n_in);
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;

        float amax = 0.0f;
        for (int c = 0; c < n_in; ++c) {
            const float av = std::fabs(row_f[c]);
            if (av > amax) amax = av;
        }
        float best_scale = 0.0f;
        uint32_t best_wsum = uint32_t(n_in) * 8u;
        if (amax > 0.0f) {
            // Exact algebraic identity: min_s sum((w - s*q)^2) = sum(w^2) - (sum(w*q))^2 / sum(q^2),
            // so maximizing (wq_sum * wq_sum) / qq_sum is mathematically identical to minimizing MSE
            // while eliminating the entire second pass over row_f and libm lroundf overhead.
            double best_score = -1.0;
            uint8_t* cand_p = cand_q.data();
            for (int ci = 0; ci < NClip; ++ci) {
                const float sc0 = (amax * clips[ci]) / 7.5f;
                const float inv = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
                float wq_sum = 0.0f;
                uint32_t qq_sum = 0u;
                uint32_t c_wsum = 0u;
                for (int c = 0; c < n_in; ++c) {
                    const float wf = row_f[c];
                    const float xs = wf * inv;
                    int qi = int(xs >= 0.0f ? (xs + 0.5f) : (xs - 0.5f));
                    if (qi < -8) qi = -8;
                    else if (qi > 7) qi = 7;
                    cand_p[c] = uint8_t(qi + 8);
                    c_wsum += uint32_t(qi + 8);
                    wq_sum += wf * float(qi);
                    qq_sum += uint32_t(qi * qi);
                }
                if (qq_sum == 0u) continue;
                const double wq_d = double(wq_sum);
                const double qq_d = double(qq_sum);
                const double score = (wq_d * wq_d) / qq_d;
                if (score > best_score) {
                    best_score = score;
                    best_scale = float(wq_d / qq_d);
                    best_wsum = c_wsum;
                    q.swap(cand_q);
                    cand_p = cand_q.data();
                }
            }
        } else {
            std::memset(q.data(), 8, n_in_sz);
        }

        scales[r] = best_scale;
        wsums[r] = best_wsum;

        const uint8_t* qp = q.data();
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = dst_u32 + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    const uint32_t b0 = (uint32_t(qp[off_e + 0]) & 0xFu) | ((uint32_t(qp[off_o + 0]) & 0xFu) << 4);
                    const uint32_t b1 = (uint32_t(qp[off_e + 1]) & 0xFu) | ((uint32_t(qp[off_o + 1]) & 0xFu) << 4);
                    const uint32_t b2 = (uint32_t(qp[off_e + 2]) & 0xFu) | ((uint32_t(qp[off_o + 2]) & 0xFu) << 4);
                    const uint32_t b3 = (uint32_t(qp[off_e + 3]) & 0xFu) | ((uint32_t(qp[off_o + 3]) & 0xFu) << 4);
                    out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

} // namespace

void imma_pack_u4_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                       int row_begin, int row_end) {
    static constexpr float kClip[3] = {1.0f, 0.82f, 0.70f};
    imma_pack_u4_rows_grid(src_f32, dst_buf, n_in, n_out, row_begin, row_end, kClip);
}

namespace {

inline uint16_t u3_f32_to_fp16_u16(float f) noexcept {
    if (!(f > 0.0f)) return 0u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp > 142u) return 0x7bffu; // clamp to max finite FP16 (65504.0)
    if (exp <= 102u) return 0u;
    if (exp < 113u) {
        const uint32_t shift = 113u - exp;
        const uint32_t sig = (0x800000u | mant);
        const uint32_t half_ulp = 1u << (shift + 12u);
        uint32_t sub = (sig + half_ulp - 1u + ((sig >> (shift + 13u)) & 1u)) >> (shift + 13u);
        return uint16_t(sub);
    }
    const uint32_t hexp = exp - 112u;
    const uint32_t r = mant + 0xfffu + ((mant >> 13) & 1u);
    if (r >= 0x800000u) {
        return (hexp + 1u >= 31u) ? uint16_t(0x7bffu) : uint16_t((hexp + 1u) << 10);
    }
    return uint16_t((hexp << 10) | (r >> 13));
}

inline float u4_fp16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

} // namespace

void imma_pack_u4_rows_fine(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                            int row_begin, int row_end) {
    static constexpr float kClipFine[5] = {1.0f, 0.90f, 0.82f, 0.74f, 0.66f};
    imma_pack_u4_rows_grid(src_f32, dst_buf, n_in, n_out, row_begin, row_end, kClipFine);
}

void imma_pack_u4_smooth_matrix(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out) {
    if (!src_f32 || !dst_buf || !imma_u4_eligible_shape(n_in, n_out)) return;
    std::vector<float> col_max(size_t(n_in), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        const float* rp = src_f32 + size_t(r) * size_t(n_in);
        for (int c = 0; c < n_in; ++c) {
            const float av = std::fabs(rp[c]);
            if (av > col_max[size_t(c)]) col_max[size_t(c)] = av;
        }
    }
    double sum_max = 0.0;
    int nz = 0;
    for (int c = 0; c < n_in; ++c) {
        if (col_max[size_t(c)] > 0.0f) {
            sum_max += double(col_max[size_t(c)]);
            ++nz;
        }
    }
    const float mean_max = (nz > 0) ? float(sum_max / double(nz)) : 1.0f;

    auto* smooth_fp16 = reinterpret_cast<uint16_t*>(dst_buf + imma_u4_smooth_off(n_in, n_out));
    std::vector<float> inv_s(size_t(n_in), 1.0f);
    for (int c = 0; c < n_in; ++c) {
        float sc = 1.0f;
        if (col_max[size_t(c)] > 0.0f && mean_max > 0.0f) {
            sc = std::sqrt(col_max[size_t(c)] / mean_max);
            if (sc < 0.25f) sc = 0.25f;
            if (sc > 4.0f) sc = 4.0f;
        }
        const uint16_t h = u3_f32_to_fp16_u16(sc);
        smooth_fp16[size_t(c)] = h;
        const float exact_s = u4_fp16_u16_to_f32(h);
        inv_s[size_t(c)] = (exact_s > 0.0f) ? (1.0f / exact_s) : 1.0f;
    }

    std::vector<float> scaled(size_t(n_out) * size_t(n_in));
    for (int r = 0; r < n_out; ++r) {
        const float* rp = src_f32 + size_t(r) * size_t(n_in);
        float* dp = scaled.data() + size_t(r) * size_t(n_in);
        for (int c = 0; c < n_in; ++c) dp[c] = rp[c] * inv_s[size_t(c)];
    }
    imma_pack_u4_rows_fine(scaled.data(), dst_buf, n_in, n_out, 0, n_out);
}

namespace {

inline float u3_fp16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t(h) >> 15) & 1u;
    uint32_t e = (uint32_t(h) >> 10) & 31u;
    uint32_t m = uint32_t(h) & 1023u;
    uint32_t out = 0u;
    if (e == 0u) {
        if (m == 0u) {
            out = s << 31;
        } else {
            e = 1u;
            while ((m & 1024u) == 0u) { m <<= 1; --e; }
            m &= 1023u;
            out = (s << 31) | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = (s << 31) | (255u << 23) | (m << 13);
    } else {
        out = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Quantize 256 contiguous floats into 8 symmetric odd levels (2u - 7)*sc (u in 0..7),
// returning packed uint32_t meta = fp16_scale | (wsum_u3 << 16) and packing 256 codes into 6 x uint4.
inline uint32_t u3_quantize_pack_group256(const float* src, uint4 out_u4[6]) noexcept {
    float amax = 0.0f, s2 = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
        s2 += a * a;
    }
    uint8_t u[256];
    uint16_t sc_h = 0u;
    uint32_t wsum = 0u;
    if (amax > 1e-12f) {
        const float rms = std::sqrt(s2 * (1.0f / 256.0f));
        float sc = std::min(amax, 2.75f * rms) * (1.0f / 7.0f);
        if (sc > 1e-12f) {
            const float inv = 0.5f / sc;
            float num = 0.0f, den = 0.0f;
            for (int i = 0; i < 256; ++i) {
                int q = int(std::floor(src[i] * inv + 4.0f));
                if (q < 0) q = 0;
                else if (q > 7) q = 7;
                const float qf = float(2 * q - 7);
                num += src[i] * qf;
                den += qf * qf;
            }
            if (den > 0.0f && num > 0.0f) sc = num / den;
        }
        sc_h = u3_f32_to_fp16_u16(sc);
        const float sc_exact = u3_fp16_u16_to_f32(sc_h);
        if (sc_exact > 1e-12f) {
            const float inv2 = 0.5f / sc_exact;
            for (int i = 0; i < 256; ++i) {
                int q = int(std::floor(src[i] * inv2 + 4.0f));
                if (q < 0) q = 0;
                else if (q > 7) q = 7;
                u[i] = uint8_t(q);
                wsum += uint32_t(q);
            }
        } else {
            sc_h = 0u;
            std::memset(u, 3, 256);
            wsum = 256u * 3u;
        }
    } else {
        std::memset(u, 3, 256);
        wsum = 256u * 3u;
    }

    auto pack_chunk32 = [](const uint8_t* p, uint32_t& w0, uint32_t& w1, uint32_t& w2) {
        w0 = 0u; w1 = 0u; w2 = 0u;
        for (int b = 0; b < 4; ++b) {
            const uint32_t u0 = p[0 * 4 + b], u1 = p[1 * 4 + b], u2 = p[2 * 4 + b], u3 = p[3 * 4 + b];
            const uint32_t u4 = p[4 * 4 + b], u5 = p[5 * 4 + b], u6 = p[6 * 4 + b], u7 = p[7 * 4 + b];
            const uint32_t b0 = u0 | (u1 << 3) | ((u2 & 3u) << 6);
            const uint32_t b1 = (u2 >> 2) | (u3 << 1) | (u4 << 4) | ((u5 & 1u) << 7);
            const uint32_t b2 = (u5 >> 1) | (u6 << 2) | (u7 << 5);
            w0 |= (b0 << (8 * b));
            w1 |= (b1 << (8 * b));
            w2 |= (b2 << (8 * b));
        }
    };

    for (int half128 = 0; half128 < 2; ++half128) {
        uint32_t w[12];
        for (int c = 0; c < 4; ++c) {
            pack_chunk32(u + half128 * 128 + c * 32, w[c * 3 + 0], w[c * 3 + 1], w[c * 3 + 2]);
        }
        out_u4[half128 * 3 + 0] = make_uint4(w[0], w[1], w[2], w[3]);
        out_u4[half128 * 3 + 1] = make_uint4(w[4], w[5], w[6], w[7]);
        out_u4[half128 * 3 + 2] = make_uint4(w[8], w[9], w[10], w[11]);
    }
    return uint32_t(sc_h) | (wsum << 16);
}

} // namespace

void imma_pack_u3_dense_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                             int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 2048 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint2* dst_meta = reinterpret_cast<uint2*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b64 = row >> 6;
        const int r = row & 63;
        for (int k4 = 0; k4 < 4; ++k4) {
            const int tid = (r << 2) | k4;
            uint4 g0[6], g1[6];
            const uint32_t m0 = u3_quantize_pack_group256(row_f + size_t(k4) * 256u, g0);
            const uint32_t m1 = u3_quantize_pack_group256(row_f + size_t(4 + k4) * 256u, g1);
            const size_t base = size_t(b64) * 12u * 256u + size_t(tid);
            for (int s = 0; s < 6; ++s) {
                dst_u4[base + size_t(s) * 256u] = g0[s];
                dst_u4[base + size_t(6 + s) * 256u] = g1[s];
            }
            dst_meta[size_t(b64) * 256u + size_t(tid)] = make_uint2(m0, m1);
        }
    }
}

void imma_pack_u3_moe_gu_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                              int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 2048 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    // Wave N3 (Bomb 1): 128-bit uint4 coalesced streaming layout (6x uint4 LDGs vs 24x scalar uint32 LDGs, 0 byte change!)
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint32_t* dst_meta = reinterpret_cast<uint32_t*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b32 = row >> 5;
        const int r = row & 31;
        for (int half = 0; half < 2; ++half) {
            for (int k4 = 0; k4 < 4; ++k4) {
                const int l128 = (r << 2) | k4;
                const int tid = (half << 7) | l128;
                const int gidx = (half << 2) | k4;
                uint4 g[6];
                const uint32_t m = u3_quantize_pack_group256(row_f + size_t(gidx) * 256u, g);
                const size_t base = size_t(b32) * 12u * 128u + size_t(half * 6) * 128u + size_t(l128);
                for (int s = 0; s < 6; ++s) {
                    dst_u4[base + size_t(s) * 128u] = g[s];
                }
                dst_meta[size_t(b32) * 256u + size_t(tid)] = m;
            }
        }
    }
}

void imma_pack_u3_moe_down_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out,
                                int row_begin, int row_end) {
    if (!src_f32 || !dst_buf || n_in != 512 || !imma_u3_eligible_shape(n_in, n_out)) return;
    if (row_begin < 0) row_begin = 0;
    if (row_end > n_out) row_end = n_out;
    if (row_begin >= row_end) return;

    // Wave N3 (Bomb 1): 128-bit uint4 coalesced streaming layout (6x uint4 LDGs vs 24x scalar uint32 LDGs, 0 byte change!)
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_buf);
    uint32_t* dst_meta = reinterpret_cast<uint32_t*>(dst_buf + imma_u3_meta_off(n_in, n_out));

    for (int row = row_begin; row < row_end; ++row) {
        const float* row_f = src_f32 + size_t(row - row_begin) * size_t(n_in);
        const int b64 = row >> 6;
        const int r = row & 63;
        for (int k2 = 0; k2 < 2; ++k2) {
            const int l128 = (r << 1) | k2;
            uint4 g[6];
            const uint32_t m = u3_quantize_pack_group256(row_f + size_t(k2) * 256u, g);
            const size_t base = size_t(b64) * 6u * 128u + size_t(l128);
            for (int s = 0; s < 6; ++s) {
                dst_u4[base + size_t(s) * 128u] = g[s];
            }
            dst_meta[size_t(b64) * 128u + size_t(l128)] = m;
        }
    }
}

void imma_register_u4_experts(const ImmaU4ExpertLayer& info) {
    u4_expert_registry().insert(info);
}

const ImmaU4ExpertLayer* imma_lookup_u4_experts(const void* engine_key, int il) noexcept {
    return u4_expert_registry().find(engine_key, il);
}

void imma_clear_u4_experts(const void* engine_key) {
    u4_expert_registry().clear_engine(engine_key);
}

static uint8_t* imma_gdn_scale_cx_scratch(int dev, cudaStream_t st) noexcept;

static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept;
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept;
static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept;
static inline bool imma_musa_dense_256cta_r16_enabled() noexcept;

void imma_register_u4_dense(const ImmaU4DenseMeta& meta) {
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)imma_gdn_scale_cx_scratch(dev, nullptr);
            (void)imma_moe_h_preq_scratch(dev, nullptr);
            if (meta.is_u3 && (imma_musa_u3_lmhead_r8_32row_enabled() || imma_musa_u3_lmhead_r8_16row_enabled())) {
                (void)imma_u3_r8_16row_scratch(dev, nullptr);
            }
        }
    }
    u4_dense_registry().insert(meta);
}

void imma_release_u4_scratch(int dev) noexcept {
    if (dev < 0 || dev >= 8) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);
    auto release_one = [](void*& ptr) noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    };
    release_one(g_moe_h_preq_buf[dev]);
    release_one(g_gdn_scale_cx_buf[dev]);
    release_one(g_u3_r8_16row_buf[dev]);
    (void)cudaGetLastError();
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}

const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* ptr) noexcept {
    return u4_dense_registry().find(ptr);
}

void imma_clear_u4_dense_range(const void* base, size_t bytes) {
    u4_dense_registry().clear_range(base, bytes);
}

size_t imma_u4_x_per256_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || rows <= 0 || (n_in % kImmaU4GroupK) != 0) return 0;
    const size_t a = make_u4_x_tiled_layout(n_in, rows).total_bytes;
    const size_t b = make_u4_x_row_layout(n_in, rows).total_bytes;
    return a > b ? a : b;
}

static inline int imma_musa_u4_direct_m4_min() noexcept {
    static const int min_n = herd::env_int("HERD_MUSA_U4_DIRECT_M4_MIN", 4096, 64, 131072);
    return min_n;
}

static inline int imma_musa_u4_direct_m2_min() noexcept {
    static const int min_n = herd::env_int("HERD_MUSA_DENSE_M2_MIN_N", 2048, 32, 131072);
    return min_n;
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_128cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b16 >> 2;
    const int sub = b16 & 3;
    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][64];
    } sm;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    const int n_passes = k_u32 / kStride;
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]       : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)]   : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub * 64 + lane64) + size_t(k_sub) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[0 * kStride], acc0); acc0 = __dp4a(hi, xp0[0 * kStride + 4], acc0);
        acc1 = __dp4a(lo, xp0[1 * kStride], acc1); acc1 = __dp4a(hi, xp0[1 * kStride + 4], acc1);
        if constexpr (R >= 4) {
            acc2 = __dp4a(lo, xp0[2 * kStride], acc2); acc2 = __dp4a(hi, xp0[2 * kStride + 4], acc2);
            acc3 = __dp4a(lo, xp0[3 * kStride], acc3); acc3 = __dp4a(hi, xp0[3 * kStride + 4], acc3);
        }
        if constexpr (R == 8) {
            acc4 = __dp4a(lo, xp0[4 * kStride], acc4); acc4 = __dp4a(hi, xp0[4 * kStride + 4], acc4);
            acc5 = __dp4a(lo, xp0[5 * kStride], acc5); acc5 = __dp4a(hi, xp0[5 * kStride + 4], acc5);
            acc6 = __dp4a(lo, xp0[6 * kStride], acc6); acc6 = __dp4a(hi, xp0[6 * kStride + 4], acc6);
            acc7 = __dp4a(lo, xp0[7 * kStride], acc7); acc7 = __dp4a(hi, xp0[7 * kStride + 4], acc7);
        }
    };

    uint4 wv = (k_sub < k_p) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        if (k_sub < k_p) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (kt + 4 < k_p) {
                    wp += 1024u;
                    wv_nxt = wp[0];
                } else if (p + 1 < n_passes) {
                    wp += size_t(k_p + k_sub - kt) * 256u;
                    wv_nxt = wp[0];
                }
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_w(wv.x, xp0 + 0);
                dp_u4_w(wv.y, xp0 + 8);
                dp_u4_w(wv.z, xp0 + 16);
                dp_u4_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if constexpr (R >= 4) u4_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    if constexpr (R == 8) {
        u4_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        u4_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    if (k4 == 0) {
        const int rslot = k_sub * 16 + (lane64 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
        if constexpr (R >= 4) { sm.sr_a[2][rslot] = acc2; sm.sr_a[3][rslot] = acc3; }
        if constexpr (R == 8) {
            sm.sr_a[4][rslot] = acc4; sm.sr_a[5][rslot] = acc5;
            sm.sr_a[6][rslot] = acc6; sm.sr_a[7][rslot] = acc7;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int mr = b16 * 16 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    const uint32_t dot_u = sm.sr_a[ri][tid] + sm.sr_a[ri][16 + tid]
                                         + sm.sr_a[ri][32 + tid] + sm.sr_a[ri][48 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

static __device__ __forceinline__ uint32_t imma_hamax_pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = __float2int_rn(v.x * inv); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv); q3 = max(-127, min(127, q3));
    const uint32_t u0 = uint32_t(q0 + 128);
    const uint32_t u1 = uint32_t(q1 + 128);
    const uint32_t u2 = uint32_t(q2 + 128);
    const uint32_t u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

// Wave X94 (2B-1, O-24, Law 7C): High-occupancy zero-shfl 64-CTA quantize for n_in=4096
// consuming precomputed per-head amax[rows, 32]. Emits x_u32[rows, 1024], x_scales[rows],
// and per-CTA partial sums part_xsum[rows, 32] (0 atomics, 0 __shfl_xor_sync, strict 0-ULP).
__global__ void __launch_bounds__(128, 4)
imma_quant_compact_u8_4096_from_hamax_64cta_kernel(const float* __restrict__ x,
                                                   const float* __restrict__ head_amax,
                                                   uint32_t* __restrict__ x_u32,
                                                   float* __restrict__ x_scales,
                                                   uint32_t* __restrict__ part_xsum) {
    const int bx = int(blockIdx.x);   // 0..31 (128 dims = 32 float4 per CTA)
    const int r  = int(blockIdx.y);   // 0..rows-1
    const int tid = int(threadIdx.x); // 0..127

    __shared__ float s_hamax[32];
    __shared__ uint32_t s_sum[32];

    if (tid < 32) {
        s_hamax[tid] = head_amax[r * 32 + tid];
    }
    __syncthreads();

    if (tid < 32) {
        float row_amax = 0.0f;
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            row_amax = fmaxf(row_amax, s_hamax[i]);
        }
        const uint32_t dst_idx = uint32_t(r) * 1024u + uint32_t(bx) * 32u + uint32_t(tid);
        if (row_amax > 0.0f) {
            const float inv = 127.0f / row_amax;
            const float4 v = reinterpret_cast<const float4*>(x + size_t(r) * 4096u + size_t(bx) * 128u)[tid];
            uint32_t lsum = 0u;
            x_u32[dst_idx] = imma_hamax_pack4_u8_from_f4(v, inv, lsum);
            s_sum[tid] = lsum;
        } else {
            x_u32[dst_idx] = 0x80808080u;
            s_sum[tid] = 512u;
        }
        if (bx == 0 && tid == 0) {
            x_scales[r] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();

    if (tid < 8) {
        const int base = tid * 4;
        s_sum[tid] = s_sum[base + 0] + s_sum[base + 1] + s_sum[base + 2] + s_sum[base + 3];
    }
    __syncthreads();

    if (tid == 0) {
        part_xsum[size_t(r) * 32u + size_t(bx)] =
            (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]) +
            (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
    }
}

// Wave X94 (2B-1, O-24): Standalone 256-CTA R=2 prequant U4 dense decode consuming
// 32-element part_xsum[rows, 32] in epilogue registers (0 extra SMEM, 0 extra barrier, 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_pxsum_r2_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const uint32_t* __restrict__ x_u32,
                                            const float* __restrict__ x_scales,
                                            const uint32_t* __restrict__ part_xsum,
                                            float* __restrict__ y,
                                            int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    constexpr int kStride = 256;
    constexpr int k_p = 8;
    const int n_passes = k_u32 / kStride;
    const int kt = k_sub;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[2][k_p * 8];
    } sm;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid]       = x_u32[off];
        sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    uint32_t xsu = 0u;
                    const uint32_t* px = part_xsum + size_t(ri) * 32u;
#pragma unroll 4
                    for (int c = 0; c < 32; ++c) xsu += px[c];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (xsu << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// Wave CDM-8C: 256-CTA (2 CTA/MP on S80, 8 rows/CTA, 100% thread utilization on R=2/4/8, ONLY 2 accumulators -> <=32 VGPR, 0 B LMEM, 2048 B SMEM)!
// 0-ULP optimized variant: independent sr_a[4][32] (512B) + warp shfl_xor reduction,
// removing SMEM reduce4 + pre-reduce __syncthreads() (only 2 barriers total).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_pfmeta_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    float ws_pf = 0.0f;
    uint32_t wsu_pf = 0u;
    uint32_t xsu_pf0 = 0u, xsu_pf1 = 0u, xsu_pf2 = 0u, xsu_pf3 = 0u;
    float xsc_pf0 = 0.0f, xsc_pf1 = 0.0f, xsc_pf2 = 0.0f, xsc_pf3 = 0.0f;
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            ws_pf = w_scales[mr] * out_scale;
            wsu_pf = w_sums[mr];
            xsu_pf0 = x_sums[0]; xsc_pf0 = x_scales[0];
            if (1 < rows) { xsu_pf1 = x_sums[1]; xsc_pf1 = x_scales[1]; }
            if (2 < rows) { xsu_pf2 = x_sums[2]; xsc_pf2 = x_scales[2]; }
            if (3 < rows) { xsu_pf3 = x_sums[3]; xsc_pf3 = x_scales[3]; }
        }
    }

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const uint32_t xsu_r = (ri == 0) ? xsu_pf0 : ((ri == 1) ? xsu_pf1 : ((ri == 2) ? xsu_pf2 : xsu_pf3));
                    const float xsc_r = (ri == 0) ? xsc_pf0 : ((ri == 1) ? xsc_pf1 : ((ri == 2) ? xsc_pf2 : xsc_pf3));
                    const int32_t sd = int32_t(dot_u - (wsu_pf << 7) - (xsu_r << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws_pf * xsc_r);
                }
            }
        }
    }
}

template <bool EPI32 = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if constexpr (EPI32) {
        if (tid < 32) {
            const int ri = tid >> 3;
            const int col = tid & 7;
            const int mr = b8 * 8 + col;
            if (mr < logical_n_out && ri < rows) {
                const float ws = w_scales[mr] * out_scale;
                const uint32_t wsu = w_sums[mr];
                const uint32_t bias = uint32_t(n_in) << 10;
                const size_t ldo = size_t(logical_n_out);
                uint32_t dot_u = 0u;
#pragma unroll
                for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + col];
                const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
            }
        }
    } else if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// [collapsed-switch]: two adjacent 8-column output blocks share one
// sx activation load. Each output retains the original dp4a order,
// shuffle reduction, integer formula, and write index (strictly 0-ULP).
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_mt_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8_base = int(blockIdx.x) * 2;
    const int tid = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

#pragma unroll 1
    for (int tile = 0; tile < 2; ++tile) {
        const int b8 = b8_base + tile;
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
        if (tile == 0) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_v1536_kernel(const uint4* __restrict__ w_u4,
                                                   const float* __restrict__ w_scales,
                                                   const uint32_t* __restrict__ w_sums,
                                                   const uint32_t* __restrict__ x_u32,
                                                   const float* __restrict__ x_scales,
                                                   const uint32_t* __restrict__ x_sums,
                                                   float* __restrict__ y,
                                                   int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else if (n_in == 1536) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        if (wi < 96) {
            if (r0 < rows) { s4[r0 * 96 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 384u)[wi]; } else { s4[r0 * 96 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u); }
            if (r0 + 2 < rows) { s4[(r0 + 2) * 96 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 384u)[wi]; } else { s4[(r0 + 2) * 96 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u); }
        }
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

// 0-ULP 4-row-per-thread weight-reuse variants (halves w_u4 loads and nibble masks).
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_prequant_128t_r4_fs_r4t_kernel(const uint4* __restrict__ w_u4,
                                           const float* __restrict__ w_scales,
                                           const uint32_t* __restrict__ w_sums,
                                           const uint32_t* __restrict__ x_u32,
                                           const float* __restrict__ x_scales,
                                           const uint32_t* __restrict__ x_sums,
                                           float* __restrict__ y,
                                           int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (0 < rows) s4[0 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 0 * 512u)[tid]; else s4[0 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (1 < rows) s4[1 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 1 * 512u)[tid]; else s4[1 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (2 < rows) s4[2 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 2 * 512u)[tid]; else s4[2 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (3 < rows) s4[3 * 128 + tid] = reinterpret_cast<const uint4*>(x_u32 + 3 * 512u)[tid]; else s4[3 * 128 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        const int k_u4 = k_u32 >> 2;
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (tid < k_u4) {
            if (0 < rows) s4[0 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 0 * size_t(k_u32))[tid]; else s4[0 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (1 < rows) s4[1 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 1 * size_t(k_u32))[tid]; else s4[1 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (2 < rows) s4[2 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 2 * size_t(k_u32))[tid]; else s4[2 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (3 < rows) s4[3 * k_u4 + tid] = reinterpret_cast<const uint4*>(x_u32 + 3 * size_t(k_u32))[tid]; else s4[3 * k_u4 + tid] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_u4_w4 = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, const uint32_t* xp2, const uint32_t* xp3, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
        acc2 = __dp4a(lo, xp2[off], acc2); acc2 = __dp4a(hi, xp2[off + 4], acc2);
        acc3 = __dp4a(lo, xp3[off], acc3); acc3 = __dp4a(hi, xp3[off + 4], acc3);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        const uint32_t* xp2 = xp1 + k_u32;
        const uint32_t* xp3 = xp2 + k_u32;
        dp_u4_w4(wv.x, xp0, xp1, xp2, xp3, 0);
        dp_u4_w4(wv.y, xp0, xp1, xp2, xp3, 8);
        dp_u4_w4(wv.z, xp0, xp1, xp2, xp3, 16);
        dp_u4_w4(wv.w, xp0, xp1, xp2, xp3, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[0][rslot] = acc0;
        sr_a[1][rslot] = acc1;
        sr_a[2][rslot] = acc2;
        sr_a[3][rslot] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256t_r4_fs_r4t_kp8_kernel(const uint4* __restrict__ w_u4,
                                               const float* __restrict__ w_scales,
                                               const uint32_t* __restrict__ w_sums,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               const uint32_t* __restrict__ x_sums,
                                               float* __restrict__ y,
                                               int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int k_p = 8;
    const int n_passes = k_u32 >> 8;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][64];

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        if (r0 < rows) s4[r0 * 128 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi]; else s4[r0 * 128 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (r0 + 2 < rows) s4[(r0 + 2) * 128 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi]; else s4[(r0 + 2) * 128 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        const int k_u4 = k_u32 >> 2;
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        if (wi < k_u4) {
            if (r0 < rows) s4[r0 * k_u4 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * size_t(k_u32))[wi]; else s4[r0 * k_u4 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (r0 + 2 < rows) s4[(r0 + 2) * k_u4 + wi] = reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * size_t(k_u32))[wi]; else s4[(r0 + 2) * k_u4 + wi] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    auto dp_u4_w4 = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, const uint32_t* xp2, const uint32_t* xp3, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
        acc2 = __dp4a(lo, xp2[off], acc2); acc2 = __dp4a(hi, xp2[off + 4], acc2);
        acc3 = __dp4a(lo, xp3[off], acc3); acc3 = __dp4a(hi, xp3[off + 4], acc3);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sx + p * 256 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        const uint32_t* xp2 = xp1 + k_u32;
        const uint32_t* xp3 = xp2 + k_u32;
        dp_u4_w4(wv.x, xp0, xp1, xp2, xp3, 0);
        dp_u4_w4(wv.y, xp0, xp1, xp2, xp3, 8);
        dp_u4_w4(wv.z, xp0, xp1, xp2, xp3, 16);
        dp_u4_w4(wv.w, xp0, xp1, xp2, xp3, 24);
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[0][rslot] = acc0;
        sr_a[1][rslot] = acc1;
        sr_a[2][rslot] = acc2;
        sr_a[3][rslot] = acc3;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

template <int MODE>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel(const uint4* __restrict__ w_u4,
                                                         const float* __restrict__ w_scales,
                                                         const uint32_t* __restrict__ w_sums,
                                                         const uint32_t* __restrict__ x_u32,
                                                         const float* __restrict__ x_scales,
                                                         const uint32_t* __restrict__ x_sums,
                                                         float* __restrict__ y,
                                                         int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    constexpr int k128 = 16;
    constexpr int k_u32 = 512;
    constexpr int k_p = 4;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ uint32_t sx[2048];
    __shared__ unsigned int sr_a[4][32];

    {
        uint4* s4 = reinterpret_cast<uint4*>(sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };
    auto dp_pass = [&](const uint4& wv, const uint32_t* xp0, const uint32_t* xp1) {
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
    };

    const uint32_t* xp0 = sx + r_base * k_u32 + kt * 32 + k4;
    const uint32_t* xp1 = xp0 + k_u32;

    if constexpr (MODE == 1) {
        const uint4 w0 = wp[0];
        const uint4 w1 = wp[1024];
        const uint4 w2 = wp[2048];
        const uint4 w3 = wp[3072];
        dp_pass(w0, xp0 + 0, xp1 + 0);
        dp_pass(w1, xp0 + 128, xp1 + 128);
        dp_pass(w2, xp0 + 256, xp1 + 256);
        dp_pass(w3, xp0 + 384, xp1 + 384);
    } else {
        const uint4 w0 = wp[0];
        const uint4 w1 = wp[1024];
        dp_pass(w0, xp0 + 0, xp1 + 0);
        const uint4 w2 = wp[2048];
        dp_pass(w1, xp0 + 128, xp1 + 128);
        const uint4 w3 = wp[3072];
        dp_pass(w2, xp0 + 256, xp1 + 256);
        dp_pass(w3, xp0 + 384, xp1 + 384);
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sr_a[r_base + 0][rslot] = acc0;
        sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r4_fullsmem_kernel(const uint4* __restrict__ w_u4,
                                               const float* __restrict__ w_scales,
                                               const uint32_t* __restrict__ w_sums,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               const uint32_t* __restrict__ x_sums,
                                               float* __restrict__ y,
                                               int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int kStride = 128;
    constexpr int k_p = 4;
    const int n_passes = k_u32 >> 7;
    const int r_grp = k_sub >> 2;
    const int kt = k_sub & 3;
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[2048];
        unsigned int sr_a[4][32];
    } sm;

    if (n_in == 2048) {
        uint4* s4 = reinterpret_cast<uint4*>(sm.sx);
        const int r0 = tid >> 7;
        const int wi = tid & 127;
        s4[r0 * 128 + wi] = (r0 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        s4[(r0 + 2) * 128 + wi] = (r0 + 2 < rows) ? reinterpret_cast<const uint4*>(x_u32 + size_t(r0 + 2) * 512u)[wi] : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    } else {
        for (int p = 0; p < n_passes; ++p) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * k_u32 + off] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 2) * k_u32 + off] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
    }
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        const uint32_t* xp0 = sm.sx + r_base * k_u32 + p * 128 + kt * 32 + k4;
        const uint32_t* xp1 = xp0 + k_u32;
        dp_u4_w(wv.x, xp0, xp1, 0);
        dp_u4_w(wv.y, xp0, xp1, 8);
        dp_u4_w(wv.z, xp0, xp1, 16);
        dp_u4_w(wv.w, xp0, xp1, 24);
        wv = wv_nxt;
    }

    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = acc0;
        sm.sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                      const float* __restrict__ w_scales,
                                      const uint32_t* __restrict__ w_sums,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      const uint32_t* __restrict__ x_sums,
                                      float* __restrict__ y,
                                      int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8, 1 for R=16
    const int n_passes = k_u32 / kStride;
    const int r_grp = k_sub / k_p;        // 0 (R=2), 0..1 (R=4), 0..3 (R=8), 0..7 (R=16)
    const int kt = k_sub & (k_p - 1);     // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8), 0 (R=16)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[R][k_p * 8];
    } sm;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 4;
            const int wi = tid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]      = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]      : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < rows) ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off + 16)] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + r_base * kStride + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Retire K-loop sm.sx reads before reusing sm.sx[512] as 0-byte 4-lane reduction scratch.
    __syncthreads();
    u4_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = acc0;
        sm.sr_a[r_base + 1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    uint32_t dot_u = 0u;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) dot_u += sm.sr_a[ri][k * 8 + tid];
                    const int32_t sd = int32_t(dot_u - (wsu << 7) - (x_sums[ri] << 3) + bias);
                    y[size_t(ri) * ldo + size_t(mr)] = float(sd) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R11-C: Fail-closed HIP toggle for 1-Pass 256-CTA R=16 prequant U4 dense decode
// (eliminates 4x weight rereads on 40L wo 2048x2048 at rows in [9..16]).
static inline bool imma_rocm_dense_256cta_r16_enabled() noexcept { return true; }

// Wave R12-A3: Fail-closed HIP mode selector for R in [9..16] wo/dense decode (n_in <= 2048):
//   unset / "" / "2" -> 2 (promoted default: 1-barrier 256T R=4 imma_u4_c64_fw_rN_kernel<256, true, 4, 512>, grid=(n_pad/64, 4))
//   "1"              -> 1 (rollback: 1-barrier 128T R=16 imma_u4_c64_fw_rN_kernel<128, true, 16, 512>, grid=(n_pad/32, 1))
//   "0"              -> 0 (pass-through to prior 256cta_r16 / launch_u4_c64_fw_rocm fallback)
//   anything else    -> stderr + std::abort()

static inline int imma_rocm_wo_r16_mode() noexcept { return 2; }

// Wave R11-C: 256-CTA (8 rows/CTA, 8 Wave32 x 2 rows/warp) 1-Pass R=16 U4 dense decode for HIP.
// LDS = 8,192 B (sx[16*128]), n_passes = k_u32/128 (4 passes for n_in=2048), 2 accumulators/thread,
// 2-deep bounds-checked weight prefetch, 0 cross-warp sr_a reduction, 0 tail barrier.
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_r16_kernel(const uint4* __restrict__ w_u4,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const uint32_t* __restrict__ x_u32,
                                       const float* __restrict__ x_scales,
                                       const uint32_t* __restrict__ x_sums,
                                       float* __restrict__ y,
                                       int n_in, int logical_n_out, int rows, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5; // 0..7 -> 2 rows per wave
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 >> 7;
    const int r_base = k_sub * 2;

    alignas(16) __shared__ uint32_t sx[16 * 128];

    auto load_chunk = [&](int p) {
        const int ri0 = k_sub;        // 0..7 (wave-uniform!)
        const int ri1 = k_sub + 8;    // 8..15 (wave-uniform!)
        const int w4 = lane32;        // 0..31 (32 x uint4 = 128 u32/row)
        const size_t p_off = size_t(p) * 128u;
        uint4 v0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri0 < rows) {
            v0 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri0) * size_t(k_u32) + p_off)[w4];
        }
        uint4 v1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        if (ri1 < rows) {
            v1 = reinterpret_cast<const uint4*>(x_u32 + size_t(ri1) * size_t(k_u32) + p_off)[w4];
        }
        reinterpret_cast<uint4*>(sx + ri0 * 128)[w4] = v0;
        reinterpret_cast<uint4*>(sx + ri1 * 128)[w4] = v1;
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32);
    unsigned int acc0 = 0u, acc1 = 0u;

    auto dp_u4_w = [&](uint32_t ww, const uint32_t* xp0, const uint32_t* xp1, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int g_kt_nxt = p * 4 + kt + 1;
            const uint4 wv_nxt = (g_kt_nxt < k128)
                ? wp[size_t(g_kt_nxt) * 256u]
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp0 = sx + r_base * 128 + kt * 32 + k4;
            const uint32_t* xp1 = xp0 + 128;
            dp_u4_w(wv.x, xp0, xp1, 0);
            dp_u4_w(wv.y, xp0, xp1, 8);
            dp_u4_w(wv.z, xp0, xp1, 16);
            dp_u4_w(wv.w, xp0, xp1, 24);
            wv = wv_nxt;
        }
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (k4 == 0) {
        const int mr = b8 * 8 + (lane32 >> 2);
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu7 = w_sums[mr] << 7;
            const uint32_t bias = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
            if (r_base < rows) {
                const int32_t sd0 = int32_t(acc0 - wsu7 - (x_sums[r_base] << 3) + bias);
                y[size_t(r_base) * ldo + size_t(mr)] = float(sd0) * (ws * x_scales[r_base]);
            }
            if (r_base + 1 < rows) {
                const int32_t sd1 = int32_t(acc1 - wsu7 - (x_sums[r_base + 1] << 3) + bias);
                y[size_t(r_base + 1) * ldo + size_t(mr)] = float(sd1) * (ws * x_scales[r_base + 1]);
            }
        }
    }
}
#endif

// Wave X4-A + Wave X7-C: 256-CTA 0-shfl Per-Head 128-element U4 GEMV (R=2/4/8, 2,192 B <= 2,500 B SMEM, 0 B LMEM).
// Preloads per-pass h_scale/h_bias into s_hsc[16]/s_hbi[16] inside load_chunk (+0 barriers!) and parks epilogue
// scalars in s_ep[4], cutting K-loop live 64-bit pointers & branches -> <=48 VGPR (V=61/67/67 -> <=48), 0-ULP!
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ h_scale,
                                        const int32_t* __restrict__ h_bias,
                                        float* __restrict__ y,
                                        int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 3 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 5; // 0..7

    constexpr int kStride = (R <= 3) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5; // 8 for R=2, 4 for R=4, 2 for R=8, 1 for R=16 (R * k_p == 16 always)
    const int r_grp = k_sub / k_p;    // 0 (R=2), 0..1 (R=4), 0..3 (R=8)
    const int kt = k_sub & (k_p - 1); // 0..7 (R=2), 0..3 (R=4), 0..1 (R=8)
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_hsc) + sizeof(s_hbi) + sizeof(s_ep) == 2192u,
                  "PerHead128 256cta rN raw SMEM must stay <= 2,192 B (<< 2,500 B)");

    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }

    auto load_chunk_0 = [&]() {
        const int cur_rows = rows;
        const int cur_nin  = n_in;
        const int ku32_c = cur_nin >> 2;
        const int k128_c = cur_nin >> 7;
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2 || R == 3) {
            const int off = ltid;
            sm.sx[ltid]       = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = wi;
            sm.sx[ri * 128 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = wi;
            sm.sx[ri * 64 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = wi;
            sm.sx[ri * 32 + wi]      = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]        : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)]   : 0x80808080u;
        }
        if (ltid < 16) {
            const int ri = ltid / k_p;
            const int kt_i = ltid & (k_p - 1);
            if (ri < cur_rows) {
                const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(kt_i);
                s_hsc[ltid] = h_scale[h_idx];
                s_hbi[ltid] = h_bias[h_idx];
            } else {
                s_hsc[ltid] = 0.0f;
                s_hbi[ltid] = 0;
            }
        }
    };

    auto load_chunk = [&](int p) {
        asm volatile("" ::: "memory");
        const int cur_rows = int(s_ep[2]);
        const int cur_nin  = int(s_ep[3]);
        const int ku32_c = cur_nin >> 2;
        const int k128_c = cur_nin >> 7;
        const int ltid = int(threadIdx.x);
        if constexpr (R == 2 || R == 3) {
            const int off = p * 256 + ltid;
            sm.sx[ltid]       = x_u32[off];
            sm.sx[256 + ltid] = (1 < cur_rows) ? x_u32[size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = ltid >> 7;
            const int wi = ltid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < cur_rows) ? x_u32[size_t(ri + 2) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 8) {
            const int ri = ltid >> 6;
            const int wi = ltid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < cur_rows)     ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < cur_rows) ? x_u32[size_t(ri + 4) * size_t(ku32_c) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = ltid >> 4;
            const int wi = ltid & 15;
            const int off = p * 32 + wi;
            sm.sx[ri * 32 + wi]      = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off)]        : 0x80808080u;
            sm.sx[ri * 32 + 16 + wi] = (ri < cur_rows) ? x_u32[size_t(ri) * size_t(ku32_c) + size_t(off + 16)]   : 0x80808080u;
        }
        if (ltid < 16) {
            const int ri = ltid / k_p;
            const int kt_i = ltid & (k_p - 1);
            if (ri < cur_rows) {
                const size_t h_idx = size_t(ri) * size_t(k128_c) + size_t(p * k_p + kt_i);
                s_hsc[ltid] = h_scale[h_idx];
                s_hbi[ltid] = h_bias[h_idx];
            } else {
                s_hsc[ltid] = 0.0f;
                s_hbi[ltid] = 0;
            }
        }
    };

    load_chunk_0();
    __syncthreads();

    // Wave X9-A: Recompute epilogue indices + read rows/n_in from s_ep[2..3] + 3x mid-block memory
    // barriers + drop loop "+R"(p) & multi-operand "+R" (55/57/58V -> <=48V 3-Wave, 0-ULP!).
    const int k_nin = s_ep[3];
    const int n_passes = (k_nin >> 2) / kStride;
    const uint4* wp = w_u4 + size_t(b8 >> 3) * size_t(k_nin >> 7) * 256u +
                      size_t((b8 & 7) * 32 + (tid & 31)) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    [[maybe_unused]] float facc2 = 0.0f;
    const int xp0_off = r_base * kStride + kt * 32 + (tid & 3);
    const int s_i0 = r_base * k_p + kt;

#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = wp[0];
        wp += size_t(k_p) * 256u;
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            dot0 = __dp4a(lo, sm.sx[xp0_off + off], dot0);           dot0 = __dp4a(hi, sm.sx[xp0_off + off + 4], dot0);
            dot1 = __dp4a(lo, sm.sx[xp0_off + kStride + off], dot1); dot1 = __dp4a(hi, sm.sx[xp0_off + kStride + off + 4], dot1);
        };
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
        const bool is_k4_0 = ((int(threadIdx.x) & 3) == 0);
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
        facc0 = fmaf(float(c0), s_hsc[s_i0], facc0);
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? s_hbi[s_i0 + k_p] : 0);
        facc1 = fmaf(float(c1), s_hsc[s_i0 + k_p], facc1);

        if constexpr (R == 3) {
            __syncthreads();
            const int cur_rows2 = int(s_ep[2]);
            const int cur_nin2  = int(s_ep[3]);
            const int ku32_2 = cur_nin2 >> 2;
            const int k128_2 = cur_nin2 >> 7;
            const int ltid2 = int(threadIdx.x);
            (&sm)->sx[ltid2] = (2 < cur_rows2)
                ? x_u32[size_t(2) * size_t(ku32_2) + size_t(p * 256 + ltid2)]
                : 0x80808080u;
            if (ltid2 < 8) {
                if (2 < cur_rows2) {
                    const size_t h_idx2 = size_t(2) * size_t(k128_2) + size_t(p * 8 + ltid2);
                    s_hsc[ltid2] = h_scale[h_idx2];
                    s_hbi[ltid2] = h_bias[h_idx2];
                } else {
                    s_hsc[ltid2] = 0.0f;
                    s_hbi[ltid2] = 0;
                }
            }
            __syncthreads();
            unsigned int dot2 = 0u;
            auto dp_u4_r2_row = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                dot2 = __dp4a(lo, (&sm)->sx[xp0_off + off],     dot2);
                dot2 = __dp4a(hi, (&sm)->sx[xp0_off + off + 4], dot2);
            };
            dp_u4_r2_row(wv.x, 0);
            dp_u4_r2_row(wv.y, 8);
            dp_u4_r2_row(wv.z, 16);
            dp_u4_r2_row(wv.w, 24);
            const int32_t c2 = int32_t(dot2 - wsu7) + (is_k4_0 ? s_hbi[s_i0] : 0);
            facc2 = fmaf(float(c2), s_hsc[s_i0], facc2);
        }

        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    // Convergent WAR guard: retire K-loop sm.sx reads before 0-shfl 4-lane float reduction in sm.sx[0..511].
    __syncthreads();
    const int etid = int(threadIdx.x);
    const int e_k4 = etid & 3;
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[etid] = facc0;
    sf[256 + etid] = facc1;
    __syncthreads();
    if (e_k4 == 0) {
        facc0 = (sf[etid] + sf[etid + 1]) + (sf[etid + 2] + sf[etid + 3]);
        facc1 = (sf[256 + etid] + sf[256 + etid + 1]) + (sf[256 + etid + 2] + sf[256 + etid + 3]);
    }
    if constexpr (R == 3) {
        __syncthreads();
        sf[etid] = facc2;
        __syncthreads();
        if (e_k4 == 0) {
            facc2 = (sf[etid] + sf[etid + 1]) + (sf[etid + 2] + sf[etid + 3]);
        }
        __syncthreads();
        if (e_k4 == 0) {
            const int rslot2 = (etid >> 5) * 8 + ((etid & 31) >> 2);
            (&sm)->sr_f[2][rslot2] = facc2;
        }
    }
    // Convergent WAR guard: retire sf reads before writing aliased sm.sr_f.
    __syncthreads();
    if (e_k4 == 0) {
        const int e_lane32 = etid & 31;
        const int e_ksub = etid >> 5;
        const int e_rbase = (e_ksub / k_p) * 2;
        const int e_kt = e_ksub & (k_p - 1);
        const int rslot = e_kt * 8 + (e_lane32 >> 2);
        sm.sr_f[e_rbase + 0][rslot] = facc0;
        sm.sr_f[e_rbase + 1][rslot] = facc1;
    }
    __syncthreads();
    if (etid < 8) {
        int e_b8 = s_ep[0];
        const int e_nout = s_ep[1];
        const int e_rows = s_ep[2];
#if defined(__MUSA_ARCH__)
        HERD_KEEP_REG_1(e_b8);
#endif
        const int mr = e_b8 * 8 + etid;
        if (mr < e_nout) {
            const float ws = w_scales[mr] * out_scale;
            const size_t ldo = size_t(e_nout);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < e_rows) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_f[ri][k * 8 + etid];
                    y[size_t(ri) * ldo + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}

// Wave X17-B: 0-barrier SLC-direct 256-CTA per-head128 GDN wo kernel (R in {2, 4, 8}).
// Eliminates load_chunk/s_hsc/s_hbi and all pass-boundary __syncthreads() by reading SLC-hot
// x_u32/h_scale/h_bias directly; identical p-order uint32 __dp4a + float fmaf -> strictly 0-ULP.
// Raw SMEM = 2,064 B (union 2,048 B + s_ep 16 B), 0-shfl, 0-atomic, 0-LMEM.
#if defined(__MUSA_BUILD__)
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_slc_rN_kernel(const uint4* __restrict__ w_u4,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ x_u32,
                                            const float* __restrict__ h_scale,
                                            const int32_t* __restrict__ h_bias,
                                            float* __restrict__ y,
                                            int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k_sub = tid >> 5;

    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : ((R == 8) ? 64 : 32));
    constexpr int k_p = kStride >> 5;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;
    const int r0 = r_base;
    const int r1 = r_base + 1;
    const bool v0 = (r0 < rows);
    const bool v1 = (r1 < rows);

    __shared__ union {
        float sf[512];
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ int32_t s_ep[4];
    static_assert(sizeof(sm) + sizeof(s_ep) == 2064u,
                  "PerHead128 256cta slc rN raw SMEM must stay <= 2,064 B");

    if (tid == 0) {
        s_ep[0] = b8;
        s_ep[1] = logical_n_out;
        s_ep[2] = rows;
        s_ep[3] = n_in;
    }
    __syncthreads();

    const int k_nin = s_ep[3];
    const int ku32 = k_nin >> 2;
    const int k128_n = k_nin >> 7;
    const int n_passes = ku32 / kStride;
    const uint4* wp = w_u4 + size_t(b8 >> 3) * size_t(k128_n) * 256u +
                      size_t((b8 & 7) * 32 + (tid & 31)) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    const int k4 = tid & 3;
    const int base_off0 = kt * 32 + k4;
    const bool is_k4_0 = (k4 == 0);

#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        const uint4 wv = wp[0];
        wp += size_t(k_p) * 256u;
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        const int po = p * kStride;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            const uint32_t x0l = v0 ? x_u32[size_t(r0) * size_t(ku32) + size_t(po + base_off0 + off)] : 0x80808080u;
            const uint32_t x0h = v0 ? x_u32[size_t(r0) * size_t(ku32) + size_t(po + base_off0 + off + 4)] : 0x80808080u;
            dot0 = __dp4a(lo, x0l, dot0); dot0 = __dp4a(hi, x0h, dot0);
            const uint32_t x1l = v1 ? x_u32[size_t(r1) * size_t(ku32) + size_t(po + base_off0 + off)] : 0x80808080u;
            const uint32_t x1h = v1 ? x_u32[size_t(r1) * size_t(ku32) + size_t(po + base_off0 + off + 4)] : 0x80808080u;
            dot1 = __dp4a(lo, x1l, dot1); dot1 = __dp4a(hi, x1h, dot1);
        };
        dp_u4_w(wv.x, 0);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.y, 8);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.z, 16);
        if constexpr (R == 2) { asm volatile("" ::: "memory"); }
        dp_u4_w(wv.w, 24);

        const uint32_t wsu7 = wsu_g << 7;
        const int h_off = p * k_p + kt;
        const int32_t hb0 = v0 ? h_bias[size_t(r0) * size_t(k128_n) + size_t(h_off)] : 0;
        const float hs0 = v0 ? h_scale[size_t(r0) * size_t(k128_n) + size_t(h_off)] : 0.0f;
        const int32_t c0 = int32_t(dot0 - wsu7) + (is_k4_0 ? hb0 : 0);
        facc0 = fmaf(float(c0), hs0, facc0);
        const int32_t hb1 = v1 ? h_bias[size_t(r1) * size_t(k128_n) + size_t(h_off)] : 0;
        const float hs1 = v1 ? h_scale[size_t(r1) * size_t(k128_n) + size_t(h_off)] : 0.0f;
        const int32_t c1 = int32_t(dot1 - wsu7) + (is_k4_0 ? hb1 : 0);
        facc1 = fmaf(float(c1), hs1, facc1);
    }

    // 0-shfl 4-lane float reduction in sm.sf (sm.sf untouched during K-loop; safe WAR barrier below).
    const int etid = int(threadIdx.x);
    const int e_k4 = etid & 3;
    __syncthreads();
    sm.sf[etid] = facc0;
    sm.sf[256 + etid] = facc1;
    __syncthreads();
    if (e_k4 == 0) {
        facc0 = (sm.sf[etid] + sm.sf[etid + 1]) + (sm.sf[etid + 2] + sm.sf[etid + 3]);
        facc1 = (sm.sf[256 + etid] + sm.sf[256 + etid + 1]) + (sm.sf[256 + etid + 2] + sm.sf[256 + etid + 3]);
    }
    __syncthreads();
    if (e_k4 == 0) {
        const int e_lane32 = etid & 31;
        const int e_ksub = etid >> 5;
        const int e_rbase = (e_ksub / k_p) * 2;
        const int e_kt = e_ksub & (k_p - 1);
        const int rslot = e_kt * 8 + (e_lane32 >> 2);
        sm.sr_f[e_rbase + 0][rslot] = facc0;
        sm.sr_f[e_rbase + 1][rslot] = facc1;
    }
    __syncthreads();
    if (etid < 8) {
        int e_b8 = s_ep[0];
        const int e_nout = s_ep[1];
        const int e_rows = s_ep[2];
#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(e_b8) :: "memory");
#endif
        const int mr = e_b8 * 8 + etid;
        if (mr < e_nout) {
            const float ws = w_scales[mr] * out_scale;
            const size_t ldo = size_t(e_nout);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < e_rows) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_f[ri][k * 8 + etid];
                    y[size_t(ri) * ldo + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}
#endif

#if defined(__MUSA_BUILD__)
// Wave X99 (O-24): Standalone FP32(4096) -> PerHead128 quantize kernel, grid=(32, rows) x 128T.
// Each CTA owns one 128-dim head block of one row: 32 lanes each load one float4, the block amax
// and code sum are reduced through shared memory in fixed lane order (no warp-exchange intrinsics,
// no global atomics), and the packed codes land in the ImmaPerHead128X layout (h_scale = amax/127,
// h_bias = 131072 - (h_sum << 3), zero head -> 0x80808080 codes with scale 0), mirroring the
// head32 WRITE_PH128 epilogue semantics without instantiating anything inside that kernel body.
// Threads 32..127 only join the convergent barriers so the kernel keeps a real block barrier.
__global__ void __launch_bounds__(128, 4)
imma_pack_fp32_4096_to_ph128_64cta_kernel(const float* __restrict__ x,
                                           uint32_t* __restrict__ x_u32,
                                           float* __restrict__ h_scale,
                                           int32_t* __restrict__ h_bias) {
    const int bx = int(blockIdx.x);    // 0..31 head blocks of 128 dims
    const int r = int(blockIdx.y);     // 0..rows-1
    const int tid = int(threadIdx.x);  // 0..127, lanes 0..31 do the work
    const int lane = tid & 31;

    __shared__ float s_amax[32];
    __shared__ float s_bmax;
    __shared__ uint32_t s_sum[32];

    float4 qv{};
    if (tid < 32) {
        qv = reinterpret_cast<const float4*>(x + size_t(r) * 4096u + size_t(bx) * 128u)[tid];
        float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
        am = fmaxf(am, fabsf(qv.z));
        am = fmaxf(am, fabsf(qv.w));
        s_amax[tid] = am;
    }
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) am = fmaxf(am, s_amax[k]);
        s_bmax = am;
    }
    __syncthreads();
    const float amax = s_bmax;
    if (tid < 32) {
#if defined(__MUSA_ARCH__)
        const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
#else
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
        uint32_t packed = 0x80808080u;
        uint32_t lsum = 4u * 128u;
        if (amax > 0.0f) {
            auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                int q = __float2int_rn(v * inv);
#else
                int q = int(rintf(v * inv));
#endif
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                return uint32_t(q + 128);
            };
            uint32_t b = q_byte(qv.x);
            packed = b;
            lsum = b;
            b = q_byte(qv.y);
            packed |= (b << 8);
            lsum += b;
            b = q_byte(qv.z);
            packed |= (b << 16);
            lsum += b;
            b = q_byte(qv.w);
            packed |= (b << 24);
            lsum += b;
        }
        s_sum[tid] = lsum;
        x_u32[uint32_t(r) * 1024u + uint32_t(bx) * 32u + uint32_t(tid)] = packed;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t h_sum = 0u;
#pragma unroll
        for (int k = 0; k < 32; ++k) h_sum += s_sum[k];
        const size_t h_slot = size_t(r) * 32u + size_t(bx);
        h_scale[h_slot] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        h_bias[h_slot] = int32_t(131072u - (h_sum << 3));
    }
}
#endif // defined(__MUSA_BUILD__)

#if defined(__MUSA_BUILD__)
// Wave X43: 0-barrier native-IMMA PerHead128 WO kernel (R in {2,4,8,16}, 128T, grid=n_pad>>4).
// Fragment machinery mirrors the proven souter IMMA decode (act_a/act_b supply pattern and the
// w0e/w0o nibble-plane split) over per-128 segments: acc is segment-local int32, the segment
// integer correction applies a redundant in-kernel W(mr,seg) nibble sum (4 uint4 per row per
// segment tile) plus the producer h_bias term, and h_scale is applied per segment via fmaf;
// the IMMA fragment already places (mr, r) on the owning lane, so there is no cross-lane
// reduction and no SMEM. No block barriers in the K-loop (none at all), no warp
// shuffles, no atomics. NOTE: float accumulation is whole-segment (one fmaf per segment)
// whereas the dp4a kernels accumulate per-lane partials, so results can differ by a few ULP
// from imma_u4_c64_perhead128_256cta_{slc_,}rN_kernel; this path therefore stays opt-in
// ([collapsed-switch], default OFF) pending S80 A/B.
template <int R>
__global__ void __launch_bounds__(128, 4)
imma_u4_c64_perhead128_souter_imma_n8_kernel(const uint4* __restrict__ w_u4,
                                             const float* __restrict__ w_scales,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ h_scale,
                                             const int32_t* __restrict__ h_bias,
                                             float* __restrict__ y,
                                             int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    constexpr int NB = (R >= 8) ? (R >> 3) : 1;
    const int tid = int(threadIdx.x);
    const int sub_base = int(blockIdx.x);
    const int k128_n = n_in >> 7;
    const int ku32 = n_in >> 2;
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp = w_u4 + (size_t(b64) * size_t(k128_n) * 4u + size_t(sub0)) * 64u + size_t(tid & 63);
    const bool act_a = (tid < 64);
    const bool act_b = (tid < 32);
    const int b_c8 = tid >> 2;
    const int b_k4 = tid & 3;
    const int mr = sub_base * 16 + (tid >> 3);
    const int r_local = tid & 7;
    float facc[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) facc[nb] = 0.0f;
    uint4 wc = (k128_n > 0 && act_a) ? wp[0] : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = 0; kt < k128_n; ++kt) {
        uint4 wn = (kt + 1 < k128_n && act_a) ? wp[size_t(kt + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t w0e = wc.x & 0x0F0F0F0Fu, w0o = (wc.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t w1e = wc.y & 0x0F0F0F0Fu, w1o = (wc.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t w2e = wc.z & 0x0F0F0F0Fu, w2o = (wc.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t w3e = wc.w & 0x0F0F0F0Fu, w3o = (wc.w >> 4) & 0x0F0F0F0Fu;
        // Wave X43 zero-reread: bytewise-add the eight register plane words (packed
        // 4-byte lanes; each lane <= 8*15=120 < 255 so no cross-byte carry), then one
        // IMMA broadcast against all-ones reduces across the MMA fragment (mp_21
        // cluster width 128 = full CTA) to this row's segment nibble sum.
        const uint32_t w_sum8 = w0e + w0o + w1e + w1o + w2e + w2o + w3e + w3o;
        uint32_t ones_vgpr = 0x01010101u;
        asm volatile("" : "+R"(ones_vgpr));
        int32_t wsum_kt = 0;
        imma_u8_m16n8k16(w_sum8, ones_vgpr, wsum_kt);
        const uint32_t wsu7 = uint32_t(wsum_kt) << 7;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            uint4 b0 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            uint4 b1 = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (act_b) {
                const int xr = nb * 8 + b_c8;
                if (xr < rows) {
                    const uint32_t* xp = x_u32 + size_t(xr) * size_t(ku32) + size_t(kt) * 32u + size_t(b_k4);
                    b0 = make_uint4(xp[0], xp[4], xp[8], xp[12]);
                    b1 = make_uint4(xp[16], xp[20], xp[24], xp[28]);
                }
            }
            int32_t acc = 0;
            imma_u8_m16n8k16(w0e, b0.x, acc); imma_u8_m16n8k16(w0o, b0.y, acc);
            imma_u8_m16n8k16(w1e, b0.z, acc); imma_u8_m16n8k16(w1o, b0.w, acc);
            imma_u8_m16n8k16(w2e, b1.x, acc); imma_u8_m16n8k16(w2o, b1.y, acc);
            imma_u8_m16n8k16(w3e, b1.z, acc); imma_u8_m16n8k16(w3o, b1.w, acc);
            const int r = nb * 8 + r_local;
            if (r < rows) {
                const int32_t hb = h_bias[size_t(r) * size_t(k128_n) + size_t(kt)];
                const float hs = h_scale[size_t(r) * size_t(k128_n) + size_t(kt)];
                const int32_t c = acc - int32_t(wsu7) + hb;
                facc[nb] = fmaf(float(c), hs, facc[nb]);
            }
        }
        wc = wn;
    }
    // Epilogue: this lane owns fragment (mr, nb*8 + r_local); no cross-lane reduction needed.
    if (mr < logical_n_out) {
        const float ws = w_scales[mr] * out_scale;
        const size_t ldo = size_t(logical_n_out);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int r = nb * 8 + r_local;
            if (r < rows) y[size_t(r) * ldo + size_t(mr)] = facc[nb] * ws;
        }
    }
    if (blockIdx.x == 0x7fffffffu) __syncthreads();
}
#endif

// Wave CDM-10A-1/3B: 256-CTA 2-pass streaming inline FP32/MulSig(4096) -> Compact-U8 U4 GEMV (R=2).
// Eliminates 30x fast_quant_compact_u8(4096) + 10x imma_quant_compact_mulsig_4096 (grid=2) drains.
// Strictly 0-ULP bit-identical to prequant 256-CTA; raw SMEM = 2,112 B (ELF ~2,644 B <= 3,072 B),
// zero local arrays (<= 48 VGPR), zero atomics.
template <bool WITH_MULSIG>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_inline_quant_256cta_r2_kernel(const uint4* __restrict__ w_u4,
                                          const float* __restrict__ w_scales,
                                          const uint32_t* __restrict__ w_sums,
                                          const float* __restrict__ x_or_att,
                                          const float* __restrict__ qg,
                                          float* __restrict__ y,
                                          int logical_n_out, float out_scale) {
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int kt = tid >> 5; // 0..7
    const int k4 = tid & 3;

    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[2][64];
    } sm;
    __shared__ union {
        float wmax[16];     // [0..7] row0, [8..15] row1
        uint32_t wsum[16];  // [0..7] row0, [8..15] row1
    } s_meta;
    static_assert(sizeof(sm) + sizeof(s_meta) == 2112u,
                  "inline_quant_256cta_r2 raw SMEM must stay <= 2,112 B for mp_21 3 KiB cliff");

    auto fetch_f4 = [&](int row, int u) -> float4 {
        const float4 av = reinterpret_cast<const float4*>(x_or_att + size_t(row) * 4096u)[u];
        if constexpr (!WITH_MULSIG) {
            return av;
        } else {
            const int head = u >> 6;
            const int lane64 = u & 63;
            const float4 gv = reinterpret_cast<const float4*>(
                qg + size_t(row) * 8192u + size_t(head) * 512u + 256u)[lane64];
            auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
            return make_float4(av.x * sig(gv.x), av.y * sig(gv.y), av.z * sig(gv.z), av.w * sig(gv.w));
        }
    };

    float am0 = 0.0f, am1 = 0.0f;
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        const int u = p * 256 + tid;
        const float4 v0 = fetch_f4(0, u);
        am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        const float4 v1 = fetch_f4(1, u);
        am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
    }
    if ((tid & 31) == 0) {
        s_meta.wmax[tid >> 5] = am0;
        s_meta.wmax[8 + (tid >> 5)] = am1;
    }
    __syncthreads();
    const float rmax0 = fmaxf(fmaxf(fmaxf(s_meta.wmax[0], s_meta.wmax[1]), fmaxf(s_meta.wmax[2], s_meta.wmax[3])),
                              fmaxf(fmaxf(s_meta.wmax[4], s_meta.wmax[5]), fmaxf(s_meta.wmax[6], s_meta.wmax[7])));
    const float rmax1 = fmaxf(fmaxf(fmaxf(s_meta.wmax[8], s_meta.wmax[9]), fmaxf(s_meta.wmax[10], s_meta.wmax[11])),
                              fmaxf(fmaxf(s_meta.wmax[12], s_meta.wmax[13]), fmaxf(s_meta.wmax[14], s_meta.wmax[15])));
    const float xsc0 = (rmax0 > 0.0f) ? (rmax0 * (1.0f / 127.0f)) : 0.0f;
    const float inv0 = (rmax0 > 0.0f) ? (127.0f / rmax0) : 0.0f;
    const float xsc1 = (rmax1 > 0.0f) ? (rmax1 * (1.0f / 127.0f)) : 0.0f;
    const float inv1 = (rmax1 > 0.0f) ? (127.0f / rmax1) : 0.0f;

    uint32_t lsum0 = 0u, lsum1 = 0u;
    auto load_chunk = [&](int p) {
        const int u = p * 256 + tid;
        if (inv0 > 0.0f) {
            sm.sx[tid] = u4_pack4_u8(fetch_f4(0, u), inv0, lsum0);
        } else {
            sm.sx[tid] = 0x80808080u;
            lsum0 += 4u * 128u;
        }
        if (inv1 > 0.0f) {
            sm.sx[256 + tid] = u4_pack4_u8(fetch_f4(1, u), inv1, lsum1);
        } else {
            sm.sx[256 + tid] = 0x80808080u;
            lsum1 += 4u * 128u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * 32u * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    unsigned int acc0 = 0u, acc1 = 0u;
    const uint32_t* const xp0 = sm.sx + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + 256;

    auto dp_u4_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, xp0[off], acc0); acc0 = __dp4a(hi, xp0[off + 4], acc0);
        acc1 = __dp4a(lo, xp1[off], acc1); acc1 = __dp4a(hi, xp1[off + 4], acc1);
    };

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < 4) {
            wp += 8u * 256u;
            wv_nxt = wp[0];
        }
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        if (p + 1 < 4) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, off);
        lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, off);
    }
    if ((tid & 31) == 0) {
        s_meta.wsum[tid >> 5] = lsum0;
        s_meta.wsum[8 + (tid >> 5)] = lsum1;
    }

    __syncthreads();
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[0][rslot] = acc0;
        sm.sr_a[1][rslot] = acc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            const uint32_t wsu = w_sums[mr];
            const uint32_t bias = 4096u << 10;
            const size_t ldo = size_t(logical_n_out);
            const uint32_t xsu0 = ((s_meta.wsum[0] + s_meta.wsum[1]) + (s_meta.wsum[2] + s_meta.wsum[3])) +
                                  ((s_meta.wsum[4] + s_meta.wsum[5]) + (s_meta.wsum[6] + s_meta.wsum[7]));
            const uint32_t xsu1 = ((s_meta.wsum[8] + s_meta.wsum[9]) + (s_meta.wsum[10] + s_meta.wsum[11])) +
                                  ((s_meta.wsum[12] + s_meta.wsum[13]) + (s_meta.wsum[14] + s_meta.wsum[15]));
            uint32_t dot0 = 0u, dot1 = 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot0 += sm.sr_a[0][k * 8 + tid];
                dot1 += sm.sr_a[1][k * 8 + tid];
            }
            const int32_t sd0 = int32_t(dot0 - (wsu << 7) - (xsu0 << 3) + bias);
            const int32_t sd1 = int32_t(dot1 - (wsu << 7) - (xsu1 << 3) + bias);
            y[size_t(mr)] = float(sd0) * (ws * xsc0);
            y[ldo + size_t(mr)] = float(sd1) * (ws * xsc1);
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave R18-B2 + Wave R20-2A: Full-width 128T Contig64 U4 PerHead128 multi-row decode (R in {4, 8, 16}, SX_STRIDE=512).
// Keeps LDS strictly == R * 512 * 4 B (8/16/32 KiB -> 4/4/2 CTA/CU on gfx1030),
// zero metadata in __shared__, scalar L1 loads for h_scale/h_bias, and 4-row sched_barrier slices
// so clang stays <= 64 VGPR (0 spill) while eliminating 2x wo weight rereads for rows in [9..16].
template <int THREADS, int R, int SX_STRIDE = 512>
__global__ void __launch_bounds__(THREADS, R == 16 ? 2 : 4)
imma_u4_c64_fw_perhead128_rN_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ h_scale,
                                    const int32_t* __restrict__ h_bias,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512);
    constexpr int kRowsPerCta = THREADS / 4;

    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;

    int b64, lane_off;
    if constexpr (THREADS == 256) {
        b64 = int(blockIdx.x);
        lane_off = tid;
    } else {
        const int b32 = int(blockIdx.x);
        b64 = b32 >> 1;
        lane_off = (b32 & 1) * 128 + tid;
    }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);

    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;

    __shared__ uint32_t smem[R * SX_STRIDE];
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) {
            smem[r * SX_STRIDE + i] = xr[i];
        }
    }
    __syncthreads();

    float acc_f[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc_f[r] = 0.0f;

    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int kt = 0; kt < k128; ++kt) {
        uint4 w_nxt;
        if (kt + 1 < k128) w_nxt = wp[size_t(kt + 1) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t wsu_g = 0u;
        auto accum_wsu = [&](uint32_t ww) {
            wsu_g = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
            wsu_g = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
        };
        accum_wsu(w_cur.x);
        accum_wsu(w_cur.y);
        accum_wsu(w_cur.z);
        accum_wsu(w_cur.w);
        const uint32_t wsu7 = wsu_g << 7;

        // Wave R19-B2b: Split R==8 into two 4-row halves separated by sched_barrier so
        // ROCm clang never overlaps 8 live dot[] + 8 h_scale/h_bias prefetches (>64 VGPR cliff).
        auto run_row4 = [&](int r0, float& f0, float& f1, float& f2, float& f3) {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            auto dp4_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu;
                const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                const uint32_t* xp = smem + r0 * SX_STRIDE + ko + off;
                d0 = __dp4a(lo, xp[0 * SX_STRIDE + 0], d0); d0 = __dp4a(hi, xp[0 * SX_STRIDE + 4], d0);
                d1 = __dp4a(lo, xp[1 * SX_STRIDE + 0], d1); d1 = __dp4a(hi, xp[1 * SX_STRIDE + 4], d1);
                d2 = __dp4a(lo, xp[2 * SX_STRIDE + 0], d2); d2 = __dp4a(hi, xp[2 * SX_STRIDE + 4], d2);
                d3 = __dp4a(lo, xp[3 * SX_STRIDE + 0], d3); d3 = __dp4a(hi, xp[3 * SX_STRIDE + 4], d3);
            };
            dp4_w(w_cur.x, 0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.y, 8);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.z, 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            dp4_w(w_cur.w, 24);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            auto fin1 = [&](int r, uint32_t dv, float& acc) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t h_off = uint32_t(ri * k128 + kt);
                const int32_t hb = ((k4 == 0) ? -1 : 0) & h_bias[h_off];
                const int32_t adj = int32_t(dv - wsu7) + hb;
                acc = fmaf(float(adj), h_scale[h_off], acc);
            };
            fin1(r0 + 0, d0, f0);
            fin1(r0 + 1, d1, f1);
            fin1(r0 + 2, d2, f2);
            fin1(r0 + 3, d3, f3);
        };
        run_row4(0, acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if constexpr (R >= 8) {
            run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if constexpr (R == 16) {
            run_row4(8, acc_f[8], acc_f[9], acc_f[10], acc_f[11]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            run_row4(12, acc_f[12], acc_f[13], acc_f[14], acc_f[15]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        w_cur = w_nxt;
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc_f[r] += __shfl_xor(acc_f[r], 1, 32);
        acc_f[r] += __shfl_xor(acc_f[r], 2, 32);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;
                }
            }
        }
    }
}
#endif

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!px.x_u32 || !px.h_scale || !px.h_bias || !y || !stream) return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const bool hip_nin_ok =
        (w.n_in == 1024 || w.n_in == 1280 || w.n_in == 1536 || w.n_in == 1792 || w.n_in == 2048) ||
        (w.n_in == 4096 && px.rows <= 8);
    if (px.n_in != w.n_in || !hip_nin_ok || px.rows < 1 || px.rows > 16) return false;
#else
    if (px.n_in != w.n_in || (w.n_in != 2048 && w.n_in != 4096) || px.rows < 1 || px.rows > 16) return false;
#endif
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in <= 2048) {
        if (px.rows <= 4) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
#endif
    const unsigned blocks8 = unsigned(n_pad >> 3);
#if defined(__MUSA_BUILD__)
    // Wave X99 (O-24): opt-in exact-R2 consumer for rows<=2 ([collapsed-switch]=1).
    // Precedes the IMMA/SLC/default branches below so the A/B isolates exactly the consumer
    // kernel; with the switch off every branch below is reached verbatim as before.
    if (imma_musa_gdn_wo_ph128_r2_enabled() && px.rows <= 2) {
        imma_u4_c64_perhead128_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    // Wave X138 (O-24): opt-in exact-R3 consumer for rows==3 ([collapsed-switch]=1).
    if (imma_musa_gdn_wo_ph128_r3_enabled() && px.rows == 3) {
        imma_u4_c64_perhead128_256cta_rN_kernel<3><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    // Wave X43: native-IMMA PerHead128 (opt-in [collapsed-switch]=1, default OFF).
    if (imma_musa_wo_perhead128_imma_enabled()) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (px.rows <= 4) {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<4><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<8><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            imma_u4_c64_perhead128_souter_imma_n8_kernel<16><<<blocks16, 128, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
#endif
#if defined(__MUSA_BUILD__)
    if (imma_musa_wo_slc_direct_enabled()) {
        if (px.rows <= 4) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<4><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<8><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            imma_u4_c64_perhead128_256cta_slc_rN_kernel<16><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
    } else
#endif
    if (px.rows <= 4) {
        imma_u4_c64_perhead128_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else if (px.rows <= 8) {
        imma_u4_c64_perhead128_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    } else {
        imma_u4_c64_perhead128_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
    }
    return true;
}

#if defined(__MUSA_BUILD__)
// Wave X99 (O-24): Decoupled GDN-wo PerHead128 exact-R2 chain. The head32 producer stays
// bit-identical (FP32 gated output); a standalone quantize kernel packs it into the
// ImmaPerHead128X layout in the caller's decode scratch and the exact-R2 perhead128 consumer
// (early dispatch above) reads it. Any ineligibility returns false so the caller keeps the
// legacy row-quantized prequant path verbatim.
bool imma_u4_dense_decode_from_ph128_r2(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale) {
    if (!imma_musa_gdn_wo_ph128_r2_enabled()) return false;
    if (!w.base || w.asym_group != 0 || w.smooth_off != 0u || w.is_u3) return false;
    if (!x || !y || !stream || !x_scratch) return false;
    if (w.n_in != 4096 || rows < 1 || rows > 2) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_scratch) & 15u) != 0u) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out || n_pad < 1024 || n_pad > 4096) return false;
    const size_t bytes_needed = size_t(rows) * imma_ph128_row_bytes(w.n_in);
    if (x_scratch_bytes < bytes_needed) return false;
    ImmaPerHead128X px = imma_ph128_view_from_q8(x_scratch, w.n_in, rows);
    auto st = static_cast<cudaStream_t>(stream);
    imma_pack_fp32_4096_to_ph128_64cta_kernel<<<dim3(32u, unsigned(rows)), 128, 0, st>>>(
        x, const_cast<uint32_t*>(px.x_u32), const_cast<float*>(px.h_scale),
        const_cast<int32_t*>(px.h_bias));
    return imma_u4_dense_decode_perhead128(w, px, y, stream, out_scale);
}

// Wave X138 (O-24): Decoupled GDN-wo PerHead128 exact-R3 chain (rows == 3, reuses e->q8_:
// 3 * 4,352 = 13,056 B < 13,824 B Q8_1, leaving gdn_leap.hip untouched).
bool imma_u4_dense_decode_from_ph128_r3(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                        void* stream, void* x_scratch, size_t x_scratch_bytes,
                                        float out_scale) {
    if (!imma_musa_gdn_wo_ph128_r3_enabled()) return false;
    const auto* wm = &w;
    if (!wm->base || wm->asym_group != 0 || wm->smooth_off != 0u || wm->is_u3) return false;
    if (!x || !y || !stream || !x_scratch) return false;
    if (wm->n_in != 4096 || rows != 3) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_scratch) & 15u) != 0u) return false;
    const int n_pad = (wm->n_out_padded > 0) ? wm->n_out_padded : wm->n_out;
    if (!imma_u4_eligible_shape(wm->n_in, n_pad) || n_pad < wm->n_out || n_pad < 1024 || n_pad > 4096) return false;
    const size_t bytes_needed = 3u * imma_ph128_row_bytes(4096);
    if (x_scratch_bytes < bytes_needed) return false;
    ImmaPerHead128X px = imma_ph128_view_from_q8(x_scratch, wm->n_in, rows);
    auto st = static_cast<cudaStream_t>(stream);
    imma_pack_fp32_4096_to_ph128_64cta_kernel<<<dim3(32u, 3u), 128, 0, st>>>(
        x, const_cast<uint32_t*>(px.x_u32), const_cast<float*>(px.h_scale),
        const_cast<int32_t*>(px.h_bias));
    return imma_u4_dense_decode_perhead128(w, px, y, stream, out_scale);
}
#endif // defined(__MUSA_BUILD__)

// Wave X25-B1: Fail-closed toggle dispatching U4 dense decode rows in [9..16] to M=1 (<1, false, 2>, V=63 <= 64
// 8-CTA/Core, 0 weight amplification vs V=109 M=4 / V=79 M=2). Default ON (unset / "" / "1"); "0" disables.
static inline bool imma_musa_u4_dense_r16_m1_enabled() noexcept { return true; }

// Wave X25-B2: Fail-closed toggle enabling SLC-coalesced dim3(n_rb, blocks) CTA grid swizzle on
// U3_g256 rN<4> argmax & prequant for rows > 4 (co-schedules all n_rb row-blocks of each 50 KiB b64 weight
// tile inside 2 MiB SLC, collapsing 4x/2x HBM weight re-reads to ~1x with 0 VGPR/SMEM change). Default ON.
static inline bool imma_musa_u3_lmhead_slc_swizzle_enabled() noexcept { return true; }

// Wave X26-A1: Fail-closed toggle dispatching U3_g256 rows>=3 prequant dense logits to 2-Cluster
// imma_u3_g256_dense_r4_2c_prequant_kernel (V<=62 vs legacy rN_prequant<4> V=114 1-Cluster, 0-ULP). Default ON.
static inline bool imma_musa_u3_r4_2c_prequant_enabled() noexcept { return true; }

// Wave X33-D: Fail-closed toggle dispatching rows in {8, 16} U3_g256 lm_head argmax to the single-pass
// 8-row 64-col 2-Cluster kernel (V=56, 0-__shfl, 0-PRIV, 0-ULP; halves weight reads & waves vs split4). Default ON.
static inline bool imma_musa_u3_lmhead_r8_64col_enabled() noexcept { return true; }

// Wave X34-A1: Fail-closed toggle dispatching rows in [9..16] U4 dense decode to the 4-Cluster
// s-outer kernel (V=46/48 <= 48 vs direct<1,false,2> V=63, -39% MIR, -57% MOV, 0-ULP). Default ON.
static inline bool imma_musa_u4_dense_souter_enabled() noexcept { return true; }

// Wave X38-2: Fail-closed opt-in toggle for 128-lane SMEM-B s-outer U4 dense decode (rows in [9..16]).
// Default OFF: live S80 mp_21 microbench falsified both accuracy (rows 0..7 bad=73728, rows 8..15 bad=0)
// and speed (12288x2048 r16 orig souter 93.84 us vs smemb 131.33 us, +37.5% slower).
static inline bool imma_musa_u4_dense_souter_smemb_enabled() noexcept { return false; }

// Wave X40-2c: Fail-closed mode toggle dispatching U4 dense rows in [3..8] to the proven 4-Cluster
// s-outer kernel (<1, true/false>, V<=48, 0-shfl, 0-barrier, 0-PRIV, 0-ULP).
//   - unset / "" / "1" -> 1: cover n_pad > 4096 (fixes wqkv_gate 12288 & wq 8192 rows=3..8 cliff)
//   - "0"              -> 0: disabled (fallback to legacy 256CTA / direct_decode)
//   - "2"              -> 2: cover all n_pad >= 64 (for S80 A/B across all dense matrices)
static inline int imma_musa_u4_dense_r8_souter_mode() noexcept { return 1; }

#if defined(__MUSA_BUILD__)
static inline bool imma_u4_try_r8_souter_dispatch(const uint4* w_u4,
                                                  const float* w_scales,
                                                  const uint32_t* w_sums,
                                                  const ImmaCompactX& cx,
                                                  float* y,
                                                  int n_in, int n_out, int n_pad,
                                                  float out_scale,
                                                  cudaStream_t st) noexcept {
    const int mode = imma_musa_u4_dense_r8_souter_mode();
    if (mode <= 0 || cx.rows < 3 || cx.rows > 8) return false;
    if (((n_pad & 15) != 0) || ((n_in & 127) != 0)) return false;
    if (mode == 1 && n_pad <= 4096) return false;
    if (mode == 2 && n_pad < 64) return false;
    const int blocks_r8 = n_pad >> 4;
    if (cx.rows == 8) {
        imma_u4_c64_souter_decode_n8_kernel<1, true><<<blocks_r8, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, n_in, n_out, cx.rows, out_scale);
    } else {
        imma_u4_c64_souter_decode_n8_kernel<1, false><<<blocks_r8, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, n_in, n_out, cx.rows, out_scale);
    }
    return true;
}
#endif


bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    if (!w.base || w.asym_group != 0 || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave I: Zero-LUT U3_g256 dense decode (lm_head 505.9 us @ 392.6 GB/s, wqkv_gate fallback, rows 1..32).
    if (w.is_u3) {
        if (w.n_in != 2048 || !imma_u3_eligible_shape(w.n_in, n_pad)) return false;
        const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
        const int blocks = n_pad / 64;
        if (cx.rows == 1) {
            imma_u3_g256_dense_r1_prequant_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, out_scale);
        } else if (cx.rows == 2) {
            imma_u3_g256_dense_rN_prequant_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows >= 5 && cx.rows <= 8 && imma_musa_u3_dense_r8_logits_enabled()) {
            imma_u3_g256_dense_r8_16row_logits_kernel<<<dim3(unsigned((n_pad + 15) / 16), unsigned((cx.rows + 7) / 8)), 256, 0, st>>>(
                w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
            if (imma_musa_u3_r4_2c_prequant_enabled()) {
                imma_u3_g256_dense_r4_2c_prequant_kernel<true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            } else {
                imma_u3_g256_dense_rN_prequant_kernel<4, true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            }
        } else {
            if (imma_musa_u3_r4_2c_prequant_enabled()) {
                imma_u3_g256_dense_r4_2c_prequant_kernel<false><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            } else {
                imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }

    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);

#if defined(__MUSA_BUILD__)
    if (imma_u4_try_r8_souter_dispatch(w_u4, w_scales, w_sums, cx, y, w.n_in, w.n_out, n_pad, out_scale, st)) {
        return true;
    }
#endif
    constexpr bool dense_256cta_on = true;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool dense_256cta_r4_n512 = true;
#else
    constexpr bool dense_256cta_r4_n512 = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int dense_pq256_npad_max = 4608;
#else
    constexpr int dense_pq256_npad_max = 4096;
#endif
    const bool n_in_ok = ((w.n_in & 1023) == 0) || (dense_256cta_r4_n512 && cx.rows >= 3 && cx.rows <= 4 && w.n_in >= 512 && ((w.n_in & 511) == 0));
#if defined(__MUSA_BUILD__)
    const bool n_pad_ok = (n_pad <= 4096 || (cx.rows >= 3 && n_pad <= 16384));
#else
    const bool n_pad_ok = (n_pad <= dense_pq256_npad_max);
#endif
    if (dense_256cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad_ok && n_in_ok) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_256cta_rN_kernel<2><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool u4_pq256_fs_on = true;
#else
            constexpr bool u4_pq256_fs_on = false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            constexpr bool u4_pq256_fs_opt = true;
#else
            constexpr bool u4_pq256_fs_opt = false;
#endif
            constexpr int u4_pq256_fs_unroll = 0;
            constexpr int u4_pq256_fs_r4t = 0;
            if (u4_pq256_fs_opt && u4_pq256_fs_on && w.n_in <= 2048 && ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                if (u4_pq256_fs_r4t == 2 && w.n_in >= 1024 && ((w.n_in & 1023) == 0)) {
                    imma_u4_c64_prequant_256t_r4_fs_r4t_kp8_kernel<<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (u4_pq256_fs_r4t == 1) {
                    imma_u4_c64_prequant_128t_r4_fs_r4t_kernel<<<blocks8, 128, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (w.n_in == 2048 && u4_pq256_fs_unroll == 1) {
                    imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel<1><<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else if (w.n_in == 2048 && u4_pq256_fs_unroll == 2) {
                    imma_u4_c64_prequant_256cta_r4_fullsmem_opt_u2048_kernel<2><<<blocks8, 256, 0, st>>>(
                        w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                } else {
                    constexpr bool u4_pq256_v1536 = false;
                    if (u4_pq256_v1536 && w.n_in == 1536) {
                        imma_u4_c64_prequant_256cta_r4_fullsmem_opt_v1536_kernel<<<blocks8, 256, 0, st>>>(
                            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                    } else {
                        constexpr bool u4_pq256_pf_meta = false;
                        constexpr bool u4_pq256_epi32 = false;
                        constexpr bool u4_pq256_mt = false;
                        if (u4_pq256_pf_meta) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_pfmeta_kernel<<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else if (u4_pq256_epi32) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel<true><<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else if (u4_pq256_mt && ((n_pad & 15) == 0)) {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_mt_kernel<<<(blocks8 + 1u) / 2u, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        } else {
                            imma_u4_c64_prequant_256cta_r4_fullsmem_opt_kernel<<<blocks8, 256, 0, st>>>(
                                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
                        }
                    }
                }
            } else if (u4_pq256_fs_on && w.n_in <= 2048 && ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                imma_u4_c64_prequant_256cta_r4_fullsmem_kernel<<<blocks8, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_prequant_256cta_rN_kernel<4><<<blocks8, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            imma_u4_c64_prequant_256cta_rN_kernel<8><<<blocks8, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }
    if (dense_256cta_on && imma_musa_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 16384 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_rN_kernel<16><<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const int wo_r16_mode = imma_rocm_wo_r16_mode();
    if (wo_r16_mode == 1 && cx.rows >= 9 && cx.rows <= 16 &&
        w.n_in <= 2048 && n_pad >= 1024 && n_pad <= 4096 && ((n_pad & 31) == 0)) {
        // Wave R20-2A: Single-launch R=16 (grid.y=1, 32 KiB LDS) eliminates 2x wo weight rereads.
        const dim3 grid(unsigned(n_pad / 32), 1u);
        imma_u4_c64_fw_rN_kernel<128, true, 16, 512><<<grid, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    if (wo_r16_mode == 2 && cx.rows >= 9 && cx.rows <= 16 &&
        w.n_in <= 2048 && n_pad >= 2048 && n_pad <= 4096 && ((n_pad & 63) == 0)) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((cx.rows + 3) / 4));
        imma_u4_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    if (dense_256cta_on && imma_rocm_dense_256cta_r16_enabled() &&
        cx.rows >= 9 && cx.rows <= 16 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 511) == 0) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
        const unsigned blocks8 = unsigned(n_pad >> 3);
        imma_u4_c64_prequant_256cta_r16_kernel<<<blocks8, 256, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
#endif
    constexpr bool dense_128cta_on = true;
    if (dense_128cta_on && cx.rows >= 1 && cx.rows <= 8 && n_pad >= 1024 && n_pad <= 4096 &&
        ((w.n_in & 1023) == 0)) {
        const unsigned blocks16 = unsigned(n_pad >> 4);
        if (cx.rows <= 2) {
            imma_u4_c64_prequant_128cta_rN_kernel<2><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (cx.rows <= 4) {
            imma_u4_c64_prequant_128cta_rN_kernel<4><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_prequant_128cta_rN_kernel<8><<<blocks16, 256, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave F2/F5.1/H3: For massive vocab projections (lm_head: n_pad >= 32768) at rows==1,
    // Native IMMA Tensor Core (3880x128T) hits 406.5 GB/s (99.7% of 407.75 GB/s S80 roof, 625.6 us)!
    // Smaller matrices at rows in {1, 2} use Full-Width 256T/128T Contig64 __dp4a + 4-lane shfl;
    // rows >= 3 uses Native IMMA Tensor Core.
    if (cx.rows == 1) {
        const bool use_sx = (w.n_in <= 4096);
#if defined(__MUSA_BUILD__)
        if (n_pad >= 32768 && use_sx) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<n_pad / 64, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            return true;
        }
#endif
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<256, true><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<256, false><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<128, true><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<128, false><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        }
        return true;
    }
    if (cx.rows == 2) {
        const bool use_sx = (w.n_in <= 4096);
        if (n_pad >= 2048) {
            const int blocks = n_pad / 64;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<256, true, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, false, 2><<<blocks, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 32;
            if (use_sx) {
                imma_u4_c64_fw_rN_kernel<128, true, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<128, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
        return true;
    }

#if defined(__MUSA_BUILD__)
    // Wave X38-2: 4-Cluster coalesced LDG.128 SMEM-B s-outer U4 dense decode for rows in [9..16] (0-ULP).
    if (cx.rows >= 9 && cx.rows <= 16 && (n_pad & 15) == 0 && (w.n_in & 127) == 0 &&
        ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u) && imma_musa_u4_dense_souter_smemb_enabled()) {
        const int blocks_smemb = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u4_c64_souter_smemb_decode_n8_kernel<2, true><<<blocks_smemb, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_souter_smemb_decode_n8_kernel<2, false><<<blocks_smemb, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave X34-A1: 4-Cluster (V=46/48) s-outer U4 dense decode for rows in [9..16] (-39% MIR, -57% MOV, 0-ULP).
    if (cx.rows > 8 && cx.rows < 17 && (n_pad & 15) == 0 && imma_musa_u4_dense_souter_enabled()) {
        const int blocks_s = n_pad >> 4;
        if (cx.rows == 16) {
            imma_u4_c64_souter_decode_n8_kernel<2, true><<<blocks_s, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_souter_decode_n8_kernel<2, false><<<blocks_s, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
        return true;
    }

    // Wave X25-B1: For rows in [9..16], dispatch already-compiled M=1 (<1, false, 2>, V=63 <= 64 8-CTA/Core)
    // instead of M=4 (V=109) / M=2 (V=79) with 0 weight-read amplification and 2x..4x higher CTA occupancy.
    if (cx.rows >= 9 && cx.rows <= 16 && ((n_pad & 15) == 0) && imma_musa_u4_dense_r16_m1_enabled()) {
        const int blocks = n_pad / 16;
        imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }

    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;

    if (use_m4) {
        const int blocks = n_pad / 64;
        if (cx.rows == 1 && w.n_in <= 4096) {
            imma_u4_c64_direct_decode_kernel<4, true, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 1) {
            imma_u4_c64_direct_decode_kernel<4, false, 1><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 2) {
            imma_u4_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else if (n8 == 3) {
            imma_u4_c64_direct_decode_kernel<4, false, 3><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        } else {
            imma_u4_c64_direct_decode_kernel<4, false, 4><<<blocks, 128, 0, st>>>(
                w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
        }
    } else {
        if (use_m2) {
            const int blocks = n_pad / 32;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<2, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<2, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<2, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<2, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        } else {
            const int blocks = n_pad / 16;
            if (cx.rows == 1 && w.n_in <= 4096) {
                imma_u4_c64_direct_decode_kernel<1, true, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 1) {
                imma_u4_c64_direct_decode_kernel<1, false, 1><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 2) {
                imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else if (n8 == 3) {
                imma_u4_c64_direct_decode_kernel<1, false, 3><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            } else {
                imma_u4_c64_direct_decode_kernel<1, false, 4><<<blocks, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
            }
        }
    }
#else
    // Wave R7 (ROCm / 0-IMMA): Compact-LDS R=8/R=16 multi-row U4 dense decode (cuts 2x-4x weight rereads!).
    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                          y, w.n_in, w.n_out, n_pad, cx.rows, out_scale, st);
#endif
    // Wave K (Road 1): Fused U3_g256 lm_head + per-CTA 64-row online softmax argmax + 1-CTA final Likeliest
    // (zero 1 MiB logits write, zero 1 MiB likeliest read, -1 64-CTA node on GPU1 tail!).
    // Currently supports rows == 1 directly (single-token decode); rows > 1 loops safely or falls back.
    return true;
}

// Wave L5 S80 hardware A/B (14196 MiB): 3880-CTA repeated inline FP32 quant in lm_head
// added +0.23 ms/tok vs 1-CTA imma_quant_compact_u8 + SLC broadcast (52.87/53.22 vs 53.50/53.76 tok/s).
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept { return false; }

// Wave N3 (X-Ray Mine A): Default ON ([collapsed-switch]=0 to compare legacy 1-Cluster r8).
// Real S80 X-Ray proved 129-VGPR 1-Cluster r8 takes 4,744 us on B=8 (9.7x slower than BW!),
// whereas 2-Cluster r4 with grid.y=(rows+3)/4 runs ~1.1 ms (strictly 0-ULP bit-identical!).
// Wave CDM-9C1-v2: Single-pass 32-row/CTA Warp-Shuffle r8 U3 lm_head argmax (opt-in =1;
// S80 verified 0-ULP exact, 88 VGPR 1-Cluster -> slower than 64-VGPR 2-Cluster split4 by ~1.3ms).
static inline bool imma_musa_u3_lmhead_r8_32row_enabled() noexcept { return false; }

// Wave CDM-9C1: Single-pass 16-row/CTA r8 U3 lm_head argmax (opt-in =1; S80 verified slower than 32-row/split4).
static inline bool imma_musa_u3_lmhead_r8_16row_enabled() noexcept { return false; }

// Wave X20-D: Fail-closed opt-in toggle for 256-CTA prequantized R=16 kernel (n=16 wqkv_gate / dense).
// Default OFF (unset / "" / "0"); "1" enables; invalid values abort fail-closed.
static inline bool imma_musa_dense_256cta_r16_enabled() noexcept { return false; }

// Wave X19-C: Fail-closed opt-in toggle for single-pass 16-row/CTA U3_g256 dense logits kernel (FastDF2 head).
// S80 empirical result: 15,520 CTA x 64 barriers regressed FastDF2 head 2.662 -> 4.515 ms (+1.85 ms) vs
// rN_prequant<4> (64-col/CTA). Default OFF (unset / "" / "0"); "1" enables; invalid values abort.
static inline bool imma_musa_u3_dense_r8_logits_enabled() noexcept { return false; }

static inline bool imma_musa_u3_lmhead_r8_split4_enabled() noexcept { return true; }

// Wave X87: Default-OFF fail-closed toggle for 128-CTA persistent 1-wave U3_g256 lm_head argmax
// (4 CTA/MP x 32 MP = 128 sweet spot on mp_21, x_u32 loaded ONCE into SMEM, no wa_pf).
// Microbench proved rows==2: 903.81 -> 541.88 us (366.6 GB/s, 96.4% of 522.62 us bare DRAM ceiling!).
static inline bool imma_musa_u3_lmhead_persist128_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}

// Campaign 3: Default-OFF fail-closed toggle for Trunk R=3/4 fast-kernel paths
// (lm_head persist128 R=3/4). Zero impact on rows=1/2.
static inline bool imma_u4_musa_trunk_r34_fast_enabled() noexcept { return false; }

// Wave X88: Default-OFF fail-closed toggle for persistent 128-CTA lm_head r2 V2 (double sr0/sr1 -> 2 barriers/tile instead of 4!):
//   0 = off (use legacy or PERSIST128 v1)
//   1 = single sr[256] (S=5204 B, avoids 6228 B occupancy cliff) + MAX_ONLY, grid=96
//   2 = single sr[256] (S=5204 B, avoids 6228 B occupancy cliff) + MAX_ONLY, grid=128 (matches 541.88 us microbench!)
static inline int imma_musa_u3_lmhead_persist128_v2_mode() noexcept { return 0; }

// Wave X88b: Keep raw SMEM strictly 5,184 B (ELF 5,204 B, matching microbench 541.88 us; 6,228 B fell off occupancy cliff -> 945 us!).
template <bool MAX_ONLY>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r2_persist128_v2_argmax_kernel(const uint4* __restrict__ w_u4,
                                                  const uint2* __restrict__ w_meta,
                                                  const uint32_t* __restrict__ x_u32,
                                                  const float* __restrict__ x_scales,
                                                  float* __restrict__ bmax,
                                                  int32_t* __restrict__ bidx,
                                                  float* __restrict__ bsum,
                                                  int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr0[256];    // 1,024 B -> total raw 5,184 B (ELF 5,204 B, strictly same wave as 541.88 us!)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    sx[512 + tid] = x_u32[512 + tid];
    sx[768 + tid] = x_u32[768 + tid];
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr0[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v0 = ((sr0[tid] + sr0[tid + 1]) + (sr0[tid + 2] + sr0[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v0)) {
                if constexpr (MAX_ONLY) {
                    if (v0 > bm0 || (v0 == bm0 && row < bi0)) { bm0 = v0; bi0 = row; }
                } else {
                    if (v0 > bm0 || (v0 == bm0 && row < bi0)) {
                        bs0 = (bm0 > -INFINITY && bm0 > v0 - 20.0f) ? (bs0 * u3_exp(bm0 - v0) + 1.0f) : 1.0f;
                        bm0 = v0; bi0 = row;
                    } else if (v0 > bm0 - 20.0f) {
                        bs0 += u3_exp(v0 - bm0);
                    }
                }
            }
        }
        __syncthreads();
        sr0[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v1 = ((sr0[tid] + sr0[tid + 1]) + (sr0[tid + 2] + sr0[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v1)) {
                if constexpr (MAX_ONLY) {
                    if (v1 > bm1 || (v1 == bm1 && row < bi1)) { bm1 = v1; bi1 = row; }
                } else {
                    if (v1 > bm1 || (v1 == bm1 && row < bi1)) {
                        bs1 = (bm1 > -INFINITY && bm1 > v1 - 20.0f) ? (bs1 * u3_exp(bm1 - v1) + 1.0f) : 1.0f;
                        bm1 = v1; bi1 = row;
                    } else if (v1 > bm1 - 20.0f) {
                        bs1 += u3_exp(v1 - bm1);
                    }
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = MAX_ONLY ? 1.0f : bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = MAX_ONLY ? 1.0f : bs1;
    }
    __syncthreads();
    if (tid < 2) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            if constexpr (MAX_ONLY) {
                const float m1 = s_bm[base + j];
                const int32_t i1 = s_bi[base + j];
                if (m1 > m || (m1 == m && i1 < at)) { m = m1; at = i1; }
            } else {
                u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
            }
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = MAX_ONLY ? 1.0f : s;
    }
}

// Wave X87: Persistent 128-CTA x 256T U3_g256 r2 argmax (V~49, S~5204 B, 0-atomic, 0-shfl, has_bar=true).
// Strictly NO wa_pf (microbench proved wa_pf +13.6 us slower and 110V). Reuses dead sx[] for 64->1 online reduce.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r2_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B (2 rows x 512 u32)
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr[256];     // 1,024 B (total raw ~5,184 B, 5 CTA/MP >= 4 on mp_21)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    sx[512 + tid] = x_u32[512 + tid];
    sx[768 + tid] = x_u32[768 + tid];
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
    }
    // Reuse dead sx[0..1023] for exact 64->1 online argmax reduction (0 extra SMEM!).
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = bs1;
    }
    __syncthreads();
    if (tid < 2) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Campaign 3: Standalone O-24 R=3/4 persistent 128-CTA x 256T U3_g256 argmax (grid=(128, 2)).
// blockIdx.y selects row-pair [2*y, 2*y+1] -> preserves 5,184 B SMEM and ~48-49V, 0-atomic, 0-shfl, priv=0.
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r34_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                                const uint2* __restrict__ w_meta,
                                                const uint32_t* __restrict__ x_u32,
                                                const float* __restrict__ x_scales,
                                                float* __restrict__ bmax,
                                                int32_t* __restrict__ bidx,
                                                float* __restrict__ bsum,
                                                int num_blocks, int n_out, int rows, float out_scale) {
    const int r_base = int(blockIdx.y) * 2;
    if (r_base >= rows) return;
    const bool has_r1 = (r_base + 1) < rows;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[1024]; // 4,096 B (2 rows x 512 u32)
    __shared__ uint32_t sxs[16];  // 64 B
    __shared__ float sr[256];     // 1,024 B (total raw ~5,184 B)
    const uint32_t* x0 = x_u32 + size_t(r_base) * 512u;
    sx[tid]       = x0[tid];
    sx[256 + tid] = x0[256 + tid];
    if (has_r1) {
        const uint32_t* x1 = x_u32 + size_t(r_base + 1) * 512u;
        sx[512 + tid] = x1[tid];
        sx[768 + tid] = x1[256 + tid];
    } else {
        sx[512 + tid] = 0x80808080u;
        sx[768 + tid] = 0x80808080u;
    }
    __syncthreads();
    if (tid < 16) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = sx + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[r_base] * out_scale;
    const float sc1 = has_r1 ? (x_scales[r_base + 1] * out_scale) : 0.0f;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<2, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<2, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 2, a0, a1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<2, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 2, a0, a1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
                a0 = 0u;
                a1 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (has_r1 && row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 128);
    float* s_bs = reinterpret_cast<float*>(sx + 256);
    if (k4 == 0) {
        s_bm[r]      = bm0; s_bi[r]      = bi0; s_bs[r]      = bs0;
        s_bm[64 + r] = bm1; s_bi[64 + r] = bi1; s_bs[64 + r] = bs1;
    }
    __syncthreads();
    if (tid < 2 && (r_base + tid) < rows) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(r_base + tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Campaign 3 (T56): 1-pass R=3 persistent 128-CTA x 256T U3_g256 argmax (grid=(128, 1)).
// Stages 3 rows x 256 u32 per K-half in sx[768] (3,072 B) + sxs[24] (96 B) + sr[256] (1,024 B)
// = 4,192 B raw SMEM (ELF 4,212 B, strictly below 5,204 B cliff). Reads U3 weights ONCE.
__device__ __forceinline__ void u3_dp12_u4_r3_smem(uint32_t w0, uint32_t w1, uint32_t w2,
                                                   const uint32_t* __restrict__ sx, int xoff,
                                                   uint32_t& a0, uint32_t& a1, uint32_t& a2) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p = sx + xoff + off;
        a0 = __dp4a(ka, p[0], a0);
        a0 = __dp4a(kb, p[1], a0);
        a1 = __dp4a(ka, p[256], a1);
        a1 = __dp4a(kb, p[257], a1);
        a2 = __dp4a(ka, p[512], a2);
        a2 = __dp4a(kb, p[513], a2);
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w0));
#endif
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w1));
#endif
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(w2));
#endif
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r3_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[768]; // 3,072 B (3 rows x 256 u32 per K-half)
    __shared__ uint32_t sxs[24]; //    96 B (3 rows x 8 group sums)
    __shared__ float sr[256];    // 1,024 B (total raw 4,192 B)
    if (tid < 24) {
        const int ri = tid >> 3, g8 = tid & 7;
        uint32_t s = 0u;
        const uint32_t* p = x_u32 + ri * 512 + g8 * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) {
#if defined(__MUSA_ARCH__)
            s = __dp4a(__ldg(p + j), 0x01010101u, s);
#else
            s = __dp4a(p[j], 0x01010101u, s);
#endif
        }
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    const float sc1 = x_scales[1] * out_scale;
    const float sc2 = x_scales[2] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;
    float bm1 = -INFINITY, bs1 = 0.0f;
    int32_t bi1 = n_out;
    float bm2 = -INFINITY, bs2 = 0.0f;
    int32_t bi2 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            const int koff = g * 256;
#if defined(__MUSA_ARCH__)
            sx[tid]       = __ldg(x_u32 + koff + tid);
            sx[256 + tid] = __ldg(x_u32 + 512 + koff + tid);
            sx[512 + tid] = __ldg(x_u32 + 1024 + koff + tid);
#else
            sx[tid]       = x_u32[koff + tid];
            sx[256 + tid] = x_u32[512 + koff + tid];
            sx[512 + tid] = x_u32[1024 + koff + tid];
#endif
            __syncthreads();
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u;
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
                const int xoff = k4 * 64 + c * 32;
#if defined(__MUSA_ARCH__)
                uint4 a = __ldg(wp);
                uint4 b = __ldg(wp + 256u);
                u3_dp12_u4_r3_smem(a.x, a.y, a.z, sx, xoff + 0, a0, a1, a2);
                asm volatile("" ::: "memory");
                uint4 cv = __ldg(wp + 512u);
#else
                uint4 a = wp[0];
                uint4 b = wp[256u];
                u3_dp12_u4_r3_smem(a.x, a.y, a.z, sx, xoff + 0, a0, a1, a2);
                asm volatile("" ::: "memory");
                uint4 cv = wp[512u];
#endif
                u3_dp12_u4_r3_smem(a.w, b.x, b.y, sx, xoff + 8, a0, a1, a2);
                asm volatile("" ::: "memory");
                u3_dp12_u4_r3_smem(b.z, b.w, cv.x, sx, xoff + 16, a0, a1, a2);
                asm volatile("" ::: "memory");
                u3_dp12_u4_r3_smem(cv.y, cv.z, cv.w, sx, xoff + 24, a0, a1, a2);
                wp += 768u;
            }
            const int gidx = g * 4 + k4;
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
            acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[8 + gidx] * 7u + 256u * 896u)), sc, acc1);
            acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[16 + gidx] * 7u + 256u * 896u)), sc, acc2);
            __syncthreads();
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc1;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc1;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm1 || (v == bm1 && row < bi1)) {
                    bs1 = (bm1 > -INFINITY && bm1 > v - 20.0f) ? (bs1 * u3_exp(bm1 - v) + 1.0f) : 1.0f;
                    bm1 = v;
                    bi1 = row;
                } else if (v > bm1 - 20.0f) {
                    bs1 += u3_exp(v - bm1);
                }
            }
        }
        __syncthreads();
        sr[tid] = acc2;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc2;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm2 || (v == bm2 && row < bi2)) {
                    bs2 = (bm2 > -INFINITY && bm2 > v - 20.0f) ? (bs2 * u3_exp(bm2 - v) + 1.0f) : 1.0f;
                    bm2 = v;
                    bi2 = row;
                } else if (v > bm2 - 20.0f) {
                    bs2 += u3_exp(v - bm2);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 192);
    float* s_bs = reinterpret_cast<float*>(sx + 384);
    if (k4 == 0) {
        s_bm[r]       = bm0; s_bi[r]       = bi0; s_bs[r]       = bs0;
        s_bm[64 + r]  = bm1; s_bi[64 + r]  = bi1; s_bs[64 + r]  = bs1;
        s_bm[128 + r] = bm2; s_bi[128 + r] = bi2; s_bs[128 + r] = bs2;
    }
    __syncthreads();
    if (tid < 3) {
        const int base = tid * 64;
        float m = s_bm[base];
        int32_t at = s_bi[base];
        float s = s_bs[base];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[base + j], s_bi[base + j], s_bs[base + j]);
        }
        const size_t dst = size_t(tid) * size_t(gridDim.x) + size_t(blockIdx.x);
        bmax[dst] = m;
        bidx[dst] = at;
        bsum[dst] = s;
    }
}

// Wave X87: Persistent 128-CTA x 256T U3_g256 r1 argmax (for dr bi32k: 512 -> 128 CTAs, 3,104 B SMEM).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_persist128_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[512]; // 2,048 B
    __shared__ uint32_t sxs[8];  // 32 B
    __shared__ float sr[256];    // 1,024 B (total raw ~3,104 B)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    __syncthreads();
    if (tid < 8) {
        uint32_t s = 0u;
        const uint32_t* p = sx + tid * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float bm0 = -INFINITY, bs0 = 0.0f;
    int32_t bi0 = n_out;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f;
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<1, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 1, a0, d1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                a0 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (v > bm0 || (v == bm0 && row < bi0)) {
                    bs0 = (bm0 > -INFINITY && bm0 > v - 20.0f) ? (bs0 * u3_exp(bm0 - v) + 1.0f) : 1.0f;
                    bm0 = v;
                    bi0 = row;
                } else if (v > bm0 - 20.0f) {
                    bs0 += u3_exp(v - bm0);
                }
            }
        }
        __syncthreads();
    }
    float* s_bm = reinterpret_cast<float*>(sx);
    int32_t* s_bi = reinterpret_cast<int32_t*>(sx + 64);
    float* s_bs = reinterpret_cast<float*>(sx + 128);
    if (k4 == 0) {
        s_bm[r] = bm0;
        s_bi[r] = bi0;
        s_bs[r] = bs0;
    }
    __syncthreads();
    if (tid == 0) {
        float m = s_bm[0];
        int32_t at = s_bi[0];
        float s = s_bs[0];
#pragma unroll 1
        for (int j = 1; j < 64; ++j) {
            u3_merge_online_argmax(m, at, s, s_bm[j], s_bi[j], s_bs[j]);
        }
        bmax[blockIdx.x] = m;
        bidx[blockIdx.x] = at;
        bsum[blockIdx.x] = s;
    }
}

// Wave X96 (Campaign 3): Pure-scalar Top-4 helpers (0 local arrays -> priv==0, deterministic small-id tie-break).
__device__ __forceinline__ bool u3_top4_is_better(float v, int32_t id,
                                                  float best_v, int32_t best_id) {
    return (v > best_v) || (v == best_v && id < best_id);
}

__device__ __forceinline__ void u3_top4_insert_scalar(
    float& v0, int32_t& i0,
    float& v1, int32_t& i1,
    float& v2, int32_t& i2,
    float& v3, int32_t& i3,
    float v, int32_t id) {
    if (u3_top4_is_better(v, id, v3, i3)) {
        if (u3_top4_is_better(v, id, v0, i0)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = id;
        } else if (u3_top4_is_better(v, id, v1, i1)) {
            v3 = v2; i3 = i2;
            v2 = v1; i2 = i1;
            v1 = v;  i1 = id;
        } else if (u3_top4_is_better(v, id, v2, i2)) {
            v3 = v2; i3 = i2;
            v2 = v;  i2 = id;
        } else {
            v3 = v;  i3 = id;
        }
    }
}

// Wave X96 (Campaign 3): O-24 standalone single-pass persistent <=128-CTA x 256T U3_g256 r1 fused Argmax + Top-4
// (eliminates +1.2 ms second lm_head weight pass of imma_u3_lmhead_topk4_diag; 3,104 B SMEM, 0-shfl, 0-atomics, priv==0,
//  strict 0-ULP parity on top4[0] / out_likeliest->token vs imma_u3_g256_dense_r1_persist128_argmax_kernel).
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_persist128_top4_kernel(const uint4* __restrict__ w_u4,
                                             const uint2* __restrict__ w_meta,
                                             const uint32_t* __restrict__ x_u32,
                                             const float* __restrict__ x_scales,
                                             float* __restrict__ bmax4,
                                             int32_t* __restrict__ bidx4,
                                             float* __restrict__ bsum,
                                             int num_blocks, int n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r = tid >> 2;
    __shared__ uint32_t sx[512]; // 2,048 B
    __shared__ uint32_t sxs[8];  // 32 B
    __shared__ float sr[256];    // 1,024 B (total raw ~3,104 B, reused in epilogue for 0 extra SMEM)
    sx[tid]       = x_u32[tid];
    sx[256 + tid] = x_u32[256 + tid];
    __syncthreads();
    if (tid < 8) {
        uint32_t s = 0u;
        const uint32_t* p = sx + tid * 64;
#pragma unroll 1
        for (int j = 0; j < 64; ++j) s = __dp4a(p[j], 0x01010101u, s);
        sxs[tid] = s;
    }
    const float sc0 = x_scales[0] * out_scale;
    __syncthreads();

#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float v) { return herd::musa_math::expf_fast(v); };
#else
    auto u3_exp = [](float v) { return __expf(v); };
#endif

    float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
    int32_t ti0 = n_out, ti1 = n_out, ti2 = n_out, ti3 = n_out;
    float bs0 = 0.0f;

#pragma unroll 1
    for (int b64 = int(blockIdx.x); b64 < num_blocks; b64 += int(gridDim.x)) {
        const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        float acc0 = 0.0f;
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int g = step >> 1, c = step & 1, gidx = g * 4 + k4;
            const int xoff = gidx * 64 + c * 32;
#if defined(__MUSA_ARCH__)
            uint4 a = __ldg(wp);
            uint4 b = __ldg(wp + 256u);
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = __ldg(wp + 512u);
#else
            uint4 a = wp[0];
            uint4 b = wp[256u];
            u3_dp12_u4_rN<1, 512, false>(a.x, a.y, a.z, sx, xoff + 0, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            uint4 cv = wp[512u];
#endif
            u3_dp12_u4_rN<1, 512, false>(a.w, b.x, b.y, sx, xoff + 8, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(b.z, b.w, cv.x, sx, xoff + 16, 1, a0, d1, d2, d3);
            asm volatile("" ::: "memory");
            u3_dp12_u4_rN<1, 512, false>(cv.y, cv.z, cv.w, sx, xoff + 24, 1, a0, d1, d2, d3);
            wp += 768u;
            if (c == 1) {
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                const uint32_t wsu8 = (m >> 16) << 8;
                acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc0);
                a0 = 0u;
            }
        }
        sr[tid] = acc0;
        __syncthreads();
        if (k4 == 0) {
            const float v = ((sr[tid] + sr[tid + 1]) + (sr[tid + 2] + sr[tid + 3])) * sc0;
            const int32_t row = b64 * 64 + r;
            if (row < n_out && !isnan(v)) {
                if (u3_top4_is_better(v, row, tv0, ti0)) {
                    bs0 = (tv0 > -INFINITY && tv0 > v - 20.0f) ? (bs0 * u3_exp(tv0 - v) + 1.0f) : 1.0f;
                    tv3 = tv2; ti3 = ti2;
                    tv2 = tv1; ti2 = ti1;
                    tv1 = tv0; ti1 = ti0;
                    tv0 = v;   ti0 = row;
                } else {
                    if (v > tv0 - 20.0f) {
                        bs0 += u3_exp(v - tv0);
                    }
                    if (u3_top4_is_better(v, row, tv3, ti3)) {
                        if (u3_top4_is_better(v, row, tv1, ti1)) {
                            tv3 = tv2; ti3 = ti2;
                            tv2 = tv1; ti2 = ti1;
                            tv1 = v;   ti1 = row;
                        } else if (u3_top4_is_better(v, row, tv2, ti2)) {
                            tv3 = tv2; ti3 = ti2;
                            tv2 = v;   ti2 = row;
                        } else {
                            tv3 = v;   ti3 = row;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // 0-shfl epilogue reusing sx[512] (1,024 B floats + 1,024 B int32s) and sr[0..63] (256 B).
    float* s_tv = reinterpret_cast<float*>(sx);
    int32_t* s_ti = reinterpret_cast<int32_t*>(sx + 256);
    float* s_bs = sr;
    if (k4 == 0) {
        const int base4 = r * 4;
        s_tv[base4 + 0] = tv0; s_tv[base4 + 1] = tv1; s_tv[base4 + 2] = tv2; s_tv[base4 + 3] = tv3;
        s_ti[base4 + 0] = ti0; s_ti[base4 + 1] = ti1; s_ti[base4 + 2] = ti2; s_ti[base4 + 3] = ti3;
        s_bs[r] = bs0;
    }
    __syncthreads();
#pragma unroll 1
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int a4 = tid * 4;
            const int b4 = (tid + stride) * 4;
            float v0 = s_tv[a4 + 0], v1 = s_tv[a4 + 1], v2 = s_tv[a4 + 2], v3 = s_tv[a4 + 3];
            int32_t i0 = s_ti[a4 + 0], i1 = s_ti[a4 + 1], i2 = s_ti[a4 + 2], i3 = s_ti[a4 + 3];
            float m = v0;
            int32_t at = i0;
            float s = s_bs[tid];
            const float ov0 = s_tv[b4 + 0], ov1 = s_tv[b4 + 1], ov2 = s_tv[b4 + 2], ov3 = s_tv[b4 + 3];
            const int32_t oi0 = s_ti[b4 + 0], oi1 = s_ti[b4 + 1], oi2 = s_ti[b4 + 2], oi3 = s_ti[b4 + 3];
            u3_merge_online_argmax(m, at, s, ov0, oi0, s_bs[tid + stride]);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov0, oi0);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov1, oi1);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov2, oi2);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov3, oi3);
            s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
            s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
            s_bs[tid] = s;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int out4 = int(blockIdx.x) * 4;
        bmax4[out4 + 0] = s_tv[0]; bmax4[out4 + 1] = s_tv[1]; bmax4[out4 + 2] = s_tv[2]; bmax4[out4 + 3] = s_tv[3];
        bidx4[out4 + 0] = s_ti[0]; bidx4[out4 + 1] = s_ti[1]; bidx4[out4 + 2] = s_ti[2]; bidx4[out4 + 3] = s_ti[3];
        bsum[blockIdx.x] = s_bs[0];
    }
}

// Wave X96 (Campaign 3): O-24 standalone 64-thread 0-shfl final reduction across <=128 CTAs
// (2,304 B SMEM, priv==0, atom==0, .has_barrier==true; writes both U3LikeliestOut and out_top4[0..3]).
__global__ void __launch_bounds__(64, 1)
imma_u3_argmax_top4_final_kernel(const float* __restrict__ bmax4,
                                 const int32_t* __restrict__ bidx4,
                                 const float* __restrict__ bsum,
                                 int num_blocks, int n_vocab,
                                 U3LikeliestOut* __restrict__ out_likeliest,
                                 int32_t* __restrict__ out_top4,
                                 const int32_t* __restrict__ remap) {
    const int tid = int(threadIdx.x);
    __shared__ float s_tv[64 * 4];    // 1,024 B
    __shared__ int32_t s_ti[64 * 4];  // 1,024 B
    __shared__ float s_bs[64];        // 256 B (total 2,304 B)

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    int32_t i0 = n_vocab, i1 = n_vocab, i2 = n_vocab, i3 = n_vocab;
    float m = -INFINITY, s = 0.0f;
    int32_t at = n_vocab;

#pragma unroll 1
    for (int b = tid; b < num_blocks; b += 64) {
        const int b4 = b * 4;
        const float cv0 = bmax4[b4 + 0], cv1 = bmax4[b4 + 1], cv2 = bmax4[b4 + 2], cv3 = bmax4[b4 + 3];
        const int32_t ci0 = bidx4[b4 + 0], ci1 = bidx4[b4 + 1], ci2 = bidx4[b4 + 2], ci3 = bidx4[b4 + 3];
        u3_merge_online_argmax(m, at, s, cv0, ci0, bsum[b]);
        if (!isnan(cv0)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv0, ci0);
        if (!isnan(cv1)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv1, ci1);
        if (!isnan(cv2)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv2, ci2);
        if (!isnan(cv3)) u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, cv3, ci3);
    }

    const int a4 = tid * 4;
    s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
    s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
    s_bs[tid] = s;
    __syncthreads();

#pragma unroll 1
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int b4 = (tid + stride) * 4;
            const float ov0 = s_tv[b4 + 0], ov1 = s_tv[b4 + 1], ov2 = s_tv[b4 + 2], ov3 = s_tv[b4 + 3];
            const int32_t oi0 = s_ti[b4 + 0], oi1 = s_ti[b4 + 1], oi2 = s_ti[b4 + 2], oi3 = s_ti[b4 + 3];
            u3_merge_online_argmax(m, at, s, ov0, oi0, s_bs[tid + stride]);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov0, oi0);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov1, oi1);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov2, oi2);
            u3_top4_insert_scalar(v0, i0, v1, i1, v2, i2, v3, i3, ov3, oi3);
            s_tv[a4 + 0] = v0; s_tv[a4 + 1] = v1; s_tv[a4 + 2] = v2; s_tv[a4 + 3] = v3;
            s_ti[a4 + 0] = i0; s_ti[a4 + 1] = i1; s_ti[a4 + 2] = i2; s_ti[a4 + 3] = i3;
            s_bs[tid] = s;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int32_t r0 = (i0 >= 0 && i0 < n_vocab) ? i0 : 0;
        const int32_t r1 = (i1 >= 0 && i1 < n_vocab) ? i1 : 0;
        const int32_t r2 = (i2 >= 0 && i2 < n_vocab) ? i2 : 0;
        const int32_t r3 = (i3 >= 0 && i3 < n_vocab) ? i3 : 0;
        const int32_t t0 = (remap != nullptr) ? remap[r0] : r0;
        if (out_likeliest != nullptr) {
            out_likeliest->token = t0;
            out_likeliest->prob = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
        if (out_top4 != nullptr) {
            out_top4[0] = t0;
            out_top4[1] = (remap != nullptr) ? remap[r1] : r1;
            out_top4[2] = (remap != nullptr) ? remap[r2] : r2;
            out_top4[3] = (remap != nullptr) ? remap[r3] : r3;
        }
    }
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override,
                           const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || !out_likeliest || !scratch || !stream) return false;
    // Wave X18-A + Wave R5-B: rows in [1..16]; rows in [9..16] use 2-pass r8_argmax (grid.y=2, 2x weights instead of 4x).
    if (rows < 1 || rows > 16 || w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;

    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;
    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    // Wave L5: Inline FP32 -> U8 quantization inside U3 lm_head argmax for n_in <= 4096 && rows <= 4
    // (eliminates standalone imma_quant_compact_u8 kernel launch & CompactX DRAM roundtrip!).
    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;

    auto* lm_out = static_cast<U3LikeliestOut*>(out_likeliest);

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else if (rows == 3) {
            imma_u3_g256_dense_rN_argmax_kernel<3, true><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;

        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, x_need, stream, &cx)) return false;

        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        int final_blocks = blocks;
        const int persist128_v2 = imma_musa_u3_lmhead_persist128_v2_mode();
        if (rows == 1) {
            if (persist128_v2 == 0 && blocks >= 128 && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r1_persist128_argmax_kernel<<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else {
                imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
            }
        } else if (rows == 2) {
            if (blocks >= 128 && persist128_v2 == 2) {
                final_blocks = 128;
                imma_u3_g256_dense_r2_persist128_v2_argmax_kernel<true><<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else if (blocks >= 128 && persist128_v2 == 1) {
                final_blocks = 96;
                imma_u3_g256_dense_r2_persist128_v2_argmax_kernel<true><<<96u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else if (blocks >= 128 && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r2_persist128_argmax_kernel<<<128u, 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
            } else {
                imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
            }
        } else {
            bool launched_r8_fast = false;
            if (rows == 3 && blocks >= 128 &&
                imma_u4_musa_trunk_r34_fast_enabled() && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r3_persist128_argmax_kernel<<<dim3(128u, 1u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, out_scale);
                launched_r8_fast = true;
            } else if (rows == 4 && blocks >= 128 &&
                imma_u4_musa_trunk_r34_fast_enabled() && imma_musa_u3_lmhead_persist128_enabled()) {
                final_blocks = 128;
                imma_u3_g256_dense_r34_persist128_argmax_kernel<<<dim3(128u, 2u), 256, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                launched_r8_fast = true;
            }
            if (rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_32row_enabled()) {
                const int blocks32 = (eff_n_out + 31) / 32;
                const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
                const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
                uint8_t* r8_sb = nullptr;
                if (x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
                    r8_sb = static_cast<uint8_t*>(scratch) + x_need;
                } else {
                    int dev_lm = 0;
                    if (bm32 + bi32 + bs32 <= kU3R8_16RowScratchBytes &&
                        cudaGetDevice(&dev_lm) == cudaSuccess) {
                        r8_sb = imma_u3_r8_16row_scratch(dev_lm, st);
                    }
                }
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm32);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm32 + bi32);
                    imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks32, eff_n_out, rows, out_scale);
                    final_blocks = blocks32;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast && rows >= 5 && rows <= 8 && imma_musa_u3_lmhead_r8_16row_enabled()) {
                const int blocks16 = (eff_n_out + 15) / 16;
                const size_t bm16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                const size_t bi16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(int32_t));
                const size_t bs16 = imma_u4_align16(size_t(rows) * size_t(blocks16) * sizeof(float));
                int dev_lm = 0;
                uint8_t* r8_sb = (bm16 + bi16 + bs16 <= kU3R8_16RowScratchBytes &&
                                  cudaGetDevice(&dev_lm) == cudaSuccess)
                    ? imma_u3_r8_16row_scratch(dev_lm, st) : nullptr;
                if (r8_sb) {
                    d_bmax = reinterpret_cast<float*>(r8_sb);
                    d_bidx = reinterpret_cast<int32_t*>(r8_sb + bm16);
                    d_bsum = reinterpret_cast<float*>(r8_sb + bm16 + bi16);
                    imma_u3_g256_dense_r8_16row_argmax_kernel<<<dim3(unsigned(blocks16), 1u), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks16, eff_n_out, rows, out_scale);
                    final_blocks = blocks16;
                    launched_r8_fast = true;
                }
            }
            if (!launched_r8_fast && rows >= 8 && rows <= 16 && (rows & 7) == 0 &&
                imma_musa_u3_lmhead_r8_64col_enabled()) {
                if (imma_musa_u3_lmhead_slc_swizzle_enabled()) {
                    imma_u3_g256_dense_r8_64col_argmax_kernel<true><<<dim3(unsigned(rows / 8), unsigned(blocks)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else {
                    imma_u3_g256_dense_r8_64col_argmax_kernel<false><<<dim3(unsigned(blocks), unsigned(rows / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
                final_blocks = blocks;
                launched_r8_fast = true;
            }
            if (!launched_r8_fast) {
                if (rows == 3) {
                    imma_u3_g256_dense_rN_argmax_kernel<3><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
                        w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                } else if (rows <= 4 || (rows <= 8 && imma_musa_u3_lmhead_r8_split4_enabled())) {
                    if (rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
                        imma_u3_g256_dense_rN_argmax_kernel<4, false, true><<<dim3(unsigned((rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(
                            w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                            d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                    } else {
                        imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                            w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                            d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                    }
                } else {
                    imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
                }
            }
        }
        imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, final_blocks, eff_n_out, lm_out, draft_vocab_remap);
        return true;
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, lm_out, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_topk4_diag(const ImmaU4DenseMeta& w, const float* x, int32_t* out_top4_dev,
                               void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                               int logical_n_out_override,
                               const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || !out_top4_dev || !scratch || !stream) return false;
    if (w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;
    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;
    const size_t b_m = imma_u4_align16(size_t(blocks) * 4u * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(blocks) * 4u * sizeof(int32_t));
    if (b_m + b_i > scratch_bytes) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* d_bmax4 = reinterpret_cast<float*>(base);
    auto* d_bidx4 = reinterpret_cast<int32_t*>(base + b_m);
    imma_u3_g256_dense_r1_inline_f32_topk4_diag_kernel<<<unsigned(blocks), 256, 0, st>>>(
        w_u4, w_meta, x, d_bmax4, d_bidx4, eff_n_out, out_scale);
    imma_u3_topk4_final_diag_kernel<<<1u, 1u, 0, st>>>(
        d_bmax4, d_bidx4, blocks * 4, eff_n_out, out_top4_dev, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_argmax_top4(const ImmaU4DenseMeta& w, const float* x,
                                void* out_likeliest, int32_t* out_top4_dev,
                                void* scratch, size_t scratch_bytes, void* stream,
                                float out_scale, int logical_n_out_override,
                                const int32_t* draft_vocab_remap) {
    if (!w.base || !w.is_u3 || !x || (!out_likeliest && !out_top4_dev) || !scratch || !stream) return false;
    if (w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    if (eff_n_out < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u3_eligible_shape(w.n_in, n_pad) || n_pad < w.n_out) return false;
    const int blocks = (eff_n_out + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;

    const int final_blocks = (blocks < 128) ? blocks : 128;
    const size_t x_need = imma_compact_x_bytes(w.n_in, 1);
    const size_t b_m4 = imma_u4_align16(size_t(final_blocks) * 4u * sizeof(float));
    const size_t b_i4 = imma_u4_align16(size_t(final_blocks) * 4u * sizeof(int32_t));
    const size_t b_s  = imma_u4_align16(size_t(final_blocks) * sizeof(float));
    if (x_need == 0 || x_need + b_m4 + b_i4 + b_s > scratch_bytes) return false;

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, nullptr, w.n_in, 1, scratch, x_need, stream, &cx)) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    auto* base = static_cast<uint8_t*>(scratch) + x_need;
    auto* d_bmax4 = reinterpret_cast<float*>(base);
    auto* d_bidx4 = reinterpret_cast<int32_t*>(base + b_m4);
    auto* d_bsum  = reinterpret_cast<float*>(base + b_m4 + b_i4);
    auto* lm_out = static_cast<U3LikeliestOut*>(out_likeliest);

    imma_u3_g256_dense_r1_persist128_top4_kernel<<<unsigned(final_blocks), 256, 0, st>>>(
        w_u4, w_meta, cx.x_u32, cx.x_scales,
        d_bmax4, d_bidx4, d_bsum, blocks, eff_n_out, out_scale);
    imma_u3_argmax_top4_final_kernel<<<1u, 64u, 0, st>>>(
        d_bmax4, d_bidx4, d_bsum, final_blocks, eff_n_out, lm_out, out_top4_dev, draft_vocab_remap);
    return true;
}

bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale,
                                         U3SplitPartial* peer_partial,
                                         uint32_t* local_seq_tx,
                                         volatile uint32_t* peer_flag) {
    if (!w_half.base || !w_half.is_u3 || !cx.x_u32 || !cx.x_scales || !out_partial || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_half.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_half.n_out_padded > 0) ? w_half.n_out_padded : w_half.n_out;
    if (num_blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_half.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_half.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else if (rows == 3) {
        imma_u3_g256_dense_rN_argmax_range_kernel<3><<<dim3(unsigned(num_blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    if (peer_partial && local_seq_tx && peer_flag) {
        imma_u3_argmax_partial_and_bar2_push_kernel<<<1u, 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
            out_partial, peer_partial, local_seq_tx, peer_flag);
    } else {
        imma_u3_argmax_partial_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
            d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, out_partial);
    }
    return true;
}

bool imma_u3_lmhead_argmax_half_merge_peer(const ImmaU4DenseMeta& w_full, const ImmaCompactX& cx, int rows,
                                           int block_start, int num_blocks, int logical_n_out,
                                           volatile uint32_t* my_flag, uint32_t* local_seq_rx,
                                           const U3SplitPartial* peer_partial, void* out_likeliest,
                                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (!w_full.base || !w_full.is_u3 || !cx.x_u32 || !cx.x_scales ||
        !my_flag || !local_seq_rx || !peer_partial || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w_full.n_in != 2048 || block_start < 0 || num_blocks < 1 || logical_n_out < 1) return false;
    const int n_pad = (w_full.n_out_padded > 0) ? w_full.n_out_padded : w_full.n_out;
    if ((block_start + num_blocks) * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(num_blocks) * sizeof(float));
    if (b_m + b_i + b_s > scratch_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch);
    float* d_bmax = reinterpret_cast<float*>(base);
    int32_t* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    float* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

    const auto* wb = static_cast<const uint8_t*>(w_full.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb) + size_t(block_start) * 12u * 256u;
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_full.scales_off) + size_t(block_start) * 256u;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<unsigned(num_blocks), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, logical_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_argmax_range_kernel<2><<<dim3(unsigned(num_blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else if (rows == 3) {
        imma_u3_g256_dense_rN_argmax_range_kernel<3><<<dim3(unsigned(num_blocks), unsigned((rows + 2) / 3)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(unsigned(num_blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum,
            block_start, num_blocks, logical_n_out, rows, out_scale);
    }
    imma_u3_argmax_final_merge_peer_kernel<<<1u, 512u, 0, st>>>(
        d_bmax, d_bidx, d_bsum, num_blocks, logical_n_out, rows,
        my_flag, local_seq_rx, peer_partial, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}

bool imma_u3_lmhead_block_reduce_launch(const ImmaU4DenseMeta& w_local, const float* x_local,
                                        int rows, int local_eff, float out_scale,
                                        void* scratch, size_t scratch_bytes, void* stream,
                                        float** out_bmax, int32_t** out_bidx, float** out_bsum,
                                        int* out_blocks) noexcept {
    if (!w_local.base || !w_local.is_u3 || !x_local || !scratch || !stream ||
        !out_bmax || !out_bidx || !out_bsum || !out_blocks) {
        return false;
    }
    // Wave R5-B: support rows in [1..16] (Sym-TP2 B=8 --batch-mtp 16-row verify);
    // rows in [9..16] use 2-pass imma_u3_g256_dense_r8_argmax_kernel (grid.y=(rows+7)/8).
    if (rows < 1 || rows > 16 || w_local.n_in != 2048) return false;
    if (local_eff < 1 || local_eff > w_local.n_out) return false;
    const int n_pad = (w_local.n_out_padded > 0) ? w_local.n_out_padded : w_local.n_out;
    const int blocks = (local_eff + 63) / 64;
    if (blocks < 1 || blocks * 64 > n_pad) return false;

    const size_t b_m = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const size_t b_i = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(int32_t));
    const size_t b_s = imma_u4_align16(size_t(rows) * size_t(blocks) * sizeof(float));
    const auto* wb = static_cast<const uint8_t*>(w_local.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w_local.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    const bool use_inline_quant =
        imma_musa_u3_lmhead_inline_quant_enabled() && (w_local.n_in <= 4096) && (rows <= 4);

    float* d_bmax = nullptr;
    int32_t* d_bidx = nullptr;
    float* d_bsum = nullptr;
    int out_blk = blocks;

    if (use_inline_quant) {
        if (b_m + b_i + b_s > scratch_bytes) return false;
        auto* base = static_cast<uint8_t*>(scratch);
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                w_u4, w_meta, x_local, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else if (rows == 3) {
            imma_u3_g256_dense_rN_argmax_kernel<3, true><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                w_u4, w_meta, x_local, nullptr, nullptr,
                d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
        }
    } else {
        const size_t x_need = imma_compact_x_bytes(w_local.n_in, rows);
        if (x_need == 0 || x_need + b_m + b_i + b_s > scratch_bytes) return false;
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x_local, nullptr, w_local.n_in, rows, scratch, x_need, stream, &cx)) return false;
        auto* base = static_cast<uint8_t*>(scratch) + x_need;
        d_bmax = reinterpret_cast<float*>(base);
        d_bidx = reinterpret_cast<int32_t*>(base + b_m);
        d_bsum = reinterpret_cast<float*>(base + b_m + b_i);

        bool launched_32row = false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (rows >= 5 && rows <= 16) {
            const int blocks32 = (local_eff + 31) / 32;
            const size_t bm32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
            const size_t bi32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(int32_t));
            const size_t bs32 = imma_u4_align16(size_t(rows) * size_t(blocks32) * sizeof(float));
            if (rows <= 8) {
                if (blocks32 >= 1 && blocks32 * 32 <= n_pad &&
                    x_need + bm32 + bi32 + bs32 <= scratch_bytes) {
                    d_bmax = reinterpret_cast<float*>(base);
                    d_bidx = reinterpret_cast<int32_t*>(base + bm32);
                    d_bsum = reinterpret_cast<float*>(base + bm32 + bi32);
                    imma_u3_g256_dense_r8_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales,
                        d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
                    out_blk = blocks32;
                    launched_32row = true;
                }
            } else {
                const size_t gsums_b = imma_u4_align16(size_t(rows) * 8u * sizeof(uint32_t));
                if (blocks32 >= 1 && blocks32 * 32 <= n_pad &&
                    x_need + gsums_b + bm32 + bi32 + bs32 <= scratch_bytes &&
                    ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u)) {
                    auto* d_xgsums = reinterpret_cast<uint32_t*>(base);
                    auto* b32_base = base + gsums_b;
                    d_bmax = reinterpret_cast<float*>(b32_base);
                    d_bidx = reinterpret_cast<int32_t*>(b32_base + bm32);
                    d_bsum = reinterpret_cast<float*>(b32_base + bm32 + bi32);
                    imma_u3_precompute_x_gsums_kernel<<<unsigned(rows), 256u, 0, st>>>(
                        cx.x_u32, d_xgsums, rows);
                    imma_u3_g256_dense_r16_32row_argmax_kernel<<<dim3(unsigned(blocks32), 1u), 256u, 0, st>>>(
                        w_u4, w_meta, cx.x_u32, cx.x_scales, d_xgsums,
                        d_bmax, d_bidx, d_bsum, blocks32, local_eff, rows, out_scale);
                    out_blk = blocks32;
                    launched_32row = true;
                }
            }
        } else if (rows >= 2 && rows <= 4 && w_local.n_in == 2048) {
            launched_32row = imma_u3_try_launch_r4_32row_argmax(
                w_u4, w_meta, cx, base, x_need, scratch_bytes,
                local_eff, n_pad, rows, out_scale, st,
                d_bmax, d_bidx, d_bsum, out_blk);
        }
#endif
        if (!launched_32row) {
            if (rows == 1) {
                imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256u, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, local_eff, out_scale);
            } else if (rows == 2) {
                imma_u3_g256_dense_rN_argmax_kernel<2, false><<<dim3(unsigned(blocks), 1u), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else if (rows == 3) {
                imma_u3_g256_dense_rN_argmax_kernel<3, false><<<dim3(unsigned(blocks), unsigned((rows + 2) / 3)), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else if (rows <= 8) {
                imma_u3_g256_dense_rN_argmax_kernel<4, false><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256u, 0, st>>>(
                    w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            } else {
                imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256u, 0, st>>>(
                    w_u4, w_meta, cx.x_u32, cx.x_scales,
                    d_bmax, d_bidx, d_bsum, blocks, local_eff, rows, out_scale);
            }
        }
    }

    *out_bmax = d_bmax;
    *out_bidx = d_bidx;
    *out_bsum = d_bsum;
    *out_blocks = out_blk;
    return true;
}

bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq, float out_scale) {
    if (!w.base || (!x && !xq) || !y || !stream || !x_scratch || rows < 1 || rows > 32) return false;
    if (w.asym_group != 0) {
        if (!x) return false;
        const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);
        return imma_u4_asym_dense_decode(ad, x, y, rows, x_scratch, x_scratch_bytes, stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    const uint16_t* w_smooth =
        (w.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w.base) + w.smooth_off)
                             : nullptr;

    if (w.is_u3) {
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
        return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
    }

    // Wave F2: Inline 2 KiB K=512 FP32 quant for rows==1 (sh_down 512->2048 -> 1 launch instead of 2!).
    if (rows == 1 && !xq && x && w.smooth_off == 0u && w.n_in == 512 && n_pad >= 2048 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_fw256_inline_q512_r1_kernel<<<n_pad / 64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, y, w.n_out, out_scale);
        return true;
    }

    // Wave CDM-10B: 1-Launch 64-CTA x 128T Inline-Quant K=256 U4 Decode for half-width sh_down (rows in 1..4).
    if (rows >= 1 && rows <= 4 && !xq && x && w.smooth_off == 0u && w.n_in == 256 &&
        n_pad >= 1024 && (n_pad & 31) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        const unsigned blocks32 = unsigned(n_pad >> 5);
        if (rows == 1) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<1><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw128_inline_q256_rN_kernel<2><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw128_inline_q256_rN_kernel<4><<<blocks32, 128, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        }
        return true;
    }

    // Wave CDM-10A-1: 256-CTA 2-pass streaming inline FP32(K=4096) U4 decode for rows==2 (b.wo).
    // Opt-in default-OFF ("0"): S80 A/B showed 256x redundant quant broadcast (-4.91% b2_288 / -4.95% b2_1280 vs 2-CTA prequant).
    // Strictly fail-closed on invalid [collapsed-switch] values (only unset, "0", or "1" allowed).
    constexpr bool wo_256cta_inline = false;
    if (wo_256cta_inline && rows == 2 && !xq && x && w.smooth_off == 0u && w.n_in == 4096 &&
        n_pad >= 1024 && n_pad <= 4096 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_inline_quant_256cta_r2_kernel<false><<<unsigned(n_pad >> 3), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            x, nullptr, y, w.n_out, out_scale);
        return true;
    }

    static const int wo_preq_min_rows = herd::env_int("HERD_MUSA_WO_PREQ_MIN_ROWS", 2, 1, 5);
    // Wave H5/J1b: Inline FP32 (K=4096) 32x512T Split-K=2 U4 Decode for GDN ssm_out (rows in 1..4, 0 LMEM!).
    if (rows >= 1 && rows < wo_preq_min_rows && !xq && x && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 1024 &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_f32_4096_r4_sk4(w_u4, w_sc, w_su, x, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, x, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }

    // Wave X63 D2-3: Fail-closed opt-in toggle extending inline K=4096 Q8_1 -> SMEM sx[4*1024]
    // (imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4>, 18,432 B SMEM, 0-shfl, 0-atomic, 64 CTA @ n_pad=4096)
    // to rows in {3, 4} for S80 A/B without touching the falsified r8_souter mode=2 path (X40-2c).
    constexpr bool wo4096_r34_fast = false;
    // Wave F3/F5.1/G3: Inline 4.5 KiB/row K=4096 Q8_1 -> SMEM sx[R*1024] for rows in {1, 2}
    // Wave G3 upgrades n_pad >= 1024 to 32x512T Split-K=2 (16,384 threads: 48.70 -> 36.98 us!).
    // (rows >= 3 uses 1x fast_quant + Native IMMA Tensor Core by default; opt-in [collapsed-switch]=1 uses R=4 inline Q8_1.)
    if (rows >= 1 && rows <= (wo4096_r34_fast ? 4 : 2) && xq && w.smooth_off == 0u && w.n_in == 4096 && n_pad >= 64 &&
        ((reinterpret_cast<uintptr_t>(xq) & 3u) == 0u)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        const auto* xb = static_cast<const block_q8_1*>(xq);
        auto st = static_cast<cudaStream_t>(stream);
        if (rows >= 3) {
            imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4><<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
        } else if (n_pad >= 1024) {
            if (rows == 1) {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r1_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
            }
        } else if (rows == 1) {
            imma_u4_c64_fw256_inline_q81_4096_r1_kernel<<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, out_scale);
        } else {
            imma_u4_c64_fw256_inline_q81_4096_rN_kernel<2><<<n_pad / 64, 256, 0, st>>>(
                w_u4, w_sc, w_su, xb, y, w.n_out, rows, out_scale);
        }
        return true;
    }

#if defined(__MUSA_BUILD__)
    // Wave X99 (O-24): opt-in GDN-wo PerHead128 exact-R2 chain ([collapsed-switch]=1)
    // at this 4096 prequant site.
    // The is_u3/asym/inline branches above have already returned, so only FP32 rows>=preq-min
    // shapes arrive here; on any ineligibility the legacy imma_quant_compact_u8 path runs verbatim.
    if (imma_musa_gdn_wo_ph128_r2_enabled() && !xq && x && x_scratch && w.n_in == 4096 &&
        rows >= 1 && rows <= 2 && rows >= wo_preq_min_rows &&
        x_scratch_bytes >= size_t(rows) * imma_ph128_row_bytes(4096)) {
        if (imma_u4_dense_decode_from_ph128_r2(w, x, y, rows, stream, x_scratch, x_scratch_bytes, out_scale)) {
            return true;
        }
    }
#endif
#if defined(__MUSA_BUILD__)
    if (imma_musa_gdn_wo_ph128_r3_enabled() && rows == 3 && !xq && x && x_scratch &&
        w.n_in == 4096 && rows >= wo_preq_min_rows && x_scratch_bytes >= 13056u) {
        if (imma_u4_dense_decode_from_ph128_r3(w, x, y, rows, stream, x_scratch, x_scratch_bytes, out_scale)) {
            return true;
        }
    }
#endif
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(x, xq, w.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx, w_smooth)) return false;
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

#if defined(__MUSA_BUILD__)
// The general GDN probe also accepts padded projections. Check this narrower
// contract before advancing state and use the same test to launch WO.
static const ImmaU4DenseMeta* resolve_staged_gdn_wo_r2(const void* wo) noexcept {
    const auto* w = imma_lookup_u4_dense(wo);
    if (!w || !w->base || w->is_u3 || w->smooth_off || w->asym_group || w->n_in != 4096 ||
        w->n_out != 2048 || (w->n_out_padded && w->n_out_padded != 2048)) return nullptr;
    return w;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_has_staged_gdn_wo_r2(const void* wo) noexcept {
    return resolve_staged_gdn_wo_r2(wo) != nullptr;
}

// Only the two-token head32 provider may call this entry. Its raw output
// has no gate yet, so the scale-only inline fallback below is not valid.
extern "C" __attribute__((visibility("default"))) bool herd_imma_staged_gdn_wo_r2(
    const void* wo, float out_scale, const float* raw, const float* ss, const float* norm,
    const float* z, size_t z_stride, bool output_sigmoid, float* y, float eps,
    void* scratch, void* stream) noexcept {
    const auto* w = resolve_staged_gdn_wo_r2(wo);
    if (!w) return false;

    // The engine lends two native Q8_1 rows (>= 9216 B) on this stream.
    // The four RMS segments are in the separate projection buffer.
    auto* base = static_cast<uint8_t*>(scratch);
    auto* codes = reinterpret_cast<uint32_t*>(base);
    auto* scales = reinterpret_cast<float*>(base + 2 * 4096);
    auto* sums = reinterpret_cast<uint32_t*>(base + 2 * 4096 + imma_align16(2 * sizeof(float)));
    auto st = static_cast<cudaStream_t>(stream);
    staged_gdn_quant_r2_kernel<<<2, 512, 0, st>>>(
        raw, ss, norm, z, z_stride, output_sigmoid, eps, codes, scales, sums);
    const ImmaCompactX cx{codes, scales, sums, 4096, 2};
    return imma_u4_dense_decode_prequant(*w, cx, y, stream, out_scale);
}
#endif

// Wave CDM-7B + Wave CDM-10B: 1-CTA-per-row (256T) GDN Split-V inv_rms scale + CompactX U8 quantize
// (0 B LMEM, <=32 VGPR). Supports both full-width V_HEADS=32 (n_in=4096) & half-width V_HEADS=16 (n_in=2048).
template <bool APPLY_GATE = false, int V_HEADS = 32>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_gdn_scale_4096_kernel(const float* __restrict__ x_scaled,
                                         const float* __restrict__ ss,
                                         uint32_t* __restrict__ x_u32_out,
                                         float* __restrict__ x_scales,
                                         uint32_t* __restrict__ x_sums,
                                         float eps,
                                         const float* __restrict__ o_norm = nullptr,
                                         const float* __restrict__ z_base = nullptr,
                                         size_t z_row_stride = 0,
                                         bool output_sigmoid = false) {
    static_assert(V_HEADS == 32 || V_HEADS == 16);
    constexpr int kDim = V_HEADS * 128;
    constexpr int kU32 = kDim / 4;
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = (V_HEADS == 32) ? (tid >> 3) : (tid >> 4);
    const int lane = (V_HEADS == 32) ? (tid & 7) : (tid & 15);

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    const float4 ss4 = reinterpret_cast<const float4*>(ss)[r * V_HEADS + head];
    const float inv_rms = herd::musa_math::rsqrtf_fast(((ss4.x + ss4.y) + (ss4.z + ss4.w)) * (1.0f / 128.0f) + eps);

    const float4* x4 = reinterpret_cast<const float4*>(x_scaled + size_t(r) * size_t(kDim)) + head * 32;
    const float4 a0 = x4[lane];
    const float4 a1 = x4[(V_HEADS == 32 ? 8 : 16) + lane];
    float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (V_HEADS == 32) {
        a2 = x4[16 + lane];
        a3 = x4[24 + lane];
    }
    float4 y0, y1, y2, y3;
    if constexpr (APPLY_GATE) {
        const float4* on4 = reinterpret_cast<const float4*>(o_norm);
        const float4* z4 = reinterpret_cast<const float4*>(z_base + size_t(r) * z_row_stride) + head * 32;
        auto gate = [&](float zv) -> float {
            const float sg = herd::musa_math::sigmoidf_fast(zv);
            return output_sigmoid ? sg : (zv * sg);
        };
        auto apply4 = [&](float4 a, float4 on, float4 z) -> float4 {
            return {
                a.x * inv_rms * on.x * gate(z.x),
                a.y * inv_rms * on.y * gate(z.y),
                a.z * inv_rms * on.z * gate(z.z),
                a.w * inv_rms * on.w * gate(z.w)
            };
        };
        y0 = apply4(a0, on4[lane], z4[lane]);
        y1 = apply4(a1, on4[(V_HEADS == 32 ? 8 : 16) + lane], z4[(V_HEADS == 32 ? 8 : 16) + lane]);
        if constexpr (V_HEADS == 32) {
            y2 = apply4(a2, on4[16 + lane], z4[16 + lane]);
            y3 = apply4(a3, on4[24 + lane], z4[24 + lane]);
        }
    } else {
        y0 = {a0.x * inv_rms, a0.y * inv_rms, a0.z * inv_rms, a0.w * inv_rms};
        y1 = {a1.x * inv_rms, a1.y * inv_rms, a1.z * inv_rms, a1.w * inv_rms};
        if constexpr (V_HEADS == 32) {
            y2 = {a2.x * inv_rms, a2.y * inv_rms, a2.z * inv_rms, a2.w * inv_rms};
            y3 = {a3.x * inv_rms, a3.y * inv_rms, a3.z * inv_rms, a3.w * inv_rms};
        }
    }

    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    if constexpr (V_HEADS == 32) {
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y2.x), fabsf(y2.y)), fmaxf(fabsf(y2.z), fabsf(y2.w))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y3.x), fabsf(y3.y)), fmaxf(fabsf(y3.z), fabsf(y3.w))));
    }

    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * size_t(kU32) + head * 32;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[lane] = u4_pack4_u8(y0, inv, lsum);
        dst[(V_HEADS == 32 ? 8 : 16) + lane] = u4_pack4_u8(y1, inv, lsum);
        if constexpr (V_HEADS == 32) {
            dst[16 + lane] = u4_pack4_u8(y2, inv, lsum);
            dst[24 + lane] = u4_pack4_u8(y3, inv, lsum);
        }
    } else {
        dst[lane] = 0x80808080u;
        dst[(V_HEADS == 32 ? 8 : 16) + lane] = 0x80808080u;
        if constexpr (V_HEADS == 32) {
            dst[16 + lane] = 0x80808080u;
            dst[24 + lane] = 0x80808080u;
            lsum = 16u * 128u;
        } else {
            lsum = 8u * 128u;
        }
    }

    const uint32_t xsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

static uint8_t* imma_gdn_scale_cx_scratch(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 8) return nullptr;
    if (g_gdn_scale_cx_buf[dev]) return static_cast<uint8_t*>(g_gdn_scale_cx_buf[dev]);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, size_t(64) << 10) == cudaSuccess && p) {
        g_gdn_scale_cx_buf[dev] = p;
        return static_cast<uint8_t*>(p);
    }
    (void)cudaGetLastError();
    return nullptr;
}

bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale,
                                    const float* o_norm, const float* z_base,
                                    size_t z_row_stride, bool output_sigmoid) {
    if (!w.base || w.is_u3 || w.smooth_off != 0u || w.asym_group != 0 || !x_scaled || !ss || !y || !stream ||
        rows < 1 || rows > 8) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((w.n_in != 4096 && w.n_in != 2048) || n_pad < 1024 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(x_scaled) | reinterpret_cast<uintptr_t>(ss)) & 15u) != 0u) return false;
    auto st = static_cast<cudaStream_t>(stream);
    constexpr bool preq_128cta_on = true;
    int dev = 0;
    if ((preq_128cta_on || w.n_in == 2048) && cudaGetDevice(&dev) == cudaSuccess) {
        if (uint8_t* sb = imma_gdn_scale_cx_scratch(dev, st)) {
            const size_t codes_b = imma_align16(size_t(rows) * size_t(w.n_in));
            const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            if (w.n_in == 2048) {
                if (o_norm && z_base) {
                    imma_quant_compact_gdn_scale_4096_kernel<true, 16><<<unsigned(rows), 256, 0, st>>>(
                        x_scaled, ss, xu, xsc, xsu, eps, o_norm, z_base, z_row_stride, output_sigmoid);
                } else {
                    imma_quant_compact_gdn_scale_4096_kernel<false, 16><<<unsigned(rows), 256, 0, st>>>(
                        x_scaled, ss, xu, xsc, xsu, eps);
                }
            } else if (o_norm && z_base) {
                imma_quant_compact_gdn_scale_4096_kernel<true, 32><<<unsigned(rows), 256, 0, st>>>(
                    x_scaled, ss, xu, xsc, xsu, eps, o_norm, z_base, z_row_stride, output_sigmoid);
            } else {
                imma_quant_compact_gdn_scale_4096_kernel<false, 32><<<unsigned(rows), 256, 0, st>>>(
                    x_scaled, ss, xu, xsc, xsu, eps);
            }
            ImmaCompactX cx{xu, xsc, xsu, w.n_in, rows};
            if (imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale)) return true;
        }
    }
    if (w.n_in != 4096 || rows > 4) return false;
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    if (rows == 1) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, out_scale, eps);
    } else if (rows == 2) {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, out_scale, eps);
    } else {
        imma_u4_c64_fw512_sk2_inline_gdn_scale_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
            w_u4, w_sc, w_su, x_scaled, ss, y, w.n_out, rows, out_scale, eps);
    }
    return true;
}

bool imma_u4_dense_decode_from_hamax_r2(const ImmaU4DenseMeta& w, const float* x, const float* head_amax,
                                        float* y, int rows, void* stream, float out_scale) {
    if (!w.base || w.is_u3 || w.smooth_off != 0u || w.asym_group != 0 || !x || !head_amax || !y || !stream ||
        rows < 1 || rows > 2 || w.n_in != 4096) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (n_pad < 1024 || n_pad > 4096 || (n_pad & 7) != 0 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(head_amax)) & 15u) != 0u) return false;
    constexpr bool dense_256cta_on = true;
    if (!dense_256cta_on) return false;
    auto st = static_cast<cudaStream_t>(stream);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    uint8_t* sb = imma_gdn_scale_cx_scratch(dev, st);
    if (!sb) return false;
    const size_t codes_b = imma_align16(size_t(rows) * size_t(w.n_in));
    const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
    auto* xu = reinterpret_cast<uint32_t*>(sb);
    auto* xsc = reinterpret_cast<float*>(sb + codes_b);
    auto* pxsum = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);

    imma_quant_compact_u8_4096_from_hamax_64cta_kernel<<<dim3(32u, unsigned(rows)), 128, 0, st>>>(
        x, head_amax, xu, xsc, pxsum);

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    imma_u4_c64_prequant_256cta_pxsum_r2_kernel<<<unsigned(n_pad >> 3), 256, 0, st>>>(
        w_u4, w_scales, w_sums, xu, xsc, pxsum, y, w.n_in, w.n_out, rows, out_scale);
    return true;
}

// Wave J3: 1-CTA-per-row FP32 att*sigmoid(gate) -> CompactX U8 quantize for rows in 5..32 (0 B LMEM!).
// Bit-identical single-quantization parity with inline_mulsig_4096_r{1,2,4} (eliminates Q8_1 double-quant!)
// and feeds directly into Native IMMA Tensor Core imma_u4_dense_decode_prequant.
__global__ void __launch_bounds__(512, 2)
imma_quant_compact_mulsig_4096_kernel(const float* __restrict__ att,
                                      const float* __restrict__ qg,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[16];
    __shared__ uint32_t s_wsum[16];
    __shared__ U4Red256Smem s_red;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 4096u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 8192u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = u4_block_max_512_smem(am, s_red, s_wmax);
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 1024u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = u4_pack4_u8(y0, inv, lsum);
        dst[s0 + 32] = u4_pack4_u8(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }
    const uint32_t xsu = u4_block_sum_512_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_quant_compact_mulsig_2048_kernel(const float* __restrict__ att,
                                      const float* __restrict__ qg,
                                      uint32_t* __restrict__ x_u32_out,
                                      float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int head = tid >> 5; // 0..7
    const int lane = tid & 31; // 0..31

    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ U4Red128Smem s_red;

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 2048u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 4096u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};
    float am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));

    const float row_amax = u4_block_max_256_smem128(am, s_red, s_wmax);

    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 512u;
    const int s0 = head * 64 + lane;
    uint32_t lsum = 0u;
    if (row_amax > 0.0f) {
        dst[s0] = u4_pack4_u8(y0, inv, lsum);
        dst[s0 + 32] = u4_pack4_u8(y1, inv, lsum);
    } else {
        dst[s0] = 0x80808080u;
        dst[s0 + 32] = 0x80808080u;
        lsum = 8u * 128u;
    }

    const uint32_t xsu = u4_block_sum_256_smem128(lsum, s_red, s_wsum);
    if (tid == 0) {
        x_scales[r] = xsc;
        x_sums[r] = xsu;
    }
}

// Wave X113 (T104 / T99 Q2): 4-barrier occ4 DP4A mulsig_4096 prequant kernel (31V / 2208B, 0-ULP).
// Standalone kernel leaves imma_quant_compact_mulsig_4096_kernel untouched for static locks.
__global__ void __launch_bounds__(512, 4)
imma_quant_compact_mulsig_4096_x101_4bar_kernel(const float* __restrict__ att,
                                                const float* __restrict__ qg,
                                                uint32_t* __restrict__ x_u32_out,
                                                float* __restrict__ x_scales,
                                                uint32_t* __restrict__ x_sums) {
    constexpr int threads = 512;
    constexpr int groups = 16;
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned head = tid >> 5;
    const unsigned lane = tid & 31;

    alignas(16) __shared__ uint32_t work[threads];
    alignas(16) __shared__ uint32_t maxima[groups];
    alignas(16) __shared__ uint32_t subtotals[groups];

    auto sync = []() {
#if defined(__MUSA_ARCH__)
        __musa_syncthreads_lm();
#else
        __syncthreads();
#endif
    };
    auto magnitude = [](float v) {
        const uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
        return bits <= 0x7f800000u ? bits : 0u;
    };
    auto sig = [](float v) -> float { return herd::musa_math::sigmoidf_fast(v); };

    const float4* a4 = reinterpret_cast<const float4*>(att + size_t(r) * 4096u + size_t(head) * 256u);
    const float4* g4 = reinterpret_cast<const float4*>(qg + size_t(r) * 8192u + size_t(head) * 512u + 256u);
    const float4 av0 = a4[lane], av1 = a4[32 + lane];
    const float4 gv0 = g4[lane], gv1 = g4[32 + lane];
    const float4 y0 = {av0.x * sig(gv0.x), av0.y * sig(gv0.y), av0.z * sig(gv0.z), av0.w * sig(gv0.w)};
    const float4 y1 = {av1.x * sig(gv1.x), av1.y * sig(gv1.y), av1.z * sig(gv1.z), av1.w * sig(gv1.w)};

    uint32_t peak = max(max(magnitude(y0.x), magnitude(y0.y)), max(magnitude(y0.z), magnitude(y0.w)));
    peak = max(peak, max(max(magnitude(y1.x), magnitude(y1.y)), max(magnitude(y1.z), magnitude(y1.w))));
    work[tid] = peak;
    sync();
    if (tid < groups) {
        uint32_t part = 0u;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part = max(part, max(max(p[0], p[1]), max(p[2], p[3])));
        }
        maxima[tid] = part;
    }
    sync();
    uint32_t bits = 0u;
#pragma unroll
    for (int i = 0; i < groups; ++i) bits = max(bits, maxima[i]);
    const float amax = __uint_as_float(bits);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    uint32_t* dst = x_u32_out + size_t(r) * 1024u;
    const unsigned s0 = head * 64u + lane;
    uint32_t unused = 0u;
    const uint32_t w0 = (amax > 0.0f) ? u4_pack4_u8(y0, inv, unused) : 0x80808080u;
    const uint32_t w1 = (amax > 0.0f) ? u4_pack4_u8(y1, inv, unused) : 0x80808080u;
    dst[s0] = w0;
    dst[s0 + 32u] = w1;
    const uint32_t lsum = __dp4a(w0, 0x01010101u, __dp4a(w1, 0x01010101u, 0u));
    work[tid] = lsum;
    sync();
    if (tid < groups) {
        uint32_t part = 0u;
#pragma unroll
        for (int j = 0; j < threads / (4 * groups); ++j) {
            const uint32_t* p = work + 4 * (tid + groups * j);
            part += (p[0] + p[1]) + (p[2] + p[3]);
        }
        subtotals[tid] = part;
    }
    sync();
    if (tid == 0) {
        uint32_t total = 0u;
#pragma unroll
        for (int i = 0; i < groups; ++i) total += subtotals[i];
        x_scales[r] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        x_sums[r] = total;
    }
}

bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    if (!w.base || w.is_u3 || w.asym_group != 0 || !att || !qg || !y || !stream || rows < 1 || rows > 32) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if ((w.n_in != 4096 && w.n_in != 2048) || n_pad < 1024 || !imma_u4_eligible_shape(w.n_in, n_pad)) return false;
    if (((reinterpret_cast<uintptr_t>(att) | reinterpret_cast<uintptr_t>(qg)) & 15u) != 0u) return false;
    auto st = static_cast<cudaStream_t>(stream);
    if (w.n_in == 2048) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
        auto* sb = static_cast<uint8_t*>(x_scratch);
        auto* xu = reinterpret_cast<uint32_t*>(sb);
        auto* xsc = reinterpret_cast<float*>(sb + codes_b);
        auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
        imma_quant_compact_mulsig_2048_kernel<<<unsigned(rows), 256, 0, st>>>(att, qg, xu, xsc, xsu);
        ImmaCompactX cx{xu, xsc, xsu, 2048, rows};
        return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
    }
    constexpr int mulsig_128cta = 4;
    // Wave CDM-10A-3B: 256-CTA 2-pass streaming inline MulSig(4096) U4 decode for rows==2 (QSA b.wo).
    // Opt-in default-OFF ("0"): S80 A/B showed 256x redundant MulSig quant broadcast (-4.91% b2_288 / -4.95% b2_1280 vs 2-CTA prequant).
    // Strictly fail-closed on invalid [collapsed-switch] values (only unset, "0", or "1" allowed).
    constexpr bool mulsig_256cta_inline = false;
    if (mulsig_256cta_inline && rows == 2 && mulsig_128cta > 0 && n_pad <= 4096) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        imma_u4_c64_inline_quant_256cta_r2_kernel<true><<<unsigned(n_pad >> 3), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(wb),
            reinterpret_cast<const float*>(wb + w.scales_off),
            reinterpret_cast<const uint32_t*>(wb + w.wsums_off),
            att, qg, y, w.n_out, out_scale);
        return true;
    }
    if (rows <= 4 && !(mulsig_128cta > 0 && rows >= 2 && rows <= mulsig_128cta && x_scratch)) {
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_sc = reinterpret_cast<const float*>(wb + w.scales_off);
        const auto* w_su = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
        if (rows == 1) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r1_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, out_scale);
        } else if (rows == 2) {
            imma_u4_c64_fw512_sk2_inline_mulsig_4096_r2_kernel<<<n_pad / 32, 512, 0, st>>>(
                w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
        } else {
            if (!imma_launch_u4_mulsig_4096_r4_sk4(
                    w_u4, w_sc, w_su, att, qg, y, n_pad, w.n_out, rows, out_scale, st)) {
                imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(
                    w_u4, w_sc, w_su, att, qg, y, w.n_out, rows, out_scale);
            }
        }
        return true;
    }
    const size_t codes_b = imma_align16(size_t(rows) * 4096u);
    const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
    const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
    if (!x_scratch || codes_b + sc_b + su_b > x_scratch_bytes) return false;
    auto* sb = static_cast<uint8_t*>(x_scratch);
    auto* xu = reinterpret_cast<uint32_t*>(sb);
    auto* xsc = reinterpret_cast<float*>(sb + codes_b);
    auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
#if defined(__MUSA_BUILD__)
    constexpr bool mulsig_4096_x101_4bar = true;
#else
    constexpr bool mulsig_4096_x101_4bar = false;
#endif
    if (mulsig_4096_x101_4bar) {
        imma_quant_compact_mulsig_4096_x101_4bar_kernel<<<unsigned(rows), 512, 0, st>>>(att, qg, xu, xsc, xsu);
    } else {
        imma_quant_compact_mulsig_4096_kernel<<<unsigned(rows), 512, 0, st>>>(att, qg, xu, xsc, xsu);
    }
    ImmaCompactX cx{xu, xsc, xsu, 4096, rows};
    return imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale);
}

bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up,
                                   const float* x, const void* xq, float* h_buf,
                                   int rows, float clamp_limit,
                                   void* x_scratch, size_t x_scratch_bytes, void* stream,
                                   float gate_scale, float up_scale,
                                   const ImmaCompactX* prequant_x) {
    if (w_gate.asym_group != 0 || w_up.asym_group != 0) return false;
    if (!w_gate.base || !w_up.base || w_gate.is_u3 || w_up.is_u3 ||
        (!x && !xq && !prequant_x) || !h_buf || !stream) return false;
    if (rows < 1 || rows > 32 || w_gate.n_in != w_up.n_in || w_gate.n_out != w_up.n_out) return false;
    if (!imma_u4_eligible_shape(w_gate.n_in, w_gate.n_out)) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == w_gate.n_in && prequant_x->rows == rows) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(x, xq, w_gate.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    const auto* wg_u4 = reinterpret_cast<const uint4*>(gb);
    const auto* wg_sc = reinterpret_cast<const float*>(gb + w_gate.scales_off);
    const auto* wg_sum = reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off);
    const auto* wu_u4 = reinterpret_cast<const uint4*>(ub);
    const auto* wu_sc = reinterpret_cast<const float*>(ub + w_up.scales_off);
    const auto* wu_sum = reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off);

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rows == 1 && w_gate.n_in <= 4096) {
        imma_u4_shared_gu_swiglu_fw128_r1_kernel<<<w_gate.n_out / 32, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, clamp_limit, gate_scale, up_scale);
        return true;
    }

#if defined(__MUSA_BUILD__)
    const int blocks = w_gate.n_out / 16;
    const int n8 = (rows + 7) / 8;

    if (n8 == 1) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 1><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else if (n8 == 2) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 2><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else if (n8 == 3) {
        imma_u4_shared_gate_up_swiglu_kernel<false, 3><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    } else {
        imma_u4_shared_gate_up_swiglu_kernel<false, 4><<<blocks, 128, 0, st>>>(
            wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
    }
#else
    // Wave R7 RX 6800 (60 CU) cold-HBM calibration: narrow shared experts (n_out=512 -> 8 blocks_x)
    // suffer CU underfill under R=8 (17.85 vs 12.05 us); gate R=8 on w_gate.n_out >= 2048 (>= 64 blocks_x).
    if (rows >= 5 && w_gate.n_out >= 2048) {
        const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 7) / 8));
        if (w_gate.n_in <= 2048) {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 8><<<grid, 128, 0, st>>>(
                wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        } else {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<false, 8><<<grid, 128, 0, st>>>(
                wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        }
    } else {
        const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 3) / 4));
        if (w_gate.n_in <= 2048) {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 4><<<grid, 128, 0, st>>>(
                wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        } else {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<false, 4><<<grid, 128, 0, st>>>(
                wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum,
                cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        }
    }
#endif
    return true;
}

int imma_musa_moe_256_sh16_overlap_mode() noexcept { return 0; }

bool imma_musa_moe_256_sh16_overlap_enabled() noexcept {
    return imma_musa_moe_256_sh16_overlap_mode() > 0;
}

bool imma_launch_moe_shared_gu_r2(const ImmaU4SharedAppend& shared_append,
                                  const ImmaCompactX& cx, int rows, void* stream) noexcept {
    if (rows != 2 || !stream || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !shared_append.w_gate || !shared_append.w_up || !shared_append.sh_h_buf) return false;
    const ImmaU4DenseMeta& w_gate = *shared_append.w_gate;
    const ImmaU4DenseMeta& w_up = *shared_append.w_up;
    if (!w_gate.base || !w_up.base || w_gate.is_u3 || shared_append.w_up->is_u3) return false;
    if (w_gate.n_in != 2048 || w_up.n_in != 2048 || w_gate.n_out != w_up.n_out ||
        w_gate.n_out <= 0 || (w_gate.n_out & 31) != 0) return false;
    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    imma_u4_shared_gu_swiglu_fw128_r2_kernel<<<unsigned(w_gate.n_out / 32), 128, 0, st>>>(
        reinterpret_cast<const uint4*>(gb),
        reinterpret_cast<const float*>(gb + w_gate.scales_off),
        reinterpret_cast<const uint32_t*>(gb + w_gate.wsums_off),
        reinterpret_cast<const uint4*>(ub),
        reinterpret_cast<const float*>(ub + w_up.scales_off),
        reinterpret_cast<const uint32_t*>(ub + w_up.wsums_off),
        cx.x_u32, cx.x_scales, cx.x_sums, shared_append.sh_h_buf,
        w_gate.n_in, w_gate.n_out, shared_append.clamp_limit,
        shared_append.gate_scale, shared_append.up_scale);
    return true;
}

const void* imma_u4_shared_gu_r2_kernel_ptr() noexcept {
    return reinterpret_cast<const void*>(&imma_u4_shared_gu_swiglu_fw128_r2_kernel);
}

bool imma_launch_moe_shared_gu_only_r2(const ImmaU4SharedAppend& shared_append,
                                       const ImmaCompactX& cx, int rows, void* stream) noexcept {
    if (rows != 2 || !stream || !cx.x_u32 || !cx.x_scales || !cx.x_sums ||
        !shared_append.w_gate || !shared_append.w_up || !shared_append.sh_h_buf) return false;
    const ImmaU4DenseMeta& w_gate = *shared_append.w_gate;
    const ImmaU4DenseMeta& w_up = *shared_append.w_up;
    if (!w_gate.base || !w_up.base || w_gate.is_u3 || w_up.is_u3) return false;
    if (w_gate.n_in != 2048 || w_up.n_in != 2048 || w_gate.n_out != 512 || w_up.n_out != 512) return false;
    const auto* gb = static_cast<const uint8_t*>(w_gate.base);
    const auto* ub = static_cast<const uint8_t*>(w_up.base);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    imma_u4_shared_gu_only_r2_kernel<<<dim3(16u, 1u), 256, 0, st>>>(
        cx.x_u32, cx.x_scales, cx.x_sums, rows,
        gb, w_gate.scales_off, w_gate.wsums_off,
        ub, w_up.scales_off, w_up.wsums_off,
        shared_append.sh_h_buf, shared_append.clamp_limit,
        shared_append.gate_scale, shared_append.up_scale);
    return true;
}

const void* imma_u4_shared_gu_only_r2_kernel_ptr() noexcept {
    return reinterpret_cast<const void*>(&imma_u4_shared_gu_only_r2_kernel);
}

bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (!w.base || !x || !y || !scratch || !stream || rows < 1) return false;
    if (w.asym_group != 0) {
        const ImmaGrAsymLayout lay = imma_gr_asym_layout(w.n_in, w.n_out, w.asym_group);
        const ImmaGrAsymDesc ad = imma_gr_asym_make_desc(w.base, lay, 1.0f);
        return imma_u4_asym_dense_prefill(ad, x, y, rows, scratch, scratch_bytes, stream, out_scale);
    }
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (!imma_u4_eligible_shape(w.n_in, n_pad)) return false;

    if (w.is_u3) {
        if (w.n_in != 2048 || !imma_u3_eligible_shape(w.n_in, n_pad)) return false;
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, scratch_bytes, stream, &cx)) return false;
        const auto* wb = static_cast<const uint8_t*>(w.base);
        const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
        const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
        cudaStream_t st = static_cast<cudaStream_t>(stream);
        imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(n_pad / 64), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, rows, out_scale);
        return true;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w.wsums_off);
    const auto* w_smooth = (w.smooth_off != 0u) ? reinterpret_cast<const uint16_t*>(wb + w.smooth_off) : nullptr;

#if defined(__MUSA_BUILD__)
    const auto xl = make_u4_x_tiled_layout(w.n_in, rows);
    if (scratch_bytes < xl.total_bytes) return false;

    auto* sb = static_cast<uint8_t*>(scratch);
    auto* x_tiles = reinterpret_cast<uint4*>(sb);
    auto* x_scales = reinterpret_cast<float*>(sb + xl.scales_off);
    auto* x_sums = reinterpret_cast<uint32_t*>(sb + xl.sums_off);

    quantize_x_u4_perrow_tiled_kernel<false><<<xl.rows_pad8, 128, 0, st>>>(
        x, nullptr, x_tiles, x_scales, x_sums, w.n_in, rows, xl.k128, w_smooth);

    const dim3 pgrid((n_pad + 127) / 128, (rows + 127) / 128);
    imma_u4_dense_prefill_128x128_kernel<<<pgrid, 512, 0, st>>>(
        w_u4, w_scales, w_sums, x_tiles, x_scales, x_sums, y, w.n_in, w.n_out, n_pad, rows, xl.rows_pad8, out_scale);
#else
    ImmaCompactX cx{};
    const bool tile64 = rocm_u4_pf_tile64_enabled();
    if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, scratch_bytes, stream, &cx, w_smooth)) return false;
    if (tile64 && try_rocm_u4_pf_tile64(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                                       y, w.n_in, w.n_out, n_pad, rows, out_scale, st)) return true;
    const bool use_sx = (w.n_in <= 4096);
    if (rows == 1) {
        if (n_pad >= 2048) {
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<256, true><<<n_pad / 64, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<256, false><<<n_pad / 64, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        } else {
            if (use_sx) {
                imma_u4_c64_fw_r1_kernel<128, true><<<n_pad / 32, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            } else {
                imma_u4_c64_fw_r1_kernel<128, false><<<n_pad / 32, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, out_scale);
            }
        }
    } else {
        launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums,
                              y, w.n_in, w.n_out, n_pad, rows, out_scale, st);
    }
#endif
    return true;
}

bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info,
                        const void* const* d_slots_layer, const int32_t* d_ids,
                        const float* xn, float* h_buf, float* d_buf,
                        void* x_scratch, size_t x_scratch_bytes,
                        void* h_scratch, size_t h_scratch_bytes,
                        int n, int n_used, float clamp_limit, void* stream,
                        const ImmaCompactX* prequant_x,
                        const ImmaU4SharedAppend* shared_append,
                        const ImmaU4InlineRoute* inline_route,
                        const ImmaU4DownCombine* down_combine,
                        bool* out_combined,
                        const RocmRouteSlot* plan) {
    if (out_combined) *out_combined = false;
    if (!d_slots_layer || (!d_ids && !inline_route) || (!xn && !prequant_x) || !h_buf || !d_buf || !stream) return false;
    if (n < 1 || n > 31 || n_used < 1) return false;
    if (!imma_u4_eligible_shape(info.n_embd, info.n_ff) || !imma_u4_eligible_shape(info.n_ff, info.n_embd))
        return false;

    const int rr = n * n_used;
    const int sh_n_ff = (shared_append && shared_append->w_down) ? shared_append->w_down->n_in : info.n_ff;
    const bool sh_n_ff_valid = (sh_n_ff == info.n_ff) || (sh_n_ff == 256 && info.n_ff == 512);
    const bool append_sh =
        shared_append && shared_append->w_down && shared_append->w_down->base && sh_n_ff_valid &&
        (shared_append->gu_already_done ||
         (shared_append->w_gate && shared_append->w_up &&
          shared_append->w_gate->base && shared_append->w_up->base &&
          shared_append->w_gate->n_in == info.n_embd && shared_append->w_gate->n_out == sh_n_ff &&
          shared_append->w_up->n_in == info.n_embd && shared_append->w_up->n_out == sh_n_ff)) &&
        shared_append->sh_h_buf && shared_append->sh_out &&
        shared_append->w_down->n_in == sh_n_ff && shared_append->w_down->n_out == info.n_embd &&
        info.n_ff == 512 &&
        (((reinterpret_cast<uintptr_t>(h_buf) | reinterpret_cast<uintptr_t>(shared_append->sh_h_buf)) & 15u) == 0u);
    if (shared_append && !append_sh) return false;
    const bool sh_is_tp2_256 = append_sh && (sh_n_ff == 256);
    if (sh_is_tp2_256 && (info.is_u3 || (info.n_embd & 127) != 0)) return false;
    const bool run_sh_gu = append_sh && !shared_append->gu_already_done;

    const bool do_inline_route =
        inline_route && inline_route->rl && inline_route->d_ids && inline_route->d_wts &&
        inline_route->n_expert >= 8 && inline_route->n_expert <= 256 &&
        n_used == 8 && info.n_embd == 2048 && info.n_ff == 512;
    if (inline_route && !do_inline_route) return false;
    // Poka-Yoke: inline parity filtering is implemented strictly on the n==1 U4 SK2 GU kernel;
    // fail closed (return false -> caller falls back to standalone musa_route_top8 + parity_rank)
    // for U3, multi-row dedup (n >= 2), micro_mega, or zero_bar paths.
    const bool inline_has_parity = do_inline_route && (inline_route->parity_rank >= 0);
    if (inline_has_parity && (n != 1 || info.is_u3)) return false;

    ImmaCompactX cx{};
    if (prequant_x && prequant_x->x_u32 && prequant_x->n_in == info.n_embd && prequant_x->rows == n) {
        cx = *prequant_x;
    } else {
        if (!x_scratch) return false;
        if (!imma_quant_compact_u8(xn, nullptr, info.n_embd, n, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* ids_use = do_inline_route ? inline_route->d_ids : d_ids;

    // Wave I: Zero-LUT 3-Bit U3_g256 MoE Decode (0.391 B/param, 16x(rr+n)x256T SK2 + 8x(rr+n)x512T Down).
    if (info.is_u3) {
        if (info.n_embd != 2048 || info.n_ff != 512 || n_used != 8 ||
            (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf)) & 15u) != 0u)) {
            return false;
        }
        if (append_sh && shared_append->w_down->is_u3) return false;
        if (run_sh_gu && (shared_append->w_gate->is_u3 || shared_append->w_up->is_u3)) return false;
        const int y_cnt = append_sh ? (rr + n) : rr;
        const uint8_t* sh_g = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = run_sh_gu ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = run_sh_gu ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = run_sh_gu ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = run_sh_gu ? shared_append->w_up->wsums_off : 0u;
        float* sh_h = append_sh ? shared_append->sh_h_buf : nullptr;
        const float sh_cl = run_sh_gu ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = run_sh_gu ? shared_append->gate_scale : 1.0f;
        const float sh_us = run_sh_gu ? shared_append->up_scale : 1.0f;

        // Wave M10-B2B: Cross-Token Deduplicated U3_g256 MoE Decode + Merged U4 Shared (n in [2..8])!
        // Without dedup + shared merge, U3 loses to U4+dedup whenever routing overlap > 13.7%-16.8%.
        const bool sh_out_aligned16 =
            !append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u);
        const bool use_u3_dedup =
            imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 16) &&
            ((info.n_embd & 127) == 0) && sh_out_aligned16;
        if (use_u3_dedup) {
            if (n == 2) {
                imma_launch_u3_moe_dedup_rN<2>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            } else if (n <= 4) {
                imma_launch_u3_moe_dedup_rN<4>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            } else if (n <= 8) {
                imma_launch_u3_moe_dedup_rN<8>(
                    d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                    shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, st);
            } else {
#if defined(__MUSA_BUILD__)
                const bool launched_subr4 = imma_try_launch_u3_moe_dedup_subr4_r16(
                        d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st);
#else
                const bool launched_subr4 = false;
#endif
                if (!launched_subr4) {
                    imma_launch_u3_moe_dedup_rN<16>(
                        d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st);
                }
            }
            return true;
        }

        if (run_sh_gu) {
            if (do_inline_route) {
                imma_u3_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            } else {
                imma_u3_moe_decode_gu_sk2_256_kernel<true, false><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us);
            }
        } else {
            if (do_inline_route) {
                imma_u3_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u3_moe_decode_gu_sk2_256_kernel<false, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
        // Wave M10-B2B: Upgrade non-dedup (e.g. n==1) U3 Down from 72-CTA fw512 to 144-CTA fw256_r128
        // unless [collapsed-switch]=0 explicitly requests legacy fw512.
        const bool use_u3_fw256 =
            (imma_musa_moe_down_mode() != 0) && ((info.n_embd & 127) == 0) && sh_out_aligned16;
        if (use_u3_fw256) {
            if (append_sh) {
                imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<true>
                    <<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.n_embd, rr,
                        static_cast<const uint8_t*>(shared_append->w_down->base),
                        shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                        shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else {
                imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<false>
                    <<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                        d_slots_layer, ids_use, h_buf, d_buf,
                        info.down_off, info.d_scales_off, info.n_embd, rr,
                        nullptr, 0, 0, nullptr, nullptr, 1.0f);
            }
        } else if (append_sh) {
            imma_u3_moe_decode_down_fw512_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.n_embd, rr,
                static_cast<const uint8_t*>(shared_append->w_down->base),
                shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        } else {
            imma_u3_moe_decode_down_fw512_inline_q512_kernel<false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
        }
        return true;
    }

    // Wave K (Roads 2B + 3 + 4B): 32-CTA x 512T Single-Launch Micro-Mega U4 MoE for rows == 1
    // (fuses inline Top-8 + Gate+Up+SwiGLU + 4-CTA slot barrier + Routed Down + Shared_DOWN into 1 launch!).
    // Default OFF based on 2x MTT S80 A/B (1 CTA/MP starves GDDR6 vs 4-CTA SK2); opt-in via [collapsed-switch]=1.
    // Strictly requires mp_cnt >= 32 (guaranteed resident 32 CTAs -> zero deadlock without cooperative launch)
    // and gu_already_done (preceding 32-CTA Router CTA 0 already cleared slot_bar[0..7]).
    constexpr bool micro_mega_on = false;
    auto device_has_32_mps = []() noexcept -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return false;
        static int cached_mp[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        if (cached_mp[dev] < 0) {
            int mp = 0;
            if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
                cached_mp[dev] = mp;
            } else {
                cached_mp[dev] = 0;
            }
        }
        return cached_mp[dev] >= 32;
    };
    if (micro_mega_on && !inline_has_parity && !sh_is_tp2_256 && n == 1 && n_used == 8 && !info.is_u3 &&
        info.n_embd == 2048 && info.n_ff == 512 &&
        append_sh && shared_append->gu_already_done && shared_append->moe_slot_bar != nullptr && do_inline_route &&
        (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf) |
           reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(shared_append->sh_out)) & 15u) == 0u) &&
        device_has_32_mps()) {
        imma_u4_moe_micro_mega_32cta_512_kernel<<<32u, 512u, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf, d_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.down_off, info.d_scales_off, info.d_wsums_off, clamp_limit,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale,
            shared_append->moe_slot_bar);
        return true;
    }

    // Wave K (Road 2B Full): Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE for n in 2..4
    // (18..36 CTAs, SMEM s_h[512] relay, ZERO inter-CTA barrier, ZERO h_buf DRAM traffic, 0 B LMEM!).
    // Default OFF based on 2x MTT S80 A/B (18-36 CTAs starves GDDR6 vs multi-CTA SK2/FW512 by 7-12%);
    // opt-in via [collapsed-switch]=1.
    constexpr bool zero_bar_fused_on = false;
    if (zero_bar_fused_on && !inline_has_parity && !sh_is_tp2_256 && n >= 2 && n <= 4 && n_used == 8 && !info.is_u3 &&
        info.n_embd == 2048 && info.n_ff == 512 &&
        (!append_sh || run_sh_gu) &&
        (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(d_buf)) & 15u) == 0u) &&
        (!append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u))) {
        const uint8_t* sh_g = append_sh ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = append_sh ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = append_sh ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = append_sh ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = append_sh ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = append_sh ? shared_append->w_up->wsums_off : 0u;
        const uint8_t* sh_d = append_sh ? static_cast<const uint8_t*>(shared_append->w_down->base) : nullptr;
        const size_t sh_d_sc = append_sh ? shared_append->w_down->scales_off : 0u;
        const size_t sh_d_su = append_sh ? shared_append->w_down->wsums_off : 0u;
        float* sh_out = append_sh ? shared_append->sh_out : nullptr;
        const float sh_cl = append_sh ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = append_sh ? shared_append->gate_scale : 1.0f;
        const float sh_us = append_sh ? shared_append->up_scale : 1.0f;
        const float sh_ds = append_sh ? shared_append->down_scale : 1.0f;
        const unsigned grid_x = unsigned(append_sh ? (rr + n) : rr);
        if (append_sh) {
            if (do_inline_route) {
                imma_u4_moe_zero_bar_fused_512_kernel<true, true><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su, sh_d, sh_d_sc, sh_d_su,
                    sh_out, sh_cl, sh_gs, sh_us, sh_ds);
            } else {
                imma_u4_moe_zero_bar_fused_512_kernel<true, false><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su, sh_d, sh_d_sc, sh_d_su,
                    sh_out, sh_cl, sh_gs, sh_us, sh_ds);
            }
        } else {
            if (do_inline_route) {
                imma_u4_moe_zero_bar_fused_512_kernel<false, true><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0u, 0u,
                    nullptr, 0.0f, 1.0f, 1.0f, 1.0f);
            } else {
                imma_u4_moe_zero_bar_fused_512_kernel<false, false><<<grid_x, 512u, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, d_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.down_off, info.d_scales_off, info.d_wsums_off, rr, clamp_limit,
                    nullptr, 0u, 0u, nullptr, 0u, 0u, nullptr, 0u, 0u,
                    nullptr, 0.0f, 1.0f, 1.0f, 1.0f);
            }
        }
        return true;
    }

    // Wave H1a + Wave K (Slice 4A): 16x(rr or rr+n)x256T SK2 Gate+Up (2x uint4 register double-buffer,
    // 128 CTAs = 4.0 full waves when Shared_GU already ran in 33-CTA Router!) + 8x(rr+n)x512T MoE Down!
    const bool use_sk2_gu =
        (info.n_embd == 2048 && info.n_ff == 512 && n_used == 8 &&
         (((reinterpret_cast<uintptr_t>(cx.x_u32) | reinterpret_cast<uintptr_t>(h_buf)) & 15u) == 0u));
    if (do_inline_route && !use_sk2_gu) return false;

    if (use_sk2_gu) {
        const uint8_t* sh_g = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_gate->base) : nullptr;
        const size_t sh_g_sc = run_sh_gu ? shared_append->w_gate->scales_off : 0u;
        const size_t sh_g_su = run_sh_gu ? shared_append->w_gate->wsums_off : 0u;
        const uint8_t* sh_u = run_sh_gu ? static_cast<const uint8_t*>(shared_append->w_up->base) : nullptr;
        const size_t sh_u_sc = run_sh_gu ? shared_append->w_up->scales_off : 0u;
        const size_t sh_u_su = run_sh_gu ? shared_append->w_up->wsums_off : 0u;
        float* sh_h = append_sh ? shared_append->sh_h_buf : nullptr;
        const float sh_cl = run_sh_gu ? shared_append->clamp_limit : 0.0f;
        const float sh_gs = run_sh_gu ? shared_append->gate_scale : 1.0f;
        const float sh_us = run_sh_gu ? shared_append->up_scale : 1.0f;

        // Dispatch the same GU as the unfused path. Decide whether DOWN owns
        // the residual before GU writes any routing or activation buffers.
        const size_t slots = size_t(n) * 9u;
        const size_t codes = slots * 512u;
        const size_t meta = imma_u4_align16(slots * sizeof(uint32_t));
        const bool combine = !sh_is_tp2_256 && n <= 2 && append_sh && down_combine && out_combined &&
            down_combine->r_io && down_combine->sg && down_combine->d_wts &&
            down_combine->prev_inj && down_combine->hc == 4 && h_scratch &&
            (reinterpret_cast<uintptr_t>(h_scratch) & 15u) == 0u && codes + 2 * meta <= h_scratch_bytes;
        auto launch_combined = [&](auto count) {
            constexpr int rows = decltype(count)::value;
            auto* hb = static_cast<uint8_t*>(h_scratch);
            auto* h_u32 = reinterpret_cast<uint32_t*>(hb);
            auto* h_sc = reinterpret_cast<float*>(hb + codes);
            auto* h_su = reinterpret_cast<uint32_t*>(hb + codes + meta);
            imma_u4_quant_h512_batch_kernel<<<rows * 9, 128, 0, st>>>(sh_h, h_buf, h_u32, h_sc, h_su);
            const auto& shared = *shared_append->w_down;
            imma_u4_moe_decode_down_zerosync_combine_kernel<rows><<<128, 256, 0, st>>>(
                d_slots_layer, ids_use, h_u32, h_sc, h_su,
                info.down_off, info.d_scales_off, info.d_wsums_off,
                static_cast<const uint8_t*>(shared.base), shared.scales_off, shared.wsums_off,
                shared_append->down_scale, down_combine->r_io, down_combine->sg,
                down_combine->d_wts, down_combine->prev_inj);
            *out_combined = true;
        };

        // Wave L4B + Wave M4-E2 + Wave X18-A + Wave R5-B: 0-extra-kernel static-Graph in-place physical expert dedup
        // + Shared merge for n in {2..16} (R=2/4/8 for n<=8; dedicated R=16 kernels for n in [9..16]).
        // Strictly leaves n == 1 untouched (falls through to dedicated n == 1 kernels below).
        const bool use_dedup =
            imma_musa_moe_dedup_enabled() && !inline_has_parity && (n >= 2 && n <= 16) && !info.is_u3 &&
            ((info.n_embd & 255) == 0) &&
            (!append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u));
        if (use_dedup) {
            if (n == 2) {
                if (!combine && imma_try_launch_moe_256_sh16_overlap_r2(
                        d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit, st)) {
                    return true;
                }
                imma_launch_moe_dedup_rN<2>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                            shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                            sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                            sh_h, sh_cl, sh_gs, sh_us, st, combine);
                if (combine) launch_combined(std::integral_constant<int, 2>{});
            } else if (n == 3 && !imma_musa_moe_r3_use_r4_enabled()) {
                // Default true <3> path; [collapsed-switch]=1 routes n==3 to R=4 (compact_dedup/per32/down_r64).
                if (combine || !imma_try_launch_moe_r3_compact(
                        d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st))
                    imma_launch_moe_dedup_rN<3>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                                shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                sh_h, sh_cl, sh_gs, sh_us, st);
            } else if (n <= 4) {
                if (!imma_try_launch_moe_compact_dedup<4>(
                        d_slots_layer, info, cx, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st)) {
                    imma_launch_moe_dedup_rN<4>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                                shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                sh_h, sh_cl, sh_gs, sh_us, st, false,
                                                n == 4 && !do_inline_route ? plan : nullptr);
                }
            } else if (n <= 8) {
                if (!imma_try_launch_moe_compact_dedup<8>(
                        d_slots_layer, info, cx, inline_route, do_inline_route,
                        shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                        sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                        sh_h, sh_cl, sh_gs, sh_us, st)) {
                    imma_launch_moe_dedup_rN<8>(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                                shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                                sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                                sh_h, sh_cl, sh_gs, sh_us, st);
                }
            } else {
                imma_launch_moe_dedup_r16(d_slots_layer, info, cx, ids_use, inline_route, do_inline_route,
                                          shared_append, append_sh, run_sh_gu, h_buf, d_buf, n, rr, clamp_limit,
                                          sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                                          sh_h, sh_cl, sh_gs, sh_us, st);
            }
            return true;
        }

        const int y_cnt = append_sh ? (rr + n) : rr;
        const int inl_parity = do_inline_route ? inline_route->parity_rank : -1;
        if (run_sh_gu) {
            if (do_inline_route) {
                imma_u4_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, inl_parity, sh_n_ff);
            } else {
                imma_u4_moe_decode_gu_sk2_256_kernel<true, false><<<dim3(16, y_cnt), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su,
                    sh_h, sh_cl, sh_gs, sh_us, -1, sh_n_ff);
            }
        } else {
            if (do_inline_route) {
                imma_u4_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, inline_route->rl, inline_route->n_expert,
                    inline_route->d_ids, inline_route->d_wts,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, inl_parity, 512);
            } else {
                imma_u4_moe_decode_gu_sk2_256_kernel<false, false><<<dim3(16, rr), 256, 0, st>>>(
                    d_slots_layer, nullptr, 0,
                    const_cast<int32_t*>(ids_use), nullptr,
                    cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f, -1, 512);
            }
        }

        const int dn_mode = imma_musa_moe_down_mode();
        if (append_sh) {
            if (n == 1 && combine) {
                launch_combined(std::integral_constant<int, 1>{});
                return true;
            } else if ((sh_is_tp2_256 || dn_mode == 1) && (info.n_embd & 127) == 0) {
                imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale, sh_n_ff);
            } else if (dn_mode == 2 && (info.n_embd & 63) == 0) {
                imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel<true><<<dim3(info.n_embd / 64, y_cnt), 256, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else if ((info.n_embd & 255) == 0) {
                imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            } else {
                imma_u4_moe_decode_down_fw128_inline_q512_kernel<true><<<dim3(info.n_embd / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, ids_use, h_buf, d_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                    static_cast<const uint8_t*>(shared_append->w_down->base),
                    shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
                    shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
            }
            return true;
        }
        if (dn_mode == 1 && (info.n_embd & 127) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel<false><<<dim3(info.n_embd / 128, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if (dn_mode == 2 && (info.n_embd & 63) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel<false><<<dim3(info.n_embd / 64, rr), 256, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if ((info.n_embd & 255) == 0 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
            imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<false><<<dim3(info.n_embd / 256, rr), 512, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
        if ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u) {
            imma_u4_moe_decode_down_fw128_inline_q512_kernel<false><<<dim3(info.n_embd / 32, rr), 128, 0, st>>>(
                d_slots_layer, ids_use, h_buf, d_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
                nullptr, 0, 0, nullptr, nullptr, 1.0f);
            return true;
        }
    }

    if (sh_is_tp2_256) return false;

    const bool smem_x512 = (info.n_embd == 2048) && ((reinterpret_cast<uintptr_t>(cx.x_u32) & 15u) == 0u);
    if (append_sh) {
        const int y_cnt = rr + n;
        if (run_sh_gu) {
            if (smem_x512) {
                imma_u4_moe_decode_gu_fw128_kernel<true, true><<<dim3(info.n_ff / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    static_cast<const uint8_t*>(shared_append->w_gate->base),
                    shared_append->w_gate->scales_off, shared_append->w_gate->wsums_off,
                    static_cast<const uint8_t*>(shared_append->w_up->base),
                    shared_append->w_up->scales_off, shared_append->w_up->wsums_off,
                    shared_append->sh_h_buf, shared_append->clamp_limit,
                    shared_append->gate_scale, shared_append->up_scale);
            } else {
                imma_u4_moe_decode_gu_fw128_kernel<true, false><<<dim3(info.n_ff / 32, y_cnt), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    static_cast<const uint8_t*>(shared_append->w_gate->base),
                    shared_append->w_gate->scales_off, shared_append->w_gate->wsums_off,
                    static_cast<const uint8_t*>(shared_append->w_up->base),
                    shared_append->w_up->scales_off, shared_append->w_up->wsums_off,
                    shared_append->sh_h_buf, shared_append->clamp_limit,
                    shared_append->gate_scale, shared_append->up_scale);
            }
        } else {
            if (smem_x512) {
                imma_u4_moe_decode_gu_fw128_kernel<false, true><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            } else {
                imma_u4_moe_decode_gu_fw128_kernel<false, false><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
                    d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, n_used, rr, clamp_limit,
                    nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
            }
        }
        imma_u4_moe_decode_down_fw128_inline_q512_kernel<true><<<dim3(info.n_embd / 32, y_cnt), 128, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
        return true;
    }

    // Wave F2/G2: Full-Width 128T Contig64 Gate+Up+SwiGLU with SMEM sx[512]!
    if (smem_x512) {
        imma_u4_moe_decode_gu_fw128_kernel<false, true><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, n_used, rr, clamp_limit,
            nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    } else {
        imma_u4_moe_decode_gu_fw128_kernel<false, false><<<dim3(info.n_ff / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, n_used, rr, clamp_limit,
            nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    }

    // Wave F2: Inline 2 KiB K=512 h_buf quant + Full-Width 128T Contig64 Down (eliminates 40x fast_quant!)
    if (info.n_ff == 512 && ((reinterpret_cast<uintptr_t>(h_buf) & 15u) == 0u)) {
        imma_u4_moe_decode_down_fw128_inline_q512_kernel<false><<<dim3(info.n_embd / 32, rr), 128, 0, st>>>(
            d_slots_layer, d_ids, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, rr,
            nullptr, 0, 0, nullptr, nullptr, 1.0f);
        return true;
    }

    if (!h_scratch) return false;
    ImmaCompactX ch{};
    if (!imma_quant_compact_u8(h_buf, nullptr, info.n_ff, rr, h_scratch, h_scratch_bytes, stream, &ch)) return false;

#if defined(__MUSA_BUILD__)
    imma_u4_moe_decode_down_compact_kernel<<<dim3(info.n_embd / 16, rr), 128, 0, st>>>(
        d_slots_layer, d_ids, ch.x_u32, ch.x_scales, ch.x_sums, d_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off,
        info.n_ff, info.n_embd);
#else
    imma_u4_moe_decode_down_fw128_prequant_kernel<<<dim3(info.n_embd / 32, rr), 128, 0, st>>>(
        d_slots_layer, d_ids, ch.x_u32, ch.x_scales, ch.x_sums, d_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off,
        info.n_ff, info.n_embd);
#endif

    return true;
}

bool imma_u4_moe_prefill(const ImmaU4ExpertLayer& info,
                         const void* const* d_slots_layer, const int32_t* d_ids,
                         const float* xn, float* hx_buf, float* dx_buf,
                         void* mq_buf, size_t mq_bytes,
                         void* mq2_buf, size_t mq2_bytes,
                         int32_t* tab_scratch, size_t tab_ints,
                         int n, int n_used, float clamp_limit, void* stream,
                         int eid_rem, int eid_stride) {
    if (!d_slots_layer || !d_ids || !xn || !hx_buf || !dx_buf || !mq_buf || !mq2_buf || !tab_scratch || !stream)
        return false;
    if (n < 1 || n_used < 1 || info.n_expert < 1 || info.n_expert > 256) return false;
    if (!imma_u4_eligible_shape(info.n_embd, info.n_ff) || !imma_u4_eligible_shape(info.n_ff, info.n_embd))
        return false;

    const int rr = n * n_used;
    const size_t need_tab_ints = size_t(info.n_expert + 1) + 2u * size_t(rr);
    if (tab_ints < need_tab_ints) return false;

    cudaStream_t st = static_cast<cudaStream_t>(stream);

    int32_t* offsets = tab_scratch;
    int32_t* sorted_tok = offsets + (info.n_expert + 1);
    int32_t* sorted_place = sorted_tok + rr;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    {
        const bool use_r8 = imma_rocm_moe_pf_r8_enabled();
        const bool use_local_q = imma_rocm_moe_pf_local_q_enabled();
        const bool use_fast_exp = imma_rocm_moe_pf_fast_exp_enabled();
        const bool use_vec_sx = imma_rocm_moe_pf_vec_sx_enabled();
        const bool use_gu_fast128 = imma_rocm_moe_pf_gu_fast128_enabled();
        const bool use_down_fast128 = imma_rocm_moe_pf_down_fast128_enabled();
        const bool use_local_q_db = imma_rocm_moe_pf_local_q_db_enabled();
        const bool use_compact_grid = imma_rocm_moe_pf_compact_grid_enabled();
        const bool do_compact = use_compact_grid && (eid_stride > 1) && (eid_rem >= 0) && (eid_rem < eid_stride);
        const int eff_rem = do_compact ? eid_rem : 0;
        const int eff_stride = do_compact ? eid_stride : 1;

        auto align16 = [](size_t x) -> size_t { return (x + 15u) & ~size_t(15u); };
        const size_t codes_b = align16(size_t(rr) * size_t(info.n_ff));
        const size_t scales_b = align16(size_t(rr) * sizeof(float));
        const size_t sums_b = align16(size_t(rr) * sizeof(uint32_t));
        const size_t need_mq2 = codes_b + scales_b + sums_b;

        if (imma_rocm_moe_pf_r8_slice128_enabled() &&
            use_r8 && use_local_q && use_vec_sx && use_gu_fast128 &&
            !use_fast_exp && !use_down_fast128 && !use_local_q_db &&
            !imma_rocm_moe_pf_down_prefetch_wcur_enabled() &&
            !info.is_u3 && info.n_expert == 256 && info.n_embd == 2048 && info.n_ff == 512 &&
            n > tp3_r8::slice_rows && n <= 1024 && n_used == 8 &&
            (eff_stride == 1 || eff_stride == 3) && eff_rem >= 0 && eff_rem < eff_stride &&
            mq_bytes >= imma_compact_x_bytes(2048, n) && need_mq2 > 0 && need_mq2 <= mq2_bytes) {
            tp3_r8::Plan* d_plan = imma_rocm_get_r8_slice_plan(st);
            if (d_plan) {
                const unsigned grid_y_cap = static_cast<unsigned>(tp3_r8::max_tasks(n, eff_rem, eff_stride));
                moe_u4_gpu_counting_sort_and_slice_kernel<<<1, 256, 0, st>>>(
                    d_ids, offsets, sorted_tok, sorted_place, rr, eff_rem, eff_stride, d_plan);
                ImmaCompactX cx{};
                if (!imma_quant_compact_u8(xn, nullptr, info.n_embd, n, mq_buf, mq_bytes, stream, &cx))
                    return false;
                imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, true, true, true>
                    <<<dim3(info.n_ff / 32, grid_y_cap), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride, d_plan);
                auto* base = static_cast<uint8_t*>(mq2_buf);
                auto* q_u32 = reinterpret_cast<uint32_t*>(base);
                auto* q_scales = reinterpret_cast<float*>(base + codes_b);
                auto* q_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
                const int ctas_per_exp = (n >= 256) ? 8 : 4;
                imma_u4_moe_prefill_local_quant_512_kernel<false, true>
                    <<<dim3(ctas_per_exp, grid_y_cap), 128, 0, st>>>(
                        d_slots_layer, offsets, hx_buf, q_u32, q_scales, q_sums,
                        eff_rem, eff_stride, d_plan);
                imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, false, false, true>
                    <<<dim3(info.n_embd / 32, grid_y_cap), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_place, q_u32, q_scales, q_sums, dx_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off,
                        info.n_ff, info.n_embd, eff_rem, eff_stride, d_plan);
                return true;
            }
        }
    }
#endif

#if defined(STRATA_USE_HIP)
    constexpr bool moe_sort_fast = false;
    if (moe_sort_fast) {
        moe_u4_gpu_counting_sort_fast_kernel<<<1, 256, 0, st>>>(
            d_ids, offsets, sorted_tok, sorted_place, rr, n_used, info.n_expert);
    } else {
        moe_u4_gpu_counting_sort_kernel<<<1, 256, 0, st>>>(
            d_ids, offsets, sorted_tok, sorted_place, rr, n_used, info.n_expert);
    }
#else
    moe_u4_gpu_counting_sort_kernel<<<1, 256, 0, st>>>(
        d_ids, offsets, sorted_tok, sorted_place, rr, n_used, info.n_expert);
#endif

    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, info.n_embd, n, mq_buf, mq_bytes, stream, &cx)) return false;

    if (info.is_u3) {
        if (info.n_embd != 2048 || info.n_ff != 512) return false;
        imma_u3_moe_prefill_gu_kernel<<<dim3(16, info.n_expert), 256, 0, st>>>(
            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, hx_buf,
            info.gate_off, info.up_off, info.gu_scales_off, clamp_limit);
        imma_u3_moe_prefill_down_kernel<<<dim3(info.n_embd / 256, info.n_expert), 512, 0, st>>>(
            d_slots_layer, offsets, sorted_place, hx_buf, dx_buf,
            info.down_off, info.d_scales_off, info.n_embd);
        return true;
    }

#if defined(__MUSA_BUILD__)
    imma_u4_moe_prefill_gate_up_swiglu_kernel<<<dim3(info.n_ff / 64, info.n_expert, 2), 512, 0, st>>>(
        d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
        info.n_embd, info.n_ff, clamp_limit);

    ImmaCompactX ch{};
    if (!imma_quant_compact_u8(hx_buf, nullptr, info.n_ff, rr, mq2_buf, mq2_bytes, stream, &ch)) return false;

    imma_u4_moe_prefill_down_scatter_kernel<<<dim3(info.n_embd / 64, info.n_expert, 2), 512, 0, st>>>(
        d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
        info.down_off, info.d_scales_off, info.d_wsums_off,
        info.n_ff, info.n_embd);
#else
    const bool use_r8 = imma_rocm_moe_pf_r8_enabled();
    const bool use_local_q = imma_rocm_moe_pf_local_q_enabled();
    const bool use_fast_exp = imma_rocm_moe_pf_fast_exp_enabled();
    const bool use_vec_sx = imma_rocm_moe_pf_vec_sx_enabled();
    const bool use_gu_fast128 = imma_rocm_moe_pf_gu_fast128_enabled();
    const bool use_down_fast128 = imma_rocm_moe_pf_down_fast128_enabled();
    const bool use_compact_grid = imma_rocm_moe_pf_compact_grid_enabled();
    const bool do_compact = use_compact_grid && (eid_stride > 1) && (eid_rem >= 0) && (eid_rem < eid_stride);
    const int eff_rem = do_compact ? eid_rem : 0;
    const int eff_stride = do_compact ? eid_stride : 1;
    const int grid_y = do_compact ? ((info.n_expert - eff_rem + eff_stride - 1) / eff_stride) : info.n_expert;
    if (grid_y <= 0) return true;

    if (use_r8) {
        if (info.n_embd <= 2048) {
            if (use_vec_sx) {
                if (use_gu_fast128) {
                    if (use_fast_exp) {
                        imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, true, true, true><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
                    } else {
                        imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, true, true><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                            info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
                    }
                } else if (use_fast_exp) {
                    imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, true, true, false><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
                } else {
                    imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, true, false><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                        info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                        info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
                }
            } else if (use_fast_exp) {
                imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, true, false><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                    d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
            } else {
                imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, false><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                    d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
            }
        } else {
            if (use_fast_exp) {
                imma_u4_moe_prefill_gu_dp4a_r8_kernel<false, true><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                    d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
            } else {
                imma_u4_moe_prefill_gu_dp4a_r8_kernel<false, false><<<dim3(info.n_ff / 32, grid_y), 128, 0, st>>>(
                    d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
                    info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
                    info.n_embd, info.n_ff, clamp_limit, eff_rem, eff_stride);
            }
        }
    } else if (info.n_embd <= 2048) {
        imma_u4_moe_prefill_gu_dp4a_kernel<true><<<dim3(info.n_ff / 32, info.n_expert), 128, 0, st>>>(
            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, clamp_limit);
    } else {
        imma_u4_moe_prefill_gu_dp4a_kernel<false><<<dim3(info.n_ff / 32, info.n_expert), 128, 0, st>>>(
            d_slots_layer, offsets, sorted_tok, cx.x_u32, cx.x_scales, cx.x_sums, hx_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            info.n_embd, info.n_ff, clamp_limit);
    }

    ImmaCompactX ch{};
    if (use_local_q && info.n_ff == 512 && mq2_buf) {
        auto align16 = [](size_t x) -> size_t { return (x + 15u) & ~size_t(15u); };
        const size_t codes_b = align16(size_t(rr) * size_t(info.n_ff));
        const size_t scales_b = align16(size_t(rr) * sizeof(float));
        const size_t sums_b = align16(size_t(rr) * sizeof(uint32_t));
        const size_t need = codes_b + scales_b + sums_b;
        if (need == 0 || need > mq2_bytes) return false;
        auto* base = static_cast<uint8_t*>(mq2_buf);
        auto* q_u32 = reinterpret_cast<uint32_t*>(base);
        auto* q_scales = reinterpret_cast<float*>(base + codes_b);
        auto* q_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
        ch.x_u32 = q_u32;
        ch.x_scales = q_scales;
        ch.x_sums = q_sums;
        ch.n_in = info.n_ff;
        ch.rows = rr;
        const int ctas_per_exp = (n >= 256) ? 8 : 4;
        const bool use_local_q_db = imma_rocm_moe_pf_local_q_db_enabled();
        if (use_local_q_db) {
            imma_u4_moe_prefill_local_quant_512_kernel<true><<<dim3(ctas_per_exp, grid_y), 128, 0, st>>>(
                d_slots_layer, offsets, hx_buf, q_u32, q_scales, q_sums, eff_rem, eff_stride);
        } else {
            imma_u4_moe_prefill_local_quant_512_kernel<false><<<dim3(ctas_per_exp, grid_y), 128, 0, st>>>(
                d_slots_layer, offsets, hx_buf, q_u32, q_scales, q_sums, eff_rem, eff_stride);
        }
    } else {
        if (!imma_quant_compact_u8(hx_buf, nullptr, info.n_ff, rr, mq2_buf, mq2_bytes, stream, &ch)) return false;
    }

    if (use_r8) {
        if (info.n_ff <= 1024) {
            if (use_vec_sx) {
                if (use_down_fast128) {
                    imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, true><<<dim3(info.n_embd / 32, grid_y), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off,
                        info.n_ff, info.n_embd, eff_rem, eff_stride);
                } else if (imma_rocm_moe_pf_down_prefetch_wcur_enabled()) {
                    imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, false, true><<<dim3(info.n_embd / 32, grid_y), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off,
                        info.n_ff, info.n_embd, eff_rem, eff_stride);
                } else {
                    imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, false, false><<<dim3(info.n_embd / 32, grid_y), 128, 0, st>>>(
                        d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
                        info.down_off, info.d_scales_off, info.d_wsums_off,
                        info.n_ff, info.n_embd, eff_rem, eff_stride);
                }
            } else {
                imma_u4_moe_prefill_down_dp4a_r8_kernel<true, false><<<dim3(info.n_embd / 32, grid_y), 128, 0, st>>>(
                    d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
                    info.down_off, info.d_scales_off, info.d_wsums_off,
                    info.n_ff, info.n_embd, eff_rem, eff_stride);
            }
        } else {
            imma_u4_moe_prefill_down_dp4a_r8_kernel<false><<<dim3(info.n_embd / 32, grid_y), 128, 0, st>>>(
                d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
                info.down_off, info.d_scales_off, info.d_wsums_off,
                info.n_ff, info.n_embd, eff_rem, eff_stride);
        }
    } else if (info.n_ff <= 1024) {
        imma_u4_moe_prefill_down_dp4a_kernel<true><<<dim3(info.n_embd / 32, info.n_expert), 128, 0, st>>>(
            d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off,
            info.n_ff, info.n_embd);
    } else {
        imma_u4_moe_prefill_down_dp4a_kernel<false><<<dim3(info.n_embd / 32, info.n_expert), 128, 0, st>>>(
            d_slots_layer, offsets, sorted_place, ch.x_u32, ch.x_scales, ch.x_sums, dx_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off,
            info.n_ff, info.n_embd);
    }
#endif

    return true;
}

