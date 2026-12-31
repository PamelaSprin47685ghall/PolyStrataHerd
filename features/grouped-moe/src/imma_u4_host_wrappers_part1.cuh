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
