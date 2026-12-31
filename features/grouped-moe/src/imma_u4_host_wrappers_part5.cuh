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

