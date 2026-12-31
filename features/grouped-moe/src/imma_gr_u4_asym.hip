#include "imma_gr_u4_asym.hpp"

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "herd_rocm_compat.cuh"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"
#else
#include "../../musa-compat/include/herd_musa_fast_math.cuh"
#include "../../musa-compat/include/herd_musa_no_shfl.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace herd::grouped_moe {
namespace {

// Wave R9-B / R10-B (AMDGCN-only): Accumulator scheduling pins prevent LLVM from hoisting
// simultaneous ds_read_b32 operands across row-pairs/quads (keeps VGPR <= 64, 0 spill on gfx1030).
__device__ __forceinline__ void gr_asym_pin_f2(float& a, float& b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(a), "+v"(b) :: "memory");
#else
    (void)a; (void)b;
#endif
}

#include "imma_gr_u4_asym_part1.cuh"
#include "imma_gr_u4_asym_part2.cuh"
#include "imma_gr_u4_asym_part3.cuh"
                      float out_scale) noexcept {
    const int n_in = w.n_in;
    const int n_out = w.n_out;
    const int n_groups = n_in / G;
    const size_t per_row_est = size_t(n_in) + sizeof(float) + size_t(n_groups) * sizeof(float) + sizeof(int32_t) + 64u;
    if (work_bytes < per_row_est) return false;

    int max_chunk = int(std::min<size_t>(size_t(rows), work_bytes / per_row_est));
    if (max_chunk < 1) max_chunk = 1;
    if (max_chunk > 4) max_chunk &= ~3;

    auto chunk_bytes = [&](int cr) -> size_t {
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        const size_t gsum_b = imma_align16(size_t(cr) * size_t(n_groups) * sizeof(float));
        const size_t xsum_b = imma_align16(size_t(cr) * sizeof(int32_t));
        return u32_b + sc_b + gsum_b + xsum_b;
    };
    while (max_chunk > 1 && chunk_bytes(max_chunk) > work_bytes) {
        max_chunk = (max_chunk > 4) ? (max_chunk - 4) : (max_chunk - 1);
    }
    if (chunk_bytes(max_chunk) > work_bytes) return false;

    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const void* w_meta = wb + w.meta_off;
    const auto* w_tail = (w.tail_rows > 0) ? reinterpret_cast<const uint4*>(wb + w.tail_off) : nullptr;
    const auto* w_tail_sc =
        (w.tail_rows > 0) ? reinterpret_cast<const float*>(wb + w.tail_scales_off) : nullptr;
    const auto* w_u4_bias = reinterpret_cast<const float*>(wb + w.u4_bias_off);
    const auto* w_tail_bias =
        (w.tail_rows > 0) ? reinterpret_cast<const uint32_t*>(wb + w.tail_bias_off) : nullptr;
    const float eff_scale = w.out_scale * out_scale;
    const bool meta_rowmajor = (n_in == 256);
    const int n_bias_segs = (w.n_bias_segs == 4) ? 4 : 1;
    const unsigned grid_x = unsigned((n_out + 15) / 16);

    auto* sb = static_cast<uint8_t*>(work_scratch);
    for (int row_off = 0; row_off < rows; row_off += max_chunk) {
        const int cr = std::min(max_chunk, rows - row_off);
        const size_t u32_b = imma_align16(size_t(cr) * size_t(n_in));
        const size_t sc_b = imma_align16(size_t(cr) * sizeof(float));
        const size_t gsum_b = imma_align16(size_t(cr) * size_t(n_groups) * sizeof(float));
        auto* x_u32 = reinterpret_cast<uint32_t*>(sb);
        auto* x_sc = reinterpret_cast<float*>(sb + u32_b);
        auto* x_gsum = reinterpret_cast<float*>(sb + u32_b + sc_b);
        auto* x_xsum = reinterpret_cast<int32_t*>(sb + u32_b + sc_b + gsum_b);

        const float* x_chunk = x + size_t(row_off) * size_t(n_in);
        float* y_chunk = y + size_t(row_off) * size_t(n_out);

        imma_quant_compact_s8_grouped_kernel<G><<<unsigned(cr), 256, 0, s>>>(
            x_chunk, x_u32, x_sc, x_gsum, x_xsum, n_in);

        if (cr >= 3) {
            if (meta_rowmajor) {
                if constexpr (G == 128) {
                    launch_dense_gemm_kernel<128, 2, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
                } else {
                    launch_dense_gemm_kernel<G, 4, true>(
                        w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                        x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                        n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
                }
            } else {
                launch_dense_gemm_kernel<G, 4, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            }
        } else if (cr == 2) {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 2, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 2, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            }
        } else {
            if (meta_rowmajor) {
                launch_dense_gemm_kernel<G, 1, true>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            } else {
                launch_dense_gemm_kernel<G, 1, false>(
                    w_u4, w_meta, w_tail, w_tail_sc, w_u4_bias, w_tail_bias,
                    x_u32, x_sc, x_gsum, x_xsum, y_chunk,
                    n_in, n_out, w.u4_rows, w.tail_rows, n_bias_segs, cr, eff_scale, grid_x, s);
            }
        }
    }
    return true;
}

} // namespace

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
    float* r_io, const float* block_out, const float* prev_inj,
    const float* w_norm, float* gr_xn, float* gr_lo,
    float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps,
    bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine,
    void* work_scratch, size_t work_bytes, void* stream,
    bool skip_prep) noexcept {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream)
        return false;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxGrRows = 16;
#else
    constexpr int kMaxGrRows = 8;
#endif
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > kMaxGrRows) return false;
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

    const bool do_moe = (moe_combine != nullptr);
    if (skip_prep && do_moe) return false;
    if (do_moe) {
        if (write_prev || !moe_combine->fo || !moe_combine->sg || !moe_combine->d ||
            !moe_combine->w || !moe_combine->inject || moe_combine->n_used < 1 || moe_combine->n_used > 16)
            return false;
        if (((reinterpret_cast<uintptr_t>(moe_combine->fo) | reinterpret_cast<uintptr_t>(moe_combine->d)) & 15u) != 0u)
            return false;
        if (fused_inj && out_inj && moe_combine->inject == out_inj) return false;
    } else if (write_prev && !skip_prep) {
        if (!block_out || !prev_inj) return false;
        if ((reinterpret_cast<uintptr_t>(block_out) & 15u) != 0u) return false;
        if (block_out == out_mixed) return false;
        if (fused_inj && out_inj && prev_inj == out_inj) return false;
    }

    auto s = static_cast<cudaStream_t>(stream);
    if (w_down.group_size == 64 && w_up.group_size == 64) {
        return dispatch_gr_fused_g<64, 64>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                           out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                           moe_combine, work_scratch, work_bytes, s, skip_prep);
    }
    if (w_down.group_size == 128 && w_up.group_size == 64) {
        return dispatch_gr_fused_g<128, 64>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                            out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                            moe_combine, work_scratch, work_bytes, s, skip_prep);
    }
    return dispatch_gr_fused_g<128, 128>(w_down, w_up, r_io, block_out, prev_inj, w_norm, gr_xn, gr_lo,
                                         out_inj, out_mixed, hc_lr, rows, eps, write_prev, fused_inj,
                                         moe_combine, work_scratch, work_bytes, s, skip_prep);
}

bool imma_u4_asym_dense_decode(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                               void* work_scratch, size_t work_bytes, void* stream,
                               float out_scale) noexcept {
    if (!w.base || !x || !y || !work_scratch || !stream || rows < 1) return false;
    if (w.n_in <= 0 || (w.n_in & 127) != 0 || w.n_out <= 0) return false;
    if (w.u4_rows < 0 || (w.u4_rows & 63) != 0 || w.tail_rows < 0 || w.u4_rows + w.tail_rows != w.n_out)
        return false;
    if (w.group_size != 64 && w.group_size != 128) return false;
    if (w.u4_rows > 0 && w.u4_bias_off == 0u) return false;
    if (w.tail_rows > 0 && w.tail_bias_off == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;

    auto s = static_cast<cudaStream_t>(stream);
    if (w.group_size == 64) {
        return dispatch_dense_g<64>(w, x, y, rows, work_scratch, work_bytes, s, out_scale);
    }
    return dispatch_dense_g<128>(w, x, y, rows, work_scratch, work_bytes, s, out_scale);
}

bool imma_u4_asym_dense_prefill(const ImmaGrAsymDesc& w, const float* x, float* y, int rows,
                                void* work_scratch, size_t work_bytes, void* stream,
                                float out_scale) noexcept {
    return imma_u4_asym_dense_decode(w, x, y, rows, work_scratch, work_bytes, stream, out_scale);
}

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)
