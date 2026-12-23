// Standalone A/B probe. The reference arm calls the original public launcher.
#include "rocm_tp3_r8_launch.hpp"
#include <hip/hip_runtime.h>
#include <herd_rocm_compat.cuh>
#include <stdexcept>

namespace tp3_r8 {
namespace {
namespace gm = herd::grouped_moe;

// Keep the production counting sort's two shared-atomic passes. Compute
// task prefixes in the same scan, before reusing counts as scatter cursors.
__global__ void __launch_bounds__(256) sort_and_slice(const int32_t* ids, int32_t* offsets,
                                                      int32_t* tok, int32_t* place,
                                                      int slots, int rem, Plan* plan) {
    const int tid = int(threadIdx.x);
    __shared__ int cursor[256];
    __shared__ uint32_t scan[256];
    cursor[tid] = 0;
    __syncthreads();
    for (int i = tid; i < slots; i += 256) {
        const int e = ids[i];
        if (unsigned(e) < 256) atomicAdd(&cursor[e], 1);
    }
    __syncthreads();
    const uint32_t val = contribution(cursor[tid]);
    scan[tid] = val;
    __syncthreads();
    for (int step = 1; step < 256; step *= 2) {
        const uint32_t add = tid < step ? 0 : scan[tid - step];
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const uint32_t prefix = scan[tid] - val;
    const uint32_t total = scan[255];
    const int start = int(prefix & 65535);
    offsets[tid] = start;
    cursor[tid] = start;
    if (tid == 255) offsets[256] = int(total & 65535);
    // No thread may return alone: the final barrier also protects cursors.
    const bool ok = (!val || tid % 3 == rem) && emit(*plan, tid, prefix, val);
    const int failed = __syncthreads_or(!ok);
    if (tid == 255) plan->count = failed ? UINT32_MAX : total >> 16;
    for (int i = tid; i < slots; i += 256) {
        const int e = ids[i];
        if (unsigned(e) < 256) {
            const int pos = atomicAdd(&cursor[e], 1);
            tok[pos] = i / 8;
            place[pos] = i;
        }
    }
}

// The three consumers keep the production arithmetic and address math.
// A CTA processes one interval and never crosses a bucket or reuses LDS
// after the original last-iteration barrier has been elided.
#include <rocm_tp3_r8_device.inc>

void check_launch() {
    if (const auto rc = hipGetLastError(); rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}
} // namespace

bool launch(const gm::ImmaU4ExpertLayer& info,
            const void* const* slots, const int32_t* ids, const float* xn, float* hx, float* dx,
            void* mq, size_t mq_bytes, void* mq2, size_t mq2_bytes, int32_t* tab, size_t tab_ints,
            int n, int n_used, float clamp_limit, void* stream, int rem, int stride, Plan* plan) {
    if (!slots || !ids || !xn || !hx || !dx || !mq || !mq2 || !tab || !stream || !plan ||
        (n != 991 && n != 1024) || n_used != 8 || stride != 3 || unsigned(rem) >= 3 ||
        info.is_u3 || info.n_expert != 256 || info.n_embd != 2048 || info.n_ff != 512 ||
        info.gate_off || info.up_off != 528384 || info.down_off != 2 * info.up_off ||
        info.gu_scales_off != gm::imma_u4_scales_off(2048, 512) ||
        info.gu_wsums_off != gm::imma_u4_wsums_off(2048, 512) ||
        info.d_scales_off != gm::imma_u4_scales_off(512, 2048) ||
        info.d_wsums_off != gm::imma_u4_wsums_off(512, 2048) || info.slot_bytes != 1597696)
        return false;
    const int rr = n * n_used;
    if (tab_ints < size_t(257 + 2 * rr) || mq_bytes < gm::imma_compact_x_bytes(2048, n) ||
        mq2_bytes < gm::imma_compact_x_bytes(512, rr)) return false;
    auto st = static_cast<hipStream_t>(stream);
    auto* tok = tab + 257;
    auto* place = tok + rr;
    sort_and_slice<<<1, 256, 0, st>>>(ids, tab, tok, place, rr, rem, plan);
    check_launch();
    gm::ImmaCompactX x{};
    if (!gm::imma_quant_compact_u8(xn, nullptr, 2048, n, mq, mq_bytes, stream, &x))
        throw std::runtime_error("R8 input quantizer declined after sort");
    check_launch();
    imma_u4_moe_prefill_gu_dp4a_r8_kernel<true, false, true, true><<<dim3(16, capacity), 128, 0, st>>>(
        slots, plan, tok, x.x_u32, x.x_scales, x.x_sums, hx, info.gate_off, info.up_off,
        info.gu_scales_off, info.gu_wsums_off, info.n_embd, info.n_ff, clamp_limit);
    check_launch();
    auto* codes = static_cast<uint32_t*>(mq2);
    auto* scales = reinterpret_cast<float*>(codes + rr * 128);
    auto* sums = reinterpret_cast<uint32_t*>(scales + rr);
    imma_u4_moe_prefill_local_quant_512_kernel<false><<<dim3(8, capacity), 128, 0, st>>>(
        slots, plan, hx, codes, scales, sums);
    check_launch();
    imma_u4_moe_prefill_down_dp4a_r8_kernel<true, true, false, false><<<dim3(64, capacity), 128, 0, st>>>(
        slots, plan, place, codes, scales, sums, dx, info.down_off, info.d_scales_off,
        info.d_wsums_off, info.n_ff, info.n_embd);
    check_launch();
    return true;
}
} // namespace tp3_r8
