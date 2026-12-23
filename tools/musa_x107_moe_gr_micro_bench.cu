// Wave X107: COLD Graph microbenchmark (100% pinned host memory via musaMallocHost).
// (A) MoE Chain 1 (22 COLD layers, 17 slots):
//     quant_h512_batch<<<18,128>>> + down_fw256_preq<<<dim3(16,17),256>>>
//     vs down_fw256_fast_inline<<<dim3(16,17),256>>> (dual-half 128T parallel self-quant).
// (B) Combine + GR_prep Chain 2 (22 COLD layers):
//     (b0) DO_MOE fused prep_noq_t512<<<dim3(4,2),512>>>
//     (b1) moe_combine_128cta<<<dim3(64,2),32>>> + prep_noq_t512<false><<<dim3(4,2),512>>>
//     (b2) moe_combine_ss_64cta<<<dim3(32,2),64>>> + gr_prep_scale_128cta<<<dim3(16,4,2),128>>>

#include <musa_fp16.h>
#include <musa_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define MUSA_CHECK(x) do { \
    musaError_t _e = (x); \
    if (_e != musaSuccess) { \
        std::fprintf(stderr, "MUSA error at %s:%d: %s\n", __FILE__, __LINE__, musaGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

__device__ __forceinline__ float sigmoidf_fast_m(float x) {
    return __musa_rcp_rn_f(1.0f + __musa_exp2_f((-x) * 1.4426950408889634f));
}

__device__ __forceinline__ float rsqrtf_fast_m(float x) {
    return rsqrtf(x);
}

__device__ __forceinline__ uint32_t pack4_u8_m(float4 v, float inv, uint32_t& lsum) {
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

__global__ void empty_node_k() {}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static void check_0ulp_f32(const char* name, const float* ref, const float* cnd, int n) {
    int bad = 0;
    uint32_t max_ulp = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t ra = 0u, rb = 0u;
        std::memcpy(&ra, &ref[i], 4);
        std::memcpy(&rb, &cnd[i], 4);
        if (ra != rb) {
            ++bad;
            const uint32_t d = (ra > rb) ? (ra - rb) : (rb - ra);
            if (d > max_ulp) max_ulp = d;
        }
    }
    std::printf("  [0-ULP %-32s] bad=%d/%d max_ulp=%u %s\n",
                name, bad, n, max_ulp, bad == 0 ? "PASS" : "FAIL");
}

template <typename LaunchFn>
float bench_graph(const char* name, int nodes, int reps, LaunchFn fn, musaStream_t st, float empty_us) {
    musaGraph_t graph;
    musaGraphExec_t exec;
    MUSA_CHECK(musaStreamBeginCapture(st, musaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) fn(i);
    MUSA_CHECK(musaStreamEndCapture(st, &graph));
    MUSA_CHECK(musaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int w = 0; w < 5; ++w) MUSA_CHECK(musaGraphLaunch(exec, st));
    MUSA_CHECK(musaStreamSynchronize(st));

    musaEvent_t ev0, ev1;
    MUSA_CHECK(musaEventCreate(&ev0));
    MUSA_CHECK(musaEventCreate(&ev1));
    std::vector<float> times;
    times.reserve(size_t(reps));
    for (int r = 0; r < reps; ++r) {
        MUSA_CHECK(musaEventRecord(ev0, st));
        MUSA_CHECK(musaGraphLaunch(exec, st));
        MUSA_CHECK(musaEventRecord(ev1, st));
        MUSA_CHECK(musaEventSynchronize(ev1));
        float ms = 0.0f;
        MUSA_CHECK(musaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms * 1000.0f / float(nodes));
    }
    std::sort(times.begin(), times.end());
    const float med = times[times.size() / 2];
    const float net = med - empty_us;
    std::printf("  %-36s: %6.2f us/layer (net %5.2f us, %dn=%5.3f ms)\n",
                name, med, net, nodes, med * float(nodes) / 1000.0f);
    MUSA_CHECK(musaEventDestroy(ev0));
    MUSA_CHECK(musaEventDestroy(ev1));
    MUSA_CHECK(musaGraphExecDestroy(exec));
    MUSA_CHECK(musaGraphDestroy(graph));
    return med;
}

// ============================================================================
// (A) MoE Chain 1: quant_h512_batch + down_fw256_preq vs down_fw256_fast_inline
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_h512_batch(const float* __restrict__ h_buf,
                   const float* __restrict__ sh_h_buf,
                   int rr,
                   uint32_t* __restrict__ h_u32_out,
                   float* __restrict__ h_sc_out,
                   uint32_t* __restrict__ h_su_out) {
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_red_f[128];
    __shared__ uint32_t s_red_u[128];
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    s_red_f[tid] = am;
    __syncthreads();
    if (tid < 4) {
        const float* p = s_red_f + tid * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) m = fmaxf(m, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        s_wmax[tid] = m;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) packed = pack4_u8_m(v, 127.0f / row_amax, lsum);
    else lsum = 4u * 128u;
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    s_red_u[tid] = lsum;
    __syncthreads();
    if (tid < 4) {
        const uint32_t* p = s_red_u + tid * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    }
}

__global__ void __launch_bounds__(256, 4)
k_down_fw256_preq(const uint4* __restrict__ w_slots,
                  const float* __restrict__ w_sc,
                  const uint32_t* __restrict__ w_su,
                  const uint32_t* __restrict__ h_u32_preq,
                  const float* __restrict__ h_sc_preq,
                  const uint32_t* __restrict__ h_su_preq,
                  float* __restrict__ d_buf,
                  float* __restrict__ sh_out,
                  int n_embd, int rr) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = (by == 0);
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    __shared__ uint32_t sh[256];
    __shared__ uint32_t sh2[256];
    __shared__ float s_hsc[2];
    __shared__ uint32_t s_hsu[2];
    const int idx0 = is_sh ? rr : (by - 1);
    const int idx1 = is_sh ? (rr + 1) : (by - 1);
    if (tid < 128) sh[tid] = h_u32_preq[size_t(idx0) * 128u + size_t(tid)];
    else if (is_sh) sh[tid] = h_u32_preq[size_t(idx1) * 128u + size_t(tid - 128)];
    if (tid == 0) {
        s_hsc[0] = h_sc_preq[idx0];
        s_hsu[0] = h_su_preq[idx0];
        if (is_sh) { s_hsc[1] = h_sc_preq[idx1]; s_hsu[1] = h_su_preq[idx1]; }
    }
    __syncthreads();
    const bool has1 = is_sh;
    const uint4* wp = w_slots + (size_t(by) * 32u + size_t(b64_0)) * 4u * 256u + size_t(tid);
    unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
    uint4 w0 = wp[0];
    uint4 w1 = wp[4u * 256u];
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int kt = step >> 1;
        const uint32_t* xp0 = sh + kt * 32 + k4;
        auto sw = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0_0 = __dp4a(lo, xp0[off], a0_0); a0_0 = __dp4a(hi, xp0[off + 4], a0_0);
            if (has1) { a0_1 = __dp4a(lo, xp0[128 + off], a0_1); a0_1 = __dp4a(hi, xp0[128 + off + 4], a0_1); }
        };
        sw(w0.x, 0); sw(w0.y, 8); sw(w0.z, 16); sw(w0.w, 24);
        w0 = w1;
        if (kt + 1 < 4) w1 = wp[(size_t(step & 1) * 4u + size_t(kt + 1)) * 256u];
        unsigned int t0 = a0_0, t1 = a0_1; a0_0 = a1_0; a0_1 = a1_1; a1_0 = t0; a1_1 = t1;
    }
    __syncthreads();
    sh[tid] = a0_0; sh2[tid] = a1_0;
    __syncthreads();
    if ((tid & 3) == 0) {
        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        a1_0 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
    }
    if (has1) {
        __syncthreads();
        sh[tid] = a0_1; sh2[tid] = a1_1;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_1 = (sh2[tid] + sh2[tid + 1]) + (sh2[tid + 2] + sh2[tid + 3]);
        }
    }
    if (k4 == 0) {
        float* out_base = is_sh ? sh_out : d_buf;
        const uint32_t bias_k = 4u << 17;
        for (int i = 0; i < 2; ++i) {
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = w_su[row] << 7;
            const float sc = w_sc[row];
            const int d0 = is_sh ? 0 : (by - 1);
            out_base[size_t(d0) * size_t(n_embd) + row] =
                float(int32_t((i == 0 ? a0_0 : a1_0) - bias - (s_hsu[0] << 3) + bias_k)) * (sc * s_hsc[0]);
            if (has1) {
                out_base[size_t(n_embd) + row] =
                    float(int32_t((i == 0 ? a0_1 : a1_1) - bias - (s_hsu[1] << 3) + bias_k)) * (sc * s_hsc[1]);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_down_fw256_fast_inline(const uint4* __restrict__ w_slots,
                         const float* __restrict__ w_sc,
                         const uint32_t* __restrict__ w_su,
                         const float* __restrict__ h_buf,
                         const float* __restrict__ sh_h_buf,
                         float* __restrict__ d_buf,
                         float* __restrict__ sh_out,
                         int n_embd) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = (by == 0);
    const int m_sub = is_sh ? 2 : 1;
    const int half = tid >> 7;
    const int l128 = tid & 127;
    const bool row_valid = (half < m_sub);
    __shared__ uint32_t sh[256];
    __shared__ union {
        uint32_t sh2[256];
        float red_f[2][128];
        uint32_t red_u[2][128];
    } sm_aux;
    __shared__ float s_wmax[2][4];
    __shared__ uint32_t s_wsum[2][4];
    __shared__ float s_hsc[2];
    const float* src = is_sh ? (sh_h_buf + size_t(half) * 512u) : (h_buf + size_t(by - 1) * 512u);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (row_valid) {
        v = reinterpret_cast<const float4*>(src)[l128];
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    sm_aux.red_f[half][l128] = am;
    __syncthreads();
    if (l128 < 4) {
        const float* p = sm_aux.red_f[half] + l128 * 32;
        float m = fmaxf(fmaxf(p[0], p[16]), fmaxf(p[8], p[24]));
#pragma unroll 1
        for (int j = 1; j < 8; ++j) m = fmaxf(m, fmaxf(fmaxf(p[j], p[j + 16]), fmaxf(p[j + 8], p[j + 24])));
        s_wmax[half][l128] = m;
    }
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_wmax[half][0], s_wmax[half][1]), fmaxf(s_wmax[half][2], s_wmax[half][3]));
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_valid) {
        if (row_amax > 0.0f) packed = pack4_u8_m(v, 127.0f / row_amax, lsum);
        else lsum = 4u * 128u;
    }
    sh[half * 128 + l128] = packed;
    sm_aux.red_u[half][l128] = lsum;
    __syncthreads();
    if (l128 < 4 && row_valid) {
        const uint32_t* p = sm_aux.red_u[half] + l128 * 32;
        uint32_t s = 0u;
#pragma unroll 1
        for (int j = 0; j < 32; ++j) s += p[j];
        s_wsum[half][l128] = s;
        if (l128 == 0) s_hsc[half] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    }
    const int k4 = tid & 3;
    const int b64_0 = bx * 2;
    const bool has1 = (m_sub >= 2);
    const uint4* wp = w_slots + (size_t(by) * 32u + size_t(b64_0)) * 4u * 256u + size_t(tid);
    unsigned int a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
    uint4 w0 = wp[0];
    uint4 w1 = wp[4u * 256u];
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int kt = step >> 1;
        const uint32_t* xp0 = sh + kt * 32 + k4;
        auto sw = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            a0_0 = __dp4a(lo, xp0[off], a0_0); a0_0 = __dp4a(hi, xp0[off + 4], a0_0);
            if (has1) { a0_1 = __dp4a(lo, xp0[128 + off], a0_1); a0_1 = __dp4a(hi, xp0[128 + off + 4], a0_1); }
        };
        sw(w0.x, 0); sw(w0.y, 8); sw(w0.z, 16); sw(w0.w, 24);
        w0 = w1;
        if (kt + 1 < 4) w1 = wp[(size_t(step & 1) * 4u + size_t(kt + 1)) * 256u];
        unsigned int t0 = a0_0, t1 = a0_1; a0_0 = a1_0; a0_1 = a1_1; a1_0 = t0; a1_1 = t1;
    }
    __syncthreads();
    sh[tid] = a0_0; sm_aux.sh2[tid] = a1_0;
    __syncthreads();
    if ((tid & 3) == 0) {
        a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
        a1_0 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
    }
    if (has1) {
        __syncthreads();
        sh[tid] = a0_1; sm_aux.sh2[tid] = a1_1;
        __syncthreads();
        if ((tid & 3) == 0) {
            a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);
            a1_1 = (sm_aux.sh2[tid] + sm_aux.sh2[tid + 1]) + (sm_aux.sh2[tid + 2] + sm_aux.sh2[tid + 3]);
        }
    }
    if (k4 == 0) {
        float* out_base = is_sh ? sh_out : d_buf;
        const uint32_t bias_k = 4u << 17;
        const uint32_t hsu0 = (s_wsum[0][0] + s_wsum[0][1]) + (s_wsum[0][2] + s_wsum[0][3]);
        const uint32_t hsu1 = has1 ? ((s_wsum[1][0] + s_wsum[1][1]) + (s_wsum[1][2] + s_wsum[1][3])) : 0u;
        for (int i = 0; i < 2; ++i) {
            const int row = (b64_0 + i) * 64 + (tid >> 2);
            const uint32_t bias = w_su[row] << 7;
            const float sc = w_sc[row];
            const int d0 = is_sh ? 0 : (by - 1);
            out_base[size_t(d0) * size_t(n_embd) + row] =
                float(int32_t((i == 0 ? a0_0 : a1_0) - bias - (hsu0 << 3) + bias_k)) * (sc * s_hsc[0]);
            if (has1) {
                out_base[size_t(n_embd) + row] =
                    float(int32_t((i == 0 ? a0_1 : a1_1) - bias - (hsu1 << 3) + bias_k)) * (sc * s_hsc[1]);
            }
        }
    }
}

// ============================================================================
// (B) Combine + GR_prep Chain 2
// ============================================================================
template <bool DO_MOE>
__global__ void __launch_bounds__(512, 2)
k_prep_noq_t512(float* __restrict__ r_io,
                const float* __restrict__ fo,
                const float* __restrict__ sg,
                const float* __restrict__ d_exp,
                const float* __restrict__ w_moe,
                const float* __restrict__ prev_inj,
                const float* __restrict__ w_norm,
                float* __restrict__ gr_xn,
                int n_used, float eps) {
    const int ks = int(blockIdx.x);
    const int r_idx = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float s_wrms[16];
    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f;
    if constexpr (DO_MOE) {
        const size_t first = size_t(r_idx) * size_t(n_used);
        const float sgv = sigmoidf_fast_m(sg[r_idx]);
        f = reinterpret_cast<const float4*>(fo + size_t(r_idx) * 2048u)[tid];
        f.x *= sgv; f.y *= sgv; f.z *= sgv; f.w *= sgv;
        for (int k = 0; k < n_used; ++k) {
            const float wk = w_moe[first + size_t(k)];
            const float4 d = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u)[tid];
            f.x = fmaf(wk, d.x, f.x); f.y = fmaf(wk, d.y, f.y);
            f.z = fmaf(wk, d.z, f.z); f.w = fmaf(wk, d.w, f.w);
        }
        const float gw = 2.0f * sigmoidf_fast_m(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        f = {fmaf(f.x, gw, r0.x), fmaf(f.y, gw, r0.y), fmaf(f.z, gw, r0.z), fmaf(f.w, gw, r0.w)};
        r4[tid] = f;
    } else {
        f = reinterpret_cast<const float4*>(r_io + stream_off)[tid];
    }
    float ss = f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if ((tid & 31) == 0) s_wrms[tid >> 5] = ss;
    __syncthreads();
    float ss_tot = s_wrms[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf_fast_m(ss_tot * (1.0f / 2048.0f) + eps);
    const float4 wn = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u)[tid];
    reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = {f.x * inv * wn.x, f.y * inv * wn.y, f.z * inv * wn.z, f.w * inv * wn.w};
}

__global__ void __launch_bounds__(32)
k_moe_combine_128cta(float* __restrict__ r_io,
                     const float* __restrict__ fo,
                     const float* __restrict__ sg,
                     const float* __restrict__ d_exp,
                     const float* __restrict__ w_moe,
                     const float* __restrict__ inject,
                     int n_used) {
    __shared__ float s_w[16];
    __shared__ float s_gw[8];
    __shared__ float s_sg;
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.y);
    const size_t first = size_t(t) * size_t(n_used);
    if (tid == 0) s_sg = sigmoidf_fast_m(sg[t]);
    if (tid < n_used) s_w[tid] = w_moe[first + size_t(tid)];
    if (tid < 4) s_gw[tid] = 2.0f * sigmoidf_fast_m(inject[size_t(t) * 4u + size_t(tid)] * 0.25f);
    __syncthreads();
    const int i = int(blockIdx.x) * 32 + tid;
    float f = fo[size_t(t) * 2048u + size_t(i)] * s_sg;
    for (int k = 0; k < n_used; ++k) f = fmaf(s_w[k], d_exp[(first + size_t(k)) * 2048u + size_t(i)], f);
    for (int c = 0; c < 4; ++c) {
        float* rp = r_io + (size_t(t) * 4u + size_t(c)) * 2048u + size_t(i);
        *rp = fmaf(f, s_gw[c], *rp);
    }
}

// 64-CTA (grid=(16,2) x 128T -> or grid=(32,2) x 64T with exact 32-lane butterfly into ss_part[2][4][16]).
__global__ void __launch_bounds__(64)
k_moe_combine_ss_64cta(float* __restrict__ r_io,
                       const float* __restrict__ fo,
                       const float* __restrict__ sg,
                       const float* __restrict__ d_exp,
                       const float* __restrict__ w_moe,
                       const float* __restrict__ inject,
                       float* __restrict__ ss_part,
                       int n_used) {
    // Each CTA covers 16 float4-aligned segments? With 32 CTAs x 64 threads = 2048 threads? No, 512 float4s/row = 16 * 32.
    // Split 512 float4s across 16 blocks of 32 threads: grid=(32,2) x 64T processes 2ks per half-block via 32-lane butterfly!
    const int bx = int(blockIdx.x);   // 0..31 -> blk16 = bx >> 1, ks_pair = bx & 1
    const int t = int(blockIdx.y);    // 0..1
    const int tid = int(threadIdx.x); // 0..63
    const int warp = tid >> 5;        // 0..1
    const int lane = tid & 31;        // 0..31
    const int blk16 = bx >> 1;        // 0..15 (matching 16 warps of prep_noq_t512!)
    const int ks = (bx & 1) * 2 + warp;
    const int v4_idx = blk16 * 32 + lane;
    const size_t first = size_t(t) * size_t(n_used);
    const float sgv = sigmoidf_fast_m(sg[t]);
    float4 f = reinterpret_cast<const float4*>(fo + size_t(t) * 2048u)[v4_idx];
    f.x *= sgv; f.y *= sgv; f.z *= sgv; f.w *= sgv;
    for (int k = 0; k < n_used; ++k) {
        const float wk = w_moe[first + size_t(k)];
        const float4 d = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u)[v4_idx];
        f.x = fmaf(wk, d.x, f.x); f.y = fmaf(wk, d.y, f.y);
        f.z = fmaf(wk, d.z, f.z); f.w = fmaf(wk, d.w, f.w);
    }
    const float gw = 2.0f * sigmoidf_fast_m(inject[size_t(t) * 4u + size_t(ks)] * 0.25f);
    const size_t stream_off = (size_t(t) * 4u + size_t(ks)) * 2048u;
    float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
    const float4 r0 = r4[v4_idx];
    const float4 rv = {fmaf(f.x, gw, r0.x), fmaf(f.y, gw, r0.y), fmaf(f.z, gw, r0.z), fmaf(f.w, gw, r0.w)};
    r4[v4_idx] = rv;
    float ss = rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if (lane == 0) {
        ss_part[(size_t(t) * 4u + size_t(ks)) * 16u + size_t(blk16)] = ss;
    }
}

__global__ void __launch_bounds__(128)
k_gr_prep_scale_128cta(const float* __restrict__ r_io,
                       const float* __restrict__ ss_part,
                       const float* __restrict__ w_norm,
                       float* __restrict__ gr_xn,
                       float eps) {
    const int blk16 = int(blockIdx.x); // 0..15
    const int ks = int(blockIdx.y);    // 0..3
    const int r_idx = int(blockIdx.z); // 0..1
    const int tid = int(threadIdx.x);  // 0..127
    const float* sp = ss_part + (size_t(r_idx) * 4u + size_t(ks)) * 16u;
    float ss_tot = sp[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) ss_tot += sp[i];
    const float inv = rsqrtf_fast_m(ss_tot * (1.0f / 2048.0f) + eps);
    const int col = blk16 * 128 + tid;
    const size_t off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u + size_t(col);
    gr_xn[off] = r_io[off] * inv * w_norm[size_t(ks) * 2048u + size_t(col)];
}

int main() {
    const int LAYERS = 22;
    const int N_EMBD = 2048;
    const int RR = 16;
    const int SLOTS = 17;
    const int N_USED = 8;
    const float EPS = 1e-6f;
    uint32_t rng = 0xCAFEBABEu;

    // Pinned host buffers (100% musaMallocHost)
    const size_t W_LEN = size_t(SLOTS) * 32u * 4u * 256u; // 17 slots x 2048x512 U4
    uint4* h_w = nullptr;
    float* h_wsc = nullptr;
    uint32_t* h_wsu = nullptr;
    float* h_hbuf = nullptr;
    float* h_shh = nullptr;
    float* h_ref_d = nullptr;
    float* h_ref_s = nullptr;
    float* h_cnd_d = nullptr;
    float* h_cnd_s = nullptr;
    MUSA_CHECK(musaMallocHost(&h_w, W_LEN * sizeof(uint4)));
    MUSA_CHECK(musaMallocHost(&h_wsc, size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_wsu, size_t(N_EMBD) * sizeof(uint32_t)));
    MUSA_CHECK(musaMallocHost(&h_hbuf, size_t(RR) * 512u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_shh, 2u * 512u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_ref_d, size_t(RR) * size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_ref_s, 2u * size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_cnd_d, size_t(RR) * size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_cnd_s, 2u * size_t(N_EMBD) * sizeof(float)));

    for (size_t i = 0; i < W_LEN; ++i) h_w[i] = make_uint4(xorshift32(rng), xorshift32(rng), xorshift32(rng), xorshift32(rng));
    for (int i = 0; i < N_EMBD; ++i) { h_wsc[i] = 0.002f; h_wsu[i] = 4096u; }
    for (size_t i = 0; i < size_t(RR) * 512u; ++i) h_hbuf[i] = float(int(xorshift32(rng) & 0xFF) - 128) * 0.02f;
    for (size_t i = 0; i < 2u * 512u; ++i) h_shh[i] = float(int(xorshift32(rng) & 0xFF) - 128) * 0.02f;

    // Device buffers (8 layers rotating >=64 MiB for cold DRAM)
    const int RING = 8;
    uint4* d_w = nullptr;
    float* d_wsc = nullptr;
    uint32_t* d_wsu = nullptr;
    float* d_hbuf = nullptr;
    float* d_shh = nullptr;
    uint32_t* d_hu32 = nullptr;
    float* d_hsc = nullptr;
    uint32_t* d_hsu = nullptr;
    float* d_dbuf = nullptr;
    float* d_shout = nullptr;
    MUSA_CHECK(musaMalloc(&d_w, size_t(RING) * W_LEN * sizeof(uint4)));
    MUSA_CHECK(musaMalloc(&d_wsc, size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_wsu, size_t(N_EMBD) * sizeof(uint32_t)));
    MUSA_CHECK(musaMalloc(&d_hbuf, size_t(RR) * 512u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_shh, 2u * 512u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_hu32, 18u * 128u * sizeof(uint32_t)));
    MUSA_CHECK(musaMalloc(&d_hsc, 18u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_hsu, 18u * sizeof(uint32_t)));
    MUSA_CHECK(musaMalloc(&d_dbuf, size_t(RR) * size_t(N_EMBD) * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_shout, 2u * size_t(N_EMBD) * sizeof(float)));

    musaStream_t st;
    MUSA_CHECK(musaStreamCreate(&st));
    for (int r = 0; r < RING; ++r) MUSA_CHECK(musaMemcpyAsync(d_w + size_t(r) * W_LEN, h_w, W_LEN * sizeof(uint4), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_wsc, h_wsc, size_t(N_EMBD) * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_wsu, h_wsu, size_t(N_EMBD) * sizeof(uint32_t), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_hbuf, h_hbuf, size_t(RR) * 512u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_shh, h_shh, 2u * 512u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaStreamSynchronize(st));

    // (A) 0-ULP verify
    k_quant_h512_batch<<<18, 128, 0, st>>>(d_hbuf, d_shh, RR, d_hu32, d_hsc, d_hsu);
    k_down_fw256_preq<<<dim3(16, 17), 256, 0, st>>>(d_w, d_wsc, d_wsu, d_hu32, d_hsc, d_hsu, d_dbuf, d_shout, N_EMBD, RR);
    MUSA_CHECK(musaMemcpyAsync(h_ref_d, d_dbuf, size_t(RR) * size_t(N_EMBD) * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaMemcpyAsync(h_ref_s, d_shout, 2u * size_t(N_EMBD) * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaStreamSynchronize(st));

    k_down_fw256_fast_inline<<<dim3(16, 17), 256, 0, st>>>(d_w, d_wsc, d_wsu, d_hbuf, d_shh, d_dbuf, d_shout, N_EMBD);
    MUSA_CHECK(musaMemcpyAsync(h_cnd_d, d_dbuf, size_t(RR) * size_t(N_EMBD) * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaMemcpyAsync(h_cnd_s, d_shout, 2u * size_t(N_EMBD) * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaStreamSynchronize(st));

    const float empty_us = bench_graph("empty_node", LAYERS, 60, [&](int idx){ (void)idx; empty_node_k<<<1, 1, 0, st>>>(); }, st, 0.0f);
    std::printf("\n=== (A) MoE Chain 1 (22 COLD layers, 17 slots) ===\n");
    check_0ulp_f32("fast_inline d_buf", h_ref_d, h_cnd_d, RR * N_EMBD);
    check_0ulp_f32("fast_inline sh_out", h_ref_s, h_cnd_s, 2 * N_EMBD);
    bench_graph("A0: quant_h512 + down_fw256_preq", LAYERS, 40, [&](int idx){
        const uint4* w = d_w + size_t(idx % RING) * W_LEN;
        k_quant_h512_batch<<<18, 128, 0, st>>>(d_hbuf, d_shh, RR, d_hu32, d_hsc, d_hsu);
        k_down_fw256_preq<<<dim3(16, 17), 256, 0, st>>>(w, d_wsc, d_wsu, d_hu32, d_hsc, d_hsu, d_dbuf, d_shout, N_EMBD, RR);
    }, st, empty_us);
    bench_graph("A1: down_fw256_fast_inline (1-kern)", LAYERS, 40, [&](int idx){
        const uint4* w = d_w + size_t(idx % RING) * W_LEN;
        k_down_fw256_fast_inline<<<dim3(16, 17), 256, 0, st>>>(w, d_wsc, d_wsu, d_hbuf, d_shh, d_dbuf, d_shout, N_EMBD);
    }, st, empty_us);

    // (B) Combine + GR_prep Chain 2
    const size_t R_LEN = 2u * 4u * 2048u;
    const size_t D_LEN = 2u * size_t(N_USED) * 2048u;
    float *h_r = nullptr, *h_fo = nullptr, *h_sg = nullptr, *h_de = nullptr, *h_wm = nullptr, *h_inj = nullptr, *h_wn = nullptr;
    float *h_r0 = nullptr, *h_r2 = nullptr, *h_xn0 = nullptr, *h_xn2 = nullptr;
    MUSA_CHECK(musaMallocHost(&h_r, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_fo, 2u * 2048u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_sg, 2u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_de, D_LEN * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_wm, 16u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_inj, 8u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_wn, 4u * 2048u * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_r0, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_r2, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_xn0, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMallocHost(&h_xn2, R_LEN * sizeof(float)));
    for (size_t i = 0; i < R_LEN; ++i) h_r[i] = float(int(xorshift32(rng) & 0xFF) - 128) * 0.01f;
    for (size_t i = 0; i < 2u * 2048u; ++i) h_fo[i] = float(int(xorshift32(rng) & 0xFF) - 128) * 0.01f;
    for (int i = 0; i < 2; ++i) h_sg[i] = 0.25f * float(i + 1);
    for (size_t i = 0; i < D_LEN; ++i) h_de[i] = float(int(xorshift32(rng) & 0xFF) - 128) * 0.01f;
    for (int i = 0; i < 16; ++i) h_wm[i] = 0.125f;
    for (int i = 0; i < 8; ++i) h_inj[i] = 0.1f * float(i);
    for (size_t i = 0; i < 4u * 2048u; ++i) h_wn[i] = 0.5f + 0.001f * float(i & 63);

    float *d_r = nullptr, *d_fo = nullptr, *d_sg = nullptr, *d_de = nullptr, *d_wm = nullptr, *d_inj = nullptr, *d_wn = nullptr, *d_xn = nullptr, *d_ssp = nullptr;
    MUSA_CHECK(musaMalloc(&d_r, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_fo, 2u * 2048u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_sg, 2u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_de, D_LEN * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_wm, 16u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_inj, 8u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_wn, 4u * 2048u * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_xn, R_LEN * sizeof(float)));
    MUSA_CHECK(musaMalloc(&d_ssp, 2u * 4u * 16u * sizeof(float)));
    MUSA_CHECK(musaMemcpyAsync(d_fo, h_fo, 2u * 2048u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_sg, h_sg, 2u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_de, h_de, D_LEN * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_wm, h_wm, 16u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_inj, h_inj, 8u * sizeof(float), musaMemcpyHostToDevice, st));
    MUSA_CHECK(musaMemcpyAsync(d_wn, h_wn, 4u * 2048u * sizeof(float), musaMemcpyHostToDevice, st));

    MUSA_CHECK(musaMemcpyAsync(d_r, h_r, R_LEN * sizeof(float), musaMemcpyHostToDevice, st));
    k_prep_noq_t512<true><<<dim3(4, 2), 512, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, d_wn, d_xn, N_USED, EPS);
    MUSA_CHECK(musaMemcpyAsync(h_r0, d_r, R_LEN * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaMemcpyAsync(h_xn0, d_xn, R_LEN * sizeof(float), musaMemcpyDeviceToHost, st));

    MUSA_CHECK(musaMemcpyAsync(d_r, h_r, R_LEN * sizeof(float), musaMemcpyHostToDevice, st));
    k_moe_combine_ss_64cta<<<dim3(32, 2), 64, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, d_ssp, N_USED);
    k_gr_prep_scale_128cta<<<dim3(16, 4, 2), 128, 0, st>>>(d_r, d_ssp, d_wn, d_xn, EPS);
    MUSA_CHECK(musaMemcpyAsync(h_r2, d_r, R_LEN * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaMemcpyAsync(h_xn2, d_xn, R_LEN * sizeof(float), musaMemcpyDeviceToHost, st));
    MUSA_CHECK(musaStreamSynchronize(st));

    std::printf("\n=== (B) Combine + GR_prep Chain 2 (22 COLD layers) ===\n");
    check_0ulp_f32("b2 r_io vs b0", h_r0, h_r2, int(R_LEN));
    check_0ulp_f32("b2 gr_xn vs b0", h_xn0, h_xn2, int(R_LEN));
    bench_graph("b0: DO_MOE fused t512 (8CTA)", LAYERS, 60, [&](int idx){
        (void)idx;
        k_prep_noq_t512<true><<<dim3(4, 2), 512, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, d_wn, d_xn, N_USED, EPS);
    }, st, empty_us);
    bench_graph("b1: comb_128cta + prep_t512<false>", LAYERS, 60, [&](int idx){
        (void)idx;
        k_moe_combine_128cta<<<dim3(64, 2), 32, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, N_USED);
        k_prep_noq_t512<false><<<dim3(4, 2), 512, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, d_wn, d_xn, N_USED, EPS);
    }, st, empty_us);
    bench_graph("b2: comb_ss_64cta + scale_128cta", LAYERS, 60, [&](int idx){
        (void)idx;
        k_moe_combine_ss_64cta<<<dim3(32, 2), 64, 0, st>>>(d_r, d_fo, d_sg, d_de, d_wm, d_inj, d_ssp, N_USED);
        k_gr_prep_scale_128cta<<<dim3(16, 4, 2), 128, 0, st>>>(d_r, d_ssp, d_wn, d_xn, EPS);
    }, st, empty_us);

    MUSA_CHECK(musaDeviceSynchronize());
    MUSA_CHECK(musaStreamDestroy(st));
    MUSA_CHECK(musaFree(d_w)); MUSA_CHECK(musaFree(d_wsc)); MUSA_CHECK(musaFree(d_wsu));
    MUSA_CHECK(musaFree(d_hbuf)); MUSA_CHECK(musaFree(d_shh));
    MUSA_CHECK(musaFree(d_hu32)); MUSA_CHECK(musaFree(d_hsc)); MUSA_CHECK(musaFree(d_hsu));
    MUSA_CHECK(musaFree(d_dbuf)); MUSA_CHECK(musaFree(d_shout));
    MUSA_CHECK(musaFree(d_r)); MUSA_CHECK(musaFree(d_fo)); MUSA_CHECK(musaFree(d_sg));
    MUSA_CHECK(musaFree(d_de)); MUSA_CHECK(musaFree(d_wm)); MUSA_CHECK(musaFree(d_inj));
    MUSA_CHECK(musaFree(d_wn)); MUSA_CHECK(musaFree(d_xn)); MUSA_CHECK(musaFree(d_ssp));
    MUSA_CHECK(musaFreeHost(h_w)); MUSA_CHECK(musaFreeHost(h_wsc)); MUSA_CHECK(musaFreeHost(h_wsu));
    MUSA_CHECK(musaFreeHost(h_hbuf)); MUSA_CHECK(musaFreeHost(h_shh));
    MUSA_CHECK(musaFreeHost(h_ref_d)); MUSA_CHECK(musaFreeHost(h_ref_s));
    MUSA_CHECK(musaFreeHost(h_cnd_d)); MUSA_CHECK(musaFreeHost(h_cnd_s));
    MUSA_CHECK(musaFreeHost(h_r)); MUSA_CHECK(musaFreeHost(h_fo)); MUSA_CHECK(musaFreeHost(h_sg));
    MUSA_CHECK(musaFreeHost(h_de)); MUSA_CHECK(musaFreeHost(h_wm)); MUSA_CHECK(musaFreeHost(h_inj));
    MUSA_CHECK(musaFreeHost(h_wn)); MUSA_CHECK(musaFreeHost(h_r0)); MUSA_CHECK(musaFreeHost(h_r2));
    MUSA_CHECK(musaFreeHost(h_xn0)); MUSA_CHECK(musaFreeHost(h_xn2));
    std::printf("DONE_X107_MICRO_BENCH\n");
    return 0;
}
