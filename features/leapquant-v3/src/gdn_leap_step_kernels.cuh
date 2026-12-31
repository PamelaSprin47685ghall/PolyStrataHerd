#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
// Wave K (Black Magic 1) / Wave R1-B (ROCm HIP): Native Raw-FP16 32-CTA x 512T register-resident 0-LMEM GDN kernels.
// Layout: each head stores [128][128] IEEE-754 FP16 in Row-Major [v_row][k_col] (8192 floats = 32 KiB/head).
// Thread mapping: 4 threads per row (row = tid >> 2 in 0..127, g = tid & 3 in 0..3).
// Each thread holds 4 named uint4 registers (s0..s3 = 16 half2 = 32 FP16 elements) with 4-way coalesced
// stride (k_block = p*4 + g, 8 contiguous FP16s/uint4 -> 100% coalesced 128B transactions, 0 B/thread LMEM!).
// Wave M10-A2: Streaming 128-bit float4 LDS + per-word __half22float2 + __floats2half2_rn eliminates
// 32 live f00..f37 FP32 registers across the pred warp reduction (drops VGPR 120-147 -> <=64-80, 0-ULP exact!).
__device__ __forceinline__ float raw_fp16_dot8_decay(uint4 w, float dc, const float* __restrict__ k8) {
    // Wave X12-A + X14-A: Convergent "+R" fences keep head32_512 at <=71 VGPR, 0 B LMEM spill on mp_21
    // (removing them explodes mcc to V=124, PRIV=140, costing +10 ms/beat!).
    // On AMDGCN dc stays in SGPR (0 VGPR); the cross-reduction CSE barrier lives on `w` at
    // raw_fp16_update8_dotq entry so LLVM cannot keep 32 unpacked v_cvt_f32_f16 live.
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4 ka = k4[0];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(dc));
#endif
    float p;
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
        const float f0 = v.x * dc;
        const float f1 = v.y * dc;
        p = f0 * ka.x;
        p = fmaf(f1, ka.y, p);
    }
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
        const float f2 = v.x * dc;
        const float f3 = v.y * dc;
        p = fmaf(f2, ka.z, p);
        p = fmaf(f3, ka.w, p);
    }
    const float4 kb = k4[1];
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
        const float f4 = v.x * dc;
        const float f5 = v.y * dc;
        p = fmaf(f4, kb.x, p);
        p = fmaf(f5, kb.y, p);
    }
    {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
        const float f6 = v.x * dc;
        const float f7 = v.y * dc;
        p = fmaf(f6, kb.z, p);
        p = fmaf(f7, kb.w, p);
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(p));
#endif
    return p;
}

__device__ __forceinline__ uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                                       const float* __restrict__ k8,
                                                       const float* __restrict__ q8,
                                                       float& o_acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Wave R9-D: Block AMDGPU GVN from keeping 32 unpacked v_cvt_f32_f16(s0..s3) FP32 VGPRs
    // live across the pred ds_swizzle reduction (keeps compact 16-VGPR uint4 s0..s3 live, 0-ULP exact).
    asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));
#endif
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4* q4 = reinterpret_cast<const float4*>(q8);
    uint4 out_w;
    {
        const float4 ka = k4[0];
        const float4 qa = q4[0];
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
            const float f0 = v.x * dc;
            const float f1 = v.y * dc;
            const float n0 = fmaf(delta, ka.x, f0);
            const float n1 = fmaf(delta, ka.y, f1);
            o_acc = fmaf(n0, qa.x, o_acc);
            o_acc = fmaf(n1, qa.y, o_acc);
            const __half2 h = __floats2half2_rn(n0, n1);
            out_w.x = *reinterpret_cast<const unsigned int*>(&h);
        }
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
            const float f2 = v.x * dc;
            const float f3 = v.y * dc;
            const float n2 = fmaf(delta, ka.z, f2);
            const float n3 = fmaf(delta, ka.w, f3);
            o_acc = fmaf(n2, qa.z, o_acc);
            o_acc = fmaf(n3, qa.w, o_acc);
            const __half2 h = __floats2half2_rn(n2, n3);
            out_w.y = *reinterpret_cast<const unsigned int*>(&h);
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        // Wave R14-B: Retire ka/qa + o_acc for w.x/w.y and hold w.z/w.w packed until kb/qb starts
        // via pure data-dependency barrier (no memory clobber; eliminates 71..83 VGPR cliff on
        // ROCm clang 23 -> <=64 VGPR, 2 CTA/CU, 0-ULP exact).
        asm volatile("" : "+v"(out_w.x), "+v"(out_w.y), "+v"(o_acc), "+v"(w.z), "+v"(w.w));
#elif defined(__MUSA_ARCH__)
        // Wave X66: Retire ka/qa + o_acc for w.x/w.y and hold w.z/w.w packed until kb/qb starts
        // on MUSA so mcc releases ka/qa before loading kb/qb (0-ULP exact, pure register barrier).
        asm volatile("" : "+R"(out_w.x), "+R"(out_w.y), "+R"(o_acc), "+R"(w.z), "+R"(w.w));
#endif
    }
    {
        const float4 kb = k4[1];
        const float4 qb = q4[1];
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
            const float f4 = v.x * dc;
            const float f5 = v.y * dc;
            const float n4 = fmaf(delta, kb.x, f4);
            const float n5 = fmaf(delta, kb.y, f5);
            o_acc = fmaf(n4, qb.x, o_acc);
            o_acc = fmaf(n5, qb.y, o_acc);
            const __half2 h = __floats2half2_rn(n4, n5);
            out_w.z = *reinterpret_cast<const unsigned int*>(&h);
        }
        {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
            const float f6 = v.x * dc;
            const float f7 = v.y * dc;
            const float n6 = fmaf(delta, kb.z, f6);
            const float n7 = fmaf(delta, kb.w, f7);
            o_acc = fmaf(n6, qb.z, o_acc);
            o_acc = fmaf(n7, qb.w, o_acc);
            const __half2 h = __floats2half2_rn(n6, n7);
            out_w.w = *reinterpret_cast<const unsigned int*>(&h);
        }
    }
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(out_w.x));
    asm volatile("" : "+R"(out_w.y));
    asm volatile("" : "+R"(out_w.z));
    asm volatile("" : "+R"(out_w.w));
    asm volatile("" : "+R"(o_acc));
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    // Wave R14-B: Retire kb/qb + o_acc before next s_i starts (zero cross-chunk VGPR overlap, 0-ULP exact).
    asm volatile("" : "+v"(out_w.z), "+v"(out_w.w), "+v"(o_acc));
#endif
    return out_w;
}

// Wave X58 Lever B: 128x128 symmetric per-row INT8 + FP16 scale GDN state compression.
// Stored in-place inside the existing 32 KiB/head slot: [0, 16384) int8_t[128][128] +
// [16384, 20480) 512x4 binary16 per-8 thread-private scales = 20480 B/head (-37.5% DRAM bandwidth, 0-barrier).
static_assert(kInt8RowScaleOffset == 16384u && kRawInt8HeadBytes == 20480u,
              "Wave X61 INT8 GDN state layout must be 16384 B matrix + 4096 B per-8 fp16 scales = 20480 B/head");

__device__ __forceinline__ float raw_int8_byte_to_float(unsigned int word, int shift) {
    return float(static_cast<signed char>(static_cast<unsigned char>((word >> shift) & 0xffu)));
}

__device__ __forceinline__ unsigned int raw_int8_quant_byte(float v, float inv_sc) {
    if (!isfinite(v) || inv_sc <= 0.0f) return 0u;
    int q = int(rintf(v * inv_sc));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<unsigned int>(static_cast<unsigned char>(static_cast<signed char>(q)));
}

[[maybe_unused]] __device__ __forceinline__ float raw_int8_dot8_decay(uint2 w, float sc_dc, const float* __restrict__ k8) {
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4 ka = k4[0];
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(sc_dc));
#endif
    float p = (raw_int8_byte_to_float(w.x, 0) * sc_dc) * ka.x;
    p = fmaf(raw_int8_byte_to_float(w.x, 8) * sc_dc, ka.y, p);
    p = fmaf(raw_int8_byte_to_float(w.x, 16) * sc_dc, ka.z, p);
    p = fmaf(raw_int8_byte_to_float(w.x, 24) * sc_dc, ka.w, p);
    const float4 kb = k4[1];
    p = fmaf(raw_int8_byte_to_float(w.y, 0) * sc_dc, kb.x, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 8) * sc_dc, kb.y, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 16) * sc_dc, kb.z, p);
    p = fmaf(raw_int8_byte_to_float(w.y, 24) * sc_dc, kb.w, p);
    return p;
}

__device__ __forceinline__ uint2 raw_int8_pack_4sc(float s0, float s1, float s2, float s3) {
    const unsigned int u0 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s0)));
    const unsigned int u1 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s1)));
    const unsigned int u2 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s2)));
    const unsigned int u3 = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(s3)));
    return make_uint2(u0 | (u1 << 16), u2 | (u3 << 16));
}

__device__ __forceinline__ void raw_int8_unpack_4sc(uint2 p, float& s0, float& s1, float& s2, float& s3) {
    s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.x & 0xffffu)));
    s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.x >> 16)));
    s2 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.y & 0xffffu)));
    s3 = __half2float(__ushort_as_half(static_cast<unsigned short>(p.y >> 16)));
}

// Wave X61: Single-pass fused unpack + update + dotq + per-8 amax + quantize (0-barrier, 0-SMEM, 0-recompute).
[[maybe_unused]] __device__ __forceinline__ uint2 raw_int8_update8_dotq_requant(uint2 w, float sc_dc, float delta,
                                                               const float* __restrict__ k8,
                                                               const float* __restrict__ q8,
                                                               float& o_acc, float& out_sc) {
    const float4* k4 = reinterpret_cast<const float4*>(k8);
    const float4* q4 = reinterpret_cast<const float4*>(q8);
    const float4 ka = k4[0];
    const float4 qa = q4[0];
    const float n0 = fmaf(delta, ka.x, raw_int8_byte_to_float(w.x, 0) * sc_dc);
    const float n1 = fmaf(delta, ka.y, raw_int8_byte_to_float(w.x, 8) * sc_dc);
    const float n2 = fmaf(delta, ka.z, raw_int8_byte_to_float(w.x, 16) * sc_dc);
    const float n3 = fmaf(delta, ka.w, raw_int8_byte_to_float(w.x, 24) * sc_dc);
    o_acc = fmaf(n0, qa.x, o_acc);
    o_acc = fmaf(n1, qa.y, o_acc);
    o_acc = fmaf(n2, qa.z, o_acc);
    o_acc = fmaf(n3, qa.w, o_acc);
    const float4 kb = k4[1];
    const float4 qb = q4[1];
    const float n4 = fmaf(delta, kb.x, raw_int8_byte_to_float(w.y, 0) * sc_dc);
    const float n5 = fmaf(delta, kb.y, raw_int8_byte_to_float(w.y, 8) * sc_dc);
    const float n6 = fmaf(delta, kb.z, raw_int8_byte_to_float(w.y, 16) * sc_dc);
    const float n7 = fmaf(delta, kb.w, raw_int8_byte_to_float(w.y, 24) * sc_dc);
    o_acc = fmaf(n4, qb.x, o_acc);
    o_acc = fmaf(n5, qb.y, o_acc);
    o_acc = fmaf(n6, qb.z, o_acc);
    o_acc = fmaf(n7, qb.w, o_acc);
    const float a01 = fmaxf(isfinite(n0) ? fabsf(n0) : 0.0f, isfinite(n1) ? fabsf(n1) : 0.0f);
    const float a23 = fmaxf(isfinite(n2) ? fabsf(n2) : 0.0f, isfinite(n3) ? fabsf(n3) : 0.0f);
    const float a45 = fmaxf(isfinite(n4) ? fabsf(n4) : 0.0f, isfinite(n5) ? fabsf(n5) : 0.0f);
    const float a67 = fmaxf(isfinite(n6) ? fabsf(n6) : 0.0f, isfinite(n7) ? fabsf(n7) : 0.0f);
    const float amax = fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
    float new_sc = 0.0f;
    float inv_sc = 0.0f;
    if (isfinite(amax) && amax > 0.0f) {
        const __half h_sc = __float2half_rn(amax * (1.0f / 127.0f));
        new_sc = __half2float(h_sc);
        if (isfinite(new_sc) && new_sc > 0.0f) inv_sc = 1.0f / new_sc;
        else new_sc = 0.0f;
    }
    out_sc = new_sc;
    if (inv_sc <= 0.0f) return make_uint2(0u, 0u);
    uint2 out_w;
    out_w.x = raw_int8_quant_byte(n0, inv_sc) |
              (raw_int8_quant_byte(n1, inv_sc) << 8) |
              (raw_int8_quant_byte(n2, inv_sc) << 16) |
              (raw_int8_quant_byte(n3, inv_sc) << 24);
    out_w.y = raw_int8_quant_byte(n4, inv_sc) |
              (raw_int8_quant_byte(n5, inv_sc) << 8) |
              (raw_int8_quant_byte(n6, inv_sc) << 16) |
              (raw_int8_quant_byte(n7, inv_sc) << 24);
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(out_w.x));
    asm volatile("" : "+R"(out_w.y));
#endif
    return out_w;
}

__global__ void __launch_bounds__(512) leap_gdn_int8_to_fp32_musa_kernel(
    const float* __restrict__ src_int8, float* __restrict__ dst_fp32) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const unsigned char* head_bytes =
        reinterpret_cast<const unsigned char*>(src_int8 + std::size_t(h) * kRawFp16HeadFloats);
    const uint2* sp = reinterpret_cast<const uint2*>(head_bytes) + std::size_t(row) * 16u;
    const uint2 sc_pack = reinterpret_cast<const uint2*>(head_bytes + kInt8RowScaleOffset)[tid];
    float sc_arr[4];
    raw_int8_unpack_4sc(sc_pack, sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]);
    float* dp = dst_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const uint2 w = sp[kb];
        const float blk_sc = sc_arr[p];
        float* d8 = dp + kb * 8;
        d8[0] = raw_int8_byte_to_float(w.x, 0) * blk_sc;
        d8[1] = raw_int8_byte_to_float(w.x, 8) * blk_sc;
        d8[2] = raw_int8_byte_to_float(w.x, 16) * blk_sc;
        d8[3] = raw_int8_byte_to_float(w.x, 24) * blk_sc;
        d8[4] = raw_int8_byte_to_float(w.y, 0) * blk_sc;
        d8[5] = raw_int8_byte_to_float(w.y, 8) * blk_sc;
        d8[6] = raw_int8_byte_to_float(w.y, 16) * blk_sc;
        d8[7] = raw_int8_byte_to_float(w.y, 24) * blk_sc;
    }
}

__global__ void __launch_bounds__(512) leap_gdn_fp32_to_int8_musa_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_int8) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const float* sp = src_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
    unsigned char* head_bytes =
        reinterpret_cast<unsigned char*>(dst_int8 + std::size_t(h) * kRawFp16HeadFloats);
    uint2* dp = reinterpret_cast<uint2*>(head_bytes) + std::size_t(row) * 16u;
    float sc_arr[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const float* s8 = sp + kb * 8;
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = s8[j];
            if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
        }
        float blk_sc = 0.0f;
        float inv_sc = 0.0f;
        if (isfinite(amax) && amax > 0.0f) {
            const __half h_sc = __float2half_rn(amax * (1.0f / 127.0f));
            blk_sc = __half2float(h_sc);
            if (isfinite(blk_sc) && blk_sc > 0.0f) inv_sc = 1.0f / blk_sc;
            else blk_sc = 0.0f;
        }
        sc_arr[p] = blk_sc;
        uint2 w = make_uint2(0u, 0u);
        if (inv_sc > 0.0f) {
            w.x = raw_int8_quant_byte(s8[0], inv_sc) |
                  (raw_int8_quant_byte(s8[1], inv_sc) << 8) |
                  (raw_int8_quant_byte(s8[2], inv_sc) << 16) |
                  (raw_int8_quant_byte(s8[3], inv_sc) << 24);
            w.y = raw_int8_quant_byte(s8[4], inv_sc) |
                  (raw_int8_quant_byte(s8[5], inv_sc) << 8) |
                  (raw_int8_quant_byte(s8[6], inv_sc) << 16) |
                  (raw_int8_quant_byte(s8[7], inv_sc) << 24);
        }
        dp[kb] = w;
    }
    reinterpret_cast<uint2*>(head_bytes + kInt8RowScaleOffset)[tid] =
        raw_int8_pack_4sc(sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]);
}

__global__ void __launch_bounds__(512) leap_gdn_raw_fp16_to_fp32_musa_kernel(
    const float* __restrict__ src_fp16, float* __restrict__ dst_fp32) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const uint4* sp = reinterpret_cast<const uint4*>(src_fp16 + std::size_t(h) * kRawFp16HeadFloats) + std::size_t(row) * 16u;
    float* dp = dst_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const uint4 w = sp[kb];
        float* d8 = dp + kb * 8;
        d8[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu)));
        d8[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16)));
        d8[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu)));
        d8[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16)));
        d8[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu)));
        d8[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16)));
        d8[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu)));
        d8[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16)));
    }
}

__global__ void __launch_bounds__(512) leap_gdn_fp32_to_raw_fp16_musa_kernel(
    const float* __restrict__ src_fp32, float* __restrict__ dst_fp16) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int row = tid >> 2;
    const int g = tid & 3;
    const float* sp = src_fp32 + std::size_t(h) * kFp32HeadFloats + std::size_t(row) * 128u;
    uint4* dp = reinterpret_cast<uint4*>(dst_fp16 + std::size_t(h) * kRawFp16HeadFloats) + std::size_t(row) * 16u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = p * 4 + g;
        const float* s8 = sp + kb * 8;
        uint4 w;
        w.x = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[0]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[1]))) << 16);
        w.y = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[2]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[3]))) << 16);
        w.z = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[4]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[5]))) << 16);
        w.w = static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[6]))) |
              (static_cast<unsigned>(__half_as_ushort(__float2half_rn(s8[7]))) << 16);
        dp[kb] = w;
    }
}

template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0,
          bool WRITE_PH128 = false, bool ZERO_SHFL = false, bool PARK_ARGS = false,
          bool INT8_STATE = false, bool TID_ITER_FENCE = false, bool PRED_O_0SHFL = false,
          bool WRITE_HAMAX = false>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    const float* __restrict__ qkv_p,
    const float* __restrict__ dec_p,
    const float* __restrict__ shr_p,
    float* __restrict__ state_h,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int h, int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state_base, std::size_t snap_stride, unsigned snaps,
    int ph128_row_base = 0, int ph128_total_rows = 0,
    float* __restrict__ head_amax_out = nullptr) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(!(WRITE_HAMAX && (WRITE_Q8 || WRITE_PH128)),
                  "WRITE_HAMAX requires FP32-only output");
    static_assert(!(PARK_ARGS && ZERO_SHFL),
                  "PARK_ARGS reuses the ZERO_SHFL reduction storage and cannot be combined with it");
    static_assert(!(PRED_O_0SHFL && ZERO_SHFL),
                  "PRED_O_0SHFL is only for ZERO_SHFL=false");
    struct GdnPredOBufEmpty { float a[1]; };
    struct GdnPredOBufFull { float a[kHeadDim]; };
    const int tid = int(threadIdx.x);
    // Wave X12-A: Power-of-two bitmask fast path eliminates 30-inst 64-bit Newton-Raphson div in bb.3.
    // Non-pow2 fallback uses repeated subtraction so LLVM never lowers `%` to bare v_rcp_f32.
    int hk;
    if ((k_heads & (k_heads - 1)) == 0) {
        hk = h & (k_heads - 1);
    } else {
        hk = h;
        if (k_heads > 0) {
            while (hk >= k_heads) hk -= k_heads;
        }
    }
    const int row = tid >> 2;
    const int g = tid & 3;
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const uint32_t z_stride_u = uint32_t(z_row_stride);
    int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (WRITE_PH128 && FIXED_ROWS >= 2) {
        // Wave R18-B1: Prevent AMDGCN from hoisting FIXED_ROWS>=2 PH128 loop invariants across
        // iterations (drops head32<F2/F3/F4,P1> from 66/76 -> <=59 VGPR, 0 spill, 2 CTA/CU).
        asm volatile("" : "+s"(loop_rows));
    }
#endif
#if defined(__MUSA_ARCH__)
    if constexpr (FIXED_ROWS >= 2) {
        asm volatile("" : "+R"(loop_rows));
    }
#endif

    uint4* sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint2* sp_i8 = reinterpret_cast<uint2*>(state_h) + std::size_t(row) * 16u;
    uint2* sc_i8_ptr =
        reinterpret_cast<uint2*>(reinterpret_cast<unsigned char*>(state_h) + kInt8RowScaleOffset);
    uint4 s0{}, s1{}, s2{}, s3{};
    uint2 q0{}, q1{}, q2{}, q3{};
    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    if constexpr (INT8_STATE) {
        q0 = sp_i8[g];
        q1 = sp_i8[4 + g];
        q2 = sp_i8[8 + g];
        q3 = sp_i8[12 + g];
        raw_int8_unpack_4sc(sc_i8_ptr[tid], sc0, sc1, sc2, sc3);
    } else {
        s0 = sp[g];
        s1 = sp[4 + g];
        s2 = sp[8 + g];
        s3 = sp[12 + g];
    }

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    alignas(8) __shared__ union {
        float s_red1[ZERO_SHFL ? kHeadDim : 1];
        unsigned char park_raw[PARK_ARGS ? 112 : 1];
    } s_red1_u;
    __shared__ typename std::conditional<PRED_O_0SHFL, GdnPredOBufFull, GdnPredOBufEmpty>::type s_po_u;
    __shared__ float s_warp[16];
    // Wave X44: warp0-only PH128 tail scratch (32 lanes; single slot when PH128 is off).
    __shared__ union {
        float s_ph_amax[WRITE_PH128 ? 32 : 1];
        std::uint32_t s_ph_lsum[WRITE_PH128 ? 32 : 1];
    } s_ph_u;
    if constexpr (!WRITE_PH128) {
        (void)s_ph_u;
    }
    struct OvGdnParkArgsFull {
        const float* qkv_p;
        const float* dec_p;
        const float* shr_p;
        float* out_p;
        const float* z_p;
        const float* o_norm;
        void* q8_p;
        float* snap_state_base;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        float eps;
        unsigned snaps;
        int h;
        int k_heads;
        int v_heads;
        int ph128_row_base;
        int ph128_total_rows;
        bool output_sigmoid;
    };
    static_assert(!PARK_ARGS || sizeof(OvGdnParkArgsFull) <= 112,
                  "PARK_ARGS storage exceeds the reused s_red1 slot");
    if constexpr (PARK_ARGS) {
        auto& s_args = *reinterpret_cast<OvGdnParkArgsFull*>(s_red1_u.park_raw);
        if (tid == 0) {
            s_args.qkv_p = qkv_p;
            s_args.dec_p = dec_p;
            s_args.shr_p = shr_p;
            s_args.out_p = out_p;
            s_args.z_p = z_p;
            s_args.o_norm = o_norm;
            s_args.q8_p = q8_p;
            s_args.snap_state_base = snap_state_base;
            s_args.z_row_stride = z_row_stride;
            s_args.snap_stride = snap_stride;
            s_args.eps = eps;
            s_args.snaps = snaps;
            s_args.h = h;
            s_args.k_heads = k_heads;
            s_args.v_heads = v_heads;
            s_args.ph128_row_base = ph128_row_base;
            s_args.ph128_total_rows = ph128_total_rows;
            s_args.output_sigmoid = output_sigmoid;
        }
        __syncthreads();
    }

    const int k_off0 = g << 3;

#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        if constexpr (PARK_ARGS) {
            const __volatile__ auto& sa =
                *reinterpret_cast<OvGdnParkArgsFull*>(s_red1_u.park_raw);
            qkv_p = sa.qkv_p;
            dec_p = sa.dec_p;
            shr_p = sa.shr_p;
            out_p = sa.out_p;
            z_p = sa.z_p;
            o_norm = sa.o_norm;
            q8_p = sa.q8_p;
            snap_state_base = sa.snap_state_base;
            z_row_stride = sa.z_row_stride;
            snap_stride = sa.snap_stride;
            eps = sa.eps;
            snaps = sa.snaps;
            h = sa.h;
            k_heads = sa.k_heads;
            v_heads = sa.v_heads;
            ph128_row_base = sa.ph128_row_base;
            ph128_total_rows = sa.ph128_total_rows;
            output_sigmoid = sa.output_sigmoid;
        }
        if constexpr (FIXED_ROWS == 0) {
#if defined(__MUSA_ARCH__)
            asm volatile("" : "+R"(t) :: "memory");
#endif
        }
        if constexpr (TID_ITER_FENCE) {
#if defined(__MUSA_ARCH__)
            int tid_iter = int(threadIdx.x);
            asm volatile("" : "+R"(tid_iter));
#endif
        }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        if constexpr (FIXED_ROWS >= 2) {
            // Wave R14-B: Prevent AMDGCN from overlapping FIXED_ROWS=3,4 induction state across
            // iterations (drops F3/F4 from 65 -> <=64 VGPR, 0 spill, unlocking 2 CTA/CU).
            asm volatile("" : "+s"(t));
        }
#endif
        const float* qkv_t = qkv_p + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            if constexpr (!INLINE_L2_QK) s_q[tid] = qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            if constexpr (!INLINE_L2_QK) s_k[tid - kHeadDim] = qk_val;
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }
        if constexpr (INLINE_L2_QK) {
            static_assert(kHeadDim == 128, "INLINE_L2_QK kInvSqrtHeadDim assumes kHeadDim == 128");
            constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f) == 0x3db504f3
            // Wave X28-B: Restore 0-shfl SMEM reduction for high-CTA seqs8 (256 CTA x 512T = 32 sub-warps/MP
            // Cluster mutex contention) while keeping 32-CTA contention-free warp-shuffle intact when ZERO_SHFL=false.
            if constexpr (ZERO_SHFL) {
                if (tid < kHeadDim) {
                    s_q[tid] = qk_val * qk_val;
                } else if (tid < 2 * kHeadDim) {
                    s_k[tid - kHeadDim] = qk_val * qk_val;
                }
                __syncthreads();
                if constexpr (EXACT_SQRT) {
                    if (tid < 16) {
                        s_out[tid] = musa_fold_sum128_lane(s_q, tid);
                    } else if (tid >= kHeadDim && tid < kHeadDim + 16) {
                        s_out[16 + (tid - kHeadDim)] = musa_fold_sum128_lane(s_k, tid - kHeadDim);
                    }
                    __syncthreads();
                    if (tid == 0 || tid == kHeadDim) {
                        const float* b = (tid == 0) ? s_out : (s_out + 16);
                        float r0 = 0.0f, r1 = 0.0f;
#pragma unroll 1
                        for (int half = 0; half < 2; ++half) {
                            const float* hb = b + half * 8;
                            const float q0 = (hb[0] + hb[1]) + (hb[2] + hb[3]);
                            const float q1 = (hb[4] + hb[5]) + (hb[6] + hb[7]);
                            if (half == 0) r0 = q0 + q1;
                            else           r1 = q0 + q1;
                        }
                        const float ss = r0 + r1;
                        s_warp[tid >> 5] = sqrtf(ss + eps);
                    }
                } else {
                    if (tid < 64) {
                        const int w = tid >> 3;
                        const int j = tid & 7;
                        const float* src = (w < 4) ? (s_q + w * 32) : (s_k + (w - 4) * 32);
                        s_out[tid] = (src[j] + src[j + 16]) + (src[j + 8] + src[j + 24]);
                    }
                    __syncthreads();
                    if (tid < 8) {
                        const float* p = s_out + tid * 8;
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const float bj = p[j] + p[j + 4];
                            if (j == 0)      b0 = bj;
                            else if (j == 1) b1 = bj;
                            else if (j == 2) b2 = bj;
                            else             b3 = bj;
                        }
                        s_warp[tid] = (b0 + b2) + (b1 + b3);
                    }
                }
            } else {
                if constexpr (EXACT_SQRT) {
                    if (tid < kHeadDim) {
                        s_q[tid] = qk_val * qk_val;
                    } else if (tid < 2 * kHeadDim) {
                        s_k[tid - kHeadDim] = qk_val * qk_val;
                    }
                    __syncthreads();

                    // Match block_sum_128: fold the eight strided terms before the sixteen-lane tree.
                    // Wave CDM-9E (E2): Compute scalar sqrtf(ss + eps) on 2 lanes (tid==0, tid==128) and
                    // broadcast via s_warp[0]/[4] (cuts 256 -> 2 SFU sqrtf calls, 0-ULP bit-exact!).
                    const int lane = tid % kHeadDim;
                    if (tid < 2 * kHeadDim && lane < 32) {
                        const float* squares = (tid < kHeadDim) ? s_q : s_k;
                        float ss = (lane < 16) ? musa_fold_sum128_lane(squares, lane) : 0.0f;
#pragma unroll
#if defined(__MUSA_BUILD__)
                        for (int off = 1; off <= 8; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
#else
                        for (int off = 1; off <= 8; off <<= 1) ss += leap_shfl_xor32(ss, off);
#endif
                        if (lane == 0) s_warp[tid >> 5] = sqrtf(ss + eps);
                    }
                    // The barrier below publishes both denominators before any thread overwrites the squares.
                } else {
                    // Wave X12-A: Guard warp-reduce to active Warps 0..7 (eliminates 8 dead warps x 5 MUTEX_LOCK_CLUSTER).
                    if (tid < 2 * kHeadDim) {
                        float sq = qk_val * qk_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
#else
                        for (int off = 16; off > 0; off >>= 1) sq += leap_shfl_xor32(sq, off);
#endif
                        if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
                    }
                }
            }
            __syncthreads();
            if (tid < kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    const float denom = s_warp[0];
                    s_q[tid] = (qk_val / denom) * kInvSqrtHeadDim;
                } else {
                    const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
#if !defined(__MUSA_BUILD__)
                    s_q[tid] = qk_val * rsqrtf(ss + eps) * kInvSqrtHeadDim;
#else
                    s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
#endif
                }
            } else if (tid < 2 * kHeadDim) {
                if constexpr (EXACT_SQRT) {
                    const float denom = s_warp[4];
                    s_k[tid - kHeadDim] = qk_val / denom;
                } else {
                    const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
#if !defined(__MUSA_BUILD__)
                    s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps);
#else
                    s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
#endif
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }

#if defined(__MUSA_ARCH__)
        if constexpr (INT8_STATE) {
            asm volatile("" : "+R"(q0.x)); asm volatile("" : "+R"(q0.y));
            asm volatile("" : "+R"(q1.x)); asm volatile("" : "+R"(q1.y));
            asm volatile("" : "+R"(q2.x)); asm volatile("" : "+R"(q2.y));
            asm volatile("" : "+R"(q3.x)); asm volatile("" : "+R"(q3.y));
        } else {
            asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
            asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
            asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
            asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
            asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
            asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
            asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
            asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
        }
#endif
        const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = 0.0f;
        if constexpr (INT8_STATE) {
            pred = raw_int8_dot8_decay(q0, sc0 * dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q1, sc1 * dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q2, sc2 * dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_int8_dot8_decay(q3, sc3 * dc, s_k + k_off0 + 96);
        } else {
            pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
            asm volatile("" ::: "memory");
            pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        }
        if constexpr (ZERO_SHFL) {
            if (g == 0)      s_out[row] = pred;
            else if (g == 2) s_red1_u.s_red1[row] = pred;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + pred;
            else if (g == 3) s_red1_u.s_red1[row] = s_red1_u.s_red1[row] + pred;
            __syncthreads();
            pred = s_out[row] + s_red1_u.s_red1[row];
        } else if constexpr (PRED_O_0SHFL) {
            if (g == 0)      s_out[row] = pred;
            else if (g == 2) s_po_u.a[row] = pred;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + pred;
            else if (g == 3) s_po_u.a[row] = s_po_u.a[row] + pred;
            __syncthreads();
            pred = s_out[row] + s_po_u.a[row];
        } else {
#if defined(__MUSA_BUILD__)
            pred += __shfl_xor_sync(0xffffffffu, pred, 1);
            pred += __shfl_xor_sync(0xffffffffu, pred, 2);
#else
            pred += leap_shfl_xor32(pred, 1);
            pred += leap_shfl_xor32(pred, 2);
#endif
        }

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        if constexpr (INT8_STATE) {
            if (v_heads > 0) {
                q0 = raw_int8_update8_dotq_requant(q0, sc0 * dc, delta, s_k + k_off0, s_q + k_off0, o, sc0);
            }
            asm volatile("" ::: "memory");
            q1 = raw_int8_update8_dotq_requant(q1, sc1 * dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o, sc1);
            asm volatile("" ::: "memory");
            q2 = raw_int8_update8_dotq_requant(q2, sc2 * dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o, sc2);
            asm volatile("" ::: "memory");
            q3 = raw_int8_update8_dotq_requant(q3, sc3 * dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o, sc3);
        } else {
            // Wave X33-C2 (Variant A2): runtime-true CTA-uniform guard splits bb.157 so the pred barrier
            // and the ZERO_SHFL WAR __syncthreads() no longer share one basic block (eliminates the
            // invalid 1,3,0,0 BARRIER_LM encoding and maxBarPerBB=2 deadlock while preserving every
            // barrier and strict 0-ULP arithmetic).
            if (v_heads > 0) {
                s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
            }
            asm volatile("" ::: "memory");
            s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
            asm volatile("" ::: "memory");
            s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
            asm volatile("" ::: "memory");
            s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);
        }
        float o_val = 0.0f;
        if constexpr (ZERO_SHFL) {
            __syncthreads();
            if (g == 0)      s_out[row] = o;
            else if (g == 2) s_red1_u.s_red1[row] = o;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + o;
            else if (g == 3) s_red1_u.s_red1[row] = s_red1_u.s_red1[row] + o;
            __syncthreads();

            // Wave M5-B1 + Wave X2 + Wave X28-B: Disjoint s_warp[8..11] + 0-shfl RMSNorm via dead s_v[0..127].
            if (tid < kHeadDim) {
                o_val = s_out[tid] + s_red1_u.s_red1[tid];
                s_v[tid] = o_val * o_val;
            }
            __syncthreads();
            if (tid < 4) {
                const float* p = s_v + tid * 32;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const float u_lo = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
                    const float u_hi = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
                    const float bj = u_lo + u_hi;
                    if (j == 0)      b0 = bj;
                    else if (j == 1) b1 = bj;
                    else if (j == 2) b2 = bj;
                    else             b3 = bj;
                }
                s_warp[8 + tid] = (b0 + b2) + (b1 + b3);
            }
            __syncthreads();
        } else if constexpr (PRED_O_0SHFL) {
            __syncthreads();
            if (g == 0)      s_out[row] = o;
            else if (g == 2) s_po_u.a[row] = o;
            __syncthreads();
            if (g == 1)      s_out[row] = s_out[row] + o;
            else if (g == 3) s_po_u.a[row] = s_po_u.a[row] + o;
            __syncthreads();
            if (tid < kHeadDim) {
                o_val = s_out[tid] + s_po_u.a[tid];
                float o_sq = o_val * o_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
#else
                for (int off = 16; off > 0; off >>= 1) o_sq += leap_shfl_xor32(o_sq, off);
#endif
                if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
            }
            __syncthreads();
        } else {
#if defined(__MUSA_BUILD__)
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
#else
            o += leap_shfl_xor32(o, 1);
            o += leap_shfl_xor32(o, 2);
#endif

            if (g == 0) s_out[row] = o;
            __syncthreads();

            // Wave M5-B1: Disjoint s_warp[8..11] for RMSNorm breaks WAR with next-row INLINE_L2_QK s_warp[0..7],
            // eliminating the inter-row __syncthreads() across rows >= 2 with zero extra SMEM!
            if (tid < kHeadDim) {
                o_val = s_out[tid];
                float o_sq = o_val * o_val;
#pragma unroll
#if defined(__MUSA_BUILD__)
                for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
#else
                for (int off = 16; off > 0; off >>= 1) o_sq += leap_shfl_xor32(o_sq, off);
#endif
                if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
            }
            __syncthreads();
        }

        float val = 0.0f;
        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            const float z_val = z_p[uint32_t(t) * z_stride_u + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tid)];
            const float on_val = o_norm[tid];
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
#if defined(__MUSA_BUILD__)
            val = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val * dev_output_gate(z_val, output_sigmoid);
#else
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * on_val * dev_output_gate(z_val, output_sigmoid);
#endif
            if constexpr (!WRITE_PH128) {
                out_p[out_base + tid] = val;
            } else {
                if (out_p) out_p[out_base + tid] = val;
            }
        }
        if constexpr (WRITE_HAMAX) {
            if (head_amax_out) {
                if (tid < kHeadDim) {
                    float am = fabsf(val);
#pragma unroll
#if defined(__MUSA_BUILD__)
                    for (int off = 16; off > 0; off >>= 1) {
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    }
#else
                    for (int off = 16; off > 0; off >>= 1) {
                        am = fmaxf(am, leap_shfl_xor32(am, off));
                    }
#endif
                    if ((tid & 31) == 0) s_warp[12 + (tid >> 5)] = am;
                }
                __syncthreads();
                if (tid == 0) {
                    const float hmax = fmaxf(fmaxf(s_warp[12], s_warp[13]), fmaxf(s_warp[14], s_warp[15]));
                    head_amax_out[uint32_t(t) * uint32_t(v_heads) + uint32_t(h)] = hmax;
                }
            }
        }
        if constexpr (WRITE_PH128) {
            // Wave X12-A: Native addrspace(1) q8_p + dead s_out[0..127] single-barrier PH128 (+0 B SMEM).
            // Eliminates 4-warp MUTEX contention (tid<128 only stores s_out[tid]=val), generic ST_B32
            // dispatch, and inter-row Barrier B (s_out is untouched by next-row qkv/INLINE_L2_QK
            // before its barrier, letting Warps 1..15 overlap snap ST_B128 + next-row qkv with Warp 0).
            if (q8_p) {
                if (tid < kHeadDim) {
                    s_out[tid] = val;
                }
                __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
                if (tid < 32) {
                    // Wave R18-B1: HIP Wave32 single-load shuffle reduction for 128-dim head amax & sum
                    // (eliminates 32x32 O(32) scan, drops VGPR <= 59, 0 spill, 0 rcpf, bit-exact 0-ULP).
                    const float4* const so4 = reinterpret_cast<const float4*>(s_out);
                    const float4 qv = so4[tid];
                    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                     fmaxf(fabsf(qv.z), fabsf(qv.w)));
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float amax = am;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    uint32_t packed = 0x80808080u;
                    uint32_t lsum = 4u * 128u;
                    if (amax > 0.0f) {
                        auto q_byte = [&](float v) -> uint32_t {
                            int q = int(rintf(v * inv));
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
                    lsum += __shfl_xor(lsum, 16, 32);
                    lsum += __shfl_xor(lsum, 8, 32);
                    lsum += __shfl_xor(lsum, 4, 32);
                    lsum += __shfl_xor(lsum, 2, 32);
                    lsum += __shfl_xor(lsum, 1, 32);
                    auto* base_u8 = static_cast<uint8_t*>(q8_p);
                    const uint32_t ph_tot = (ph128_total_rows > 0) ? uint32_t(ph128_total_rows) : uint32_t(loop_rows);
                    const uint32_t ph_row = uint32_t(ph128_row_base + t);
                    const uint32_t dst_u32_off = (ph_row * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                    reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
                    if (tid == 0) {
                        const uint32_t h_sum = lsum;
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = ph_row * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = ph_tot * d_inner;
                        const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
                }
#else
                {
                    // Wave X44: MUSA/CUDA 32-lane SMEM reduction (0-shfl per the 512T iron law).
                    // The bare block balances braces across the HIP/non-HIP split: HIP keeps
                    // its `if (tid < 32)` guard, while here all threads must reach the two
                    // convergent __syncthreads() below (a barrier inside `tid < 32` would hang).
                    // amax is a max and h_sum an integer sum, so combining per-lane partials is
                    // bit-identical (0-ULP): each lane reads only its own float4 of s_out,
                    // quantizes only its own 4 values, and partials combine in lane order.
                    // s_ph_* scratch is warp0-only and warp0 program order plus the next row
                    // existing barriers keep it race-free without a trailing barrier.
                    const float4* const so4 = reinterpret_cast<const float4*>(s_out);
                    float4 qv{};
                    if (tid < 32) {
                        qv = so4[tid];
                        float am = fmaxf(fabsf(qv.x), fabsf(qv.y));
                        am = fmaxf(am, fabsf(qv.z));
                        am = fmaxf(am, fabsf(qv.w));
                        s_ph_u.s_ph_amax[tid] = am;
                    }
                    __syncthreads();
                    float amax = 0.0f;
                    if (tid < 32) {
                        float am = 0.0f;
                        for (int k = 0; k < 32; ++k) am = fmaxf(am, s_ph_u.s_ph_amax[k]);
                        amax = am;
                    }
                    __syncthreads();
                    if (tid < 32) {
#if defined(__MUSA_BUILD__)
                        const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
#else
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
                        auto q_byte = [&](float v) -> uint32_t {
#if defined(__MUSA_ARCH__)
                            int q = __float2int_rn(v * inv);
#else
                            int q = int(rintf(v * inv));
#endif
                            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                            return uint32_t(q + 128);
                        };
                        uint32_t packed = 0x80808080u;
                        uint32_t lsum = 4u * 128u;
                        if (amax > 0.0f) {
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
                        s_ph_u.s_ph_lsum[tid] = lsum;
                        auto* base_u8 = static_cast<uint8_t*>(q8_p);
                        const uint32_t ph_row = uint32_t(ph128_row_base + t);
                        const uint32_t dst_u32_off = (ph_row * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                        reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t h_sum = 128u * 128u;
                        if (amax > 0.0f) {
                            uint32_t s = 0u;
                            for (int k = 0; k < 32; ++k) s += s_ph_u.s_ph_lsum[k];
                            h_sum = s;
                        }
                        auto* base_u8 = static_cast<uint8_t*>(q8_p);
                        const uint32_t ph_tot = (ph128_total_rows > 0) ? uint32_t(ph128_total_rows) : uint32_t(loop_rows);
                        const uint32_t ph_row = uint32_t(ph128_row_base + t);
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = ph_row * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = ph_tot * d_inner;
                        const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
                }
#endif
            }
        }
        if constexpr (WRITE_Q8) {
#if defined(__MUSA_BUILD__)
            if constexpr (ZERO_SHFL) {
                if (q8_p) {
                    if (tid < kHeadDim) s_q[tid] = val;
                    __syncthreads();
                    if (tid < 4) {
                        const float* p = s_q + tid * 32;
                        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
                        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const float a0 = p[j], a1 = p[j + 16], a2 = p[j + 8], a3 = p[j + 24];
                            const float b0 = p[j + 4], b1 = p[j + 20], b2 = p[j + 12], b3 = p[j + 28];
                            const float am_lo = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                            const float am_hi = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
                            const float amj = fmaxf(am_lo, am_hi);
                            const float qs_lo = (a0 + a1) + (a2 + a3);
                            const float qs_hi = (b0 + b1) + (b2 + b3);
                            const float qsj = qs_lo + qs_hi;
                            if (j == 0)      { m0 = amj; q0 = qsj; }
                            else if (j == 1) { m1 = amj; q1 = qsj; }
                            else if (j == 2) { m2 = amj; q2 = qsj; }
                            else             { m3 = amj; q3 = qsj; }
                        }
                        s_k[tid] = fmaxf(fmaxf(m0, m2), fmaxf(m1, m3));
                        s_k[4 + tid] = (q0 + q2) + (q1 + q3);
                    }
                    __syncthreads();
                    if (tid < kHeadDim) {
                        const int b = tid >> 5;
                        const float amax = s_k[b];
                        const float qsum = s_k[4 + b];
                        auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                        const float fs = strata::kernels::q8_1_finite(qsum);
                        blocks[b].qs[tid & 31] = q_i;
                        if ((tid & 31) == 0) {
                            blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                            blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                        }
                    }
                    if (t + 1 < loop_rows) __syncthreads();
                }
            } else {
                if (q8_p && tid < kHeadDim) {
                    float amax = fabsf(val);
                    float qsum = val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
                    }
                    auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                    const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                    const float fs = strata::kernels::q8_1_finite(qsum);
                    const int b = tid >> 5;
                    blocks[b].qs[tid & 31] = q_i;
                    if ((tid & 31) == 0) {
                        blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                        blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                    }
                }
            }
#else
            if (q8_p && tid < kHeadDim) {
                float amax = fabsf(val);
                float qsum = val;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, leap_shfl_xor32(amax, off));
                    qsum += leap_shfl_xor32(qsum, off);
                }
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                const float fs = strata::kernels::q8_1_finite(qsum);
                const int b = tid >> 5;
                blocks[b].qs[tid & 31] = q_i;
                if ((tid & 31) == 0) {
                    blocks[b].d = static_cast<std::uint16_t>(__half_as_ushort(__float2half(d_q)));
                    blocks[b].s = static_cast<std::uint16_t>(__half_as_ushort(__float2half(fs)));
                }
            }
#endif
        }
        if (snap_state_base && leap_snap_hit(snaps, t)) {
            float* snap_h = snap_state_base + std::size_t(h) * kRawFp16HeadFloats +
                            leap_snap_off(snap_stride, snaps, t);
            if constexpr (INT8_STATE) {
                uint2* snp_i8 = reinterpret_cast<uint2*>(snap_h) + std::size_t(row) * 16u;
                snp_i8[g] = q0;
                snp_i8[4 + g] = q1;
                snp_i8[8 + g] = q2;
                snp_i8[12 + g] = q3;
                reinterpret_cast<uint2*>(
                    reinterpret_cast<unsigned char*>(snap_h) + kInt8RowScaleOffset)[tid] =
                    raw_int8_pack_4sc(sc0, sc1, sc2, sc3);
            } else {
                uint4* snp = reinterpret_cast<uint4*>(snap_h) + std::size_t(row) * 16u;
                snp[g] = s0;
                snp[4 + g] = s1;
                snp[8 + g] = s2;
                snp[12 + g] = s3;
            }
        }
    }

    if constexpr (INT8_STATE) {
        sp_i8[g] = q0;
        sp_i8[4 + g] = q1;
        sp_i8[8 + g] = q2;
        sp_i8[12 + g] = q3;
        sc_i8_ptr[tid] = raw_int8_pack_4sc(sc0, sc1, sc2, sc3);
    } else {
        sp[g] = s0;
        sp[4 + g] = s1;
        sp[8 + g] = s2;
        sp[12 + g] = s3;
    }
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true,
          int FIXED_ROWS = 0, bool WRITE_PH128 = false, bool INT8_STATE = false,
          bool PARK_ARGS = false, bool TID_ITER_FENCE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    SeqBatch seqs,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in,
    int total_rows = 0) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    static_assert(FIXED_ROWS == 0 ||
                  (((FIXED_ROWS >= 1 && FIXED_ROWS <= 4) || (FIXED_ROWS >= 5 && FIXED_ROWS <= 8)) &&
                   !USE_SEQS && INLINE_L2_QK && !WRITE_Q8),
                  "FIXED_ROWS requires single-sequence inline-L2 no-Q8 rows 1..8");
    const int h = int(blockIdx.x);
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;

    int rows = (FIXED_ROWS == 0) ? rows_in : FIXED_ROWS;
    unsigned snaps = snaps_in;
    float* state_h = nullptr;
    float* snap_state_base = nullptr;
    const float* qkv_p = qkv;
    const float* dec_p = decay;
    const float* shr_p = share;
    float* out_p = out;
    const float* z_p = z_base;
    void* q8_p = (WRITE_Q8 || WRITE_PH128) ? out_q8 : nullptr;
    int ph128_first = 0;

    if constexpr (USE_SEQS) {
        const int s = int(blockIdx.y);
        if (s >= seqs.n) return;
        const int first = seqs.first[s];
        ph128_first = first;
        rows = seqs.rows[s];
        state_h = seqs.state[s] + std::size_t(h) * kRawFp16HeadFloats;
        snap_state_base = seqs.snap[s];
        snaps = snap_state_base ? 1u : 0u;
        qkv_p = qkv + std::size_t(first) * row_n;
        dec_p = decay + std::size_t(first) * std::size_t(v_heads);
        shr_p = share + std::size_t(first) * std::size_t(v_heads);
        out_p = WRITE_PH128 ? nullptr : (out + std::size_t(first) * d_inner);
        z_p = z_base + std::size_t(first) * z_row_stride;
        if constexpr (WRITE_Q8) {
            q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
        }
    } else {
        state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
        snap_state_base = snap_state;
    }

    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, TID_ITER_FENCE>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_state_base,
        USE_SEQS ? std::size_t(0) : snap_stride, snaps, ph128_first, total_rows);
}

// Wave X94 (2B-1, O-24): Standalone head32 512T FIXED_ROWS=2 kernel emitting per-head
// amax[t * v_heads + h] via s_warp[12..15] (+0 B SMEM, 0 atomics, strict 0-ULP).
template <bool PARK_ARGS = false, bool TID_ITER_FENCE = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    float* __restrict__ head_amax_out,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in) {
    const int h = int(blockIdx.x);
    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    leap_q4_gdn_raw_fp16_head32_512_musa_body<
        true, false, false, 2, false, false, PARK_ARGS, false, TID_ITER_FENCE, false, true>(
        qkv, decay, share, state_h, out, z_base, z_row_stride, o_norm, nullptr,
        h, k_heads, v_heads, 2, eps, output_sigmoid, snap_state, snap_stride, snaps_in,
        0, 0, head_amax_out);
}

#if defined(__MUSA_BUILD__)
#include "gdn_head32_staged.cuh"

#endif

#if defined(__MUSA_BUILD__)
// Wave X96 (Campaign 3 Stage 2, O-24): Standalone sibling-tree raw-FP16 GDN state-only kernel
// for FIXED_ROWS in {3, 4} with parent = {-1, 0, 0[, 0]}.
// - t == 0: load S_init from state_h -> step row 0 -> store post-row0 S_root to snap_slot[0].
// - t == 1: step row 1 from in-register S_root -> store S_cand0 to snap_slot[1].
// - t >= 2: reload S_root from snap_slot[0] (4x uint4 hot SLC hit, +0 VGPR, +0 VRAM) -> step row t;
//           if t < FIXED_ROWS - 1 store to snap_slot[t], else store final S_cand{rows-2} to state_h.
// Strict 0-ULP arithmetic parity with head32_512_musa_body<INLINE_L2_QK=true, WRITE_Q8=false>,
// priv=0, atom=0, .has_barrier=true.
template <int FIXED_ROWS>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride) {
    static_assert(FIXED_ROWS == 3 || FIXED_ROWS == 4,
                  "leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel requires FIXED_ROWS in {3, 4}");
    static_assert(kHeadDim == 128, "sibling_rN assumes kHeadDim == 128");
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f; // bit-exact 1.0f / sqrtf(128.0f) == 0x3db504f3

    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = ((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads);
    const int row = tid >> 2;
    const int g = tid & 3;
    const int k_off0 = g * 8;
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const uint32_t row_n = uint32_t(2 * k_heads + v_heads) * uint32_t(kHeadDim);
    const uint32_t z_stride_u = uint32_t(z_row_stride);
    int loop_rows = FIXED_ROWS;
#if defined(__MUSA_ARCH__)
    asm volatile("" : "+R"(loop_rows));
#endif

    float* const state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;
    float* const snap_h0 = snap_state + std::size_t(h) * kRawFp16HeadFloats;
    uint4* const sp = reinterpret_cast<uint4*>(state_h) + std::size_t(row) * 16u;
    uint4* const snp0 = reinterpret_cast<uint4*>(snap_h0) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[4 + g];
    uint4 s2 = sp[8 + g];
    uint4 s3 = sp[12 + g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[12];

    for (int t = 0; t < loop_rows; ++t) {
        if (t >= 2) {
            // Reload post-row0 root state S_root from snap_slot[0] (hot SLC hit, +0 VGPR).
            s0 = snp0[g];
            s1 = snp0[4 + g];
            s2 = snp0[8 + g];
            s3 = snp0[12 + g];
        }

        const float* qkv_t = qkv + uint32_t(t) * row_n;
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }

        if (tid < 2 * kHeadDim) {
            float sq = qk_val * qk_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0) s_warp[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < kHeadDim) {
            const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
            s_q[tid] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps) * kInvSqrtHeadDim;
        } else if (tid < 2 * kHeadDim) {
            const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
            s_k[tid - kHeadDim] = qk_val * herd::musa_math::rsqrtf_fast(ss + eps);
        }
        __syncthreads();

#if defined(__MUSA_ARCH__)
        asm volatile("" : "+R"(s0.x)); asm volatile("" : "+R"(s0.y));
        asm volatile("" : "+R"(s0.z)); asm volatile("" : "+R"(s0.w));
        asm volatile("" : "+R"(s1.x)); asm volatile("" : "+R"(s1.y));
        asm volatile("" : "+R"(s1.z)); asm volatile("" : "+R"(s1.w));
        asm volatile("" : "+R"(s2.x)); asm volatile("" : "+R"(s2.y));
        asm volatile("" : "+R"(s2.z)); asm volatile("" : "+R"(s2.w));
        asm volatile("" : "+R"(s3.x)); asm volatile("" : "+R"(s3.y));
        asm volatile("" : "+R"(s3.z)); asm volatile("" : "+R"(s3.w));
#endif
        const float dc = decay[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = share[std::size_t(t) * std::size_t(v_heads) + h];
        float pred = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 32);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s2, dc, s_k + k_off0 + 64);
        asm volatile("" ::: "memory");
        pred += raw_fp16_dot8_decay(s3, dc, s_k + k_off0 + 96);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);

        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        if (v_heads > 0) {
            s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o);
        }
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 32, s_q + k_off0 + 32, o);
        asm volatile("" ::: "memory");
        s2 = raw_fp16_update8_dotq(s2, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o);
        asm volatile("" ::: "memory");
        s3 = raw_fp16_update8_dotq(s3, dc, delta, s_k + k_off0 + 96, s_q + k_off0 + 96, o);

        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (g == 0) s_out[row] = o;
        __syncthreads();

        float o_val = 0.0f;
        if (tid < kHeadDim) {
            o_val = s_out[tid];
            float o_sq = o_val * o_val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
        }
        __syncthreads();

        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            const float z_val = z_base[uint32_t(t) * z_stride_u + uint32_t(h) * uint32_t(kHeadDim) + uint32_t(tid)];
            const float on_val = o_norm[tid];
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
            out[out_base + tid] = o_val * herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps) * on_val *
                                  dev_output_gate(z_val, output_sigmoid);
        }

        if (t < loop_rows - 1) {
            uint4* const snp = reinterpret_cast<uint4*>(snap_h0 + std::size_t(t) * snap_stride) +
                               std::size_t(row) * 16u;
            snp[g] = s0;
            snp[4 + g] = s1;
            snp[8 + g] = s2;
            snp[12 + g] = s3;
        }
    }

    sp[g] = s0;
    sp[4 + g] = s1;
    sp[8 + g] = s2;
    sp[12 + g] = s3;
}
#endif

#endif
