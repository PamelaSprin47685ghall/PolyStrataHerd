#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
void leap_gdn_raw_fp16_to_fp32(
    const float* src_fp16,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_raw_fp16_to_fp32: requires dim == 128");
    require_arg(src_fp16 != nullptr && dst_fp32 != nullptr && src_fp16 != dst_fp32,
                "leap_gdn_raw_fp16_to_fp32: requires non-null non-aliasing src_fp16 and dst_fp32");
    const hipStream_t st = as_stream(stream);
    leap_gdn_raw_fp16_to_fp32_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp16, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_raw_fp16_to_fp32");
}

void leap_gdn_fp32_to_raw_fp16(
    const float* src_fp32,
    float* dst_fp16,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_fp32_to_raw_fp16: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_fp16 != nullptr && src_fp32 != dst_fp16,
                "leap_gdn_fp32_to_raw_fp16: requires non-null non-aliasing src_fp32 and dst_fp16");
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_raw_fp16_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp32, dst_fp16);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_raw_fp16");
}

void leap_gdn_int8_to_fp32(
    const float* src_int8,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_int8_to_fp32: requires dim == 128");
    require_arg(src_int8 != nullptr && dst_fp32 != nullptr && src_int8 != dst_fp32,
                "leap_gdn_int8_to_fp32: requires non-null non-aliasing src_int8 and dst_fp32");
    const hipStream_t st = as_stream(stream);
    leap_gdn_int8_to_fp32_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_int8, dst_fp32);
    check_hip(hipGetLastError(), "leap_gdn_int8_to_fp32");
}

void leap_gdn_fp32_to_int8(
    const float* src_fp32,
    float* dst_int8,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_fp32_to_int8: requires dim == 128");
    require_arg(src_fp32 != nullptr && dst_int8 != nullptr && src_fp32 != dst_int8,
                "leap_gdn_fp32_to_int8: requires non-null non-aliasing src_fp32 and dst_int8");
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_int8_musa_kernel<<<static_cast<unsigned>(v_heads), 512, 0, st>>>(src_fp32, dst_int8);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_int8");
}

#if defined(__HIP_PLATFORM_AMD__)
namespace {
__device__ __forceinline__ float leap_subwarp8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 8));
    v = fmaxf(v, __shfl_xor(v, 2, 8));
    v = fmaxf(v, __shfl_xor(v, 4, 8));
    return v;
}

// Zero-neutral signed 4-bit two's-complement error-feedback nibble in [-7, +7].
// Encoding 0 as 0x0 guarantees zero-initialized err_fb storage decodes to 0 (no -7 bias).
__device__ __forceinline__ uint32_t leap_i4ef_pack_err_nib(float residual) {
    const int ei = max(-7, min(7, __float2int_rn(residual * 14.0f)));
    return static_cast<uint32_t>(ei) & 0xFu;
}

__device__ __forceinline__ int leap_i4ef_unpack_err_nib(uint32_t nib) {
    return static_cast<int>((nib & 0xFu) ^ 8u) - 8;
}

__global__ void leap_gdn_i4ef_wide16_r128_kernel(
    uint4* __restrict__ state_q_i8_w16,
    uint2* __restrict__ err_fb_i4_w8,
    float* __restrict__ row_scales,
    const float4* __restrict__ upd_f4,
    float decay,
    int n_rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub_row = lane >> 3;
    const int slane = lane & 7;
    const int rows_per_block = (static_cast<int>(blockDim.x) >> 5) * 4;
    const int row = static_cast<int>(blockIdx.x) * rows_per_block + wave * 4 + sub_row;
    if (row >= n_rows) return;
    const std::size_t widx = std::size_t(row) * 8 + slane;
    const float old_sc = row_scales[row];
    const float old_es = old_sc * (0.5f * decay / 7.0f);
    const uint4 qpack = state_q_i8_w16[widx];
    const uint2 epack = err_fb_i4_w8[widx];
    const float4 u0 = upd_f4[widx * 4 + 0];
    const float4 u1 = upd_f4[widx * 4 + 1];
    const float4 u2 = upd_f4[widx * 4 + 2];
    const float4 u3 = upd_f4[widx * 4 + 3];
    const uint32_t qw[4] = {qpack.x, qpack.y, qpack.z, qpack.w};
    const uint32_t ew[2] = {epack.x, epack.y};
    const float uv[16] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w,
                          u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w};
    float pre[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int8_t qb = static_cast<int8_t>((qw[i >> 2] >> ((i & 3) * 8)) & 0xFFu);
        const int ec = leap_i4ef_unpack_err_nib(ew[i >> 3] >> ((i & 7) * 4));
        const float val = fmaf(float(qb) * old_sc, decay, uv[i] + float(ec) * old_es);
        pre[i] = val;
        amax = fmaxf(amax, fabsf(val));
    }
    amax = leap_subwarp8_max(amax);
    const float denom = fmaxf(amax, 1.0e-12f);
    const float new_sc = denom * (1.0f / 127.0f);
    const float inv_sc = 127.0f / denom;
    uint32_t out_qw[4] = {0u, 0u, 0u, 0u};
    uint32_t out_ew[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int qi = max(-127, min(127, __float2int_rn(pre[i] * inv_sc)));
        const uint32_t ci = leap_i4ef_pack_err_nib(fmaf(pre[i], inv_sc, -float(qi)));
        out_qw[i >> 2] |= ((uint32_t(int8_t(qi)) & 0xFFu) << ((i & 3) * 8));
        out_ew[i >> 3] |= (ci << ((i & 7) * 4));
    }
    state_q_i8_w16[widx] = make_uint4(out_qw[0], out_qw[1], out_qw[2], out_qw[3]);
    err_fb_i4_w8[widx] = make_uint2(out_ew[0], out_ew[1]);
    if (slane == 0) row_scales[row] = new_sc;
}
}  // namespace

void leap_gdn_i4ef_r128_step(
    void* state_q_i8_w16,
    void* err_fb_i4_w8,
    float* row_scales,
    const float* upd_fp32,
    float decay,
    int n_rows,
    void* stream) {
    if (n_rows <= 0) return;
    require_arg(state_q_i8_w16 && err_fb_i4_w8 && row_scales && upd_fp32,
                "leap_gdn_i4ef_r128_step: null buffer");
    const int blocks = (n_rows + 31) / 32;
    const hipStream_t st = as_stream(stream);
    leap_gdn_i4ef_wide16_r128_kernel<<<static_cast<unsigned>(blocks), 256, 0, st>>>(
        static_cast<uint4*>(state_q_i8_w16),
        static_cast<uint2*>(err_fb_i4_w8),
        row_scales,
        reinterpret_cast<const float4*>(upd_fp32),
        decay,
        n_rows);
    check_hip(hipGetLastError(), "leap_gdn_i4ef_r128_step");
}

__global__ void leap_gdn_i4ef_to_fp32_kernel(
    const uint8_t* __restrict__ src_i4ef,
    float* __restrict__ dst_fp32,
    int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int i = static_cast<int>(threadIdx.x);
    const uint8_t* rp = src_i4ef + std::size_t(row) * GdnI4EfRowLayout::kRowBytes;
    const float scale = *reinterpret_cast<const float*>(rp + GdnI4EfRowLayout::kStateQBytes +
                                                        GdnI4EfRowLayout::kErrFbBytes);
    const int8_t q = static_cast<int8_t>(rp[i]);
    const uint8_t eb = rp[GdnI4EfRowLayout::kStateQBytes + (i >> 1)];
    const int ec = leap_i4ef_unpack_err_nib(static_cast<uint32_t>(eb >> ((i & 1) * 4)));
    dst_fp32[std::size_t(row) * kHeadDim + i] =
        fmaf(static_cast<float>(ec), scale * (1.0f / 14.0f), static_cast<float>(q) * scale);
}

__global__ void leap_gdn_fp32_to_i4ef_kernel(
    const float* __restrict__ src_fp32,
    uint8_t* __restrict__ dst_i4ef,
    int n_rows) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int i = static_cast<int>(threadIdx.x);
    __shared__ float s_abs[kHeadDim];
    __shared__ uint8_t s_nib[kHeadDim];
    const float v = src_fp32[std::size_t(row) * kHeadDim + i];
    s_abs[i] = fabsf(v);
    __syncthreads();
    for (int s = kHeadDim / 2; s > 0; s >>= 1) {
        if (i < s) s_abs[i] = fmaxf(s_abs[i], s_abs[i + s]);
        __syncthreads();
    }
    const float denom = fmaxf(s_abs[0], 1.0e-12f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv = 127.0f / denom;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    uint8_t* rp = dst_i4ef + std::size_t(row) * GdnI4EfRowLayout::kRowBytes;
    rp[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    const float residual = fmaf(v, inv, -static_cast<float>(q));
    s_nib[i] = static_cast<uint8_t>(leap_i4ef_pack_err_nib(residual));
    __syncthreads();
    if (i < kHeadDim / 2) {
        rp[GdnI4EfRowLayout::kStateQBytes + i] =
            static_cast<uint8_t>((s_nib[2 * i] & 0x0Fu) | ((s_nib[2 * i + 1] & 0x0Fu) << 4));
    }
    if (i == 0) {
        float* sp = reinterpret_cast<float*>(rp + GdnI4EfRowLayout::kStateQBytes + GdnI4EfRowLayout::kErrFbBytes);
        *sp = scale;
    }
}

void leap_gdn_i4ef_to_fp32(
    const void* src_i4ef,
    float* dst_fp32,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim && src_i4ef != nullptr && dst_fp32 != nullptr,
                "leap_gdn_i4ef_to_fp32: requires dim == 128 and non-null buffers");
    const int n_rows = v_heads * dim;
    const hipStream_t st = as_stream(stream);
    leap_gdn_i4ef_to_fp32_kernel<<<static_cast<unsigned>(n_rows), kHeadDim, 0, st>>>(
        static_cast<const uint8_t*>(src_i4ef), dst_fp32, n_rows);
    check_hip(hipGetLastError(), "leap_gdn_i4ef_to_fp32");
}

void leap_gdn_fp32_to_i4ef(
    const float* src_fp32,
    void* dst_i4ef,
    int v_heads,
    int dim,
    void* stream) {
    if (v_heads <= 0) return;
    require_arg(dim == kHeadDim && src_fp32 != nullptr && dst_i4ef != nullptr,
                "leap_gdn_fp32_to_i4ef: requires dim == 128 and non-null buffers");
    const int n_rows = v_heads * dim;
    const hipStream_t st = as_stream(stream);
    leap_gdn_fp32_to_i4ef_kernel<<<static_cast<unsigned>(n_rows), kHeadDim, 0, st>>>(
        src_fp32, static_cast<uint8_t*>(dst_i4ef), n_rows);
    check_hip(hipGetLastError(), "leap_gdn_fp32_to_i4ef");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream) {
    (void)k_heads;
    (void)stream;
}
#endif

void leap_q4_gdn_raw_fp16_decode_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* past,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_past,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    if (rows <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_decode_fused: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_decode_fused: heads must be positive");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);

    if (rows == 1) {
        leap_q4_conv_l2_gates_shfl_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, eps, snap_past, stride, sn_p, nullptr, 0);
    } else {
        leap_q4_conv_l2_gates_shfl_window_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, rows, eps, snap_past, stride, sn_p, nullptr, 0);
    }
    const SeqBatch empty_seqs{};
    if (out_xq != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
            o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
            o_norm, nullptr, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_decode_fused");
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool leap_q4_gdn_raw_fp16_conv_epilogue_allowed() noexcept {
    return true;
}

void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128) {
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_rN: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_state_only_rN: heads must be positive");
    require_arg(rows >= 1, "leap_q4_gdn_raw_fp16_state_only_rN: rows must be positive");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const SeqBatch empty_seqs{};
    const bool do_ph128 = write_ph128 && (out_xq != nullptr);
    if (!do_ph128 && out_xq != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
            o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
    } else {
        auto launch_head32 = [&](auto count, auto ph128_tag) {
            constexpr int fixed_rows = decltype(count)::value;
            constexpr bool ph128 = decltype(ph128_tag)::value;
            void* xq = ph128 ? out_xq : nullptr;
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false, fixed_rows, ph128, false, false, false><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
                o_norm, xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
        };
        auto launch_with_ph = [&](auto count) {
            if (do_ph128) launch_head32(count, std::true_type{});
            else launch_head32(count, std::false_type{});
        };
        if (rows >= 1 && rows <= 4) {
            if (rows == 1) launch_with_ph(std::integral_constant<int, 1>{});
            else if (rows == 2) launch_with_ph(std::integral_constant<int, 2>{});
            else if (rows == 3) launch_with_ph(std::integral_constant<int, 3>{});
            else launch_with_ph(std::integral_constant<int, 4>{});
        } else if (rows >= 5 && rows <= 8) {
            if (rows == 5) launch_with_ph(std::integral_constant<int, 5>{});
            else if (rows == 6) launch_with_ph(std::integral_constant<int, 6>{});
            else if (rows == 7) launch_with_ph(std::integral_constant<int, 7>{});
            else launch_with_ph(std::integral_constant<int, 8>{});
        } else {
            launch_with_ph(std::integral_constant<int, 0>{});
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_rN");
}

void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    bool write_ph128) {
    leap_q4_gdn_raw_fp16_state_only_rN(
        qkv_gate, qkv_tmp, alpha_tmp, beta_tmp, state_fp16, o_norm, out, out_xq,
        s_dim, v_heads, k_heads, 1, eps, stream, snap_state, stride, snaps, output_sigmoid, write_ph128);
}

void leap_q4_gdn_raw_fp16_state_only_hamax_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* head_amax_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    if (s_dim != kHeadDim || rows != 2 || v_heads != 32 || !out || !head_amax_out) {
        throw std::invalid_argument("leap_q4_gdn_raw_fp16_state_only_hamax_r2: requires s_dim=128, v_heads=32, rows=2");
    }
    auto st = static_cast<hipStream_t>(stream);
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    const unsigned sn_s = snap_state ? snaps : 0u;
    leap_q4_gdn_raw_fp16_head32_512_hamax_r2_musa_kernel<false, false><<<v_heads, 512, 0, st>>>(
        qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
        o_norm, head_amax_out, k_heads, v_heads, eps, output_sigmoid, snap_state, stride, sn_s);
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_hamax_r2");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_sibling_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    const unsigned req_mask = (rows == 3) ? 0x3u : ((rows == 4) ? 0x7u : 0u);
    if (s_dim != kHeadDim || req_mask == 0u || v_heads <= 0 || k_heads <= 0 ||
        !qkv_gate || !qkv_tmp || !alpha_tmp || !beta_tmp || !state_fp16 || !o_norm || !out ||
        !snap_state || (snaps & req_mask) != req_mask) {
        throw std::invalid_argument(
            "leap_q4_gdn_raw_fp16_state_only_sibling_rN: requires s_dim=128, rows in {3,4}, non-null snap_state with snaps covering bits 0..rows-2");
    }
    auto st = static_cast<hipStream_t>(stream);
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    if (rows == 3) {
        leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel<3><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_sibling_rN_musa_kernel<4><<<v_heads, 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, qkv_gate + conv_dim, qg_stride,
            o_norm, k_heads, v_heads, eps, output_sigmoid, snap_state, stride);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_sibling_rN");
}

void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    int v_splits) {
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: requires s_dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: heads must be positive");
    require_arg(rows >= 1 && rows <= 4, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: rows must be in 1..4");
    require_arg(ss_out != nullptr, "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: ss_out must be non-null");
    require_arg(v_splits == 2 || v_splits == 4,
                "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN: v_splits must be 2 or 4");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const float* const z_ptr = qkv_gate ? (qkv_gate + conv_dim) : nullptr;
    const bool apply_gate = (z_ptr != nullptr && o_norm != nullptr);
    if (v_splits == 4) {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 3><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 4><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 3><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 4><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    } else {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 3><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 4><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 3) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 3><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else if (rows == 4) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 4><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN");
}
#if defined(__MUSA_BUILD__)

bool leap_q4_gdn_raw_fp16_state_only_vsplit2_256_r2(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    float* state_fp16,
    const float* o_norm,
    float* out,
    float* ss_out,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid) {
    (void)qkv_gate;
    (void)o_norm;
    (void)output_sigmoid;
    (void)qkv_tmp; (void)alpha_tmp; (void)beta_tmp; (void)state_fp16;
    (void)out; (void)ss_out; (void)s_dim; (void)v_heads; (void)k_heads;
    (void)rows; (void)eps; (void)stream; (void)snap_state; (void)stride; (void)snaps;
    return false;
}

void leap_q4_gdn_raw_fp16_state_only_staged_r2(
    const float* qkv, const float* decay, const float* share, float* state,
    float* raw, float* squares, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t snap_stride, unsigned snaps) {
    // Eligibility is checked before dispatch. Never replay a state update
    // on a second path if the launch reports an error.
    leap_q4_gdn_raw_fp16_head32_staged_r2_kernel<<<64, 256, 0, as_stream(stream)>>>(
        qkv, decay, share, state, raw, squares, k_heads, eps, snap_state, snap_stride, snaps);
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_staged_r2");
}
#endif
#endif

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    bool output_sigmoid,
    void* out_q8,
    bool write_ph128,
    const std::uint8_t* d_parity) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_q4_gdn_raw_fp16_step_seqs_fused: requires dim == 128");
    require_arg(seqs.n >= 1 && seqs.n <= SeqBatch::kMax,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: 1 to 32 sequences");
    require_arg(n_head > 0 && k_heads > 0,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: n_head and k_heads must be positive");
    const int v_heads = n_head;
    const int conv_heads = 2 * k_heads + v_heads;
    const std::size_t conv_dim = std::size_t(conv_heads) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
#if defined(__MUSA_BUILD__)
    require_arg(!write_ph128 || (out_q8 != nullptr && seqs.n <= 8 &&
                                 !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: write_ph128 requires non-null out_q8, "
                "seqs.n <= 8, and multi-row/seq batch");
    require_arg(d_parity == nullptr || (seqs.n <= 8 &&
                                        !(seqs.n == 1 && seqs.rows[0] == 1)),
                "leap_q4_gdn_raw_fp16_step_seqs_fused: d_parity requires "
                "seqs.n <= 8, and multi-row/seq batch");
#else
    require_arg(!write_ph128 && d_parity == nullptr,
                "leap_q4_gdn_raw_fp16_step_seqs_fused: write_ph128/d_parity are MUSA-only");
#endif

    SeqConvBatch conv_batch{};
    for (int i = 0; i < seqs.n; ++i) {
        conv_batch.past[i] = past[i];
        conv_batch.snap[i] = past_snap ? past_snap[i] : nullptr;
    }

    if (seqs.n == 1 && seqs.rows[0] == 1) {
        const std::size_t row0 = static_cast<std::size_t>(seqs.first[0]);
        const float* qg0 = qkv_gate + row0 * qg_stride;
        const float* ba0 = beta_alpha + row0 * (2 * std::size_t(v_heads));
        const float* z0 = z + row0 * qg_stride;
        float* out0 = out + row0 * d_inner;
        auto* q8_0 = out_q8 ? static_cast<LeapQ8Block*>(out_q8) + (row0 * d_inner) / 32 : nullptr;
        const unsigned sn_p = conv_batch.snap[0] ? 1u : 0u;
        const unsigned sn_s = seqs.snap[0] ? 1u : 0u;
        const SeqBatch empty_seqs{};
        leap_q4_conv_l2_gates_shfl_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>(
            qg0, ba0, conv_w, conv_batch.past[0], qkv_tmp, alpha_tmp, beta_tmp, dt, a,
            k_heads, v_heads, norm_eps, conv_batch.snap[0], 0u, sn_p, nullptr, 0);
        if (q8_0 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                o_norm, q8_0, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs.state[0], empty_seqs, out0, z0, qg_stride,
                o_norm, nullptr, k_heads, v_heads, 1, norm_eps, output_sigmoid, seqs.snap[0], 0u, sn_s);
        }
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
        return;
    }

    const dim3 conv_grid(static_cast<unsigned>(conv_heads), static_cast<unsigned>(seqs.n));
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
    const SeqBatch4 seqs4 = use_seqs4 ? pack_seq_batch4(seqs) : SeqBatch4{};
    const SeqBatch8 seqs8 = use_seqs8 ? pack_seq_batch8(seqs) : SeqBatch8{};
    static const bool prof_step = herd::env_flag_01("HERD_MUSA_PROFILE_GDN_STEP", false);
    static int prof_step_cnt = 0;
    bool do_pstep = false;
    cudaEvent_t pev0 = nullptr, pev1 = nullptr, pev2 = nullptr;
    if (prof_step) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone &&
            prof_step_cnt++ < 34) {
            do_pstep = true;
            (void)cudaEventCreate(&pev0);
            (void)cudaEventCreate(&pev1);
            (void)cudaEventCreate(&pev2);
            (void)cudaEventRecord(pev0, st);
        }
    }
    if (use_seqs4) {
        const SeqConvBatch4 conv4 = pack_seq_conv_batch4(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            leap_q4_conv_norm_gates_seqs4_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        } else {
            leap_q4_conv_norm_gates_seqs4_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv4, seqs4, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
    } else if (use_seqs8) {
        const SeqConvBatch8 conv8 = pack_seq_conv_batch8(conv_batch, seqs.n);
        if (d_parity != nullptr) {
            leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv8, seqs8, d_parity, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        } else {
            leap_q4_conv_norm_gates_seqs8_kernel<<<conv_grid, kHeadDim, 0, st>>>(
                qkv_gate, beta_alpha, conv_w, conv8, seqs8, qkv_tmp, alpha_tmp, beta_tmp,
                dt, a, v_heads, k_heads, norm_eps);
        }
    } else {
        leap_q4_conv_norm_gates_seqs_kernel<false><<<conv_grid, kHeadDim, 0, st>>>(
            qkv_gate, beta_alpha, conv_w, conv_batch, seqs, qkv_tmp, alpha_tmp, beta_tmp,
            dt, a, v_heads, k_heads, norm_eps, 0);
    }
    if (do_pstep) (void)cudaEventRecord(pev1, st);
    if (use_seqs4) {
#if defined(__MUSA_BUILD__)
        if (d_parity != nullptr) {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else if (write_ph128) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
        } else if (out_q8 != nullptr) {
#else
        if (out_q8 != nullptr) {
#endif
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
        }
    } else if (use_seqs8) {
        if (d_parity != nullptr) {
            if (write_ph128) {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, nullptr, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
            } else if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, seqs8, d_parity, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        } else if (write_ph128) {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
        } else if (out_q8 != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
        }
    } else {
#if defined(__MUSA_BUILD__)
        // Wave X44: seqs.n > 8 chunked via the zero-dynamic-index seqs8 kernel (<=8/chunk,
        // same <true,false> body params as the retired 32-slot fallback). Each chunk keeps
        // its own ph128_first/total_rows semantics: per-seq blocks index by their absolute
        // `first` inside the body, only the out_q8 header totals stay per-launch (rows here
        // is the fused-step total, identical across chunks).
        for (int base = 0; base < seqs.n; base += 8) {
            const int cnt = (seqs.n - base < 8) ? (seqs.n - base) : 8;
            const SeqBatch8 chunk = pack_seq_batch8_range(seqs, base, cnt);
            if (out_q8 != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, cnt), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                    o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false><<<dim3(v_heads, cnt), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, chunk, out, z, qg_stride,
                    o_norm, nullptr, k_heads, v_heads, norm_eps, output_sigmoid);
            }
        }
#else
        if (out_q8 != nullptr) {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride,
                o_norm, out_q8, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, nullptr, seqs, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, 0, norm_eps, output_sigmoid, nullptr, 0u, 0u);
        }
#endif
    }
    if (do_pstep) {
        (void)cudaEventRecord(pev2, st);
        (void)cudaEventSynchronize(pev2);
        float t_tot = 0.0f, t_conv = 0.0f, t_state = 0.0f;
        (void)cudaEventElapsedTime(&t_tot, pev0, pev2);
        (void)cudaEventElapsedTime(&t_conv, pev0, pev1);
        (void)cudaEventElapsedTime(&t_state, pev1, pev2);
        std::fprintf(stderr,
                     "[herd-prof-gdn-step] seqs=%d rows=%d dparity=%d inline_l2=%d zero_shfl=%d: "
                     "tot=%.3fms (conv=%.3fms state=%.3fms)\n",
                     seqs.n, rows, d_parity != nullptr ? 1 : 0,
                     0, 0,
                     t_tot, t_conv, t_state);
        (void)cudaEventDestroy(pev0);
        (void)cudaEventDestroy(pev1);
        (void)cudaEventDestroy(pev2);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_step_seqs_fused");
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool musa_gdn_seqs4_fixed2_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return false;
#endif
}


static inline int musa_gdn_seqs4_all_same_rows_234(const SeqBatch& seqs) noexcept {
    if (seqs.n <= 0) return 0;
    const int r = seqs.rows[0];
    if (r != 2 && r != 3 && r != 4) return 0;
    for (int s = 1; s < seqs.n; ++s) {
        if (seqs.rows[s] != r) return 0;
    }
    return r;
}

void leap_q4_gdn_raw_fp16_state_only_seqs4(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs4: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 4,
                "leap_q4_gdn_raw_fp16_state_only_seqs4: requires 1 <= seqs.n <= 4");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    const int seqs4_fixed_r = musa_gdn_seqs4_fixed2_enabled() ? musa_gdn_seqs4_all_same_rows_234(seqs) : 0;
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs4: write_ph128 requires non-null out_xq");
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else if (out_xq != nullptr) {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
        }
    } else {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4");
}

void leap_q4_gdn_raw_fp16_state_only_seqs8(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs8: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 8,
                "leap_q4_gdn_raw_fp16_state_only_seqs8: requires 1 <= seqs.n <= 8");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs8: write_ph128 requires non-null out_xq");
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, nullptr, z, qg_stride,
            o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
    } else if (out_xq != nullptr) {
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
            o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid);
    } else {
        leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride,
            o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid);
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs8");
}
#endif

#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(
    const float* qkv_gate,
    const float* qkv_tmp,
    const float* alpha_tmp,
    const float* beta_tmp,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    const float* o_norm,
    float* out,
    void* out_xq,
    int s_dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    bool output_sigmoid,
    bool write_ph128) {
    if (rows <= 0 || seqs.n <= 0) return;
    require_arg(s_dim == kHeadDim, "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0 && seqs.n <= 4,
                "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: requires 1 <= seqs.n <= 4");
    const std::size_t conv_dim = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const std::size_t qg_stride = conv_dim + d_inner;
    const float* z = qkv_gate + conv_dim;
    const hipStream_t st = as_stream(stream);
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    const int seqs4_fixed_r = musa_gdn_seqs4_fixed2_enabled() ? musa_gdn_seqs4_all_same_rows_234(seqs) : 0;
    if (write_ph128) {
        require_arg(out_xq != nullptr,
                    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity: write_ph128 requires non-null out_xq");
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, nullptr, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else if (out_xq != nullptr) {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<true, true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, out_xq, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    } else {
        if (seqs4_fixed_r == 2) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 2, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 3) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 3, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        } else if (seqs4_fixed_r == 4) {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false, 4, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        } else {
            leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs4, d_parity, out, z, qg_stride,
                o_norm, nullptr, k_heads, v_heads, eps, output_sigmoid, rows);
        }
    }
    check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity");
}

void leap_q4_ple_conv_res_seqs4_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    require_arg(seqs.n >= 1 && seqs.n <= 4 && hlen > 0 && hlen <= 16,
                "leap_q4_ple_conv_res_seqs4_dparity: requires 1 <= seqs.n <= 4 and hist_len in 1..16");
    const SeqBatch4 seqs4 = pack_seq_batch4(seqs);
    leap_q4_ple_conv_res_seqs4_dparity_musa_kernel<<<dim3(grid_div(channels, 256), unsigned(seqs.n)), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, seqs4, d_parity, hidden, channels, conv_k, dil);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_seqs4_dparity");
}

void leap_q4_ple_conv_res_seqs8_dparity(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    const SeqBatch& seqs,
    const std::uint8_t* d_parity,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    void* stream) {
    if (seqs.n <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    require_arg(seqs.n >= 1 && seqs.n <= 8 && hlen > 0 && hlen <= 16,
                "leap_q4_ple_conv_res_seqs8_dparity: requires 1 <= seqs.n <= 8 and hist_len in 1..16");
    const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
    leap_q4_ple_conv_res_seqs8_dparity_musa_kernel<<<dim3(grid_div(channels, 256), unsigned(seqs.n)), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, seqs8, d_parity, hidden, channels, conv_k, dil);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_seqs8_dparity");
}

void leap_q4_ple_conv_res_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps) {
    if (rows <= 0 || channels <= 0) return;
    require_arg(conv_k == 4 && dil == 3,
                "leap_q4_ple_conv_res_bar_safe: requires conv_k == 4 and dil == 3");
    leap_q4_ple_conv_res_bar_safe_kernel<<<grid_div(channels, 256), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, hist, hidden, channels, rows, snap, stride, snaps);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_bar_safe");
}

void leap_q4_ple_conv_res_sibling_bar_safe(
    const float* conv_in,
    const float* gated,
    const float* w_conv,
    float* hist,
    float* hidden,
    int channels,
    int conv_k,
    int dil,
    int rows,
    void* stream,
    float* snap,
    std::size_t stride,
    unsigned snaps) {
    if (rows <= 0 || channels <= 0) return;
    const unsigned req_mask = (rows == 3) ? 0x3u : ((rows == 4) ? 0x7u : 0u);
    require_arg(conv_k == 4 && dil == 3 && req_mask != 0u &&
                snap != nullptr && (snaps & req_mask) == req_mask,
                "leap_q4_ple_conv_res_sibling_bar_safe: requires conv_k == 4, dil == 3, rows in {3, 4}, non-null snap with snaps covering bits 0..rows-2");
    leap_q4_ple_conv_res_sibling_bar_safe_kernel<<<grid_div(channels, 256), 256, 0, as_stream(stream)>>>(
        conv_in, gated, w_conv, hist, hidden, channels, rows, snap, stride);
    check_hip(hipGetLastError(), "leap_q4_ple_conv_res_sibling_bar_safe");
}
#endif

void leap_gdn_raw_fp16_step(
    float* qkv,
    float* alpha,
    float* beta,
    const float* dt,
    const float* a,
    float* state_fp16,
    const float* z,
    const float* o_norm,
    float* out,
    int dim,
    int v_heads,
    int k_heads,
    int rows,
    float eps,
    void* stream,
    float* snap_state,
    std::size_t stride,
    unsigned snaps,
    bool output_sigmoid,
    void* out_q8) {
    if (rows <= 0) return;
    require_arg(dim == kHeadDim, "leap_gdn_raw_fp16_step: requires dim == 128");
    require_arg(v_heads > 0 && k_heads > 0, "leap_gdn_raw_fp16_step: heads must be positive");
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * std::size_t(kHeadDim);
    const std::size_t d_inner = std::size_t(v_heads) * std::size_t(kHeadDim);
    const unsigned sn = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const SeqBatch empty_seqs{};

    leap_gdn_norm_kernel<true><<<static_cast<unsigned>(rows * k_heads), kHeadDim, 0, st>>>(
        qkv, k_heads, row_n, eps, alpha, beta, dt, a, v_heads);
    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false><<<v_heads, 512, 0, st>>>(
        qkv, alpha, beta, state_fp16, empty_seqs, out, z, d_inner, o_norm, out_q8,
        k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn);
    check_hip(hipGetLastError(), "leap_gdn_raw_fp16_step");
}
#endif
