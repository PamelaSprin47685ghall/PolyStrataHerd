// ---------------------------------------------------------------------------
// 4. Global Kernel Wrappers (Dense Window, Selected Sparse, Batched Seqs4)
// ---------------------------------------------------------------------------

// Wave X41-A: Bijective linear CTA remapping placing `split` on the outermost wave axis
// while keeping external launch dims `dim3(kv_heads, splits, z_dim)` unchanged.
__device__ __forceinline__ void fp16_decode_split_outer_cta(int& kh, int& split, int& z) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    kh = int(blockIdx.x);
    split = int(blockIdx.y);
    z = int(blockIdx.z);
#else
    const int gx = int(gridDim.x);
    const int gy = int(gridDim.y);
    const int gz = int(gridDim.z);
    const int cta = int(blockIdx.x) + gx * (int(blockIdx.y) + gy * int(blockIdx.z));
    z = cta % gz;
    const int rem = cta / gz;
    kh = rem % gx;
    split = rem / gx;
#endif
}

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_dense_window_kernel(const float* __restrict__ query,
                            const uint16_t* __restrict__ k_fp16,
                            const uint16_t* __restrict__ v_fp16,
                            float* __restrict__ score,
                            float* __restrict__ output,
                            int heads,
                            int kv_heads,
                            long long pos,
                            const long long* __restrict__ at,
                            int room,
                            int first_tok,
                            int tokens,
                            bool whole,
                            float scale,
                            int splits,
                            int rec_stride,
                            const float* __restrict__ qg_gate,
                            void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, t = 0;
    fp16_decode_split_outer_cta(kh, split, t);
    const int row_idx = first_tok + t;
    const long long key_last = at
        ? (whole ? at[2 * (tokens - 1)] : at[2 * row_idx])
        : (pos + (whole ? (tokens - 1) : row_idx));
    int n_keys = int(key_last) + 1;
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<false, DirectSplit1>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        nullptr,
        qg_gate,
        ph128_out, tokens, row_idx);
}


template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_selected_kernel(const float* __restrict__ query,
                        const uint16_t* __restrict__ k_fp16,
                        const uint16_t* __restrict__ v_fp16,
                        const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ counts,
                        int capacity,
                        float* __restrict__ score,
                        float* __restrict__ output,
                        int heads,
                        int kv_heads,
                        int first_tok,
                        int total_rows,
                        float scale,
                        int splits,
                        int rec_stride,
                        const float* __restrict__ qg_gate,
                        void* __restrict__ ph128_out) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, r = 0;
    fp16_decode_split_outer_cta(kh, split, r);
    const int row_idx = first_tok + r;
    int n_keys = counts ? counts[row_idx] : 0;
    if (n_keys > capacity) n_keys = capacity;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(row_idx) * size_t(heads) * 256u;
    const size_t rec_off = size_t(r) * size_t(heads) * size_t(rec_stride);
    ov_fp16_scan_core<true, DirectSplit1>(
        sm,
        query + q_off,
        k_fp16,
        v_fp16,
        score ? (score + rec_off) : nullptr,
        output ? (output + q_off) : nullptr,
        heads, kv_heads, kh, split, splits, rec_stride, n_keys, scale,
        ids + size_t(row_idx) * size_t(capacity),
        qg_gate,
        ph128_out, total_rows, row_idx);
}


__global__ void __launch_bounds__(256, 4)
ov_fp16_merge_window_kernel(const float* __restrict__ rec,
                            float* __restrict__ out,
                            int heads,
                            int first_tok,
                            int rec_stride,
                            int splits,
                            const float* __restrict__ qg_gate,
                            void* __restrict__ ph128_out,
                            int ph128_total_rows) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int row_idx = first_tok + r;
    const float* rec_h = rec + (size_t(r) * size_t(heads) + size_t(head_idx)) * size_t(rec_stride);
    float* out_h = out + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 256u;
    const float* qg_h = qg_gate
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, ph128_out, heads, head_idx, ph128_total_rows, row_idx);
}

// 4-slot scalar-argument batched scan/merge (0 struct-array by value -> strictly 0 B LMEM).
// Wave X7-B: Supports optional PerHead128 fused sigmoid+quant (DirectSplit1=true & merge; DirectSplit1=false stays 0 VGPR overhead!).
template <bool DirectSplit1>
__global__ void __launch_bounds__(128, FP16_SCAN_CTA_PER_MP)
ov_fp16_seqs4_scan_kernel(int chunk, int max_tok, int heads, int kv_heads, float scale,
                          const float* q0, float* o0, const uint16_t* k0, const uint16_t* v0, const long long* at0,
                          float* sc0, int keys0, int sr0, int rc0, int tok0, int str0, int sp0,
                          const float* q1, float* o1, const uint16_t* k1, const uint16_t* v1, const long long* at1,
                          float* sc1, int keys1, int sr1, int rc1, int tok1, int str1, int sp1,
                          const float* q2, float* o2, const uint16_t* k2, const uint16_t* v2, const long long* at2,
                          float* sc2, int keys2, int sr2, int rc2, int tok2, int str2, int sp2,
                          const float* q3, float* o3, const uint16_t* k3, const uint16_t* v3, const long long* at3,
                          float* sc3, int keys3, int sr3, int rc3, int tok3, int str3, int sp3,
                          const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                          int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16ScanSmem sm;
    int kh = 0, split = 0, z = 0;
    fp16_decode_split_outer_cta(kh, split, z);
    const int slot = z / max_tok;
    const int t = z - slot * max_tok;
    if (slot >= chunk) return;

    const float* q = q0; float* out = o0; const uint16_t* kc = k0; const uint16_t* vc = v0;
    const long long* at = at0; float* sc = sc0;
    int keys = keys0, sr = sr0, rc = rc0, toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: q = q1; out = o1; kc = k1; vc = v1; at = at1; sc = sc1; keys = keys1; sr = sr1; rc = rc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: q = q2; out = o2; kc = k2; vc = v2; at = at2; sc = sc2; keys = keys2; sr = sr2; rc = rc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: q = q3; out = o3; kc = k3; vc = v3; at = at3; sc = sc3; keys = keys3; sr = sr3; rc = rc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks || split >= splits) return;
    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out,
            ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}


__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs4_merge_kernel(int chunk, int max_tok, int heads,
                           float* o0, const float* sc0, int tok0, int str0, int sp0,
                           float* o1, const float* sc1, int tok1, int str1, int sp1,
                           float* o2, const float* sc2, int tok2, int str2, int sp2,
                           float* o3, const float* sc3, int tok3, int str3, int sp3,
                           const float* __restrict__ qg_gate, void* __restrict__ ph128_out,
                           int ph128_total_rows, int rb0, int rb1, int rb2, int rb3) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / max_tok;
    const int t = y - slot * max_tok;
    if (slot >= chunk) return;

    float* out = o0; const float* sc = sc0; int toks = tok0, stride = str0, splits = sp0, rb = rb0;
    switch (slot) {
        case 0: break;
        case 1: out = o1; sc = sc1; toks = tok1; stride = str1; splits = sp1; rb = rb1; break;
        case 2: out = o2; sc = sc2; toks = tok2; stride = str2; splits = sp2; rb = rb2; break;
        default: out = o3; sc = sc3; toks = tok3; stride = str3; splits = sp3; rb = rb3; break;
    }
    if (t >= toks) return;
    const int row_idx = rb + t;
    const float* rec_h = sc + (size_t(t) * size_t(heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (qg_gate + (size_t(row_idx) * size_t(heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? ph128_out : nullptr,
                       heads, head_idx, do_ph128 ? ph128_total_rows : 0, row_idx);
}

// Wave X35-A: 8-seq merged QSA scan + merge kernels (strict 0-ULP to seqs4; constant-index switch to avoid
// dynamic struct indexing / private memory spills; 0 __shfl*).

// Wave X11-B: 1-CTA/Q-head 128T half2 0-Split-K + inline PerHead128 direct core.
// Reuses existing Fp16ScanSmem (0 new SMEM struct), eliminates SMEM kbuf/vbuf staging, drops
// barriers from 27 -> 10 per 16-key tile, keeps <= 36 VGPR (4-Wave), 0-shfl/0-ballot/0-atomic/0-LMEM.

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct OvFp16Seqs8Args {
    const float* q[8];
    float* o[8];
    const uint16_t* k[8];
    const uint16_t* v[8];
    const long long* at[8];
    float* sc[8];
    const float* qg_gate;
    void* ph128_out;
    int keys[8];
    int sr[8];
    int rc[8];
    int tok[8];
    int str[8];
    int sp[8];
    int rb[8];
    int chunk;
    int max_tok;
    int heads;
    int kv_heads;
    float scale;
    int ph128_total_rows;
};
static_assert(sizeof(OvFp16Seqs8Args) <= 1024u, "OvFp16Seqs8Args must stay <= 1024 B");

template <bool DirectSplit1>
__global__ void __launch_bounds__(128, 16)
ov_fp16_seqs8_scan_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16ScanSmem sm;
    const int kh = int(blockIdx.x);
    const int split = int(blockIdx.y);
    const int z = int(blockIdx.z);
    const int slot = z / args.max_tok;
    const int t = z - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    const int splits = args.sp[slot];
    if (t >= toks || split >= splits) return;

    const float* q = args.q[slot];
    float* out = args.o[slot];
    const uint16_t* kc = args.k[slot];
    const uint16_t* vc = args.v[slot];
    const long long* at = args.at[slot];
    float* sc = args.sc[slot];
    const int keys = args.keys[slot];
    const int sr = args.sr[slot];
    const int rc = args.rc[slot];
    const int stride = args.str[slot];
    const int rb = args.rb[slot];

    const int room = (sr > 0 && t >= rc) ? sr : keys;
    int n_keys = at ? (int(at[2 * t]) + 1) : (keys - toks + t + 1);
    if (room > 0 && n_keys > room) n_keys = room;
    if (n_keys < 0) n_keys = 0;

    const size_t q_off = size_t(t) * size_t(args.heads) * 256u;
    const size_t rec_off = size_t(t) * size_t(args.heads) * size_t(stride);
    if constexpr (DirectSplit1) {
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            args.heads, args.kv_heads, kh, split, splits, stride, n_keys, args.scale,
            nullptr, args.qg_gate, args.ph128_out,
            args.ph128_total_rows, rb + t);
    } else {
        ov_fp16_scan_core<false, false>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            args.heads, args.kv_heads, kh, split, splits, stride, n_keys, args.scale,
            nullptr, nullptr, nullptr, 0, 0);
    }
}

__global__ void __launch_bounds__(256, 4)
ov_fp16_seqs8_merge_hip_kernel(OvFp16Seqs8Args args) {
    __shared__ Fp16MergeSmem sm;
    const int head_idx = int(blockIdx.x);
    const int y = int(blockIdx.y);
    const int slot = y / args.max_tok;
    const int t = y - slot * args.max_tok;
    if (slot >= args.chunk) return;

    const int toks = args.tok[slot];
    if (t >= toks) return;

    float* out = args.o[slot];
    const float* sc = args.sc[slot];
    const int stride = args.str[slot];
    const int splits = args.sp[slot];
    const int row_idx = args.rb[slot] + t;
    const float* rec_h = sc + (size_t(t) * size_t(args.heads) + size_t(head_idx)) * size_t(stride);
    float* out_h = out + (size_t(t) * size_t(args.heads) + size_t(head_idx)) * 256u;
    const bool do_ph128 = (args.qg_gate != nullptr && args.ph128_out != nullptr && args.ph128_total_rows > 0);
    const float* qg_h = do_ph128
        ? (args.qg_gate + (size_t(row_idx) * size_t(args.heads) + size_t(head_idx)) * 512u)
        : nullptr;
    ov_fp16_merge_core(sm, rec_h, out_h, splits, qg_h, do_ph128 ? args.ph128_out : nullptr,
                       args.heads, head_idx, do_ph128 ? args.ph128_total_rows : 0, row_idx);
}

#endif

}  // namespace

