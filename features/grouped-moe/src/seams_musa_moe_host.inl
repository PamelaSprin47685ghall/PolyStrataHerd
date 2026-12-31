#if defined(HERD_IMMA_REPACK_ENGINE)
// Per-Engine Pass 0 / Pass 1 tracker for carving 1 MiB resident Decode-X scratch inside e->dense_
// (zero cudaMalloc, 100% MUSA-Graph safe, multi-GPU isolated).
struct ImmaScratchReserve {
    std::atomic<bool> lock{false};
    struct Slot {
        const Engine* e;
        bool p0_reserved;
        const uint8_t* p1_dense;
    };
    Slot slots[16]{};
    int count = 0;

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    bool claim_p0(const Engine* e) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) {
                if (slots[i].p0_reserved) { rel(); return false; }
                slots[i].p0_reserved = true;
                rel();
                return true;
            }
        }
        if (count < 16) slots[count++] = {e, true, nullptr};
        rel();
        return true;
    }

    bool claim_p1(const Engine* e, const uint8_t* dense) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) {
                if (slots[i].p1_dense == dense) { rel(); return false; }
                slots[i].p1_dense = dense;
                slots[i].p0_reserved = false; // ready for any future reload
                rel();
                return true;
            }
        }
        if (count < 16) slots[count++] = {e, false, dense};
        rel();
        return true;
    }

    void reset_p0(const Engine* e) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) { slots[i].p0_reserved = false; break; }
        }
        rel();
    }

    void erase(const Engine* e) noexcept {
        acq();
        for (int i = 0; i < count; ++i) {
            if (slots[i].e == e) {
                slots[i] = slots[count - 1];
                slots[count - 1] = {};
                --count;
                break;
            }
        }
        rel();
    }
};

ImmaScratchReserve& imma_scratch_reserve() noexcept {
    static ImmaScratchReserve tr;
    return tr;
}

static cudaError_t upload_repacked_weight(Engine* e, void* dst, const void* src, size_t bytes) {
#if defined(__MUSA_BUILD__)
    return gm::MusaWeightUpload::copy(e, static_cast<cudaStream_t>(e->st_), dst, src, bytes);
#else
    (void)e;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
#endif
}

[[maybe_unused]] static cudaError_t upload_pinned_h2d(void* dst, const void* src, size_t bytes) {
#if defined(__MUSA_BUILD__)
    return gm::MusaWeightUpload::copy_pinned(dst, src, bytes, nullptr);
#else
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
#endif
}

// Offline in-place UINT8 IMMA weight replacement at Engine::upload_as (zero duplicate weights!).
// Pass 0 (!e->dense_): reserves 1 MiB resident Decode-X scratch once per Engine + advances e->dense_at_
//   by exact repacked Contig64 IMMA layout size without reserving bytes for the original packed GGUF tensor.
// Pass 1 (e->dense_ != nullptr): multi-threaded CPU dequantize -> symmetric per-256 UINT8 Contig64 pack ->
//   single H2D copy directly into e->dense_ + register in lock-free ImmaRegistry.
#if defined(STRATA_USE_HIP)
static bool musa_upload_as_sym_tp3(Engine* e, const strata::TensorInfo* t, const std::string& name,
                                   int64_t n_in, int64_t n_out, Engine::Want want, float (*fix)(float),
                                   bool is_output, bool is_shexp, bool is_beta_alpha,
                                   bool is_nextn, bool is_draft_block, bool u4_dense_on, bool all_u4_on,
                                   int draft_dense_u8_mode, bool draft_dense_u8_on,
                                   Dev* out_dev) {
    if (!e || !t || fix) return false;
    const auto* tp3_eng = gm::sym_tp3_lookup_engine(e);
    if (!tp3_eng || !tp3_eng->geom.valid) return false;

    const int rank = tp3_eng->rank;
    const auto& g = tp3_eng->geom;
    const int64_t n_in_full = int64_t(t->shape[0]);
    const int64_t t_n_out = int64_t(t->elements() / std::max<uint64_t>(t->shape[0], 1));
    const bool is_dt_or_a =
        (name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos);
    const bool is_row_split = (n_in_full == n_in && t_n_out > n_out);
    const bool is_col_split = (n_in_full > n_in && t_n_out == n_out);
    const bool is_1d_split = (t->shape.size() == 1 && n_out == 1 && n_in_full > n_in && is_dt_or_a);
    const bool is_tp3_output = is_output && (want == Engine::kAnyMat || want == Engine::kExactBF16) &&
                               (n_in_full == n_in && t_n_out == n_out);

    auto dequant_one_row = [&](const uint8_t* row_src, float* row_dst, int64_t width) {
        if (t->type == ggml_f32) {
            std::memcpy(row_dst, row_src, size_t(width) * sizeof(float));
        } else if (t->type == ggml_bf16) {
            const auto* h = reinterpret_cast<const uint16_t*>(row_src);
            for (int64_t j = 0; j < width; ++j) {
                uint32_t bits = uint32_t(h[j]) << 16;
                float val = 0.0f;
                std::memcpy(&val, &bits, sizeof(float));
                row_dst[j] = val;
            }
        } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, width)) {
            std::memset(row_dst, 0, size_t(width) * sizeof(float));
        }
    };

    const int orig_k = tp3_eng->orig_k_heads;
    const int orig_v = tp3_eng->orig_v_heads;
    const int s_dim = (orig_v > 0) ? (tp3_eng->orig_d_inner / orig_v) : 128;
    const int q_full = (tp3_eng->orig_conv_dim - tp3_eng->orig_d_inner) / 2;
    const int q_local = g.gdn_k_heads * s_dim;
    const int q_off = g.gdn_k_head_off * s_dim;
    const int v_local = g.gdn_d_inner;

    // A. Split F32 vectors / conv1d weights.
    if (want == Engine::kF32 && (is_row_split || is_1d_split)) {
        const size_t out_bytes = size_t(n_in) * size_t(n_out) * sizeof(float);
        constexpr size_t kDenseTail = 256u;
        const size_t slot_advance = ((out_bytes + 255u) & ~size_t(255u)) + kDenseTail;
        if (!e->dense_) {
            if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            e->dense_at_ += slot_advance;
            *out_dev = Dev{nullptr, ggml_f32, int(n_in), int(n_out)};
            return true;
        }
        if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
            uint8_t* x_sc = e->dense_ + e->dense_at_;
            e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
            gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
        }
        uint8_t* dst_dev = e->dense_ + e->dense_at_;
        e->dense_at_ += slot_advance;
        if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp3 F32 " + name);

        const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
        const size_t src_bytes = e->home(*t).payload(*t);
        std::vector<float> host_f32(size_t(n_in) * size_t(n_out));
        if (is_1d_split) {
            std::vector<float> full_v(static_cast<size_t>(n_in_full));
            dequant_one_row(src, full_v.data(), n_in_full);
            if (n_in == g.gdn_v_heads && n_in_full == orig_v) {
                for (int64_t lh = 0; lh < n_in; ++lh) {
                    const int gv = g.map_gdn_v_head(int(lh), orig_k);
                    host_f32[size_t(lh)] = full_v[size_t(gv)];
                }
            } else {
                std::memcpy(host_f32.data(), full_v.data(), size_t(n_in) * sizeof(float));
            }
        } else {
            const size_t in_row_b = src_bytes / size_t(t_n_out);
            const bool is_conv1d = (name.find("ssm_conv1d") != std::string::npos);
            for (int64_t r = 0; r < n_out; ++r) {
                int64_t src_r = r;
                if (is_conv1d && q_full > 0 && (2 * q_local + v_local == n_out)) {
                    if (r < q_local) src_r = q_off + r;
                    else if (r < 2 * q_local) src_r = q_full + q_off + (r - q_local);
                    else {
                        const int64_t vo = r - 2 * q_local;
                        const int gv = g.map_gdn_v_head(int(vo / s_dim), orig_k);
                        src_r = 2 * q_full + int64_t(gv) * s_dim + (vo % s_dim);
                    }
                } else if (name.find("q_norm") != std::string::npos || name.find("k_norm") != std::string::npos) {
                    src_r = r;
                }
                dequant_one_row(src + size_t(src_r) * in_row_b, host_f32.data() + size_t(r) * size_t(n_in), n_in);
            }
        }
        if (const auto err = cudaMemcpy(dst_dev, host_f32.data(), out_bytes, cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            throw std::runtime_error("musa_upload_as(sym_tp3 F32): cudaMemcpy failed for " + name + ": " +
                                     cudaGetErrorString(err));
        }
        *out_dev = Dev{dst_dev, ggml_f32, int(n_in), int(n_out)};
        return true;
    }

    // B. 3-way 64-row-aligned output.weight (lm_head U3_g256).
    if (is_tp3_output) {
        const int local_rows = tp3_eng->vocab.local_rows[rank];
        const int n_out_pad = gm::imma_pad64(local_rows);
        if (!gm::imma_u3_eligible_shape(int(n_in), n_out_pad)) {
            throw std::runtime_error("musa_upload_as(sym_tp3 output): ineligible U3 shape");
        }
        const size_t out = gm::imma_u3_bytes(int(n_in), n_out_pad);
        constexpr size_t kDenseTail = 256u;
        const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
        if (!e->dense_) {
            if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            e->dense_at_ += slot_advance;
            *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)};
            return true;
        }
        if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
            uint8_t* x_sc = e->dense_ + e->dense_at_;
            e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
            gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
        }
        uint8_t* dst_dev = e->dense_ + e->dense_at_;
        e->dense_at_ += slot_advance;
        if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp3 output.weight");

        const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
        const size_t src_bytes = e->home(*t).payload(*t);
        const size_t in_row_b = src_bytes / size_t(t_n_out);
        std::vector<uint8_t> packed(out, 0u);
        const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
        constexpr int kChunk = 2048;
        std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
        for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
            const int m = std::min(kChunk, n_out_pad - r0);
            const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
            auto worker = [&](unsigned tid) {
                const int per = (m + int(n_thr) - 1) / int(n_thr);
                const int a = int(tid) * per;
                const int b = std::min(m, a + per);
                if (a >= b) return;
                for (int row = a; row < b; ++row) {
                    const int lr = r0 + row;
                    float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                    if (lr >= local_rows) {
                        std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                        continue;
                    }
                    const int gr = tp3_eng->vocab.local_to_global(rank, lr);
                    dequant_one_row(src + size_t(gr) * in_row_b, dst_f, n_in);
                }
                gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                            int(n_in), n_out_pad, r0 + a, r0 + b);
            };
            if (n_thr <= 1) worker(0);
            else {
                std::vector<std::thread> pool;
                pool.reserve(n_thr);
                for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                for (auto& th : pool) th.join();
            }
        }
        if (const auto err = cudaMemcpy(dst_dev, packed.data(), out, cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            throw std::runtime_error("musa_upload_as(sym_tp3 output): cudaMemcpy failed: " +
                                     std::string(cudaGetErrorString(err)));
        }
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = local_rows;
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
        meta.wsums_off = 0u;
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.is_u3 = true;
        gm::imma_register_u4_dense(meta);
        *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)};
        return true;
    }

    // C. Split IMMA matrices (GDN qkv_gate/qkv/gate/beta_alpha/ssm_out, QSA q/k/v/o, Shared Expert).
    if ((want == Engine::kAnyMat || want == Engine::kExactBF16) && (is_row_split || is_col_split)) {
        const int n_out_pad = gm::imma_pad64(int(n_out));
        const bool is_large_u4_cand =
            (t->type == ggml_q4_K) ||
            (all_u4_on && (is_shexp ||
                           name.find("ssm_out") != std::string::npos ||
                           name.find("attn_output") != std::string::npos ||
                           name.find("attn_q.weight") != std::string::npos ||
                           name.find("attn_qkv_gate") != std::string::npos));
        bool use_u4_s = false;
        if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
            if (is_nextn && draft_dense_u8_on) use_u4_s = false;
            else if (is_draft_block && draft_dense_u8_mode == 1) use_u4_s = false;
            else if (is_beta_alpha) use_u4_s = false;
            else use_u4_s = is_large_u4_cand;
        }
        if (!gm::imma_u8_eligible_shape_pad(int(n_in), int(n_out))) {
            throw std::runtime_error("musa_upload_as(sym_tp3 mat): ineligible IMMA shape for " + name);
        }
        const size_t out = use_u4_s ? gm::imma_u4_bytes(int(n_in), n_out_pad)
                                    : gm::imma_u8_bytes(int(n_in), n_out_pad);
        constexpr size_t kDenseTail = 256u;
        const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
        if (!e->dense_) {
            if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            e->dense_at_ += slot_advance;
            *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)};
            return true;
        }
        if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
            uint8_t* x_sc = e->dense_ + e->dense_at_;
            e->dense_at_ += gm::kImmaDecodeXScratchBytes;
            if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
            gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
        }
        uint8_t* dst_dev = e->dense_ + e->dense_at_;
        e->dense_at_ += slot_advance;
        if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp3 mat " + name);

        const bool skip_zero = (is_shexp && !g.run_shared);
        const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
        const size_t src_bytes = e->home(*t).payload(*t);
        const size_t in_row_b = src_bytes / size_t(t_n_out);
        const bool is_qkv_gate = (name.find("attn_qkv_gate") != std::string::npos);
        const bool is_qkv_only = !is_qkv_gate && (name.find("attn_qkv.") != std::string::npos);
        const bool is_attn_gate = (name.find("attn_gate.") != std::string::npos);
        const bool is_ssm_ab_single = !is_beta_alpha &&
            (name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos);
        const bool is_ssm_out = (name.find("ssm_out") != std::string::npos);
        const bool is_qsa_q = (name.find("attn_q.weight") != std::string::npos);
        const bool is_qsa_k = (name.find("attn_k.weight") != std::string::npos);
        const bool is_qsa_v = (name.find("attn_v.weight") != std::string::npos);
        const bool is_qsa_o = (name.find("attn_output.weight") != std::string::npos);
        const int qsa_hd = 256;

        auto map_src_row = [&](int64_t lr) -> int64_t {
            if (is_col_split) return lr;
            if (is_shexp) return int64_t(g.sh_off) + lr;
            if (is_qsa_q && n_out == int64_t(2) * g.qsa_n_head * qsa_hd) {
                const int64_t h_local = lr / (2 * qsa_hd);
                const int64_t within = lr % (2 * qsa_hd);
                return (int64_t(g.qsa_q_head_off) + h_local) * (2 * qsa_hd) + within;
            }
            if ((is_qsa_k || is_qsa_v) && n_out == int64_t(g.qsa_n_kv) * qsa_hd) {
                return int64_t(g.qsa_kv_head_off) * qsa_hd + lr;
            }
            if (is_qkv_gate && q_full > 0 && (2 * q_local + 2 * v_local == n_out)) {
                if (lr < q_local) return q_off + lr;
                if (lr < 2 * q_local) return q_full + q_off + (lr - q_local);
                if (lr < 2 * q_local + v_local) {
                    const int64_t vo = lr - 2 * q_local;
                    const int gv = g.map_gdn_v_head(int(vo / s_dim), orig_k);
                    return 2 * q_full + int64_t(gv) * s_dim + (vo % s_dim);
                }
                const int64_t zo = lr - 2 * q_local - v_local;
                const int gv = g.map_gdn_v_head(int(zo / s_dim), orig_k);
                return 2 * q_full + tp3_eng->orig_d_inner + int64_t(gv) * s_dim + (zo % s_dim);
            }
            if (is_qkv_only && q_full > 0 && (2 * q_local + v_local == n_out)) {
                if (lr < q_local) return q_off + lr;
                if (lr < 2 * q_local) return q_full + q_off + (lr - q_local);
                const int64_t vo = lr - 2 * q_local;
                const int gv = g.map_gdn_v_head(int(vo / s_dim), orig_k);
                return 2 * q_full + int64_t(gv) * s_dim + (vo % s_dim);
            }
            if (is_attn_gate && v_local > 0 && n_out == v_local) {
                const int gv = g.map_gdn_v_head(int(lr / s_dim), orig_k);
                return int64_t(gv) * s_dim + (lr % s_dim);
            }
            if (is_beta_alpha && g.gdn_v_heads > 0 && n_out == 2 * g.gdn_v_heads) {
                if (lr < g.gdn_v_heads) return g.map_gdn_v_head(int(lr), orig_k);
                return int64_t(orig_v) + g.map_gdn_v_head(int(lr - g.gdn_v_heads), orig_k);
            }
            if (is_ssm_ab_single && g.gdn_v_heads > 0 && n_out == g.gdn_v_heads) {
                return g.map_gdn_v_head(int(lr), orig_k);
            }
            return lr;
        };

        std::vector<uint8_t> packed(out, 0u);
        if (!skip_zero) {
            const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
            constexpr int kChunk = 2048;
            std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
            for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
                const int m = std::min(kChunk, n_out_pad - r0);
                const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
                auto worker = [&](unsigned tid) {
                    const int per = (m + int(n_thr) - 1) / int(n_thr);
                    const int a = int(tid) * per;
                    const int b = std::min(m, a + per);
                    if (a >= b) return;
                    std::vector<float> col_tmp(is_col_split ? size_t(n_in_full) : 0u);
                    for (int row = a; row < b; ++row) {
                        const int64_t lr = int64_t(r0 + row);
                        float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                        if (lr >= n_out) {
                            std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                            continue;
                        }
                        const int64_t sr = map_src_row(lr);
                        if (is_col_split) {
                            dequant_one_row(src + size_t(sr) * in_row_b, col_tmp.data(), n_in_full);
                            if (is_ssm_out && g.gdn_v_heads > 0 && n_in == int64_t(g.gdn_v_heads) * s_dim) {
                                for (int lh = 0; lh < g.gdn_v_heads; ++lh) {
                                    const int gv = g.map_gdn_v_head(lh, orig_k);
                                    std::memcpy(dst_f + size_t(lh) * size_t(s_dim),
                                                col_tmp.data() + size_t(gv) * size_t(s_dim),
                                                size_t(s_dim) * sizeof(float));
                                }
                            } else if (is_qsa_o && n_in == int64_t(g.qsa_n_head) * qsa_hd) {
                                std::memcpy(dst_f, col_tmp.data() + size_t(g.qsa_q_head_off) * qsa_hd,
                                            size_t(n_in) * sizeof(float));
                            } else if (is_shexp) {
                                std::memcpy(dst_f, col_tmp.data() + size_t(g.sh_off),
                                            size_t(n_in) * sizeof(float));
                            } else {
                                std::memcpy(dst_f, col_tmp.data(), size_t(n_in) * sizeof(float));
                            }
                        } else {
                            dequant_one_row(src + size_t(sr) * in_row_b, dst_f, n_in);
                        }
                    }
                    if (use_u4_s) {
                        gm::imma_pack_u4_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                              int(n_in), n_out_pad, r0 + a, r0 + b);
                    } else {
                        gm::imma_pack_u8_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                              int(n_in), n_out_pad, r0 + a, r0 + b);
                    }
                };
                if (n_thr <= 1) worker(0);
                else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }
            }
        }
        if (const auto err = cudaMemcpy(dst_dev, packed.data(), out, cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            throw std::runtime_error("musa_upload_as(sym_tp3 mat): cudaMemcpy failed for " + name + ": " +
                                     cudaGetErrorString(err));
        }
        if (use_u4_s) {
            gm::ImmaU4DenseMeta meta{};
            meta.base = dst_dev;
            meta.n_in = int(n_in);
            meta.n_out = int(n_out);
            meta.n_out_padded = n_out_pad;
            meta.scales_off = gm::imma_u4_scales_off(int(n_in), n_out_pad);
            meta.wsums_off = gm::imma_u4_wsums_off(int(n_in), n_out_pad);
            meta.total_bytes = out;
            meta.orig_type = t->type;
            gm::imma_register_u4_dense(meta);
        } else {
            gm::ImmaU8Meta meta{};
            meta.base = dst_dev;
            meta.n_in = int(n_in);
            meta.n_out = int(n_out);
            meta.n_out_padded = n_out_pad;
            meta.scales_off = gm::imma_u8_scales_off(int(n_in), n_out_pad);
            meta.wsums_off = gm::imma_u8_wsums_off(int(n_in), n_out_pad);
            meta.total_bytes = out;
            meta.orig_type = t->type;
            gm::imma_register_u8(meta);
        }
        *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)};
        return true;
    }
    return false;
}
#endif

static bool musa_upload_as_sym_tp2(Engine* e, const strata::TensorInfo* t, const std::string& name,
                                   int64_t n_in, int64_t n_out, Engine::Want want, float (*fix)(float),
                                   bool is_output, bool is_shexp, bool is_beta_alpha,
                                   bool is_nextn, bool is_draft_block, bool u4_dense_on, bool all_u4_on,
                                   int draft_dense_u8_mode, bool draft_dense_u8_on,
                                   Dev* out_dev) {
    // Wave CDM-10B: Symmetric TP+EP=2 per-rank weight slicing (zero upstream changes).
    // Only intercepts tensors whose GGUF shape differs from the half-width request (or output.weight);
    // replicated tensors (hc_*, ple_*, idx_*, gate_inp, sh_gate_inp, norms, nextn.*) fall through cleanly.
    if (e && t && !fix) {
        if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
            const int rank = tp2_eng->rank;
            const int64_t n_in_full = int64_t(t->shape[0]);
            const int64_t t_n_out = int64_t(t->elements() / std::max<uint64_t>(t->shape[0], 1));
            const bool is_dt_or_a =
                (name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos);
            const bool is_row_split = (n_in_full == n_in && t_n_out == 2 * n_out);
            const bool is_col_split = (n_in_full == 2 * n_in && t_n_out == n_out);
            const bool is_1d_split = (t->shape.size() == 1 && n_out == 1 && n_in_full == 2 * n_in && is_dt_or_a);
            const int64_t col_off = int64_t(rank) * n_in;
            const bool is_tp2_output = is_output && (want == Engine::kAnyMat || want == Engine::kExactBF16) &&
                                       (n_in_full == n_in && t_n_out == n_out);

            auto dequant_one_row = [&](const uint8_t* row_src, float* row_dst, int64_t width) {
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(width) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < width; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, width)) {
                    std::memset(row_dst, 0, size_t(width) * sizeof(float));
                }
            };

            // A. Split F32 vectors / conv1d weights (ssm_conv1d [4, 8192->4096], ssm_dt / ssm_a [32->16]).
            if (want == Engine::kF32 && (is_row_split || is_1d_split)) {
                const size_t out_bytes = size_t(n_in) * size_t(n_out) * sizeof(float);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out_bytes + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, ggml_f32, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 F32 " + name);

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const int orig_k = tp2_eng->orig_k_heads;
                const int orig_v = tp2_eng->orig_v_heads;
                const int kh = orig_k / 2;
                const int vh = orig_v / 2;
                const int s_dim = (orig_v > 0) ? (tp2_eng->orig_d_inner / orig_v) : 128;
                auto map_gdn_v_head = [&](int64_t lh) -> int64_t {
                    if (kh > 0 && orig_k > 0) {
                        return (lh / kh) * orig_k + int64_t(rank) * kh + (lh % kh);
                    }
                    return int64_t(rank) * vh + lh;
                };
                std::vector<float> host_f32(size_t(n_in) * size_t(n_out));
                if (is_1d_split) {
                    std::vector<float> full_v(static_cast<size_t>(n_in_full));
                    dequant_one_row(src, full_v.data(), n_in_full);
                    if (is_dt_or_a && n_in == vh && n_in_full == orig_v) {
                        for (int64_t lh = 0; lh < n_in; ++lh) {
                            host_f32[size_t(lh)] = full_v[size_t(map_gdn_v_head(lh))];
                        }
                    } else {
                        std::memcpy(host_f32.data(), full_v.data() + size_t(col_off),
                                    size_t(n_in) * sizeof(float));
                    }
                } else {
                    const size_t in_row_b = src_bytes / size_t(t_n_out);
                    const bool is_conv1d = (name.find("ssm_conv1d") != std::string::npos);
                    const int q_half = (tp2_eng->orig_conv_dim - tp2_eng->orig_d_inner) / 4;
                    const int v_half = tp2_eng->orig_d_inner / 2;
                    for (int64_t r = 0; r < n_out; ++r) {
                        int64_t src_r = 0;
                        if (is_conv1d && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + v_half == n_out)) {
                            if (r < q_half) src_r = int64_t(rank) * q_half + r;
                            else if (r < 2 * q_half) src_r = 2 * q_half + int64_t(rank) * q_half + (r - q_half);
                            else {
                                const int64_t vo = r - 2 * q_half;
                                src_r = 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                            }
                        } else {
                            src_r = int64_t(rank) * n_out + r;
                        }
                        dequant_one_row(src + size_t(src_r) * in_row_b, host_f32.data() + size_t(r) * size_t(n_in), n_in);
                    }
                }
                if (const auto err = upload_repacked_weight(e, dst_dev, host_f32.data(), out_bytes);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 F32): cudaMemcpy failed for " + name + ": " +
                                             cudaGetErrorString(err));
                }
                { *out_dev = Dev{dst_dev, ggml_f32, int(n_in), int(n_out)}; return true; }
            }

            // B. Segmented-balanced output.weight (lm_head U3_g256: 50/50 for BOTH full 248k and draft 131k!).
            if (is_tp2_output) {
                const int local_rows = tp2_eng->vocab.local_rows(rank);
                const int n_out_pad = gm::imma_pad64(local_rows);
                if (!gm::imma_u3_eligible_shape(int(n_in), n_out_pad)) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 output): ineligible U3 shape");
                }
                const size_t out = gm::imma_u3_bytes(int(n_in), n_out_pad);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 output.weight");

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const size_t in_row_b = src_bytes / size_t(t_n_out);
                std::vector<uint8_t> packed(out, 0u);
                const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
                constexpr int kChunk = 2048;
                std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
                for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
                    const int m = std::min(kChunk, n_out_pad - r0);
                    const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
                    auto worker = [&](unsigned tid) {
                        const int per = (m + int(n_thr) - 1) / int(n_thr);
                        const int a = int(tid) * per;
                        const int b = std::min(m, a + per);
                        if (a >= b) return;
                        for (int row = a; row < b; ++row) {
                            const int lr = r0 + row;
                            float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                            if (lr >= local_rows) {
                                std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                                continue;
                            }
                            const int gr = tp2_eng->vocab.local_to_global(rank, lr);
                            dequant_one_row(src + size_t(gr) * in_row_b, dst_f, n_in);
                        }
                        gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                    int(n_in), n_out_pad, r0 + a, r0 + b);
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }
                }
                if (const auto err = upload_repacked_weight(e, dst_dev, packed.data(), out);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 output): cudaMemcpy failed: " +
                                             std::string(cudaGetErrorString(err)));
                }
                gm::ImmaU4DenseMeta meta{};
                meta.base = dst_dev;
                meta.n_in = int(n_in);
                meta.n_out = local_rows;
                meta.n_out_padded = n_out_pad;
                meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
                meta.wsums_off = 0u;
                meta.total_bytes = out;
                meta.orig_type = t->type;
                meta.is_u3 = true;
                gm::imma_register_u4_dense(meta);
                { *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)}; return true; }
            }

            // C. Split IMMA matrices (4-way qkv_gate, 3-way qkv, 2-way beta_alpha pad64, row-split, col-split).
            if ((want == Engine::kAnyMat || want == Engine::kExactBF16) && (is_row_split || is_col_split)) {
                const int n_out_pad = gm::imma_pad64(int(n_out));
                const bool is_large_u4_cand =
                    (t->type == ggml_q4_K) ||
                    (all_u4_on && (is_shexp ||
                                   name.find("ssm_out") != std::string::npos ||
                                   name.find("attn_output") != std::string::npos ||
                                   name.find("attn_q.weight") != std::string::npos ||
                                   name.find("attn_qkv_gate") != std::string::npos));
                bool use_u4_s = false;
                if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
                    if (is_nextn && draft_dense_u8_on) use_u4_s = false;
                    else if (is_draft_block && draft_dense_u8_mode == 1) use_u4_s = false;
                    else if (is_beta_alpha) use_u4_s = false;
                    else use_u4_s = is_large_u4_cand;
                }
                if (!gm::imma_u8_eligible_shape_pad(int(n_in), int(n_out))) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 mat): ineligible IMMA shape for " + name);
                }
                const size_t out = use_u4_s ? gm::imma_u4_bytes(int(n_in), n_out_pad)
                                            : gm::imma_u8_bytes(int(n_in), n_out_pad);
                constexpr size_t kDenseTail = 256u;
                const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;
                if (!e->dense_) {
                    if (imma_scratch_reserve().claim_p0(e)) e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    e->dense_at_ += slot_advance;
                    { *out_dev = Dev{nullptr, t->type, int(n_in), int(n_out)}; return true; }
                }
                if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
                    uint8_t* x_sc = e->dense_ + e->dense_at_;
                    e->dense_at_ += gm::kImmaDecodeXScratchBytes;
                    if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for IMMA scratch");
                    gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
                }
                uint8_t* dst_dev = e->dense_ + e->dense_at_;
                e->dense_at_ += slot_advance;
                if (e->dense_at_ > e->dense_bytes_) throw std::logic_error("dense arena too small for sym_tp2 mat " + name);

                const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
                const size_t src_bytes = e->home(*t).payload(*t);
                const size_t in_row_b = src_bytes / size_t(t_n_out);
                const bool is_qkv_gate = (name.find("attn_qkv_gate") != std::string::npos);
                const bool is_qkv_only = !is_qkv_gate && (name.find("attn_qkv.") != std::string::npos);
                const bool is_attn_gate = (name.find("attn_gate.") != std::string::npos);
                const bool is_ssm_ab_single = !is_beta_alpha &&
                    (name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos);
                const bool is_ssm_out = (name.find("ssm_out") != std::string::npos);
                const int q_half = (tp2_eng->orig_conv_dim - tp2_eng->orig_d_inner) / 4;
                const int v_half = tp2_eng->orig_d_inner / 2;
                const int orig_k = tp2_eng->orig_k_heads;
                const int orig_v = tp2_eng->orig_v_heads;
                const int kh = orig_k / 2;
                const int vh = orig_v / 2;
                const int s_dim = (orig_v > 0) ? (tp2_eng->orig_d_inner / orig_v) : 128;
                auto map_gdn_v_head = [&](int64_t lh) -> int64_t {
                    if (kh > 0 && orig_k > 0) {
                        return (lh / kh) * orig_k + int64_t(rank) * kh + (lh % kh);
                    }
                    return int64_t(rank) * vh + lh;
                };

                auto map_src_row = [&](int64_t lr) -> int64_t {
                    if (is_col_split) return lr;
                    if (is_qkv_gate && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + 2 * v_half == n_out)) {
                        if (lr < q_half) return int64_t(rank) * q_half + lr;
                        if (lr < 2 * q_half) return 2 * q_half + int64_t(rank) * q_half + (lr - q_half);
                        if (lr < 2 * q_half + v_half) {
                            const int64_t vo = lr - 2 * q_half;
                            return 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                        }
                        const int64_t zo = lr - 2 * q_half - v_half;
                        return 4 * q_half + 2 * v_half + map_gdn_v_head(zo / s_dim) * s_dim + (zo % s_dim);
                    }
                    if (is_qkv_only && q_half > 0 && v_half > 0 && s_dim > 0 && (2 * q_half + v_half == n_out)) {
                        if (lr < q_half) return int64_t(rank) * q_half + lr;
                        if (lr < 2 * q_half) return 2 * q_half + int64_t(rank) * q_half + (lr - q_half);
                        const int64_t vo = lr - 2 * q_half;
                        return 4 * q_half + map_gdn_v_head(vo / s_dim) * s_dim + (vo % s_dim);
                    }
                    if (is_attn_gate && v_half > 0 && s_dim > 0 && n_out == v_half) {
                        return map_gdn_v_head(lr / s_dim) * s_dim + (lr % s_dim);
                    }
                    if (is_beta_alpha && vh > 0 && n_out == 2 * vh) {
                        if (lr < vh) return map_gdn_v_head(lr);
                        return int64_t(orig_v) + map_gdn_v_head(lr - vh);
                    }
                    if (is_ssm_ab_single && vh > 0 && n_out == vh) {
                        return map_gdn_v_head(lr);
                    }
                    return int64_t(rank) * n_out + lr;
                };

                std::vector<uint8_t> packed(out, 0u);
                const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
                constexpr int kChunk = 2048;
                std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunk)) * size_t(n_in));
                for (int r0 = 0; r0 < n_out_pad; r0 += kChunk) {
                    const int m = std::min(kChunk, n_out_pad - r0);
                    const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
                    auto worker = [&](unsigned tid) {
                        const int per = (m + int(n_thr) - 1) / int(n_thr);
                        const int a = int(tid) * per;
                        const int b = std::min(m, a + per);
                        if (a >= b) return;
                        std::vector<float> col_tmp(is_col_split ? size_t(n_in_full) : 0u);
                        for (int row = a; row < b; ++row) {
                            const int64_t lr = int64_t(r0 + row);
                            float* dst_f = f_chunk.data() + size_t(row) * size_t(n_in);
                            if (lr >= n_out) {
                                std::memset(dst_f, 0, size_t(n_in) * sizeof(float));
                                continue;
                            }
                            const int64_t sr = map_src_row(lr);
                            if (is_col_split) {
                                dequant_one_row(src + size_t(sr) * in_row_b, col_tmp.data(), n_in_full);
                                if (is_ssm_out && vh > 0 && s_dim > 0 && n_in == int64_t(vh) * s_dim) {
                                    for (int64_t lh = 0; lh < vh; ++lh) {
                                        std::memcpy(dst_f + size_t(lh) * size_t(s_dim),
                                                    col_tmp.data() + size_t(map_gdn_v_head(lh)) * size_t(s_dim),
                                                    size_t(s_dim) * sizeof(float));
                                    }
                                } else {
                                    std::memcpy(dst_f, col_tmp.data() + size_t(col_off),
                                                size_t(n_in) * sizeof(float));
                                }
                            } else {
                                dequant_one_row(src + size_t(sr) * in_row_b, dst_f, n_in);
                            }
                        }
                        if (use_u4_s) {
                            gm::imma_pack_u4_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                  int(n_in), n_out_pad, r0 + a, r0 + b);
                        } else {
                            gm::imma_pack_u8_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed.data(),
                                                  int(n_in), n_out_pad, r0 + a, r0 + b);
                        }
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }
                }
                if (const auto err = upload_repacked_weight(e, dst_dev, packed.data(), out);
                    err != cudaSuccess) {
                    throw std::runtime_error("musa_upload_as(sym_tp2 mat): cudaMemcpy failed for " + name + ": " +
                                             cudaGetErrorString(err));
                }
                if (use_u4_s) {
                    gm::ImmaU4DenseMeta meta{};
                    meta.base = dst_dev;
                    meta.n_in = int(n_in);
                    meta.n_out = int(n_out);
                    meta.n_out_padded = n_out_pad;
                    meta.scales_off = gm::imma_u4_scales_off(int(n_in), n_out_pad);
                    meta.wsums_off = gm::imma_u4_wsums_off(int(n_in), n_out_pad);
                    meta.total_bytes = out;
                    meta.orig_type = t->type;
                    gm::imma_register_u4_dense(meta);
                } else {
                    gm::ImmaU8Meta meta{};
                    meta.base = dst_dev;
                    meta.n_in = int(n_in);
                    meta.n_out = int(n_out);
                    meta.n_out_padded = n_out_pad;
                    meta.scales_off = gm::imma_u8_scales_off(int(n_in), n_out_pad);
                    meta.wsums_off = gm::imma_u8_wsums_off(int(n_in), n_out_pad);
                    meta.total_bytes = out;
                    meta.orig_type = t->type;
                    gm::imma_register_u8(meta);
                }
                { *out_dev = Dev{dst_dev, t->type, int(n_in), int(n_out)}; return true; }
            }
        }
    }
    return false;
}

Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                   Engine::Want want, float (*fix)(float)) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
#endif
    // Inkling2 invokes native_mmvq_many* / gemv_set directly on raw weight pointers bypassing Engine::lin(),
    // so never repack Inkling2 dense weights into IMMA layout.
    if (e && dynamic_cast<Inkling2*>(e) != nullptr) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
    const bool repack_on = imma_repack_active();
    static const bool u4_dense_on = ::herd::env_flag_01("HERD_MUSA_IMMA_U4_DENSE", true);
    static const bool all_u4_on = ::herd::env_flag_01("HERD_MUSA_IMMA_ALL_U4", true);
    static const bool repack_shexp = ::herd::env_flag_01("HERD_MUSA_IMMA_SHEXP", true);
    static const bool repack_router = ::herd::env_flag_01("HERD_MUSA_IMMA_ROUTER", true);
    // HERD_MUSA_IMMA_OUTPUT: "u4" (default, 366 GB/s, saves 107 MiB VRAM), "u8", or "0" (off)
    static const int output_mode = [] {
        const char* v = ::herd::env_str("HERD_MUSA_IMMA_OUTPUT");
        if (!v || !*v || std::strcmp(v, "u4") == 0 || std::strcmp(v, "1") == 0) return 4;
        if (std::strcmp(v, "u8") == 0) return 8;
        return 0;
    }();
    constexpr int hc_mode = 8;
    if (e && !e->dense_ && e->dense_at_ == 0) {
        imma_scratch_reserve().reset_p0(e);
    }
    if (e && e->dense_ && e->dense_at_ == 0 && e->dense_bytes_ > 0) {
        gm::imma_clear_u8_range(e->dense_, e->dense_bytes_);
        gm::imma_clear_u4_dense_range(e->dense_, e->dense_bytes_);
        gm::imma_clear_decode_scratch_range(e->dense_, e->dense_bytes_);
    }
    const bool is_output = (name == "output.weight");
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_shexp = (name.find("_shexp") != std::string::npos);
    const bool is_beta_alpha = (name.find("ssm_beta_alpha") != std::string::npos);
    const bool is_router = (name.find("ffn_gate_inp") != std::string::npos) && !is_shexp;
    const bool is_nextn = (name.find("nextn.") != std::string::npos);
    const std::string draft_blk_prefix = (e && e->n_layer_ > 0) ? ("blk." + std::to_string(e->n_layer_) + ".") : std::string();
    const bool is_draft_block = is_nextn || (!draft_blk_prefix.empty() && name.rfind(draft_blk_prefix, 0) == 0);
    // Keep nextn.* and blk.40 draft block strictly in lossless IMMA U8 (mode 1).
    constexpr int draft_dense_u8_mode = 1;
    constexpr bool draft_dense_u8_on = true;

    Dev tp2_dev{};
#if defined(STRATA_USE_HIP)
    if (musa_upload_as_sym_tp3(e, t, name, n_in, n_out, want, fix,
                               is_output, is_shexp, is_beta_alpha,
                               is_nextn, is_draft_block, u4_dense_on, all_u4_on,
                               draft_dense_u8_mode, draft_dense_u8_on, &tp2_dev)) {
        return tp2_dev;
    }
#endif
    if (musa_upload_as_sym_tp2(e, t, name, n_in, n_out, want, fix,
                               is_output, is_shexp, is_beta_alpha,
                               is_nextn, is_draft_block, u4_dense_on, all_u4_on,
                               draft_dense_u8_mode, draft_dense_u8_on, &tp2_dev)) {
        return tp2_dev;
    }

    const bool skip_sensitive =
        (n_out < 64) || // keeps sh_gate_inp (n_out=1) & tiny vectors untouched
        (t->type == ggml_f32 && !(is_router && repack_router)) ||
        (is_output && output_mode == 0) ||
        (is_hc && hc_mode == 0) ||
        (is_router && !repack_router) ||
        (is_shexp && !repack_shexp);
    if (!repack_on || !e || !t || fix || skip_sensitive ||
        (want != Engine::kAnyMat && want != Engine::kExactBF16) ||
        !gm::imma_u8_eligible_shape_pad(int(n_in), int(n_out))) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    const bool shape_ok = (int64_t(t->shape[0]) == n_in && int64_t(rest) == n_out);
    const bool type_ok = (t->type == ggml_f32 || t->type == ggml_bf16 ||
                          strata::quant::can_dequant(static_cast<strata::quant::Type>(t->type)));
    if (!shape_ok || !type_ok) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }
    const size_t src_bytes = e->home(*t).payload(*t);
    const size_t in_row = src_bytes / size_t(n_out);
    if (in_row * size_t(n_out) != src_bytes) {
        return original_upload_as(e, t, name, n_in, n_out, want, fix);
    }

    const int n_out_pad = gm::imma_pad64(int(n_out));
    const bool is_hc_down = is_hc && (name.find("_down") != std::string::npos);
    const bool is_hc_up = is_hc && (name.find("_up") != std::string::npos);
    const bool is_large_u4_candidate =
        (t->type == ggml_q4_K) ||
        (all_u4_on && (is_shexp ||
                       name.find("ssm_out") != std::string::npos ||
                       name.find("attn_output") != std::string::npos ||
                       name.find("attn_q.weight") != std::string::npos ||
                       name.find("attn_qkv_gate") != std::string::npos));
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_output) use_u4 = (output_mode == 4);
        else if (is_nextn && draft_dense_u8_on) use_u4 = false;
        else if (is_draft_block && draft_dense_u8_mode == 1) use_u4 = false;
        else if (is_hc) use_u4 = (hc_mode == 4);
        else if (is_beta_alpha || is_router) use_u4 = false; // tiny (0.12-0.5 MiB): keep U8 for exact decay/routing!
        else use_u4 = is_large_u4_candidate;
    }
    // Wave I: Zero-LUT 3-Bit U3_g256 on output.weight (lm_head); attn_qkv_gate stays on Wave H U4.
    const bool use_u3 =
        use_u4 && int(n_in) == 2048 && gm::imma_u3_eligible_shape(int(n_in), n_out_pad) && is_output;
    // Wave K (Black Magic 5B): Lossless SmoothQuant U4 for Hyper-Connection hc_*_down[_inject].
    const bool use_smooth_u4 = use_u4 && !use_u3 && is_hc_down && int(n_in) == 8192;
    const int local_rows = n_out_pad;
    const size_t out = use_u3 ? gm::imma_u3_bytes(int(n_in), local_rows)
                              : (use_smooth_u4 ? gm::imma_u4_smooth_bytes(int(n_in), local_rows)
                                               : (use_u4 ? gm::imma_u4_bytes(int(n_in), local_rows)
                                                         : gm::imma_u8_bytes(int(n_in), local_rows)));
    constexpr size_t kDenseTail = 256u;
    const size_t slot_advance = ((out + 255u) & ~size_t(255u)) + kDenseTail;

    if (!e->dense_) {
        if (imma_scratch_reserve().claim_p0(e)) {
            e->dense_at_ += gm::kImmaDecodeXScratchBytes;
        }
        const Dev d{nullptr, t->type, int(n_in), int(n_out)};
        e->dense_at_ += slot_advance;
        return d;
    }

    if (imma_scratch_reserve().claim_p1(e, e->dense_)) {
        uint8_t* x_sc = e->dense_ + e->dense_at_;
        e->dense_at_ += gm::kImmaDecodeXScratchBytes;
        if (e->dense_at_ > e->dense_bytes_) {
            throw std::logic_error("the dense arena is too small for IMMA decode scratch");
        }
        gm::imma_register_decode_scratch(e, x_sc, gm::kImmaDecodeXScratchBytes);
    }

    uint8_t* dst_dev = e->dense_ + e->dense_at_;
    const Dev d{dst_dev, t->type, int(n_in), int(n_out)};
    e->dense_at_ += slot_advance;
    if (e->dense_at_ > e->dense_bytes_) {
        throw std::logic_error("the dense arena is too small for IMMA " + t->name);
    }

    const uint8_t* src = static_cast<const uint8_t*>(e->home(*t).data(*t));
    const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    constexpr int kChunkRows = 2048;

    auto pack_slice = [&](int row_offset, int slice_rows, std::vector<uint8_t>& packed_out) {
        packed_out.resize(out);
        if (use_smooth_u4) {
            std::vector<float> f_full(size_t(slice_rows) * size_t(n_in));
            for (int row = 0; row < slice_rows; ++row) {
                const int64_t src_row = int64_t(row_offset + row);
                float* row_dst = f_full.data() + size_t(row) * size_t(n_in);
                if (src_row >= n_out) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                    continue;
                }
                const uint8_t* row_src = src + size_t(src_row) * in_row;
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                }
            }
            gm::imma_pack_u4_smooth_matrix(f_full.data(), packed_out.data(), int(n_in), slice_rows);
            return;
        }
        std::vector<float> f_chunk(size_t(std::min(slice_rows, kChunkRows)) * size_t(n_in));
        for (int r0 = 0; r0 < slice_rows; r0 += kChunkRows) {
            const int m = std::min(kChunkRows, slice_rows - r0);
            const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
            auto worker = [&](unsigned tid) {
                const int rows_per = (m + int(n_thr) - 1) / int(n_thr);
                const int a = int(tid) * rows_per;
                const int b = std::min(m, a + rows_per);
                if (a >= b) return;
                for (int row = a; row < b; ++row) {
                    const int64_t src_row = int64_t(row_offset + r0 + row);
                    float* row_dst = f_chunk.data() + size_t(row) * size_t(n_in);
                    if (src_row >= n_out) {
                        std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                        continue;
                    }
                    const uint8_t* row_src = src + size_t(src_row) * in_row;
                    if (t->type == ggml_f32) {
                        std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                    } else if (t->type == ggml_bf16) {
                        const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                        for (int64_t j = 0; j < n_in; ++j) {
                            uint32_t bits = uint32_t(h[j]) << 16;
                            float val = 0.0f;
                            std::memcpy(&val, &bits, sizeof(float));
                            row_dst[j] = val;
                        }
                    } else {
                        if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                            std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                        }
                    }
                }
                if (use_u3) {
                    gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                                int(n_in), slice_rows, r0 + a, r0 + b);
                } else if (use_u4 && is_hc_up) {
                    gm::imma_pack_u4_rows_fine(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                               int(n_in), slice_rows, r0 + a, r0 + b);
                } else if (use_u4) {
                    gm::imma_pack_u4_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                          int(n_in), slice_rows, r0 + a, r0 + b);
                } else {
                    gm::imma_pack_u8_rows(f_chunk.data() + size_t(a) * size_t(n_in), packed_out.data(),
                                          int(n_in), slice_rows, r0 + a, r0 + b);
                }
            };
            if (n_thr <= 1) {
                worker(0);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(n_thr);
                for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                for (auto& th : pool) th.join();
            }
        }
    };

    std::vector<uint8_t> packed;
    pack_slice(0, local_rows, packed);
    if (const auto err = upload_repacked_weight(e, dst_dev, packed.data(), out); err != cudaSuccess) {
        throw std::runtime_error("musa_upload_as: cudaMemcpy failed for " + t->name + ": " + cudaGetErrorString(err));
    }

    if (use_u3) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
        meta.wsums_off = 0u;
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.is_u3 = true;
        gm::imma_register_u4_dense(meta);
    } else if (use_u4) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u4_scales_off(int(n_in), n_out_pad);
        meta.wsums_off = gm::imma_u4_wsums_off(int(n_in), n_out_pad);
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.smooth_off = use_smooth_u4 ? gm::imma_u4_smooth_off(int(n_in), n_out_pad) : 0u;
        gm::imma_register_u4_dense(meta);
    } else {
        gm::ImmaU8Meta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = gm::imma_u8_scales_off(int(n_in), n_out_pad);
        meta.wsums_off = gm::imma_u8_wsums_off(int(n_in), n_out_pad);
        meta.total_bytes = out;
        meta.orig_type = t->type;
        gm::imma_register_u8(meta);
    }

    static std::atomic<int> logged{0};
    if (::herd::seam_trace_enabled() && logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        std::fprintf(stderr, "[herd-imma] repacked %s [%lld x %lld (pad %d)] type=%u -> %s %zu B\n",
                     t->name.c_str(), (long long)n_in, (long long)n_out, n_out_pad, t->type, use_u4 ? "U4" : "U8", out);
    }
    return d;
}

// Wave X41-D: Exact per-layer GGUF bits-per-weight predicate (<= 3.5 bpw <=> 16*b <= 7*v).
// Fail-closed: F32/F16/BF16 or unknown types (b == 0 || v <= 0) return false (retain U4).
static inline bool musa_gguf_type_bpw_le_3p5(uint32_t tp) noexcept {
    const size_t b = strata::poly::type_block_bytes(tp);
    const int v = strata::poly::type_block_values(tp);
    if (b == 0 || v <= 0) return false;
    return (b * 16u) <= (size_t(v) * 7u);
}

// Wave X41-D: Fail-closed parser for HERD_MUSA_U3_EXPERTS=auto|AUTO (keeps legacy IIFE lambdas untouched).
// Legal values: unset, "", "0", "1", "main", "MAIN", "auto", "AUTO". Any other value aborts fail-closed.
static inline bool musa_u3_experts_auto_enabled() noexcept {
    const char* v = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
    if (!v || !v[0]) return false;
    if ((v[0] == '0' || v[0] == '1') && v[1] == '\0') return false;
    if (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0) return false;
    if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return true;
    std::fprintf(stderr,
                 "[herd-musa] FATAL: invalid HERD_MUSA_U3_EXPERTS='%s' "
                 "(expected unset, '', '0', '1', 'main', 'MAIN', 'auto', or 'AUTO')\n",
                 v);
    std::abort();
}

// Wave C: Offline in-place routed expert replacement into Engine::exp_ (ZERO duplicate weights!).
// Packs all routed experts on this GPU directly into U4 Contig64 IMMA layout and freezes the cache
// so original IQ2_S/IQ3_XXS bytes are never allocated or mixed into Engine::exp_.
void musa_fill_expert_cache(Engine* e) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_fill_expert_cache(e);
        return;
    }
#endif
    if (e && dynamic_cast<Inkling2*>(e) != nullptr) {
        original_fill_expert_cache(e);
        return;
    }
#if defined(STRATA_USE_HIP)
    // HERD_ROCM_IMMA_EXPERTS: unset/""/"auto" -> keep sub-3.5 bpw single-card routed experts native
    // (dense-only IMMA repack for 16 GiB RX 6800 Qwen4 IQ2_M and Sage-A1.5), "0" -> always dense-only,
    // "1" -> force IMMA routed experts. TP3/TP2 always pack U4 experts unless explicitly "0".
    static const int rocm_experts_mode = []() noexcept -> int {
        const char* v = ::herd::env_str("HERD_ROCM_IMMA_EXPERTS");
        if (!v || v[0] == '\0' || std::strcmp(v, "auto") == 0) return -1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        std::fprintf(stderr,
                     "[herd] grouped-moe: invalid HERD_ROCM_IMMA_EXPERTS='%s' "
                     "(expected unset, empty, auto, 0, or 1)\n",
                     v);
        std::abort();
    }();
    if (rocm_experts_mode == 0) {
        original_fill_expert_cache(e);
        return;
    }
    if (e && rocm_experts_mode < 0 && !gm::sym_tp3_lookup_engine(e) && !gm::sym_tp2_lookup_engine(e)) {
        const char* u3_env = ::herd::env_str("HERD_ROCM_U3_EXPERTS");
        const bool u3_explicit = (u3_env && u3_env[0] != '\0' && !(u3_env[0] == '0' && u3_env[1] == '\0'));
        if (!u3_explicit) {
            bool has_low_bpw_moe = false;
            for (const Layer& L : e->layers_) {
                if (!L.moe) continue;
                if (musa_gguf_type_bpw_le_3p5(L.gu_type) || musa_gguf_type_bpw_le_3p5(L.u_type) ||
                    musa_gguf_type_bpw_le_3p5(L.d_type)) {
                    has_low_bpw_moe = true;
                    break;
                }
            }
            if (has_low_bpw_moe) {
                original_fill_expert_cache(e);
                return;
            }
        }
    }
#endif
    static const bool experts_u4_on = ::herd::env_flag_01("HERD_MUSA_IMMA_EXPERTS", true);
    // For blk.40-only GPU0 draft mini-engines (lo_ == n_layer_, n_moe_ == 1), upstream
    // Engine::alloc() skips d_ids_/d_wts_/d_slots_ because mmq_ is null. Pre-allocate them
    // before the entry check so dr0->load() runs IMMA U4 packing, musa_upload_draft_slots(),
    // and gm::imma_register_u4_experts() (tracked & freed by Engine::~Engine()).
    if (experts_u4_on && e && e->opt_.gpu_experts && !dump_blocks_imma(e) &&
        e->draft_ && e->lo_ == e->n_layer_ && e->n_moe_ == 1 &&
        (!e->d_slots_ || !e->d_ids_ || !e->d_wts_)) {
        const size_t rr = size_t(std::max(1, e->card_rows()));
        if (!e->d_ids_) {
            e->d_ids_ = static_cast<int32_t*>(e->dmalloc(rr * sizeof(int32_t), "gpu0 draft d_ids"));
        }
        if (!e->d_wts_) {
            e->d_wts_ = static_cast<float*>(e->dmalloc(rr * sizeof(float), "gpu0 draft d_wts"));
        }
        if (!e->d_slots_) {
            const size_t nslots = size_t(std::max(1, e->n_layer_)) * size_t(std::max(1, e->n_expert_));
            e->d_slots_ = static_cast<void**>(e->dmalloc(nslots * sizeof(void*), "gpu0 draft d_slots"));
            (void)cudaMemset(e->d_slots_, 0, nslots * sizeof(void*));
        }
    }
    if (!experts_u4_on || !e || !e->opt_.gpu_experts || dump_blocks_imma(e) ||
        !e->d_slots_ || !e->d_ids_ || !e->d_wts_ ||
        e->n_moe_ <= 0 || e->expert_cap_ >= 0 ||
        e->pool_on_ || e->exp_ || e->gelu_ || (e->situ_beta_ > 0.0f) ||
        e->n_expert_ < 1 || e->n_expert_ > 256 || int(e->layers_.size()) > 64 ||
        !gm::imma_u4_eligible_shape(e->n_embd_, e->n_ff_exp_) ||
        !gm::imma_u4_eligible_shape(e->n_ff_exp_, e->n_embd_)) {
        original_fill_expert_cache(e);
        return;
    }

    const int n_embd = e->n_embd_;
    const int n_ff = e->n_ff_exp_;
    const int n_exp = e->n_expert_;

    auto dequant_ok = [](uint32_t tp) {
        return tp == ggml_f32 || tp == ggml_bf16 ||
               strata::quant::can_dequant(static_cast<strata::quant::Type>(tp));
    };

    int moe_layers = 0;
    uint64_t layer_mask = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        if (!L.exp_gate || !L.exp_up || !L.exp_down ||
            !L.h_s_gate.empty() || !L.h_s_up.empty() || !L.h_s_down.empty() ||
            !dequant_ok(L.gu_type) || !dequant_ok(L.u_type) || !dequant_ok(L.d_type) ||
            (L.gu_bytes % size_t(n_ff)) != 0 || (L.u_bytes % size_t(n_ff)) != 0 ||
            (L.d_bytes % size_t(n_embd)) != 0) {
            original_fill_expert_cache(e);
            return;
        }
        ++moe_layers;
        layer_mask |= (uint64_t(1) << unsigned(il));
    }
    if (moe_layers <= 0 || moe_layers != e->n_moe_) {
        original_fill_expert_cache(e);
        return;
    }

    const size_t gate_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_embd, n_ff));
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_ff, n_embd));
    const size_t u4_slot_bytes = gm::imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256u;
    const bool need_own_scratch = (gm::imma_lookup_decode_scratch(e) == nullptr);
    const size_t own_scratch_bytes = need_own_scratch ? gm::kImmaDecodeXScratchBytes : size_t(0);

    // Wave CDM-10B: Symmetric TP+EP=2 Even/Odd 128+128 ALL-U4 expert residency!
    // GPU0 (rank=0) loads only even experts (0,2,...,254) for ALL moe_layers (incl. blk.40);
    // GPU1 (rank=1) loads only odd  experts (1,3,...,255) for ALL moe_layers (~7.8-8.0 GiB/card).
    // Reuses native 256-entry L.slot table (local -> real GPU ptr, remote -> e->exp_ sentinel so
    // outside_bytes_ == 0 while q4_route_card marks non-local slots eid=-1, wt=0.0f).
#if defined(STRATA_USE_HIP)
    if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e); tp3_eng && tp3_eng->geom.valid) {
        const int base_rem = tp3_eng->geom.expert_rem;
        size_t total_local_slots = 0;
        for (int il = 0; il < int(e->layers_.size()); ++il) {
            if (!e->layers_[size_t(il)].moe) continue;
            for (int ei = 0; ei < n_exp; ++ei) {
                if ((ei % 3) == base_rem) ++total_local_slots;
            }
        }
        const size_t total_per_card = total_local_slots * u4_slot_bytes;
        size_t free_cur = 0, tot_cur = 0;
        const bool ok_mem = (cudaMemGetInfo(&free_cur, &tot_cur) == cudaSuccess);
        const size_t min_margin = size_t(1536) << 20;
        if (!ok_mem || free_cur <= total_per_card + min_margin + own_scratch_bytes + 256u) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp3): insufficient VRAM on dev=" +
                                     std::to_string(e->device_) + " (free=" +
                                     std::to_string(free_cur >> 20) + " MiB, need=" +
                                     std::to_string((total_per_card + min_margin) >> 20) + " MiB)");
        }
        e->reserve_mib_ = 1536;
        e->exp_ = static_cast<uint8_t*>(e->dmalloc(total_per_card + own_scratch_bytes + 256u, "the sym-TP3 expert cache"));
        if (cudaMemset(e->exp_, 0, total_per_card + own_scratch_bytes + 256u) != cudaSuccess) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp3): cudaMemset failed");
        }
        if (need_own_scratch) {
            gm::imma_register_decode_scratch(e, e->exp_ + total_per_card, own_scratch_bytes);
        }
        e->exp_at_ = 0;
        e->slot_max_ = u4_slot_bytes;
        e->n_trade_ = 1;

        auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
            for (int r = 0; r < no; ++r) {
                const uint8_t* rs = src + size_t(r) * row_bytes;
                float* rd = dst + size_t(r) * size_t(ni);
                if (tp == ggml_f32) {
                    std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                } else if (tp == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(rs);
                    for (int j = 0; j < ni; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(float));
                        rd[j] = v;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                    std::memset(rd, 0, size_t(ni) * sizeof(float));
                }
            }
        };

        std::vector<int> local_eids;
        local_eids.reserve(size_t((n_exp + 2) / 3));
        const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        constexpr int kBatch = 32;
        std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
        const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);
        size_t dev_at = 0;

        for (int il = 0; il < int(e->layers_.size()); ++il) {
            Layer& L = e->layers_[size_t(il)];
            if (!L.moe) continue;
            local_eids.clear();
            for (int ei = 0; ei < n_exp; ++ei) {
                if ((ei % 3) == base_rem) local_eids.push_back(ei);
            }
            const int n_local_il = int(local_eids.size());
            for (int ei = 0; ei < n_exp; ++ei) L.slot[size_t(ei)] = e->exp_;
            const size_t g_row_b = L.gu_bytes / size_t(n_ff);
            const size_t u_row_b = L.u_bytes / size_t(n_ff);
            const size_t d_row_b = L.d_bytes / size_t(n_embd);
            for (int off = 0; off < n_local_il; off += kBatch) {
                const int cnt = std::min(kBatch, n_local_il - off);
                const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                auto worker = [&](unsigned tid) {
                    std::vector<float> tmp(max_mat_floats);
                    for (int j = int(tid); j < cnt; j += int(n_thr)) {
                        const size_t ei = size_t(local_eids[size_t(off + j)]);
                        uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                        dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                    }
                };
                if (n_thr <= 1) worker(0);
                else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }
                const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                uint8_t* dev_dst = e->exp_ + dev_at;
                if (const auto err = cudaMemcpy(dev_dst, host_batch.data(), copy_bytes, cudaMemcpyHostToDevice);
                    err != cudaSuccess) {
                    throw std::runtime_error(std::string("sym_tp3 cudaMemcpy failed: ") + cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    const size_t local_ei = size_t(local_eids[size_t(off + j)]);
                    L.slot[local_ei] = dev_dst + size_t(j) * u4_slot_bytes;
                }
                dev_at += copy_bytes;
            }
            L.slot_bytes = u4_slot_bytes;
            L.trade = 0;
            L.card = 1;
        }

        e->exp_at_ = total_per_card;
        e->cached_ = moe_layers * n_exp;
        e->full_bytes_ = total_per_card;
        e->full_cached_ = e->cached_;
        e->freeze_experts_asked_ = true;
        e->freeze_experts_ = true;
        e->stage_trims_ = false;
        e->stage_wide_ = 0;
        e->stage_narrow_ = 0;
        e->stage_bytes_ = 0;

        musa_upload_draft_slots(e);
        gm::imma_clear_u4_experts(e);
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = layer_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);
        return;
    }
#endif
    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e); tp2_eng && (n_exp % 2 == 0)) {
        const int rank = tp2_eng->rank;
        const int n_half = n_exp / 2;
        const size_t total_per_card = size_t(moe_layers) * size_t(n_half) * u4_slot_bytes;
        size_t free_cur = 0, tot_cur = 0;
        const bool ok_mem = (cudaMemGetInfo(&free_cur, &tot_cur) == cudaSuccess);
        const size_t min_margin = size_t(1536) << 20;
        if (!ok_mem || free_cur <= total_per_card + min_margin + own_scratch_bytes + 256u) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp2): insufficient VRAM on dev=" +
                                     std::to_string(e->device_) + " (free=" +
                                     std::to_string(free_cur >> 20) + " MiB, need=" +
                                     std::to_string((total_per_card + min_margin) >> 20) + " MiB)");
        }
        e->reserve_mib_ = 1536;
        e->exp_ = static_cast<uint8_t*>(e->dmalloc(total_per_card + own_scratch_bytes + 256u, "the sym-TP2 expert cache"));
        if (cudaMemset(e->exp_, 0, total_per_card + own_scratch_bytes + 256u) != cudaSuccess) {
            throw std::runtime_error("musa_fill_expert_cache(sym-tp2): cudaMemset failed");
        }
        if (need_own_scratch) {
            gm::imma_register_decode_scratch(e, e->exp_ + total_per_card, own_scratch_bytes);
        }
        e->exp_at_ = 0;
        e->slot_max_ = u4_slot_bytes;
        e->n_trade_ = 1;

        auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
            for (int r = 0; r < no; ++r) {
                const uint8_t* rs = src + size_t(r) * row_bytes;
                float* rd = dst + size_t(r) * size_t(ni);
                if (tp == ggml_f32) {
                    std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                } else if (tp == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(rs);
                    for (int j = 0; j < ni; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(float));
                        rd[j] = v;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                    std::memset(rd, 0, size_t(ni) * sizeof(float));
                }
            }
        };

        const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        constexpr int kBatch = 32;
        std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
        const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);
        size_t dev_at = 0;

        for (int il = 0; il < int(e->layers_.size()); ++il) {
            Layer& L = e->layers_[size_t(il)];
            if (!L.moe) continue;
            const size_t g_row_b = L.gu_bytes / size_t(n_ff);
            const size_t u_row_b = L.u_bytes / size_t(n_ff);
            const size_t d_row_b = L.d_bytes / size_t(n_embd);
            for (int off = 0; off < n_half; off += kBatch) {
                const int cnt = std::min(kBatch, n_half - off);
                const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                auto worker = [&](unsigned tid) {
                    std::vector<float> tmp(max_mat_floats);
                    for (int j = int(tid); j < cnt; j += int(n_thr)) {
                        const size_t ei = size_t((off + j) * 2 + rank);
                        uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                        dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                        dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                    }
                };
                if (n_thr <= 1) worker(0);
                else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }

                const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                uint8_t* dev_dst = e->exp_ + dev_at;
                if (const auto err = upload_repacked_weight(e, dev_dst, host_batch.data(), copy_bytes);
                    err != cudaSuccess) {
                    throw std::runtime_error(std::string("sym_tp2 cudaMemcpy failed: ") + cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    const size_t local_ei = size_t((off + j) * 2 + rank);
                    const size_t remote_ei = local_ei ^ size_t(1);
                    L.slot[local_ei] = dev_dst + size_t(j) * u4_slot_bytes;
                    L.slot[remote_ei] = e->exp_;
                }
                dev_at += copy_bytes;
            }
            L.slot_bytes = u4_slot_bytes;
            L.trade = 0;
            L.card = 1;
        }

        e->exp_at_ = total_per_card;
        e->cached_ = moe_layers * n_exp;
        e->full_bytes_ = total_per_card;
        e->full_cached_ = e->cached_;
        e->freeze_experts_asked_ = true;
        e->freeze_experts_ = true;
        e->stage_trims_ = false;
        e->stage_wide_ = 0;
        e->stage_narrow_ = 0;
        e->stage_bytes_ = 0;

        musa_upload_draft_slots(e);
        gm::imma_clear_u4_experts(e);
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = layer_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);

        size_t free_after = 0, tot_after = 0;
        (void)cudaMemGetInfo(&free_after, &tot_after);
        std::fprintf(stderr,
                     "[herd-sym-tp2] dev=%d loaded %d/%d ALL-U4 layers x %d %s experts "
                     "(%zu MiB exp_; real free=%zu MiB)\n",
                     e->device_, moe_layers, int(e->layers_.size()), n_half,
                     rank == 0 ? "EVEN" : "ODD", total_per_card >> 20, free_after >> 20);
        return;
    }


    // Wave K (Black Magic 4): Default to full in-place zero-unpack Contig64 U4 routed experts
    // (1-cycle unsigned __dp4a with zero 3-bit shift unpack). Opt into U3_g256 via HERD_ROCM_U3_EXPERTS=1
    // (or HERD_MUSA_U3_EXPERTS=1 on MUSA / fallback) for all layers, or =main (draft blk.40 locked U4).
    static const bool u3_experts_on = [] {
        const char* v = nullptr;
#if defined(STRATA_USE_HIP)
        v = ::herd::env_str("HERD_ROCM_U3_EXPERTS");
#endif
        if (!v) v = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
    static const bool u3_experts_main_only = [] {
        const char* v = nullptr;
#if defined(STRATA_USE_HIP)
        v = ::herd::env_str("HERD_ROCM_U3_EXPERTS");
#endif
        if (!v) v = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
        return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);
    }();
    const bool u3_experts_auto = musa_u3_experts_auto_enabled();
    // Wave K (Black Magic 4): Deterministic Fisher-Yates physical slot permutation per layer to break
    // GDDR6 channel/bank hot-spots across co-activated experts while keeping 100% bit-exact routing.
    auto build_expert_perm = [](int n_e, int layer_idx, std::vector<int>& perm, std::vector<int>& inv_perm) {
        perm.resize(size_t(n_e));
        inv_perm.resize(size_t(n_e));
        for (int i = 0; i < n_e; ++i) perm[size_t(i)] = i;
        if (n_e > 1) {
            uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t(layer_idx + 1) * 0xBF58476D1CE4E5B9ULL);
            auto next_u64 = [&state]() noexcept -> uint64_t {
                uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            for (int i = n_e - 1; i > 0; --i) {
                const int j = int(next_u64() % uint64_t(i + 1));
                std::swap(perm[size_t(i)], perm[size_t(j)]);
            }
            bool is_identity = true;
            for (int i = 0; i < n_e; ++i) {
                if (perm[size_t(i)] != i) {
                    is_identity = false;
                    break;
                }
            }
            if (is_identity) std::swap(perm[0], perm[1]);
        }
        for (int ei = 0; ei < n_e; ++ei) inv_perm[size_t(perm[size_t(ei)])] = ei;
    };
    const bool u3_eligible = (n_embd == 2048) && (n_ff == 512) &&
                             gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                             gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t u3_gate_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : 0u;
    const size_t u3_up_bytes = u3_gate_bytes;
    const size_t u3_down_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : 0u;
    const size_t u3_slot_bytes = u3_eligible
        ? (gm::imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256u)
        : 0u;

    constexpr uint8_t kFmtNative = 0;
    constexpr uint8_t kFmtU4 = 1;
    constexpr uint8_t kFmtU3 = 2;
    struct LayerPlan {
        int il;
        uint8_t fmt; // 0=native, 1=U4, 2=U3
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    plans.reserve(size_t(moe_layers));
    size_t need_total = 0;
    int u3_layers = 0;
    int u4_layers = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        const bool raw_ok = strata::kernels::native_mmvq_supported(int(L.gu_type)) &&
                            strata::kernels::native_mmvq_supported(int(L.u_type)) &&
                            strata::kernels::native_mmvq_supported(int(L.d_type));
        const size_t raw_unit = raw_ok
            ? std::lcm(std::lcm(std::lcm(type_block_bytes(L.gu_type), type_block_bytes(L.u_type)),
                                type_block_bytes(L.d_type)),
                       size_t(8))
            : size_t(256);
        const size_t raw_slot = (L.gu2() + L.d_bytes + kTail + raw_unit - 1) / raw_unit * raw_unit;
        const bool layer_low_bpw = musa_gguf_type_bpw_le_3p5(L.gu_type) &&
                                   musa_gguf_type_bpw_le_3p5(L.u_type) &&
                                   musa_gguf_type_bpw_le_3p5(L.d_type);
        const bool want_u3 = u3_eligible &&
            (u3_experts_on || ((u3_experts_main_only || (u3_experts_auto && layer_low_bpw)) && il < e->n_layer_));
        const uint8_t fmt = want_u3 ? kFmtU3 : kFmtU4;
        const size_t sb = want_u3 ? u3_slot_bytes : u4_slot_bytes;
        plans.push_back({il, fmt, raw_ok, raw_slot, sb});
        need_total += size_t(n_exp) * sb;
        if (want_u3) ++u3_layers;
        else ++u4_layers;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        original_fill_expert_cache(e);
        return;
    }
    // Keep ample VRAM headroom for cover(4096), full-prompt ensure_prompt() scratch (~2.2 GiB),
    // GDN prefill workspace, and 0-LMEM MUSA Graphs on both GPUs without unnecessarily evicting
    // trailing U4 expert layers to slow 6-kernel tiled_experts under --batch 2/4!
    // Wave X4-C: Align minimum VRAM reserve with upstream --vram-reserve-mib floor (256 MiB).
    // Strictly parse HERD_MUSA_U4_RESERVE_MIB (non-empty, no leading/trailing whitespace or suffix,
    // [0, INT_MAX], no overflow) so malformed/negative/overflow env never clobbers default 2400 MiB
    // or valid explicit CLI --vram-reserve-mib; no static cache so multi-Engine re-entry is exact.
    constexpr int kMinReserveMib = 256;
    int default_res = 2400;
    bool has_env = false;
    int env_mib = 0;
    const char* rv = nullptr;
#if defined(STRATA_USE_HIP)
    rv = ::herd::env_str("HERD_ROCM_U4_RESERVE_MIB");
#endif
    if (!rv) rv = ::herd::env_str("HERD_MUSA_U4_RESERVE_MIB");
    if (rv) {
        if (rv[0] != '\0' && !std::isspace(static_cast<unsigned char>(rv[0])) && rv[0] != '-') {
            errno = 0;
            char* end = nullptr;
            const long long parsed = std::strtoll(rv, &end, 10);
            if (errno == 0 && end != rv && *end == '\0' && parsed >= 0 && parsed <= INT_MAX) {
                has_env = true;
                env_mib = static_cast<int>(parsed);
            }
        }
    }
    const bool has_cli = (e->opt_.vram_reserve_mib >= 0);
    int res_mib = default_res;
    if (has_env && has_cli) {
        res_mib = std::max(std::max(env_mib, e->opt_.vram_reserve_mib), kMinReserveMib);
    } else if (has_env) {
        res_mib = std::max(env_mib, kMinReserveMib);
    } else if (has_cli) {
        res_mib = std::max(e->opt_.vram_reserve_mib, kMinReserveMib);
    }
    const size_t reserve = size_t(res_mib) << 20;
    if (free_b <= reserve + own_scratch_bytes + 256u) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight on dev=%d (%zu MiB free, %d MiB reserve); falling back\n",
                     e->device_, free_b >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }
    size_t budget = free_b - reserve - own_scratch_bytes - 256u;

    // Wave X42-B: Single-GPU U3_g256 adaptive reserve floor (preserves default_res = 2400 for dual-GPU
    // and strictly honors explicit HERD_MUSA_U4_RESERVE_MIB or CLI --vram-reserve-mib).
    if (!has_env && !has_cli && !e->split_ && !e->next_ && u3_layers > 0 &&
        need_total > budget) {
        const int single_floor = std::max((e->opt_.batch >= 4 ? 640 : 512), 2 * kMinReserveMib);
        const size_t single_reserve = size_t(single_floor) << 20;
        if (free_b > single_reserve + own_scratch_bytes + 256u) {
            const size_t single_budget = free_b - single_reserve - own_scratch_bytes - 256u;
            if (single_budget > budget) {
                std::fprintf(stderr,
                             "[herd-imma-u4] single-GPU U3 adaptive reserve on dev=%d: "
                             "%d MiB -> %d MiB (need=%zu MiB, budget %zu -> %zu MiB)\n",
                             e->device_, res_mib, single_floor,
                             need_total >> 20, budget >> 20, single_budget >> 20);
                res_mib = single_floor;
                budget = single_budget;
            }
        }
    }

    // Adaptive per-layer U4/U3 budget: if packed experts exceed safe headroom on this GPU, downgrade
    // the minimum number of trailing layers to compact in-place native GGUF slots inside the SAME e->exp_
    // buffer (zero duplicate weights, 100% all_cached, zero OOM / zero MUSA Graph drops).
    int native_layers = 0;
    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t plan_layer_bytes = size_t(n_exp) * p.slot_bytes;
            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;
            if (!p.raw_ok || raw_layer_bytes >= plan_layer_bytes) continue;
            if (p.fmt == kFmtU3) --u3_layers;
            else if (p.fmt == kFmtU4) --u4_layers;
            p.fmt = kFmtNative;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (plan_layer_bytes - raw_layer_bytes);
            ++native_layers;
        }
    }
    if ((u3_layers + u4_layers) <= 0 || need_total > budget) {
        std::fprintf(stderr, "[herd-imma-u4] VRAM headroom too tight even after adaptive trim on dev=%d "
                             "(%zu MiB need, %zu MiB budget, %d MiB reserve); falling back\n",
                     e->device_, need_total >> 20, budget >> 20, res_mib);
        original_fill_expert_cache(e);
        return;
    }

    uint64_t u3_mask = 0;
    uint64_t u4_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        if (p.fmt == kFmtU3) u3_mask |= (uint64_t(1) << unsigned(p.il));
        else if (p.fmt == kFmtU4) u4_mask |= (uint64_t(1) << unsigned(p.il));
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }
#if defined(__MUSA_BUILD__)
    layer_mask = u3_mask | u4_mask;
#endif

    e->reserve_mib_ = res_mib;
    e->exp_ = static_cast<uint8_t*>(e->dmalloc(need_total + own_scratch_bytes + 256u, "the expert cache"));
    if (cudaMemset(e->exp_, 0, need_total + own_scratch_bytes + 256u) != cudaSuccess) {
        throw std::runtime_error("musa_fill_expert_cache: cudaMemset failed");
    }
#if defined(__MUSA_BUILD__)
    // The nonblocking upload stream does not wait for this default-stream clear.
    if (gm::MusaWeightUpload::active_for(e)) {
        if (const auto err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
            throw std::runtime_error(std::string("musa_fill_expert_cache: clearing expert cache: ") +
                                     cudaGetErrorString(err));
        }
    }
#endif
    if (need_own_scratch) {
        gm::imma_register_decode_scratch(e, e->exp_ + need_total, own_scratch_bytes);
    }
    e->exp_at_ = 0;
    e->cached_ = 0;
    e->slot_max_ = max_slot_bytes;
    e->n_trade_ = int(trade_sizes.size());

    const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    constexpr int kBatchExperts = 32;
    std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);

    auto dequant_matrix = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int n_in, int n_out) {
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* rs = src + size_t(r) * row_bytes;
            float* rd = dst + size_t(r) * size_t(n_in);
            if (tp == ggml_f32) {
                std::memcpy(rd, rs, size_t(n_in) * sizeof(float));
            } else if (tp == ggml_bf16) {
                const auto* h = reinterpret_cast<const uint16_t*>(rs);
                for (int j = 0; j < n_in; ++j) {
                    uint32_t bits = uint32_t(h[j]) << 16;
                    float v = 0.0f;
                    std::memcpy(&v, &bits, sizeof(float));
                    rd[j] = v;
                }
            } else {
                if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, n_in)) {
                    std::memset(rd, 0, size_t(n_in) * sizeof(float));
                }
            }
        }
    };

    const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        const size_t sb = plan.slot_bytes;
        L.slot_bytes = sb;
        L.trade = int(std::find(trade_sizes.begin(), trade_sizes.end(), sb) - trade_sizes.begin());

        if (plan.fmt != kFmtNative) {
            const bool layer_is_u3 = (plan.fmt == kFmtU3);
            const size_t l_gate_bytes = layer_is_u3 ? u3_gate_bytes : gate_bytes;
            const size_t l_up_bytes = layer_is_u3 ? u3_up_bytes : up_bytes;
            const size_t g_row_b = L.gu_bytes / size_t(n_ff);
            const size_t u_row_b = L.u_bytes / size_t(n_ff);
            const size_t d_row_b = L.d_bytes / size_t(n_embd);

            std::vector<int> perm, inv_perm;
            build_expert_perm(n_exp, plan.il, perm, inv_perm);

            // Pack in contiguous physical-slot order (p = 0..n_exp-1) via inv_perm[p] so we keep
            // full kBatchExperts=32 contiguous H2D transfers while scattering logical experts physically.
            for (int p0 = 0; p0 < n_exp; p0 += kBatchExperts) {
                const int cnt = std::min(kBatchExperts, n_exp - p0);
                const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                auto worker = [&](unsigned tid) {
                    std::vector<float> tmp(max_mat_floats);
                    for (int j = int(tid); j < cnt; j += int(n_thr)) {
                        const int phys = p0 + j;
                        const size_t ei = size_t(inv_perm[size_t(phys)]);
                        uint8_t* dst = host_batch.data() + size_t(j) * sb;
                        // gate [n_ff x n_embd]
                        dequant_matrix(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                        if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                        // up [n_ff x n_embd]
                        dequant_matrix(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                        if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
                        // down [n_embd x n_ff]
                        dequant_matrix(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                        if (layer_is_u3) gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
                        else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
                    }
                };
                if (n_thr <= 1) {
                    worker(0);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_thr);
                    for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                    for (auto& th : pool) th.join();
                }

                uint8_t* dev_dst = e->exp_ + e->exp_at_;
                const size_t copy_bytes = size_t(cnt) * sb;
                if (const auto err = upload_repacked_weight(e, dev_dst, host_batch.data(), copy_bytes); err != cudaSuccess) {
                    throw std::runtime_error(std::string("musa_fill_expert_cache: cudaMemcpy failed: ") +
                                             cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    const int phys = p0 + j;
                    const size_t ei = size_t(inv_perm[size_t(phys)]);
                    L.slot[ei] = dev_dst + size_t(j) * sb;
                    ++e->cached_;
                }
                e->exp_at_ += copy_bytes;
            }
        } else {
            // Compact native GGUF layer inside the same e->exp_ buffer (bit omitted from layer_mask).
            const size_t gu2 = L.gu2();
            const size_t used = gu2 + L.d_bytes;
            for (int e0 = 0; e0 < n_exp; e0 += kBatchExperts) {
                const int cnt = std::min(kBatchExperts, n_exp - e0);
                for (int j = 0; j < cnt; ++j) {
                    const size_t ei = size_t(e0 + j);
                    uint8_t* dst = host_batch.data() + size_t(j) * sb;
                    std::memcpy(dst, L.exp_gate + ei * L.gu_stride, L.gu_bytes);
                    std::memcpy(dst + L.gu_bytes, L.exp_up + ei * L.u_stride, L.u_bytes);
                    std::memcpy(dst + gu2, L.exp_down + ei * L.d_bytes, L.d_bytes);
                    if (sb > used) std::memset(dst + used, 0, sb - used);
                }
                uint8_t* dev_dst = e->exp_ + e->exp_at_;
                const size_t copy_bytes = size_t(cnt) * sb;
                if (const auto err = upload_repacked_weight(e, dev_dst, host_batch.data(), copy_bytes); err != cudaSuccess) {
                    throw std::runtime_error(std::string("musa_fill_expert_cache: native cudaMemcpy failed: ") +
                                             cudaGetErrorString(err));
                }
                for (int j = 0; j < cnt; ++j) {
                    L.slot[size_t(e0 + j)] = dev_dst + size_t(j) * sb;
                    ++e->cached_;
                }
                e->exp_at_ += copy_bytes;
            }
        }
    }

    // Pre-mark resident MoE layers as on-card (L.card = 1) so the VERY FIRST decode step
    // enters Engine::run()/step()'s whole-pass MUSA Graph directly instead of recording 120+
    // one-shot per-layer graphs (which permanently leak ~3 GiB in MUSA 4.3's graph driver pool).
    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        if (plan.fmt != kFmtNative ||
            (strata::kernels::native_mmvq_ids_supported(int(L.gu_type)) &&
             strata::kernels::native_mmvq_ids_supported(int(L.u_type)) &&
             strata::kernels::native_mmvq_ids_supported(int(L.d_type)))) {
            L.card = 1;
        }
    }

    e->full_bytes_ = need_total;
    e->full_cached_ = e->cached_;
    // Freeze expert slots permanently so shrink_cache/grow_cache/follow never evicts or mixes raw GGUF bytes.
    e->freeze_experts_asked_ = true;
    e->freeze_experts_ = true;
    // All routed experts are permanently VRAM-resident: skip unused ~400 MiB staging allocation in ensure_stage()
    // so dev=0 keeps ample headroom for full-context KV cache and MUSA Graph instantiation.
    e->stage_trims_ = false;
    e->stage_wide_ = 0;
    e->stage_narrow_ = 0;
    e->stage_bytes_ = 0;

    // Upload d_slots_ immediately so both initial Prefill (moe_rows) and Decode (moe_card) see valid pointers.
    if (e->d_slots_) {
        e->h_slots_.assign(size_t(e->n_layer_) * size_t(n_exp), nullptr);
        const int hi = std::min(e->hi_, e->n_layer_);
        for (int il = std::max(0, e->lo_); il < hi; ++il) {
            if (!e->layers_[size_t(il)].moe) continue;
            std::copy(e->layers_[size_t(il)].slot.begin(), e->layers_[size_t(il)].slot.end(),
                      e->h_slots_.begin() + ptrdiff_t(il) * n_exp);
        }
        if (const auto err = upload_repacked_weight(e, e->d_slots_, e->h_slots_.data(),
                                                     e->h_slots_.size() * sizeof(void*));
            err != cudaSuccess) {
            throw std::runtime_error(std::string("musa_fill_expert_cache: d_slots_ upload failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    // Upload dedicated 2 KiB device slot table for blk.40 (il == n_layer_) without overflowing upstream e->d_slots_.
    musa_upload_draft_slots(e);

    // Wave M10-B1: Idempotent clear + disjoint per-format registration (U3_g256 main + U4 draft blk.40 coexist).
    gm::imma_clear_u4_experts(e);
    if (u3_mask != 0) {
        gm::ImmaU4ExpertLayer info_u3{};
        info_u3.engine_key = e;
        info_u3.n_embd = n_embd;
        info_u3.n_ff = n_ff;
        info_u3.n_expert = n_exp;
        info_u3.gate_off = 0;
        info_u3.up_off = u3_gate_bytes;
        info_u3.down_off = u3_gate_bytes + u3_up_bytes;
        info_u3.gu_scales_off = gm::imma_u3_meta_off(n_embd, n_ff);
        info_u3.gu_wsums_off = 0u;
        info_u3.d_scales_off = gm::imma_u3_meta_off(n_ff, n_embd);
        info_u3.d_wsums_off = 0u;
        info_u3.slot_bytes = u3_slot_bytes;
        info_u3.layer_mask = u3_mask;
        info_u3.is_u3 = true;
        gm::imma_register_u4_experts(info_u3);
    }
    if (u4_mask != 0) {
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = u4_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);
    }

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
    if (e->split_ && e->device_ == 1 && gm::sym_pp_enabled_by_env()) {
        (void)gm::sym_pp_init_runtime(/*with_ep2=*/false);
    }
#endif
    size_t free_after = 0, tot_after = 0;
    const bool ok_after = (cudaMemGetInfo(&free_after, &tot_after) == cudaSuccess);
    const char* mode_tag = (u3_layers > 0 && u4_layers > 0) ? "u3+u4" : (u3_layers > 0 ? "u3" : "u4");
    std::fprintf(stderr,
                 "[herd-imma-%s] packed %d U3_g256 + %d U4 + %d native/%d layers x %d experts "
                 "(%zu MiB exp_, zero duplicate; dev=%d, real free=%zu MiB)\n",
                 mode_tag, u3_layers, u4_layers, native_layers, moe_layers, n_exp, need_total >> 20, e->device_,
                 ok_after ? (free_after >> 20)
                          : ((free_b > need_total ? (free_b - need_total) : size_t(0)) >> 20));
}
#endif
