namespace gm = herd::grouped_moe;

#if defined(STRATA_USE_HIP)
static inline const char* tp3_dump_logits_path() noexcept {
    static const char* p = ::herd::env_str("HERD_TP3_DUMP_LOGITS_PATH");
    return p;
}

struct Tp3VerifyRows {
    const int* seqs;
    const int64_t* positions;
    const int32_t* tokens;
    const int* snaps;
    const Likeliest* picks;
};

static inline void tp3_dump_logits_f32(const float* buf, int rows, int n_vocab,
                                       const Tp3VerifyRows* verify = nullptr) {
    const char* path = tp3_dump_logits_path();
    if (!path) return;
    if (!buf || rows <= 0 || n_vocab <= 0) throw std::runtime_error("TP3: invalid logits buffer");
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    FILE* fp = std::fopen(path, "ab");
    if (!fp) throw std::runtime_error("TP3: cannot open logits dump");
    const long offset = std::fseek(fp, 0, SEEK_END) == 0 ? std::ftell(fp) : -1;
    const size_t total = size_t(rows) * size_t(n_vocab);
    const bool ok = offset >= 0 && std::fwrite(buf, sizeof(float), total, fp) == total;
    if (std::fclose(fp) != 0 || !ok) throw std::runtime_error("TP3: incomplete logits dump");
    for (int i = 0; i < rows; ++i) {
        const size_t byte = size_t(offset) + size_t(i) * size_t(n_vocab) * sizeof(float);
        if (verify) {
            std::fprintf(stderr, "[tp3-verify-row] offset=%zu seq=%d pos=%lld token=%d snap=%d n=%d row=%d pick=%d\n",
                         byte, verify->seqs[i], static_cast<long long>(verify->positions[i]), verify->tokens[i],
                         verify->snaps ? verify->snaps[i] : -1, rows, i, verify->picks[i].token);
        } else {
            std::fprintf(stderr, "[tp3-eval-row] offset=%zu n=%d row=%d\n", byte, rows, i);
        }
    }
}


static inline bool tp3_kl_causal_probe_enabled() noexcept {
    static const bool on = ::herd::parse_strict_01_getenv("herd-sym-tp3", "HERD_ROCM_TP3_KL_CAUSAL_PROBE", false);
    return on;
}

static inline bool tp3_kl_causal_capture(void* stream) noexcept {
    if (!stream) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
    return err == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

struct Tp3KlStats {
    uint64_t hash = 14695981039346656037ULL;
    double sum = 0.0;
    double l2sq = 0.0;
    double max_abs = 0.0;
};

static inline void tp3_kl_fnv_bytes(uint64_t& h, const void* data, size_t bytes) noexcept {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
}

static inline void tp3_kl_stats_floats(Tp3KlStats& s, const float* v, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        tp3_kl_fnv_bytes(s.hash, &v[i], sizeof(float));
        const double d = double(v[i]);
        s.sum += d;
        s.l2sq += d * d;
        const double a = std::fabs(d);
        if (a > s.max_abs) s.max_abs = a;
    }
}

static inline bool tp3_kl_copy(void* dst, const void* src, size_t bytes, void* stream) noexcept {
    if (!dst || !src || !stream || bytes == 0) return false;
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost,
                           static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

static inline bool tp3_kl_sync(void* stream) noexcept {
    return stream && cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

static inline std::array<int, 3> tp3_kl_rows(int rows) noexcept {
    std::array<int, 3> out{-1, -1, -1};
    if (rows <= 0) return out;
    int n = 0;
    const int cand[3] = {0, rows / 2, rows - 1};
    for (int r : cand) {
        bool seen = false;
        for (int i = 0; i < n; ++i) if (out[i] == r) seen = true;
        if (!seen) out[n++] = r;
    }
    return out;
}

static inline uint32_t tp3_kl_float_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

struct Tp3KlTopOne {
    int id = -1;
    float value = 0.0f;
};

static inline bool tp3_kl_before(float a, int ai, float b, int bi) noexcept {
    return (a > b) || (a == b && ai < bi);
}

static inline std::array<Tp3KlTopOne, 16> tp3_kl_top16(const float* v, int n) noexcept {
    std::array<Tp3KlTopOne, 16> out{};
    bool used[4096] = {};
    const int lim = (n < 4096) ? n : 4096;
    for (int k = 0; k < 16; ++k) {
        int best = -1;
        for (int i = 0; i < lim; ++i) {
            if (used[i]) continue;
            if (best < 0 || tp3_kl_before(v[i], i, v[best], best)) best = i;
        }
        if (best < 0) break;
        used[best] = true;
        out[size_t(k)] = Tp3KlTopOne{best, v[best]};
    }
    return out;
}

static inline std::atomic<unsigned long long>& tp3_kl_seq(int rank) noexcept {
    static std::atomic<unsigned long long> seq[3] = {{0}, {0}, {0}};
    return seq[(rank >= 0 && rank < 3) ? rank : 0];
}

static inline std::mutex& tp3_kl_mu() noexcept {
    static std::mutex mu;
    return mu;
}

static inline bool tp3_pp_prof_enabled() noexcept {
    static const bool on = ::herd::env_flag_01("HERD_TP3_PP_PROF", false);
    return on;
}

enum Tp3PpProfCat {
    kTp3ProfChunk = 0,
    kTp3ProfAttnAr = 1,
    kTp3ProfMoePf = 2,
    kTp3ProfMoeAr = 3,
    kTp3ProfGdn = 4,
    kTp3ProfQsa = 5,
    kTp3ProfShared = 6,
    kTp3ProfGr = 7,
    kTp3ProfRouter = 8,
    kTp3ProfNumCats = 9
};
static constexpr int kTp3ProfCap = 128;

struct Tp3PpProfRank {
    cudaEvent_t s[kTp3ProfNumCats][kTp3ProfCap]{};
    cudaEvent_t e[kTp3ProfNumCats][kTp3ProfCap]{};
    int cnt[kTp3ProfNumCats]{};
    int drop[kTp3ProfNumCats]{};
    bool init = false;
};
static Tp3PpProfRank g_tp3_pp_prof[3]{};

static inline void tp3_pp_prof_ensure_init(int rank) noexcept {
    Tp3PpProfRank& pr = g_tp3_pp_prof[rank];
    if (pr.init) return;
    (void)cudaSetDevice(rank);
    for (int c = 0; c < kTp3ProfNumCats; ++c) {
        for (int i = 0; i < kTp3ProfCap; ++i) {
            (void)cudaEventCreate(&pr.s[c][i]);
            (void)cudaEventCreate(&pr.e[c][i]);
        }
    }
    pr.init = true;
}

static inline int tp3_pp_prof_begin(int rank, int cat, void* stream) noexcept {
    if (!tp3_pp_prof_enabled() || rank < 0 || rank > 2 || cat < 0 || cat >= kTp3ProfNumCats || !stream) return -1;
    Tp3PpProfRank& pr = g_tp3_pp_prof[rank];
    if (!pr.init) tp3_pp_prof_ensure_init(rank);
    const int idx = pr.cnt[cat];
    if (idx >= kTp3ProfCap) {
        pr.drop[cat] += 1;
        return -1;
    }
    pr.cnt[cat] = idx + 1;
    (void)cudaEventRecord(pr.s[cat][idx], static_cast<cudaStream_t>(stream));
    return idx;
}

static inline void tp3_pp_prof_end(int rank, int cat, int idx, void* stream) noexcept {
    if (idx < 0 || rank < 0 || rank > 2 || cat < 0 || cat >= kTp3ProfNumCats || !stream) return;
    (void)cudaEventRecord(g_tp3_pp_prof[rank].e[cat][idx], static_cast<cudaStream_t>(stream));
}

static inline void tp3_pp_prof_flush(int chunk_idx, int total_chunks, int n_rows, double wall_ms) noexcept {
    if (!tp3_pp_prof_enabled()) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    for (int r = 0; r < 3; ++r) {
        Tp3PpProfRank& pr = g_tp3_pp_prof[r];
        if (!pr.init) continue;
        (void)cudaSetDevice(r);
        float sum_ms[kTp3ProfNumCats]{};
        for (int c = 0; c < kTp3ProfNumCats; ++c) {
            const int n = pr.cnt[c];
            for (int i = 0; i < n; ++i) {
                (void)cudaEventSynchronize(pr.e[c][i]);
                float dt = 0.0f;
                if (cudaEventElapsedTime(&dt, pr.s[c][i], pr.e[c][i]) == cudaSuccess) {
                    sum_ms[c] += dt;
                }
            }
        }
        std::fprintf(stderr,
                     "[herd-tp3-pp-prof] chunk=%d/%d rows=%d wall=%.3fms rank=%d "
                     "chunk_gpu=%.3fms attn_ar=%.3fms(%d,drop=%d) "
                     "moe_pf=%.3fms(%d,drop=%d) moe_ar=%.3fms(%d,drop=%d) "
                     "gdn=%.3fms(%d,drop=%d) qsa=%.3fms(%d,drop=%d) "
                     "shared=%.3fms(%d,drop=%d) gr=%.3fms(%d,drop=%d) router=%.3fms(%d,drop=%d)\n",
                     chunk_idx, total_chunks, n_rows, wall_ms, r,
                     sum_ms[kTp3ProfChunk],
                     sum_ms[kTp3ProfAttnAr], pr.cnt[kTp3ProfAttnAr], pr.drop[kTp3ProfAttnAr],
                     sum_ms[kTp3ProfMoePf], pr.cnt[kTp3ProfMoePf], pr.drop[kTp3ProfMoePf],
                     sum_ms[kTp3ProfMoeAr], pr.cnt[kTp3ProfMoeAr], pr.drop[kTp3ProfMoeAr],
                     sum_ms[kTp3ProfGdn], pr.cnt[kTp3ProfGdn], pr.drop[kTp3ProfGdn],
                     sum_ms[kTp3ProfQsa], pr.cnt[kTp3ProfQsa], pr.drop[kTp3ProfQsa],
                     sum_ms[kTp3ProfShared], pr.cnt[kTp3ProfShared], pr.drop[kTp3ProfShared],
                     sum_ms[kTp3ProfGr], pr.cnt[kTp3ProfGr], pr.drop[kTp3ProfGr],
                     sum_ms[kTp3ProfRouter], pr.cnt[kTp3ProfRouter], pr.drop[kTp3ProfRouter]);
        for (int c = 0; c < kTp3ProfNumCats; ++c) {
            pr.cnt[c] = 0;
            pr.drop[c] = 0;
        }
    }
    (void)cudaSetDevice(0);
}
#endif

constexpr char module[] = "grouped-moe";
constexpr int ggml_f32 = 0, ggml_q8_0 = 8, ggml_q4_K = 12, ggml_q5_K = 13, ggml_q6_K = 14, ggml_bf16 = 30;
decltype(&native_mmvq_ids_group) original_group;
decltype(&native_mmvq_ids) original_ids;
decltype(&native_q8_0_mmvq) original_dense;
decltype(&native_mmvq_pair) original_pair;
decltype(&native_quantize_q8_1) original_quantize;
#if defined(__MUSA_BUILD__)
decltype(&native_mmvq) original_native_mmvq;
struct MusaLastQ81Src {
    const void* q = nullptr;
    const float* x = nullptr;
    int width = 0;
    int cols = 0;
    void* stream = nullptr;
};
thread_local MusaLastQ81Src g_musa_last_q8_1_src{};
#endif
decltype(&swiglu_clamp_rows) original_swiglu_rows;
#if !defined(STRATA_GPU_METAL)
decltype(&swiglu_clamp_q8_rows) original_swiglu_q8_rows;
#endif
#if defined(STRATA_USE_HIP)
decltype(&gemm_iq_i8_grouped) original_prefill;
decltype(&gemv_f32) original_fp32;
decltype(&gemv_pair) original_fp32_pair;
void (*original_shared)(Qwen35*, const Layer&, int, int);
#endif
void (*original_q4_shared)(Qwen4*, const Layer&, int, int);
#if defined(STRATA_USE_HIP)
bool rocm_imma_repack_env() noexcept {
    static const bool on = []() noexcept -> bool {
        if (const char* v = ::herd::env_str("HERD_ROCM_IMMA_REPACK")) {
            return ::herd::parse_strict_01_env("herd", "HERD_ROCM_IMMA_REPACK", v, false);
        }
        return ::herd::rocm_sym_tp3_enabled_env();
    }();
    return on;
}
#endif

#if defined(HERD_IMMA_REPACK_ENGINE)
bool imma_repack_active() noexcept {
#if defined(__MUSA_BUILD__)
    return true;
#else
    return rocm_imma_repack_env();
#endif
}

bool allow_imma_with_dump() noexcept {
    static const bool on = herd::parse_strict_01_getenv("herd", "HERD_ALLOW_IMMA_WITH_DUMP", false);
    return on;
}

inline bool dump_blocks_imma(const Engine* e) noexcept {
    return e && e->opt_.dump && !allow_imma_with_dump();
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
// Wave X65 D2: Fail-closed frequency-sorted compact draft lm_head + int32 remap table.
// Option B guard: sym_dev_embed_from_pick_kernel keeps full n_vocab dev_tok_embd (dev_vocab == n_vocab)
// so remapped real_tok >= K is never silently clamped to 0.
struct CompactDraftVocabMap {
    bool enabled = false;
    int32_t k = 0;
    int32_t n_vocab = 0;
    std::vector<int32_t> host_remap;
    int32_t* dev_remap = nullptr;
    int dev_id = -1;
};

inline CompactDraftVocabMap load_compact_draft_vocab_map(int32_t n_vocab) {
    CompactDraftVocabMap out{};
    out.n_vocab = n_vocab;
    const char* map_path = ::herd::env_str("HERD_MUSA_DRAFT_VOCAB_MAP");
    const char* k_env = ::herd::env_str("HERD_MUSA_DRAFT_VOCAB_K");
    const bool has_map = (map_path && map_path[0] != '\0');
    const bool has_k = (k_env && k_env[0] != '\0');
    if (!has_map && !has_k) return out;
    if (has_map != has_k) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: both HERD_MUSA_DRAFT_VOCAB_MAP and HERD_MUSA_DRAFT_VOCAB_K required; fail-closed\n");
        return out;
    }
    char* endp = nullptr;
    errno = 0;
    const long k_long = std::strtol(k_env, &endp, 10);
    if (errno != 0 || endp == k_env || *endp != '\0' || k_long <= 0 || k_long > n_vocab || (k_long & 63L) != 0) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: invalid HERD_MUSA_DRAFT_VOCAB_K; fail-closed\n");
        return out;
    }
    const int32_t k = static_cast<int32_t>(k_long);
    FILE* fp = std::fopen(map_path, "rb");
    if (!fp) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: open failed; fail-closed\n");
        return out;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return out; }
    const long fsize = std::ftell(fp);
    const long expected_bytes = long(k) * 4L;
    if (fsize != expected_bytes || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        std::fprintf(stderr, "[herd-draft-vocab] WARN: byte size mismatch (%ld != %ld); fail-closed\n", fsize, expected_bytes);
        return out;
    }
    std::vector<int32_t> table(static_cast<size_t>(k));
    if (std::fread(table.data(), sizeof(int32_t), static_cast<size_t>(k), fp) != static_cast<size_t>(k)) {
        std::fclose(fp);
        std::fprintf(stderr, "[herd-draft-vocab] WARN: short read; fail-closed\n");
        return out;
    }
    std::fclose(fp);
    std::vector<uint8_t> seen(static_cast<size_t>(n_vocab), 0u);
    for (int32_t i = 0; i < k; ++i) {
        const int32_t tok = table[static_cast<size_t>(i)];
        if (tok < 0 || tok >= n_vocab || seen[static_cast<size_t>(tok)]) {
            std::fprintf(stderr, "[herd-draft-vocab] WARN: bad/dup token %d at %d; fail-closed\n", int(tok), int(i));
            return out;
        }
        seen[static_cast<size_t>(tok)] = 1u;
    }
    out.enabled = true;
    out.k = k;
    out.host_remap = std::move(table);
    return out;
}

inline const int32_t* ensure_draft_vocab_remap_device(CompactDraftVocabMap& map, int dev_id) noexcept {
    if (!map.enabled || map.host_remap.empty()) return nullptr;
    if (map.dev_remap && map.dev_id == dev_id) return map.dev_remap;
    if (map.dev_remap) {
        (void)cudaSetDevice(map.dev_id);
        (void)cudaFree(map.dev_remap);
        map.dev_remap = nullptr;
        map.dev_id = -1;
    }
    if (cudaSetDevice(dev_id) != cudaSuccess) return nullptr;
    int32_t* d_ptr = nullptr;
    const size_t bytes = map.host_remap.size() * sizeof(int32_t);
    if (cudaMalloc(&d_ptr, bytes) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    const auto remap_h2d = [&]() noexcept -> cudaError_t {
#if defined(__MUSA_BUILD__)
        return herd::grouped_moe::MusaWeightUpload::copy_pinned(d_ptr, map.host_remap.data(), bytes);
#else
        return cudaMemcpy(d_ptr, map.host_remap.data(), bytes, cudaMemcpyHostToDevice);
#endif
    };
    if (remap_h2d() != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(d_ptr);
        return nullptr;
    }
    map.dev_remap = d_ptr;
    map.dev_id = dev_id;
    return map.dev_remap;
}

// Wave X66 D2: Compact frequency-sorted draft lm_head U3 device buffer cache (Option B).
// Keeps dev_tok_embd at full n_vocab rows (dev_vocab == n_vocab); never shrinks main verify lm_head.
struct CompactDraftLmHeadCache {
    bool initialized = false;
    bool active = false;
    int dev_id = -1;
    int32_t n_vocab = 0;
    int32_t n_in = 0;
    CompactDraftVocabMap map{};
    uint8_t* dev_buf = nullptr;
    gm::ImmaU4DenseMeta meta{};
};

inline bool compact_draft_vocab_env_configured() noexcept {
    static const bool configured = []() noexcept -> bool {
        const char* map_path = ::herd::env_str("HERD_MUSA_DRAFT_VOCAB_MAP");
        const char* k_env = ::herd::env_str("HERD_MUSA_DRAFT_VOCAB_K");
        return (map_path && map_path[0] != '\0') || (k_env && k_env[0] != '\0');
    }();
    return configured;
}

inline bool ensure_compact_draft_lmhead(Qwen4* e,
                                        const gm::ImmaU4DenseMeta** out_meta,
                                        const int32_t** out_remap,
                                        int* out_k) noexcept {
    if (!compact_draft_vocab_env_configured()) return false;
    if (!e || !e->gg_ || e->n_vocab_ <= 0 || e->n_embd_ <= 0) return false;

    static std::mutex mu;
    static CompactDraftLmHeadCache cache{};
    std::lock_guard<std::mutex> lk(mu);

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;

    if (cache.initialized && cache.dev_id == cur_dev &&
        cache.n_vocab == e->n_vocab_ && cache.n_in == e->n_embd_) {
        if (!cache.active || !cache.dev_buf || !cache.map.dev_remap) return false;
        if (out_meta) *out_meta = &cache.meta;
        if (out_remap) *out_remap = cache.map.dev_remap;
        if (out_k) *out_k = int(cache.map.k);
        return true;
    }

    if (cache.dev_buf) {
        (void)cudaSetDevice(cache.dev_id);
        (void)cudaFree(cache.dev_buf);
        cache.dev_buf = nullptr;
    }
    if (cache.map.dev_remap) {
        (void)cudaSetDevice(cache.map.dev_id);
        (void)cudaFree(cache.map.dev_remap);
        cache.map.dev_remap = nullptr;
        cache.map.dev_id = -1;
    }
    (void)cudaSetDevice(cur_dev);

    cache.initialized = true;
    cache.active = false;
    cache.dev_id = cur_dev;
    cache.n_vocab = e->n_vocab_;
    cache.n_in = e->n_embd_;
    cache.meta = {};

    CompactDraftVocabMap loaded = load_compact_draft_vocab_map(e->n_vocab_);
    if (!loaded.enabled || loaded.k <= 0 || loaded.host_remap.empty()) {
        return false;
    }

    const strata::TensorInfo* out_t = e->gg_->find("output.weight");
    if (!out_t) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: output.weight not found in GGUF; fail-closed\n");
        return false;
    }
    const int64_t n_in = int64_t(e->n_embd_);
    const int64_t n_out_full = int64_t(e->n_vocab_);
    const uint64_t rest = out_t->elements() / std::max<uint64_t>(out_t->shape[0], 1);
    if (int64_t(out_t->shape[0]) != n_in || int64_t(rest) != n_out_full) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: output.weight shape mismatch; fail-closed\n");
        return false;
    }
    const bool type_ok = (out_t->type == ggml_f32 || out_t->type == ggml_bf16 ||
                          strata::quant::can_dequant(static_cast<strata::quant::Type>(out_t->type)));
    if (!type_ok || !gm::imma_u3_eligible_shape(int(n_in), gm::imma_pad64(int(loaded.k)))) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: unsupported output.weight type/shape; fail-closed\n");
        return false;
    }

    const size_t src_bytes = e->home(*out_t).payload(*out_t);
    const size_t in_row = src_bytes / size_t(n_out_full);
    if (in_row * size_t(n_out_full) != src_bytes) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: output.weight row stride mismatch; fail-closed\n");
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(e->home(*out_t).data(*out_t));
    if (!src) {
        std::fprintf(stderr, "[herd-draft-vocab] WARN: output.weight data unavailable; fail-closed\n");
        return false;
    }

    const int k = int(loaded.k);
    const int n_out_pad = gm::imma_pad64(k);
    const size_t packed_bytes = gm::imma_u3_bytes(int(n_in), n_out_pad);
    std::vector<uint8_t> packed(packed_bytes, 0u);
    constexpr int kChunkRows = 2048;
    const unsigned hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    std::vector<float> f_chunk(size_t(std::min(n_out_pad, kChunkRows)) * size_t(n_in));

    for (int r0 = 0; r0 < n_out_pad; r0 += kChunkRows) {
        const int m = std::min(kChunkRows, n_out_pad - r0);
        const unsigned n_thr = std::min(hw_threads, unsigned((m + 63) / 64));
        auto worker = [&](unsigned tid) {
            const int rows_per = (m + int(n_thr) - 1) / int(n_thr);
            const int a = int(tid) * rows_per;
            const int b = std::min(m, a + rows_per);
            if (a >= b) return;
            for (int row = a; row < b; ++row) {
                const int dst_row = r0 + row;
                float* row_dst = f_chunk.data() + size_t(row) * size_t(n_in);
                if (dst_row >= k) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                    continue;
                }
                const int32_t src_row = loaded.host_remap[static_cast<size_t>(dst_row)];
                const uint8_t* row_src = src + size_t(src_row) * in_row;
                if (out_t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                } else if (out_t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(out_t->type),
                                                       row_src, row_dst, n_in)) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                }
            }
            gm::imma_pack_u3_dense_rows(f_chunk.data() + size_t(a) * size_t(n_in),
                                        packed.data(), int(n_in), n_out_pad, r0 + a, r0 + b);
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

    uint8_t* d_buf = nullptr;
    if (cudaMalloc(&d_buf, packed_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[herd-draft-vocab] WARN: cudaMalloc(%zu B) failed; fail-closed\n", packed_bytes);
        return false;
    }
    const auto clm_h2d = [&]() noexcept -> cudaError_t {
#if defined(__MUSA_BUILD__)
        return herd::grouped_moe::MusaWeightUpload::copy_pinned(d_buf, packed.data(), packed_bytes);
#else
        return cudaMemcpy(d_buf, packed.data(), packed_bytes, cudaMemcpyHostToDevice);
#endif
    };
    if (clm_h2d() != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(d_buf);
        std::fprintf(stderr, "[herd-draft-vocab] WARN: cudaMemcpy H2D failed; fail-closed\n");
        return false;
    }
    const int32_t* d_remap = ensure_draft_vocab_remap_device(loaded, cur_dev);
    if (!d_remap) {
        (void)cudaFree(d_buf);
        std::fprintf(stderr, "[herd-draft-vocab] WARN: remap upload failed; fail-closed\n");
        return false;
    }

    cache.map = std::move(loaded);
    cache.dev_buf = d_buf;
    cache.meta = {};
    cache.meta.base = d_buf;
    cache.meta.n_in = int(n_in);
    cache.meta.n_out = k;
    cache.meta.n_out_padded = n_out_pad;
    cache.meta.scales_off = gm::imma_u3_meta_off(int(n_in), n_out_pad);
    cache.meta.wsums_off = 0u;
    cache.meta.total_bytes = packed_bytes;
    cache.meta.orig_type = out_t->type;
    cache.meta.is_u3 = true;
    cache.active = true;

    std::fprintf(stderr,
                 "[herd-draft-vocab] compact K=%d active (remap uploaded, dev_tok_embd full n_vocab=%d)\n",
                 k, int(e->n_vocab_));
    if (out_meta) *out_meta = &cache.meta;
    if (out_remap) *out_remap = cache.map.dev_remap;
    if (out_k) *out_k = k;
    return true;
}

inline bool musa_mtp_topk_diag_enabled() noexcept {
    static const bool on = ::herd::parse_strict_01_getenv("herd-musa", "HERD_MUSA_MTP_TOPK_DIAG", false);
    return on;
}

inline bool musa_mtp_topk_diag_buffers(int dev, int32_t** out_dev, int32_t** out_host) noexcept {
    if (dev < 0 || dev >= 4) return false;
    static int32_t* d_buf[4] = {};
    static int32_t* h_buf[4] = {};
    if (!d_buf[dev]) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(dev);
        if (cudaMalloc(&d_buf[dev], 4 * sizeof(int32_t)) != cudaSuccess) {
            d_buf[dev] = nullptr;
            (void)cudaSetDevice(prev_dev);
            return false;
        }
        if (cudaHostAlloc(&h_buf[dev], 4 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaFree(d_buf[dev]);
            d_buf[dev] = nullptr;
            h_buf[dev] = nullptr;
            (void)cudaSetDevice(prev_dev);
            return false;
        }
        (void)cudaSetDevice(prev_dev);
    }
    if (out_dev) *out_dev = d_buf[dev];
    if (out_host) *out_host = h_buf[dev];
    return true;
}

inline bool musa_draft_lmhead_argmax_dispatch(Qwen4* e,
                                              const gm::ImmaU4DenseMeta* full_out_u4,
                                              const float* x, int rows, void* d_dst,
                                              void* lds, size_t lds_bytes, void* stream,
                                              float out_scale, int dr) noexcept {
    const gm::ImmaU4DenseMeta* compact_u4 = nullptr;
    const int32_t* compact_remap = nullptr;
    int compact_k = 0;
    const bool need_top4 = (rows == 1) && musa_mtp_topk_diag_enabled();
    auto try_single_pass_top4 = [&](const gm::ImmaU4DenseMeta& meta, int k_out, const int32_t* remap) -> bool {
        if (!need_top4) return false;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int32_t *d_top4 = nullptr, *h_top4 = nullptr;
        if (!musa_mtp_topk_diag_buffers(dev, &d_top4, &h_top4)) return false;
        if (!gm::imma_u3_lmhead_argmax_top4(meta, x, d_dst, d_top4, lds, lds_bytes, stream,
                                            out_scale, k_out, remap)) {
            (void)cudaMemsetAsync(d_top4, 0xFF, 4 * sizeof(int32_t), static_cast<cudaStream_t>(stream));
            (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  static_cast<cudaStream_t>(stream));
            return false;
        }
        (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                              static_cast<cudaStream_t>(stream));
        return true;
    };
    auto run_topk4_diag = [&](const gm::ImmaU4DenseMeta& meta, int k_out, const int32_t* remap) {
        if (rows != 1 || !musa_mtp_topk_diag_enabled()) return;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return;
        int32_t *d_top4 = nullptr, *h_top4 = nullptr;
        if (!musa_mtp_topk_diag_buffers(dev, &d_top4, &h_top4)) return;
        if (gm::imma_u3_lmhead_topk4_diag(meta, x, d_top4, lds, lds_bytes, stream, out_scale, k_out, remap)) {
            (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  static_cast<cudaStream_t>(stream));
        }
    };
    if (ensure_compact_draft_lmhead(e, &compact_u4, &compact_remap, &compact_k)) {
        if (try_single_pass_top4(*compact_u4, compact_k, compact_remap)) {
            return true;
        }
        if (gm::imma_u3_lmhead_argmax(*compact_u4, x, rows, d_dst, lds, lds_bytes, stream,
                                      out_scale, compact_k, compact_remap)) {
            run_topk4_diag(*compact_u4, compact_k, compact_remap);
            return true;
        }
    }
    if (full_out_u4 && try_single_pass_top4(*full_out_u4, dr, nullptr)) {
        return true;
    }
    const bool ok = full_out_u4 && gm::imma_u3_lmhead_argmax(*full_out_u4, x, rows, d_dst, lds, lds_bytes,
                                                             stream, out_scale, dr);
    if (ok) run_topk4_diag(*full_out_u4, dr, nullptr);
    return ok;
}
#endif

inline void imma_quantize_q8_1(const float* x, void* q, int width, int cols, void* stream) {
#if defined(__MUSA_BUILD__)
    if (gm::quantize_q8_1_musa(x, q, width, cols, stream)) return;
#endif
    original_quantize(x, q, width, cols, stream);
}

void (*original_q4_gr_finish)(Qwen4*, const Qwen4::GrWeights&, bool, float*, void*, float*, int);
void (*original_q4_gr_read)(Qwen4*, const Qwen4::GrWeights&, const float*, float*, void*, float*, int);
#if defined(STRATA_USE_HIP)
void (*original_q4_gdn_prof)(Qwen4*, Qwen4::Block&, int);
void (*original_q4_attn_prof)(Qwen4*, Qwen4::Block&, int, int64_t, int);
void (*original_gdn_step_sigmoid)(float*, float*, float*, const float*, const float*, float*, const float*, const float*, float*, int, int, int, int, float, void*, float*, size_t, unsigned);
void (*original_gdn_step_seqs_sigmoid)(float*, float*, float*, const float*, const float*, const strata::poly::SeqStates&, const float*, const float*, float*, int, int, int, int, float, void*);
#endif
void (*original_q4_gr_read_after_write)(Qwen4*, const Qwen4::GrWeights&, float*, const float*, const float*, float*, void*, float*, int);
#if defined(STRATA_USE_HIP)
void (*original_q4_gr_write)(float*, const float*, const float*, int, int, int, void*);
struct PendingPfMoeArGrNorm {
    bool active = false;
    bool q4_gr_write_seen = false;
    Engine* eng = nullptr;
    int rank = -1;
    const float* d_buf = nullptr;
    const int32_t* ids = nullptr;
    const float* wts = nullptr;
    float* fo = nullptr;
    int n_embd = 0;
    int n_used = 0;
    int rows = 0;
    float* r = nullptr;
    const float* inject = nullptr;
    int hc = 0;
    void* stream = nullptr;
    int layer = -1;
};
thread_local PendingPfMoeArGrNorm g_pending_pf_moe_ar_gr_norm;
static void flush_pending_pf_moe_ar_gr_norm();
#endif
void (*original_q4_mul_sigmoid_q8_1)(const float*, const float*, void*, int, int, int, void*);
void (*original_q4_mtp_eh_concat)(const float*, const float*, const float*, const float*, float*, int, int, int, float, void*);
void (*original_q4_moe_combine_gr_write)(float*, const float*, const float*, const float*, const float*,
                                         const float*, const int32_t*, const float*, float*, int64_t,
                                         int, int, int, int, void*);
bool (*original_q4_lin_mixed)(Qwen4*, const Dev* const*, float* const*, int, int);
bool (*original_q4_moe_sum_later)(const Qwen4*, int);
Dev (*original_upload_as)(Engine*, const strata::TensorInfo*, const std::string&, int64_t, int64_t,
                          Engine::Want, float (*)(float));
void (*original_fill_expert_cache)(Engine*);
bool (*original_moe_host)(Engine*, Layer&, int, int, const std::function<void()>*);
void (*original_moe_router)(Engine*, const Layer&, int);
void (*original_musa_engine_destroy)(Engine*) = nullptr;
std::unique_ptr<Engine> (*original_engine_open)(const Options&) = nullptr;
void (*original_engine_load)(Engine*, const Options&) = nullptr;
#if defined(__MUSA_BUILD__)
void (*original_engine_h2d)(Engine*, void*, const void*, size_t) = nullptr;
#endif
#if defined(STRATA_USE_HIP)
void (*original_q4_load_geometry)(Qwen4*) = nullptr;
#endif
thread_local int g_sym_tp2_open_draft_req = -1;
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept;
[[maybe_unused]] thread_local int g_sym_tp3_open_draft_req = -1;
extern "C" void herd_musa_sym_tp3_on_q4_geometry(void* qwen4_ptr) noexcept;
extern "C" void herd_q4_hot_tail_prepare_single(void* engine_ptr, int seq, int64_t pos) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_prepare_batch(void* engine_ptr, const int* seqs, int n) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_mark_hot_ahead(void* engine_ptr, int seq) noexcept __attribute__((weak));
extern "C" __attribute__((weak)) bool herd_q4_saw4_draft_rows_ready(const void* engine_ptr, int n) noexcept;
extern "C" __attribute__((weak)) bool herd_q4_drw2_prep_pair(void* engine_ptr, int il, int64_t pos_keep) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2_attend_row1(void* engine_ptr, int il, int64_t pos_next);
extern "C" __attribute__((weak)) bool herd_q4_drw2b_prep_all(void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept;
extern "C" __attribute__((weak)) void herd_q4_drw2b_attend_sub(void* engine_ptr, int il, int sub_m, bool any_sparse);
extern "C" __attribute__((weak)) bool herd_q4_drw2b_saw4_ring_ready(void* engine_ptr, int il) noexcept;
extern "C" __attribute__((weak)) bool herd_q4_fp16_sibling_tree_enabled() noexcept;
extern "C" __attribute__((weak)) bool herd_q4_fp16_sibling_tree_supported(const void* engine_ptr, int rows) noexcept;
extern "C" __attribute__((weak)) bool herd_q4_fp16_sibling_tree_arm(void* engine_ptr, int rows, int64_t base_pos) noexcept;
extern "C" __attribute__((weak)) void herd_q4_fp16_sibling_tree_disarm(void* engine_ptr) noexcept;
extern "C" __attribute__((weak)) bool herd_q4_fp16_sibling_tree_compact_kv(void* engine_ptr, int64_t base_pos, int hit_branch) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_conv_sibling_tree_arm(int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_gdn_conv_sibling_tree_disarm() noexcept;
extern "C" __attribute__((weak)) bool herd_q4_rec_sibling_tree_arm(const void* engine, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_q4_rec_sibling_tree_disarm(const void* engine) noexcept;
#endif
#if defined(__MUSA_BUILD__)
void (*original_gemm_f32)(void*, const float*, const float*, float*, int, int, int, int);
decltype(&gemv_f32) original_musa_gemv_f32;
decltype(&gemv_pair) original_musa_gemv_pair;
extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept;
#endif

extern "C" __attribute__((weak)) int herd_q4_idx_pool_fmt(const void* engine_ptr) noexcept;
extern "C" __attribute__((weak)) void herd_q4_idx_store_pool_quant(
    const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    int64_t pos, int64_t turn0, int rows, float eps, int idx_pool_fmt, void* stream,
    const long long* at, const int32_t* block_axes) noexcept;
extern "C" __attribute__((weak)) void herd_q4_idx_store_pool_seqs_quant(
    const float* idx_kraw, const float* w_k_norm, float* const* raw_rings, void* const* pools,
    const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
    int sections, int rows, float eps, int idx_pool_fmt, void* stream) noexcept;

#if defined(STRATA_USE_HIP)
extern "C" bool herd_q4_attn_store_rows(strata::poly::Qwen4*, strata::poly::Qwen4::Block*, int, bool) __attribute__((weak));

#endif

void preflight() {
#if defined(STRATA_USE_HIP)
    const bool repack_on = rocm_imma_repack_env();
    const bool tp2_on = gm::sym_tp2_enabled_by_env();
    const bool pp_on = gm::sym_pp_enabled_by_env();
    const bool tp3_on = gm::sym_tp3_enabled_by_env();
    (void)gm::sym_tp3_pingpong_enabled_by_env();
    if ((tp2_on ? 1 : 0) + (pp_on ? 1 : 0) + (tp3_on ? 1 : 0) > 1) {
        std::fprintf(stderr,
                     "[herd-sym-tp3] FATAL: HERD_ROCM_SYM_TP2=1, HERD_ROCM_SYM_PP=1, and HERD_ROCM_SYM_TP3=1 are mutually exclusive\n");
        std::abort();
    }
    if (tp2_on && !repack_on) {
        std::fprintf(stderr,
                     "[herd-sym-tp2] FATAL: HERD_ROCM_SYM_TP2=1 requires HERD_ROCM_IMMA_REPACK=1\n");
        std::abort();
    }
    if (pp_on && !repack_on) {
        std::fprintf(stderr,
                     "[herd-sym-pp] FATAL: HERD_ROCM_SYM_PP=1 requires HERD_ROCM_IMMA_REPACK=1\n");
        std::abort();
    }
    if (tp3_on && !repack_on) {
        std::fprintf(stderr,
                     "[herd-sym-tp3] FATAL: HERD_ROCM_SYM_TP3=1 requires HERD_ROCM_IMMA_REPACK=1\n");
        std::abort();
    }
#endif
}
bool (*original_route_card)(Qwen35*, int, int, int32_t*, float*);
bool (*original_q4_route_card)(Qwen4*, int, int, int32_t*, float*);
bool (*original_ink_route_card)(Inkling2*, int, int, int32_t*, float*);
bool (*original_moe)(Engine*, Layer&, int, int, bool, int, int, bool);
void (*original_moe_rows)(Engine*, Layer&, int, int);
enum class Family { none, inkling, qwen4, sage, lfm };
Family family(Engine* e) {
    if (dynamic_cast<Inkling2*>(e)) return Family::inkling;
    if (dynamic_cast<Qwen4*>(e)) return Family::qwen4;
    if (dynamic_cast<Qwen35*>(e)) return Family::sage;
#if !defined(STRATA_USE_HIP)
    if (dynamic_cast<Lfm2Moe*>(e)) return Family::lfm;
#endif
    return Family::none;
}

#if !defined(STRATA_USE_HIP)
void trace_launch(Family model, int phase, int type, int assignments) {
    static const bool trace = ::herd::seam_trace_enabled();
    if (!trace) return;
    struct Hits {
        std::atomic<unsigned long long> calls[5][3][43]{}, slots[5][3][43]{};
        ~Hits() {
            constexpr const char* phases[] = {"card", "resident", "prefill"};
            constexpr const char* names[] = {"unknown", "Inkling2", "Qwen4", "Sage", "LFM"};
            for (int m = 1; m < 5; ++m) for (int p = 0; p < 3; ++p) for (int t = 0; t < 43; ++t) {
                const auto n = calls[m][p][t].load(std::memory_order_relaxed);
                if (n) std::fprintf(stderr, "[herd] grouped-moe %s CUDA %s type=%d host launches=%llu assignments=%llu\n",
                                    names[m], phases[p], t, n, slots[m][p][t].load(std::memory_order_relaxed));
            }
        }
    };
    static Hits hits;
    hits.calls[int(model)][phase][type].fetch_add(1, std::memory_order_relaxed);
    hits.slots[int(model)][phase][type].fetch_add(assignments, std::memory_order_relaxed);
}
#else
void trace_launch_hip(Family model, int phase, int type, int assignments) {
    static const bool trace = ::herd::seam_trace_enabled();
    if (!trace || model == Family::none || type < 0 || type >= 43 || phase < 0 || phase >= 4) return;
    struct Hits {
        std::atomic<unsigned long long> calls[5][4][43]{}, slots[5][4][43]{};
        ~Hits() {
            constexpr const char* phases[] = {"card", "fused-gate-up", "prefill", "shared"};
            constexpr const char* names[] = {"unknown", "Inkling2", "Qwen4", "Sage", "LFM"};
            for (int m = 1; m < 5; ++m) for (int p = 0; p < 4; ++p) for (int t = 0; t < 43; ++t) {
                const auto n = calls[m][p][t].load(std::memory_order_relaxed);
                if (n) std::fprintf(stderr, "[herd] grouped-moe %s HIP %s type=%d host launches=%llu assignments=%llu\n",
                                    names[m], phases[p], t, n, slots[m][p][t].load(std::memory_order_relaxed));
            }
        }
    };
    static Hits hits;
    hits.calls[int(model)][phase][type].fetch_add(1, std::memory_order_relaxed);
    hits.slots[int(model)][phase][type].fetch_add(assignments, std::memory_order_relaxed);
}
#endif

// moe_rows may launch expert products from Behind's worker thread. A
// stream identifies the scope on either thread, without owning any buffers.
struct PromptScope;
std::mutex prompt_mutex;
PromptScope* prompts;
struct PromptScope {
    void* const stream;
    const Family model;
    PromptScope* next;
    PromptScope(void* s, Family f) : stream(s), model(f) {
        std::lock_guard lock(prompt_mutex);
        next = prompts;
        prompts = this;
    }
    ~PromptScope() {
        std::lock_guard lock(prompt_mutex);
        auto** link = &prompts;
        while (*link != this) link = &(*link)->next;
        *link = next;
    }
};

Family prompt_family(void* stream) {
    std::lock_guard lock(prompt_mutex);
    for (auto* p = prompts; p; p = p->next) if (p->stream == stream) return p->model;
    return Family::none;
}

#if defined(HERD_IMMA_REPACK_ENGINE)
struct MusaDraftSlotsEntry {
    const Engine* eng = nullptr;
    void** dev_slots = nullptr;
    int n_expert = 0;
};

static std::atomic<bool> g_draft_slots_lock{false};
static MusaDraftSlotsEntry g_draft_slots[8]{};

void musa_upload_draft_slots(Engine* e) {
    if (!e || e->recording_) return;
    if (e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size())) return;
    const Layer& L = e->layers_[size_t(e->n_layer_)];
    if (!L.moe || int(L.slot.size()) != e->n_expert_ || e->n_expert_ <= 0) return;

    const size_t bytes = size_t(e->n_expert_) * sizeof(void*);
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    int idx = -1;
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) { idx = i; break; }
    }
    if (idx < 0) {
        for (int i = 0; i < 8; ++i) {
            if (!g_draft_slots[i].eng) { idx = i; break; }
        }
    }
    if (idx < 0) {
        g_draft_slots_lock.store(false, std::memory_order_release);
        return;
    }
    if (g_draft_slots[idx].dev_slots && g_draft_slots[idx].n_expert != e->n_expert_) {
        (void)cudaFree(g_draft_slots[idx].dev_slots);
        g_draft_slots[idx].dev_slots = nullptr;
        g_draft_slots[idx].n_expert = 0;
    }
    if (!g_draft_slots[idx].dev_slots) {
        void* raw = nullptr;
        if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
            g_draft_slots_lock.store(false, std::memory_order_release);
            return;
        }
        g_draft_slots[idx].eng = e;
        g_draft_slots[idx].dev_slots = static_cast<void**>(raw);
        g_draft_slots[idx].n_expert = e->n_expert_;
    }
    void** dst = g_draft_slots[idx].dev_slots;
    g_draft_slots_lock.store(false, std::memory_order_release);

    const auto copy_draft_slots = [&]() -> cudaError_t {
#if defined(__MUSA_BUILD__)
        if (gm::MusaWeightUpload::active_for(e)) {
            return gm::MusaWeightUpload::copy(e, static_cast<cudaStream_t>(e->st_), dst, L.slot.data(), bytes);
        }
        return gm::MusaWeightUpload::copy_pinned(dst, L.slot.data(), bytes, static_cast<cudaStream_t>(e->st_));
#else
        return cudaMemcpy(dst, L.slot.data(), bytes, cudaMemcpyHostToDevice);
#endif
    };
    if (const auto err = copy_draft_slots(); err != cudaSuccess) {
        throw std::runtime_error(std::string("musa_upload_draft_slots: cudaMemcpy failed: ") +
                                 cudaGetErrorString(err));
    }
}

const void* const* musa_layer_slots(Engine* e, int index) noexcept {
    if (!e || index < 0) return nullptr;
    if (index < e->n_layer_) {
        return e->d_slots_ ? (e->d_slots_ + size_t(index) * size_t(e->n_expert_)) : nullptr;
    }
    if (index == e->n_layer_) {
        while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
        const void* const* res = nullptr;
        for (int i = 0; i < 8; ++i) {
            if (g_draft_slots[i].eng == e && g_draft_slots[i].n_expert == e->n_expert_) {
                res = g_draft_slots[i].dev_slots;
                break;
            }
        }
        g_draft_slots_lock.store(false, std::memory_order_release);
        return res;
    }
    return nullptr;
}

void ensure_musa_d_slots(Engine* e) {
    if (!e || !e->d_slots_ || e->recording_) return;
    const size_t want = size_t(e->n_layer_) * size_t(e->n_expert_);
    if (e->h_slots_.size() != want) {
        e->h_slots_.assign(want, nullptr);
        const int hi = std::min(e->hi_, e->n_layer_);
        for (int il = std::max(0, e->lo_); il < hi; ++il) {
            if (!e->layers_[size_t(il)].moe) continue;
            std::copy(e->layers_[size_t(il)].slot.begin(), e->layers_[size_t(il)].slot.end(),
                      e->h_slots_.begin() + ptrdiff_t(il) * e->n_expert_);
        }
        const auto copy_main_slots = [&]() -> cudaError_t {
#if defined(__MUSA_BUILD__)
            if (gm::MusaWeightUpload::active_for(e)) {
                return gm::MusaWeightUpload::copy(e, static_cast<cudaStream_t>(e->st_),
                                                  e->d_slots_, e->h_slots_.data(), want * sizeof(void*));
            }
            return gm::MusaWeightUpload::copy_pinned(e->d_slots_, e->h_slots_.data(), want * sizeof(void*),
                                                     static_cast<cudaStream_t>(e->st_));
#else
            return cudaMemcpy(e->d_slots_, e->h_slots_.data(), want * sizeof(void*), cudaMemcpyHostToDevice);
#endif
        };
        if (const auto err = copy_main_slots(); err != cudaSuccess) {
            e->h_slots_.clear();
            throw std::runtime_error(std::string("ensure_musa_d_slots: cudaMemcpy failed: ") +
                                     cudaGetErrorString(err));
        }
    }
    if (e->n_layer_ < int(e->layers_.size()) && e->layers_[size_t(e->n_layer_)].moe &&
        !musa_layer_slots(e, e->n_layer_)) {
        musa_upload_draft_slots(e);
    }
}
#endif

#if defined(HERD_IMMA_REPACK_ENGINE)
// Wave C: Cover mid-size prompt chunks (e.g. warmup n=16, where card_rows() < n*n_used and n < kStageRows)
// that bypass both moe_card() and moe_rows() and enter Engine::moe(). Without this seam, native IQ2_S/IQ3_XXS
// kernels would misread U4 Contig64 bytes inside L.slot[e].
bool musa_moe_host(Engine* e, Layer& layer, int index, int rows, const std::function<void()>* first) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return original_moe_host(e, layer, index, rows, first);
#endif
    if (e && rows >= 1 && e->all_cached() && !dump_blocks_imma(e) &&
        e->d_slots_ && e->d_ids_ && e->d_wts_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            if (first && *first) (*first)();
            ensure_musa_d_slots(e);
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / std::max(1, e->n_used_)));
            if (ds && ds_bytes >= (size_t(1) << 20) && e->route_card(index, rows, e->d_ids_, e->d_wts_)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                const void* const* layer_slots = musa_layer_slots(e, index);
                bool ok = (layer_slots != nullptr);
                for (int at = 0; ok && at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    const int32_t* ids_chunk = e->d_ids_ + size_t(at) * size_t(e->n_used_);
                    const float* wts_chunk = e->d_wts_ + size_t(at) * size_t(e->n_used_);
                    const float* xn_chunk = e->xn_ + size_t(at) * size_t(e->n_embd_);
                    float* fo_chunk = e->fo_ + size_t(at) * size_t(e->n_embd_);
                    if (!gm::imma_u4_moe_decode(*u4e, layer_slots, ids_chunk, xn_chunk, e->h_, e->d_,
                                                x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                                m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
#if defined(STRATA_USE_HIP)
                    if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                        const int pf_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfMoeAr, e->st_);
                        const bool ar_ok = gm::sym_tp3_moe_sum_allreduce_f32(tp3_eng->rank, e->d_, ids_chunk, wts_chunk, fo_chunk,
                                                                             e->n_embd_, e->n_used_, m, e->st_, index);
                        tp3_pp_prof_end(tp3_eng->rank, kTp3ProfMoeAr, pf_idx, e->st_);
                        if (!ar_ok) {
                            ok = false;
                            break;
                        }
                    } else
#endif
                    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                        if (!gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng->rank, e->d_, ids_chunk, wts_chunk, fo_chunk,
                                                               e->n_embd_, e->n_used_, m, e->st_)) {
                            ok = false;
                            break;
                        }
                    } else {
                        moe_sum(e->d_, wts_chunk, fo_chunk, e->n_embd_, e->n_used_, m, e->st_);
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
    }
    return original_moe_host(e, layer, index, rows, first);
}
#endif

#if defined(STRATA_USE_HIP)
static inline void tp3_kl_probe_router_in(Engine* e, int layer, int rows) noexcept {
    if (!tp3_kl_causal_probe_enabled() || !e || !e->xn_ || !e->rl_ || !e->st_ || rows < 1 ||
        e->n_embd_ < 1 || e->n_expert_ < 1) return;
    if (tp3_kl_causal_capture(e->st_)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[kl-causal] skipped during graph capture\n");
            std::fflush(stderr);
        }
        return;
    }
    const auto* tp3 = gm::sym_tp3_lookup_engine(e);
    if (!tp3) return;
    const int rank = tp3->rank;
    const int dim = e->n_embd_;
    const int nexpert = e->n_expert_;
    std::vector<float> hx((size_t(dim)));
    std::vector<float> hr((size_t(nexpert)));
    for (int row : tp3_kl_rows(rows)) {
        if (row < 0) continue;
        if (!tp3_kl_copy(hx.data(), e->xn_ + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), e->st_) ||
            !tp3_kl_copy(hr.data(), e->rl_ + size_t(row) * size_t(nexpert), size_t(nexpert) * sizeof(float), e->st_) ||
            !tp3_kl_sync(e->st_)) continue;
        Tp3KlStats xs{}, rs{};
        tp3_kl_stats_floats(xs, hx.data(), size_t(dim));
        tp3_kl_stats_floats(rs, hr.data(), size_t(nexpert));
        const auto top = tp3_kl_top16(hr.data(), nexpert);
        double margin34 = 0.0, margin78 = 0.0;
        if (top[3].id >= 0 && top[4].id >= 0) margin34 = double(top[3].value) - double(top[4].value);
        if (top[7].id >= 0 && top[8].id >= 0) margin78 = double(top[7].value) - double(top[8].value);
        const unsigned long long seq = tp3_kl_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(tp3_kl_mu());
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=router_in path=seams rows=%d row=%d xn_hash=0x%016llx xn_sum=%.9g xn_l2=%.9g xn_max=%.9g logits_hash=0x%016llx top16=[",
            rank, layer, seq, rows, row,
            (unsigned long long)xs.hash, xs.sum, std::sqrt(xs.l2sq), xs.max_abs,
            (unsigned long long)rs.hash);
        for (int k = 0; k < 16; ++k) {
            if (k) std::fprintf(stderr, ",");
            if (top[size_t(k)].id >= 0) {
                std::fprintf(stderr, "%d:%.9g/0x%08x", top[size_t(k)].id, double(top[size_t(k)].value),
                             unsigned(tp3_kl_float_bits(top[size_t(k)].value)));
            } else std::fprintf(stderr, "-1:0/0x00000000");
        }
        std::fprintf(stderr, "] margin34=%.9g margin78=%.9g\n", margin34, margin78);
        std::fflush(stderr);
    }
}

static inline void tp3_kl_probe_router_out(Engine* e, int layer, int rows) noexcept {
    if (!tp3_kl_causal_probe_enabled() || !e || !e->d_ids_ || !e->d_wts_ || !e->st_ || rows < 1) return;
    if (tp3_kl_causal_capture(e->st_)) return;
    const auto* tp3 = gm::sym_tp3_lookup_engine(e);
    if (!tp3) return;
    const int rank = tp3->rank;
    for (int row : tp3_kl_rows(rows)) {
        if (row < 0) continue;
        int32_t hi[8]{};
        float hw[8]{};
        if (!tp3_kl_copy(hi, e->d_ids_ + size_t(row) * 8u, sizeof(hi), e->st_) ||
            !tp3_kl_copy(hw, e->d_wts_ + size_t(row) * 8u, sizeof(hw), e->st_) ||
            !tp3_kl_sync(e->st_)) continue;
        uint64_t ih = 14695981039346656037ULL, wh = 14695981039346656037ULL;
        tp3_kl_fnv_bytes(ih, hi, sizeof(hi));
        tp3_kl_fnv_bytes(wh, hw, sizeof(hw));
        const unsigned long long seq = tp3_kl_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(tp3_kl_mu());
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=router_out path=seams rows=%d row=%d ids_hash=0x%016llx wts_hash=0x%016llx ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]\n",
            rank, layer, seq, rows, row, (unsigned long long)ih, (unsigned long long)wh,
            int(hi[0]), int(hi[1]), int(hi[2]), int(hi[3]), int(hi[4]), int(hi[5]), int(hi[6]), int(hi[7]),
            double(hw[0]), double(hw[1]), double(hw[2]), double(hw[3]), double(hw[4]), double(hw[5]), double(hw[6]), double(hw[7]));
        std::fflush(stderr);
    }
}

static inline void tp3_kl_probe_vec(const char* phase, int rank, int layer, const char* path,
                                      const float* buf, int rows, int dim, void* stream,
                                      unsigned long long* seq_out = nullptr) noexcept {
    if (!tp3_kl_causal_probe_enabled() || !buf || rows < 1 || dim < 1 || !stream) return;
    if (tp3_kl_causal_capture(stream)) return;
    std::vector<float> h((size_t(dim)));
    for (int row : tp3_kl_rows(rows)) {
        if (row < 0) continue;
        if (!tp3_kl_copy(h.data(), buf + size_t(row) * size_t(dim), size_t(dim) * sizeof(float), stream) ||
            !tp3_kl_sync(stream)) continue;
        Tp3KlStats s{};
        tp3_kl_stats_floats(s, h.data(), size_t(dim));
        const unsigned long long seq = tp3_kl_seq(rank).fetch_add(1, std::memory_order_relaxed);
        if (seq_out && row == tp3_kl_rows(rows)[0]) *seq_out = seq;
        std::lock_guard<std::mutex> lk(tp3_kl_mu());
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=%s path=%s rows=%d row=%d hash=0x%016llx sum=%.9g l2=%.9g max=%.9g\n",
            rank, layer, seq, phase, path, rows, row, (unsigned long long)s.hash, s.sum, std::sqrt(s.l2sq), s.max_abs);
        std::fflush(stderr);
    }
}

static inline void tp3_kl_probe_routed(int rank, int layer, const char* path,
                                         const float* d_buf, const int32_t* ids, const float* wts,
                                         int n_embd, int n_used, int rows, void* stream) noexcept {
    if (!tp3_kl_causal_probe_enabled() || !d_buf || !ids || !wts || !stream || rows < 1 || n_embd < 1 || n_used < 1) return;
    if (tp3_kl_causal_capture(stream)) return;
    std::vector<float> h((size_t(n_embd)));
    std::vector<int32_t> hi((size_t(n_used)));
    std::vector<float> hw((size_t(n_used)));

    for (int row : tp3_kl_rows(rows)) {
        if (row < 0) continue;
        if (!tp3_kl_copy(hi.data(), ids + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(int32_t), stream) ||
            !tp3_kl_copy(hw.data(), wts + size_t(row) * size_t(n_used), size_t(n_used) * sizeof(float), stream) ||
            !tp3_kl_sync(stream)) continue;
        Tp3KlStats all{};
        uint64_t ih = 14695981039346656037ULL, wh = 14695981039346656037ULL;
        tp3_kl_fnv_bytes(ih, hi.data(), size_t(n_used) * sizeof(int32_t));
        tp3_kl_fnv_bytes(wh, hw.data(), size_t(n_used) * sizeof(float));
        char slotbuf[2048]{};
        size_t used = 0;
        for (int k = 0; k < n_used; ++k) {
            Tp3KlStats one{};
            if (hi[size_t(k)] >= 0) {
                if (!tp3_kl_copy(h.data(), d_buf + (size_t(row) * size_t(n_used) + size_t(k)) * size_t(n_embd),
                                 size_t(n_embd) * sizeof(float), stream) || !tp3_kl_sync(stream)) continue;
                tp3_kl_stats_floats(one, h.data(), size_t(n_embd));
                all.hash = one.hash;
                all.sum += one.sum;
                all.l2sq += one.l2sq;
                if (one.max_abs > all.max_abs) all.max_abs = one.max_abs;
            }
            if (used < sizeof(slotbuf)) {
                const int w = std::snprintf(slotbuf + used, sizeof(slotbuf) - used,
                                             "%s%d:0x%016llx", k ? "," : "", int(hi[size_t(k)]),
                                             (unsigned long long)one.hash);
                if (w > 0) used += size_t(w);
            }
        }
        const unsigned long long seq = tp3_kl_seq(rank).fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(tp3_kl_mu());
        std::fprintf(stderr,
            "[kl-causal] v=1 rank=%d layer=%d call_seq=%llu phase=routed_partial path=%s rows=%d row=%d ids_hash=0x%016llx wts_hash=0x%016llx routed_hash=0x%016llx routed_sum=%.9g routed_l2=%.9g routed_max=%.9g slots=[%s]\n",
            rank, layer, seq, path, rows, row,
            (unsigned long long)ih, (unsigned long long)wh, (unsigned long long)all.hash,
            all.sum, std::sqrt(all.l2sq), all.max_abs, slotbuf);
        std::fflush(stderr);
    }
}
#endif

