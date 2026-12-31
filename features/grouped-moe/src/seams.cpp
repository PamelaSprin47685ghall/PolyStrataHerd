#include "grouped.hpp"
#include "decode.hpp"
#include "hook_pad.hpp"
#include "prefill.hpp"
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#define HERD_IMMA_REPACK_ENGINE 1
#include "gguf_types.hpp"
#include "imma_repack.hpp"
#include "imma_gr_u4_asym.hpp"
#include "imma_u4_experts.hpp"
#include "musa_sym_tp2.hpp"
#if defined(STRATA_USE_HIP)
#include "musa_sym_tp3.hpp"
#include "rocm_tp3_draft_commit_host.hpp"
#include <cublas_v2.h>
#endif
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
// Upstream poly/runtime.hpp::ck() calls cudaGetLastError() without (void), which
// triggers -Werror=unused-result against ROCm's [[nodiscard]] hipGetLastError().
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif
#include "runtime.hpp"
#if defined(STRATA_USE_HIP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
#include <cuda_runtime.h>
#if defined(__MUSA_BUILD__)
#include "musa_weight_upload.hpp"
#endif
#include <strata/artifact/gguf_reader.hpp>
#include <strata/quant/dequant.hpp>
#include <algorithm>
#include <array>
#if __cplusplus >= 202002L
#include <bit>
#endif
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
#endif
#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
#include "musa_sym_pp.hpp"
#include "musa_bgen_profile.hpp"
#include <dlfcn.h>
#include <optional>
#endif
#if defined(STRATA_USE_HIP)
#ifndef cudaStreamCaptureModeRelaxed
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#endif
#ifndef cudaErrorUnknown
#define cudaErrorUnknown hipErrorUnknown
#endif
#endif

#include <herd/env.hpp>
#include <herd/patch.hpp>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
namespace herd::grouped_moe {
bool herd_rocm_try_attn_value_split(const float* q, const uint16_t* kcache, const uint16_t* vcache,
                                    int64_t pos, int rows, float* score, int chunk, float* out,
                                    int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, bool whole, const long long* at, int room,
                                    size_t score_floats, const float* sinks, float* ml_out);
}
#endif

#include "qwen35.hpp"
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#if defined(STRATA_USE_HIP)
#include "rocm_gdn_r4.hpp"
#include "rocm_qsa.hpp"
#include "rocm_tp3_pair_room.hpp"
#include "rocm_tp3_qsa_pair_host.hpp"
#endif
#include "inkling2.hpp"
#if !defined(STRATA_USE_HIP)
#include "lfm2moe.hpp"
#endif
#include "mmq.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {
using namespace strata::kernels;
using namespace strata::poly;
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

void moe_rows(Engine* e, Layer& layer, int index, int rows) {
#if defined(STRATA_USE_HIP)
    flush_pending_pf_moe_ar_gr_norm();
#endif
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
        imma_repack_active() &&
#endif
        e && rows >= 1 && e->all_cached() && !e->prompt_lent_ && !e->work_lent_ && !dump_blocks_imma(e) &&
        e->d_slots_ && e->mq_ && e->mq2_ && e->tab_ && e->hx_ && e->dx_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
#if defined(STRATA_USE_HIP)
            const auto* tp3_eng_rt = gm::sym_tp3_lookup_engine(e);
            const int pf_rt_idx = (tp3_eng_rt && rows > gm::kSymTp3MaxRows)
                ? tp3_pp_prof_begin(tp3_eng_rt->rank, kTp3ProfRouter, e->st_) : -1;
#endif
            e->router_scores(layer, rows);
#if defined(STRATA_USE_HIP)
            tp3_kl_probe_router_in(e, index, rows);
#endif
            const bool routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
#if defined(STRATA_USE_HIP)
            if (routed_ok) tp3_kl_probe_router_out(e, index, rows);
#endif
#if defined(STRATA_USE_HIP)
            if (pf_rt_idx >= 0) tp3_pp_prof_end(tp3_eng_rt->rank, kTp3ProfRouter, pf_rt_idx, e->st_);
#endif
            if (routed_ok) {
#if defined(STRATA_USE_HIP)
                const auto* tp3_eng_pf = gm::sym_tp3_lookup_engine(e);
                const bool run_sh_here = !(tp3_eng_pf && !tp3_eng_pf->geom.run_shared);
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows >= 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _xn_p0 = false;
                    if (!_xn_p0) {
                        _xn_p0 = true;
                        float _hxn[2048];
                        if (cudaMemcpyAsync(_hxn, e->xn_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) == cudaSuccess) {
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            double _xs = 0.0, _xl = 0.0;
                            for (int _j = 0; _j < 2048; ++_j) { _xs += double(_hxn[_j]); _xl += double(_hxn[_j]) * double(_hxn[_j]); }
                            int32_t _hi[8]; float _hw[8];
                            (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            std::fprintf(stderr, "[xn-l0] rank=0 idx=%d rows=%d xn_sum32=%.6f xn_l2=%.6f\n", index, rows, _xs, std::sqrt(_xl));
                            std::fprintf(stderr, "[crh-pre] ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                            std::fflush(stderr);
                        }
                    }
                }
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows == 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _xn_p0 = false;
                    if (!_xn_p0) {
                        _xn_p0 = true;
                        float _hxn[2048];
                        if (cudaMemcpyAsync(_hxn, e->xn_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) == cudaSuccess) {
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            double _xs = 0.0, _xl = 0.0;
                            for (int _j = 0; _j < 2048; ++_j) { _xs += double(_hxn[_j]); _xl += double(_hxn[_j]) * double(_hxn[_j]); }
                            int32_t _hi[8]; float _hw[8];
                            (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                            std::fprintf(stderr, "[xn-l0] rank=0 idx=%d rows=%d xn_sum32=%.6f xn_l2=%.6f\n", index, rows, _xs, std::sqrt(_xl));
                            std::fprintf(stderr, "[crh-pre] ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                            std::fflush(stderr);
                        }
                    }
                }
                bool sh_async_pending = false;
                int sh_async_rank = -1;
                static cudaStream_t s_tp3_sh_st[3] = {nullptr, nullptr, nullptr};
                static cudaEvent_t s_tp3_sh_pre[3] = {nullptr, nullptr, nullptr};
                static cudaEvent_t s_tp3_sh_post[3] = {nullptr, nullptr, nullptr};
                void* orig_st_sh = e->st_;
                if (tp3_eng_pf && rows > gm::kSymTp3MaxRows && run_sh_here &&
                    tp3_eng_pf->rank >= 0 && tp3_eng_pf->rank < 3) {
                    const int r = tp3_eng_pf->rank;
                    if (!s_tp3_sh_st[r]) {
                        (void)cudaStreamCreateWithFlags(&s_tp3_sh_st[r], cudaStreamNonBlocking);
                        (void)cudaEventCreateWithFlags(&s_tp3_sh_pre[r], cudaEventDisableTiming);
                        (void)cudaEventCreateWithFlags(&s_tp3_sh_post[r], cudaEventDisableTiming);
                    }
                    (void)cudaEventRecord(s_tp3_sh_pre[r], static_cast<cudaStream_t>(orig_st_sh));
                    (void)cudaStreamWaitEvent(s_tp3_sh_st[r], s_tp3_sh_pre[r], 0);
                    const int pf_sh_idx = tp3_pp_prof_begin(r, kTp3ProfShared, s_tp3_sh_st[r]);
                    {
                        struct Tp3SharedStreamGuard {
                            void** st_slot;
                            void* orig_st;
                            void* blas;
                            bool blas_switched;
                            Tp3SharedStreamGuard(void** st_p, void* new_st, void* b)
                                : st_slot(st_p), orig_st(*st_p), blas(b), blas_switched(false) {
                                *st_slot = new_st;
                                if (blas) {
                                    (void)cublasSetStream(static_cast<cublasHandle_t>(blas),
                                                          static_cast<cudaStream_t>(new_st));
                                    blas_switched = true;
                                }
                            }
                            ~Tp3SharedStreamGuard() {
                                if (blas_switched) {
                                    (void)cublasSetStream(static_cast<cublasHandle_t>(blas),
                                                          static_cast<cudaStream_t>(orig_st));
                                }
                                *st_slot = orig_st;
                            }
                        } sh_guard(&e->st_, s_tp3_sh_st[r], e->blas_);
                        e->moe_shared(layer, index, rows);
                    }
                    if (pf_sh_idx >= 0) tp3_pp_prof_end(r, kTp3ProfShared, pf_sh_idx, s_tp3_sh_st[r]);
                    (void)cudaEventRecord(s_tp3_sh_post[r], s_tp3_sh_st[r]);
                    sh_async_pending = true;
                    sh_async_rank = r;
                } else {
                    const int pf_sh_idx = (tp3_eng_pf && rows > gm::kSymTp3MaxRows)
                        ? tp3_pp_prof_begin(tp3_eng_pf->rank, kTp3ProfShared, e->st_) : -1;
                    if (run_sh_here) {
                        e->moe_shared(layer, index, rows);
                    } else {
                        (void)cudaMemsetAsync(e->fo_, 0, size_t(rows) * size_t(e->n_embd_) * sizeof(float),
                                              static_cast<cudaStream_t>(e->st_));
                    }
                    if (pf_sh_idx >= 0) tp3_pp_prof_end(tp3_eng_pf->rank, kTp3ProfShared, pf_sh_idx, e->st_);
                }
#else
                e->moe_shared(layer, index, rows);
#endif
                const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
                const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
                const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
                const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
                const void* const* layer_slots = musa_layer_slots(e, index);
#if defined(STRATA_USE_HIP)
                const int pf_moe_idx = (tp3_eng_pf && rows > gm::kSymTp3MaxRows)
                    ? tp3_pp_prof_begin(tp3_eng_pf->rank, kTp3ProfMoePf, e->st_) : -1;
#endif
#if defined(STRATA_USE_HIP)
                const int pf_eid_rem = tp3_eng_pf ? tp3_eng_pf->geom.expert_rem : 0;
                const int pf_eid_stride = tp3_eng_pf ? 3 : 1;
                const bool pf_ok = layer_slots && gm::imma_u4_moe_prefill(*u4e, layer_slots, e->d_ids_, e->xn_, e->hx_, e->dx_,
                                            e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                            e->tab_, tab_ints, rows, e->n_used_,
                                            e->clamp_exp_[size_t(index)], e->st_, pf_eid_rem, pf_eid_stride);
#else
                const bool pf_ok = layer_slots && gm::imma_u4_moe_prefill(*u4e, layer_slots, e->d_ids_, e->xn_, e->hx_, e->dx_,
                                            e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                            e->tab_, tab_ints, rows, e->n_used_,
                                            e->clamp_exp_[size_t(index)], e->st_);
#endif
#if defined(STRATA_USE_HIP)
                if (tp3_eng_pf) tp3_pp_prof_end(tp3_eng_pf->rank, kTp3ProfMoePf, pf_moe_idx, e->st_);
                if (sh_async_pending) {
                    (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(orig_st_sh), s_tp3_sh_post[sh_async_rank], 0);
                    sh_async_pending = false;
                }
                if (tp3_eng_pf && e->fo_) {
                    tp3_kl_probe_vec("shared_partial", tp3_eng_pf->rank, index, "shared",
                                     e->fo_, rows, e->n_embd_, e->st_);
                }
                if (tp3_eng_pf && tp3_eng_pf->rank == 0 && index == 0 && rows >= 512 && ::herd::env_flag_01("HERD_ROCM_TP3_DEBUG_AR_FP32", false)) {
                    static bool _crh_p = false;
                    if (!_crh_p) {
                        _crh_p = true;
                        int32_t _hi[8]; float _hw[8]; float _hfo[2048];
                        (void)cudaMemcpyAsync(_hi, e->d_ids_ + size_t(511) * 8u, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaMemcpyAsync(_hw, e->d_wts_ + size_t(511) * 8u, 8u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaMemcpyAsync(_hfo, e->fo_ + size_t(511) * 2048u, 2048u * sizeof(float), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_));
                        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
                        double _fs = 0.0, _fl = 0.0;
                        for (int _j = 0; _j < 2048; ++_j) { _fs += double(_hfo[_j]); _fl += double(_hfo[_j]) * double(_hfo[_j]); }
                        std::fprintf(stderr, "[crh-post] fo_sum32=%.6f fo_l2=%.6f ids=[%d,%d,%d,%d,%d,%d,%d,%d] wts=[%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]\n", _fs, std::sqrt(_fl), _hi[0],_hi[1],_hi[2],_hi[3],_hi[4],_hi[5],_hi[6],_hi[7], _hw[0],_hw[1],_hw[2],_hw[3],_hw[4],_hw[5],_hw[6],_hw[7]);
                        std::fflush(stderr);
                    }
                }
#endif
                if (pf_ok) {
                    bool sum_ok = false;
#if defined(STRATA_USE_HIP)
                    if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                        if (gm::sym_tp3_pf_moe_ar_gr_norm_enabled() &&
                            rows > gm::kSymTp3MaxRows && original_q4_gr_write &&
                            e->dx_ && e->d_ids_ && e->d_wts_ && e->fo_ && e->st_) {
                            if (auto* q4_pf = dynamic_cast<Qwen4*>(e)) {
                                const int nxt = index + 1;
                                if (!q4_pf->opt_.dump && !q4_pf->df2_ &&
                                    q4_pf->hc_ == 4 && q4_pf->n_embd_ == gm::kSymTp3MaxDim &&
                                    nxt < q4_pf->hi_ && nxt < int(q4_pf->blocks_.size()) &&
                                    !q4_pf->blocks_[size_t(nxt)].has_ple) {
                                    g_pending_pf_moe_ar_gr_norm = {};
                                    g_pending_pf_moe_ar_gr_norm.active = true;
                                    g_pending_pf_moe_ar_gr_norm.q4_gr_write_seen = false;
                                    g_pending_pf_moe_ar_gr_norm.eng = e;
                                    g_pending_pf_moe_ar_gr_norm.rank = tp3_eng->rank;
                                    g_pending_pf_moe_ar_gr_norm.d_buf = e->dx_;
                                    g_pending_pf_moe_ar_gr_norm.ids = e->d_ids_;
                                    g_pending_pf_moe_ar_gr_norm.wts = e->d_wts_;
                                    g_pending_pf_moe_ar_gr_norm.fo = e->fo_;
                                    g_pending_pf_moe_ar_gr_norm.n_embd = e->n_embd_;
                                    g_pending_pf_moe_ar_gr_norm.n_used = e->n_used_;
                                    g_pending_pf_moe_ar_gr_norm.rows = rows;
                                    g_pending_pf_moe_ar_gr_norm.stream = e->st_;
                                    g_pending_pf_moe_ar_gr_norm.layer = index;
                                    tp3_kl_probe_routed(tp3_eng->rank, index, "pending", e->dx_, e->d_ids_, e->d_wts_,
                                                        e->n_embd_, e->n_used_, rows, e->st_);
                                    return;
                                }
                            }
                        }
                        tp3_kl_probe_routed(tp3_eng->rank, index, "direct", e->dx_, e->d_ids_, e->d_wts_,
                                            e->n_embd_, e->n_used_, rows, e->st_);
                        const int pf_ar_idx = tp3_pp_prof_begin(tp3_eng->rank, kTp3ProfMoeAr, e->st_);
                        sum_ok = gm::sym_tp3_moe_sum_allreduce_f32(tp3_eng->rank, e->dx_, e->d_ids_, e->d_wts_, e->fo_,
                                                                   e->n_embd_, e->n_used_, rows, e->st_, index);
                        tp3_pp_prof_end(tp3_eng->rank, kTp3ProfMoeAr, pf_ar_idx, e->st_);
                        if (sum_ok) tp3_kl_probe_vec("ar_post", tp3_eng->rank, index, "plain_f32", e->fo_, rows, e->n_embd_, e->st_);
                    } else
#endif
                    if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                        sum_ok = gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng->rank, e->dx_, e->d_ids_, e->d_wts_, e->fo_,
                                                                   e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        moe_sum(e->dx_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                        sum_ok = true;
                    }
                    if (sum_ok) return;
                }
            }
        }
    }
#endif
    const auto model = family(e);
    if (model == Family::none || model == Family::lfm) return original_moe_rows(e, layer, index, rows);
    const PromptScope scope(e->st_, model);
    original_moe_rows(e, layer, index, rows);
}

#if !defined(STRATA_USE_HIP)
decltype(&gemm_iq_f16_grouped) original_f16_prefill;
decltype(&gemm_iq_i8_grouped) original_i8_prefill;
decltype(&native_mmvq_slots) original_slots;
#if defined(__MUSA_BUILD__)
decltype(&gemm_iq_i8_takes) original_i8_takes;

bool musa_i8_takes(int type, int k) {
    if (k <= 0) return false;
    if (type == 8) return k % 32 == 0;
    if (type == 12 || type == 13 || type == 14 ||
        type == 17 || type == 18 || type == 21 || type == 22)
        return k % 256 == 0;
    return original_i8_takes(type, k);
}

void musa_gemm_f32_seam(void* blas, const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows) {
    if (!gm::musa_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows))
        original_gemm_f32(blas, w, x, y, n_in, n_out, rows_per_x, rows);
}

void musa_gemv_f32_seam(const float* w, const float* x, float* y,
                        int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    if (!gm::musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream))
        original_musa_gemv_f32(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

void musa_gemv_pair_seam(int type, const void* w1, const void* w2, const float* x,
                         float* y1, float* y2, int n_in, int n_out1, int n_out2,
                         int rows, void* stream) {
    if (!gm::musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream))
        original_musa_gemv_pair(type, w1, w2, x, y1, y2, n_in, n_out1, n_out2, rows, stream);
}
#endif
#endif

#include "seams_musa_moe_host.inl"

#if !defined(STRATA_USE_HIP)
bool slots(int type, const MmvqSlots& a, int count, int k, int n, void* stream) {
    if (count < 2 || !gm::cuda_direct(type, a, count, k, n, stream)) return original_slots(type, a, count, k, n, stream);
    const Family owner = n == 2304 ? Family::inkling : (a.lanes ? Family::qwen4 : Family::sage);
    trace_launch(owner, 1, type, count);
    return true;
}

bool i8_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                const int32_t* bounds, int experts, int max_rows, const int32_t* ids, float* y, int64_t ld,
                void* stream, const int32_t* from, const int64_t* offsets) {
    const auto model = prompt_family(stream);
#if defined(__MUSA_BUILD__)
    // MUSA mp_21 routes supported INT8 prefill types directly to our hardware __dp4a kernel
    // and fails closed instead of falling back to upstream Ampere mma.sync kernels.
    if (gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                            stream, from, offsets)) {
        if (model != Family::none) trace_launch(model, 2, type, 0);
        return true;
    }
    return false;
#else
    if (model != Family::none && gm::cuda_prefill_i8(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld,
                                                     stream, from, offsets)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_i8_prefill(type, w, stride, n, k, x, rows, bounds, experts, max_rows, ids, y, ld, stream, from, offsets);
#endif
}

bool f16_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int ldx,
                 const int32_t* bounds, int experts, int max_rows, float* y, int ldy, void* stream) {
    const auto model = prompt_family(stream);
    if (model != Family::none && gm::cuda_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream)) {
        trace_launch(model, 2, type, 0);
        return true;
    }
    return original_f16_prefill(type, w, stride, n, k, x, ldx, bounds, experts, max_rows, y, ldy, stream);
}
#endif
void (*original_lin)(Engine*, const Dev&, const float*, float*, int, const void*, int, bool);
void (*original_lin_pair)(Engine*, const Dev&, const Dev&, const float*, float*, float*, int, const void*);

// Reuse the engine scratch for both cohort widths. Defer grouping until a
// product actually needs it, since some formats bypass the grouped kernels.
struct RouteCohort {
    Engine* engine;
    void* buffer;
    const int32_t* ids;
    bool group_consumer;
    bool ready = false;
    int quantized_width = 0;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const Layer* fused_layer = nullptr;
    int layer_index = 0;
    int assignments = 0;
    bool gate_up_fused = false;
#endif
#if !defined(STRATA_USE_HIP)
    Family model = Family::none;
#endif
};
thread_local RouteCohort* current_route;

#if defined(HERD_IMMA_REPACK_ENGINE)
// Wave F2: Per-layer pre-quantized CompactX(e->xn_) cache shared across
//   router_scores (lin_pair) -> moe_shared (shared_impl) -> moe_card (imma_u4_moe_decode).
// Poka-Yoke buffer isolation: lives exclusively in the top 128 KiB [ds_bytes - 128 KiB, ds_bytes)
// of Engine's 1 MiB resident decode_scratch, so sh_down / gr_finish / lin_raw running in
// [0, ds_bytes - 128 KiB) can NEVER overwrite it even for multi-row B=2/4/8 decode.
constexpr size_t kMoeXnCacheBytes = size_t(128) << 10;
constexpr size_t kMoeSlotBarBytes = 1024u; // 16 x 16 uint32 cache-line-aligned slots (O-05 16-bx Last-Arriver barrier)

inline size_t imma_work_scratch_bytes(size_t ds_bytes) noexcept {
    return (ds_bytes > kMoeXnCacheBytes) ? (ds_bytes - kMoeXnCacheBytes) : ds_bytes;
}

inline uint32_t* imma_moe_slot_bar_in_scratch(void* ds, size_t ds_bytes) noexcept {
    if (!ds || ds_bytes < kMoeXnCacheBytes) return nullptr;
    return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeSlotBarBytes));
}

struct MoePreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool valid = false;
    int sh_gate_done_layer = -1;
    int sh_gu_done_layer = -1;
    const float* sh_h_buf = nullptr;
    int routed_done_layer = -1;
    int routed_parity_rank = -2;
#if defined(STRATA_USE_HIP)
    const gm::RocmRouteSlot* plan = nullptr;
    const void* plan_stream = nullptr;
    const int32_t* plan_ids = nullptr;
#endif
};

thread_local MoePreQuantXn g_moe_xn_cache{};

#if defined(STRATA_USE_HIP)
// The R4 CompactX ends after the aligned code, scale and sum arrays. Both
// projections finish reading the plan before this stream reuses the X slot.
gm::RocmRouteSlot* rocm_route_plan_slot(void* xn_slot) noexcept {
    const size_t off = gm::imma_compact_x_bytes(2048, 4);
    if (!xn_slot || (reinterpret_cast<uintptr_t>(xn_slot) & 15u) ||
        off + 32 * sizeof(gm::RocmRouteSlot) > kMoeXnCacheBytes - kMoeSlotBarBytes) return nullptr;
    return reinterpret_cast<gm::RocmRouteSlot*>(static_cast<uint8_t*>(xn_slot) + off);
}

bool rocm_route_r4(const Qwen4* e, const gm::SymTp3EngineInfo* tp, int il, int rows) noexcept {
    if (rows != 4 || !tp || !tp->geom.valid || tp->engine != e || tp->stream != e->st_ ||
        il < 0 || il >= e->n_layer_ || e->df2_ || e->prefetch_k_ > 0 ||
        e->n_embd_ != 2048 || e->n_ff_exp_ != 512 || e->n_expert_ != 256 || e->n_used_ != 8 ||
        e->n_ff_shexp_ != 256 || !e->rows_of_ || e->n_rows_of_ != 4) return false;
    const auto* r = e->rows_of_;
    return r[0].snap && r[2].snap && r[0].snap != r[2].snap && !r[1].snap && !r[3].snap &&
           r[0].seq != r[2].seq && r[0].seq == r[1].seq && r[2].seq == r[3].seq &&
           r[0].pos + 1 == r[1].pos && r[2].pos + 1 == r[3].pos;
}

const gm::RocmRouteSlot* take_rocm_route_plan(MoePreQuantXn& cache, const Engine* e, int il, int rows,
                                              int parity, const gm::ImmaU4ExpertLayer& weights,
                                              void* ds, size_t ds_bytes) noexcept {
    const auto* plan = cache.plan;
    cache.plan = nullptr;
    if (!plan || !cache.valid || cache.eng != e || cache.plan_stream != e->st_ || cache.plan_ids != e->d_ids_ ||
        cache.xn != e->xn_ || cache.routed_done_layer != il || cache.routed_parity_rank != parity ||
        cache.rows != rows || rows != 4 || e->n_used_ != 8 || weights.engine_key != e || weights.is_u3 ||
        weights.n_embd != 2048 || weights.n_ff != 512 || weights.n_expert != 256 ||
        !ds || ds_bytes < kMoeXnCacheBytes || cache.cx.n_in != 2048 || cache.cx.rows != rows) return nullptr;
    auto* slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
    return cache.cx.x_u32 == static_cast<void*>(slot) && plan == rocm_route_plan_slot(slot) ? plan : nullptr;
}
#endif

// Wave F4: Defer U4 Shared Expert (gate+up+swiglu + down) from shared_impl into the immediately
// following moe_card so it executes as extra assignment(s) [rr .. rr + n - 1] inside the SAME
// 2 MoE launches (eliminates 80 Graph nodes for B=1..8 with zero extra VRAM via idle e->g_!).
struct DeferredSharedExpert {
    const Engine* eng = nullptr;
    int layer = -1;
    int rows = 0;
    gm::ImmaU4SharedAppend app{};
    bool valid = false;
};

thread_local DeferredSharedExpert g_deferred_shared{};

// Wave F4: Defer previous-layer q4_moe_combine_gr_write into next-layer q4_gr_read_musa
// (fusing MoE combine + residual write + next-layer GR RMSNorm + 4-stream CompactX quant into 1 launch!).
struct PendingMoeCombine {
    float* r = nullptr;
    const float* fo = nullptr;
    const float* sg = nullptr;
    const float* d = nullptr;
    const float* w = nullptr;
    const float* inject = nullptr;
    int n_embd = 0;
    int n_used = 0;
    int hc = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
    const int32_t* ids = nullptr;
    int tp2_rank = -1;
    int tp3_rank = -1;
    bool tp3_run_shared = true;

    // Local GR cannot reduce rank partials or mask non-owned expert slots.
    bool can_fuse_local_gr(const float* residual, int count, int dim, int channels, const void* st) const noexcept {
        return valid && tp2_rank < 0 && tp3_rank < 0 && r == residual && rows == count &&
               n_embd == dim && hc == channels && stream == st;
    }
};

struct MoeCombineAlreadyDone {
    const Engine* eng = nullptr;
    const float* r = nullptr;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMoeCombine g_pending_moe_combine{};
thread_local MoeCombineAlreadyDone g_moe_combine_already_done{};
thread_local bool g_allow_defer_moe_combine = false;
thread_local bool g_allow_defer_tp2_moe_ar = false;

// If the next GR can consume the expert outputs, it already owns combine.
// Otherwise commit the residual in DOWN before it leaves this stage.
// The zerosync combine kernel hard-asserts Rows==1||2; never widen the moe_card
// gate past rows==2 (seams.cpp can_down_combine).


// Wave G3: Defer QSA q4_mul_sigmoid_q8_1 into the immediately following U4 attn_output lin_raw
// (fuses 16x256 mul_sigmoid + 32x256 attn_output into ONE 32x512T Split-K=2 launch, zero q8_ traffic!).
struct PendingMulSigmoid {
    const float* att = nullptr;
    const float* qg = nullptr;
    void* q8 = nullptr;
    int head_dim = 0;
    int n_head = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingMulSigmoid g_pending_mulsig{};
thread_local bool g_allow_defer_mulsig = false;

// Wave X4-A: Zero-alloc Per-Head 128-element compact U8 handoff from GDN/QSA to immediately
// following U4 `wo` lin_raw (reuses e->q8_, skips fast_quant(4096) & FP32 att_/gated_ write).
struct PendingPerHead128 {
    const void* expected_x = nullptr;
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingPerHead128 g_pending_ph128{};

inline void clear_pending_ph128() noexcept {
    g_pending_ph128 = {};
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
// Wave X11-A: Zero-cold-record 4-Byte d_parity 2-bank state ping-pong for packed_tiktok (B=4/8).
extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_dparity_ready() noexcept;

inline bool musa_leapquant_dparity_ready() noexcept {
    using ReadyFn = bool (*)() noexcept;
    static const ReadyFn cached_fn = []() noexcept -> ReadyFn {
        if (herd_leapquant_qwen4_dparity_ready != nullptr) return &herd_leapquant_qwen4_dparity_ready;
        return reinterpret_cast<ReadyFn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_dparity_ready"));
    }();
    const ReadyFn fn =
        (herd_leapquant_qwen4_dparity_ready != nullptr) ? &herd_leapquant_qwen4_dparity_ready : cached_fn;
    return (fn != nullptr) && fn();
}

#if defined(__MUSA_BUILD__)
struct PackedDParityState {
    const void* engine = nullptr;
    const uint8_t* d_parity = nullptr;
    bool active = false;
};

thread_local PackedDParityState g_packed_dparity{};

struct PackedDParityGuard {
    PackedDParityState prev{};
    bool armed = false;
    PackedDParityGuard(const void* engine, const uint8_t* d_parity) noexcept {
        if (engine != nullptr && d_parity != nullptr) {
            prev = g_packed_dparity;
            g_packed_dparity = PackedDParityState{engine, d_parity, true};
            armed = true;
        }
    }
    ~PackedDParityGuard() {
        if (armed) {
            g_packed_dparity = prev;
        }
    }
    PackedDParityGuard(const PackedDParityGuard&) = delete;
    PackedDParityGuard& operator=(const PackedDParityGuard&) = delete;
};
#endif
#endif

// Wave M10-S2C: Defer MTP q4_mtp_eh_concat into the immediately following U8 d_proj lin_raw
// (fuses eh_concat + fast_quant(4096) into ONE 64 B-SMEM launch, eliminating 128 KiB gr_xn_ traffic!).
struct PendingEhConcat {
    const float* e = nullptr;
    const float* h = nullptr;
    const float* w_enorm = nullptr;
    const float* w_hnorm = nullptr;
    float* eh_in = nullptr;
    int n_embd = 0;
    int hc = 0;
    int rows = 0;
    float eps = 0.0f;
    void* stream = nullptr;
    bool valid = false;
};

thread_local PendingEhConcat g_pending_eh_concat{};

inline void flush_pending_eh_concat() {
    if (!g_pending_eh_concat.valid) return;
    const auto p = g_pending_eh_concat;
    g_pending_eh_concat = {};
    original_q4_mtp_eh_concat(p.e, p.h, p.w_enorm, p.w_hnorm, p.eh_in, p.n_embd, p.hc, p.rows, p.eps, p.stream);
}

inline void flush_pending_mulsig() {
    if (!g_pending_mulsig.valid) return;
    const auto p = g_pending_mulsig;
    g_pending_mulsig = {};
    if (!gm::q4_mul_sigmoid_q8_1_musa(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream)) {
        original_q4_mul_sigmoid_q8_1(p.att, p.qg, p.q8, p.head_dim, p.n_head, p.rows, p.stream);
    }
}

inline void flush_pending_moe_combine() {
    g_moe_combine_already_done = {};
    if (!g_pending_moe_combine.valid) return;
    const auto p = g_pending_moe_combine;
    g_pending_moe_combine = {};
#if defined(STRATA_USE_HIP)
    if (p.tp3_rank >= 0) {
        if (!gm::sym_tp3_moe_combine_allreduce_gr_write(
                p.tp3_rank, p.tp3_run_shared, p.r, p.fo, p.sg, p.d, p.w, p.ids, p.inject,
                nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
            throw std::runtime_error("flush_pending_moe_combine: sym_tp3_moe_combine_allreduce_gr_write failed");
        }
        return;
    }
#endif
    if (p.tp2_rank >= 0) {
        if (!gm::sym_tp2_moe_combine_allreduce_gr_write(
                p.tp2_rank, p.r, p.fo, p.sg, p.d, p.w, p.ids, p.inject,
                nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
            throw std::runtime_error("flush_pending_moe_combine: sym_tp2_moe_combine_allreduce_gr_write failed");
        }
        return;
    }
    if (!gm::q4_moe_combine_gr_write_musa(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                          nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream)) {
        original_q4_moe_combine_gr_write(p.r, p.fo, p.sg, p.d, p.w, nullptr, nullptr, p.inject,
                                         nullptr, 0, p.n_embd, p.n_used, p.hc, p.rows, p.stream);
    }
}

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)
struct DeferMoeCombineGuard {
    bool prev_allow;
    bool prev_mulsig;
    explicit DeferMoeCombineGuard() noexcept
        : prev_allow(g_allow_defer_moe_combine), prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_moe_combine = false;
        g_allow_defer_mulsig = true;
    }
    ~DeferMoeCombineGuard() {
        clear_pending_ph128();
        flush_pending_eh_concat();
        flush_pending_mulsig();
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = prev_allow;
        g_allow_defer_mulsig = prev_mulsig;
    }
};
#endif

#if defined(STRATA_USE_HIP)
// Wave R13-D: Scoped HIP-only RAII guard enabling thread-local QSA mul_sigmoid deferral
// into U4 attn_output decode without altering g_allow_defer_moe_combine.
struct HipDeferMulsigGuard {
    bool prev_mulsig;
    explicit HipDeferMulsigGuard() noexcept : prev_mulsig(g_allow_defer_mulsig) {
        g_allow_defer_mulsig = true;
    }
    HipDeferMulsigGuard(const HipDeferMulsigGuard&) = delete;
    HipDeferMulsigGuard& operator=(const HipDeferMulsigGuard&) = delete;
    ~HipDeferMulsigGuard() noexcept(false) {
        g_allow_defer_mulsig = prev_mulsig;
        if (std::uncaught_exceptions()) {
            g_pending_mulsig = {};
            g_pending_moe_combine = {};
            g_moe_combine_already_done = {};
            return;
        }
        flush_pending_mulsig();
        flush_pending_moe_combine();
    }
};

struct HipDeferTp2MoeArGuard {
    bool prev_allow;
    explicit HipDeferTp2MoeArGuard() noexcept : prev_allow(g_allow_defer_tp2_moe_ar) {
        g_allow_defer_tp2_moe_ar = false;
    }
    HipDeferTp2MoeArGuard(const HipDeferTp2MoeArGuard&) = delete;
    HipDeferTp2MoeArGuard& operator=(const HipDeferTp2MoeArGuard&) = delete;
    ~HipDeferTp2MoeArGuard() noexcept(false) {
        g_allow_defer_tp2_moe_ar = prev_allow;
        if (std::uncaught_exceptions()) {
            g_pending_mulsig = {};
            g_pending_moe_combine = {};
            g_moe_combine_already_done = {};
            return;
        }
        flush_pending_moe_combine();
    }
};
#endif

// Wave G1: Skip rogue 20x/card PCIe D2H copy2_kernel(rl_, h_rl_, ..., xn_, h_x_, ...)
// inside whole-pass recordings when 100% of experts reside in VRAM (all_cached()).
void musa_moe_router(Engine* e, const Layer& L, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) {
        original_moe_router(e, L, n);
        return;
    }
#endif
    if (e && e->whole_rec_ && e->all_cached() && !dump_blocks_imma(e)) {
        e->router_scores(L, n);
        return;
    }
    original_moe_router(e, L, n);
}
#endif

bool moe_card(Engine* e, Layer& layer, int index, int rows,
              bool defer_active, int prev_il, int prev_pass, bool defer_cur) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
        imma_repack_active() &&
#endif
        e && rows >= 1 && rows * e->n_used_ <= e->card_rows() && e->all_cached() &&
        !e->bell_ && !e->card_far_ && !dump_blocks_imma(e) &&
        e->d_slots_ && e->d_ids_ && e->d_wts_ && e->xn_ && e->h_ && e->d_) {
        if (const auto* u4e = gm::imma_lookup_u4_experts(e, index)) {
            ensure_musa_d_slots(e);
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const bool is_qwen4 = (dynamic_cast<Qwen4*>(e) != nullptr);
            const auto* tp2_eng_mc = gm::sym_tp2_lookup_engine(e);
#if defined(STRATA_USE_HIP)
            const auto* tp3_eng_mc = gm::sym_tp3_lookup_engine(e);
            const bool split_parity_active = (tp2_eng_mc != nullptr || tp3_eng_mc != nullptr);
            const int exp_rem_mc = tp3_eng_mc ? tp3_eng_mc->geom.expert_rem : -1;
            const int parity_rank_mc = tp3_eng_mc ? ((gm::kSymTp3World << 4) | exp_rem_mc)
                                                  : (tp2_eng_mc ? tp2_eng_mc->rank : -1);
#else
            const bool split_parity_active = (tp2_eng_mc != nullptr);
            const int parity_rank_mc = tp2_eng_mc ? tp2_eng_mc->rank : -1;
#endif
            const bool already_routed =
                g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                g_moe_xn_cache.rows == rows &&
                g_moe_xn_cache.routed_done_layer == index &&
                g_moe_xn_cache.routed_parity_rank == parity_rank_mc;
            const bool can_inline_route =
                !already_routed &&
#if defined(STRATA_USE_HIP)
                (!tp3_eng_mc) &&
#endif
                (!split_parity_active || (rows == 1 && !u4e->is_u3)) &&
                ds && ds_bytes >= (size_t(1) << 20) && is_qwen4 &&
                e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 &&
                u4e->n_embd == 2048 && u4e->n_ff == 512 && e->rl_ != nullptr;
            bool routed_ok = already_routed || can_inline_route;
            if (!routed_ok && ds && ds_bytes >= (size_t(1) << 20)) {
                if (e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256 && is_qwen4) {
                    routed_ok = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_,
#if defined(STRATA_USE_HIP)
                                                    tp3_eng_mc ? -1 : (tp2_eng_mc ? tp2_eng_mc->rank : -1));
                    if (routed_ok && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
                    }
#else
                                                    tp2_eng_mc ? tp2_eng_mc->rank : -1);
#endif
                }
                if (!routed_ok) {
                    routed_ok = e->route_card(index, rows, e->d_ids_, e->d_wts_);
                    if (routed_ok && tp2_eng_mc) {
                        (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                            tp2_eng_mc->rank, e->st_);
#if defined(STRATA_USE_HIP)
                    } else if (routed_ok && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
#endif
                    }
                }
            }
            if (routed_ok) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const size_t half = work_bytes / 2u;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + half;
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                const gm::ImmaU4SharedAppend* sh_app =
                    (g_deferred_shared.valid && g_deferred_shared.eng == e &&
                     g_deferred_shared.layer == index && g_deferred_shared.rows == rows)
                        ? &g_deferred_shared.app
                        : nullptr;
                const gm::ImmaU4InlineRoute inl_rt{e->rl_, e->n_expert_, e->d_ids_, e->d_wts_, parity_rank_mc};
                // A combined DOWN writes all four HC streams, not the per-expert scratch.
                auto* q4_dc = dynamic_cast<Qwen4*>(e);
                const bool has_df2_tap =
                    (q4_dc && q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     index >= 0 && index < int(q4_dc->df2_tap_slot_.size()) &&
                     q4_dc->df2_tap_slot_[size_t(index)] >= 0);
                const bool can_down_combine =
                    !split_parity_active && !g_allow_defer_moe_combine && q4_dc &&
                    (rows == 1 || rows == 2) && sh_app != nullptr &&
                    q4_dc->n_embd_ == 2048 && q4_dc->hc_ == 4 && e->n_used_ == 8 &&
                    e->moe_sum_later(rows) && !e->opt_.dump && (::herd::env_str("HERD_MUSA_LAYER_DUMP_POS") == nullptr) && !has_df2_tap &&
                    q4_dc->r_ && q4_dc->sg_ && e->d_wts_ && q4_dc->gr_inj_ffn_;
                const gm::ImmaU4DownCombine dc_desc =
                    can_down_combine
                        ? gm::ImmaU4DownCombine{q4_dc->r_, q4_dc->sg_, e->d_wts_, q4_dc->gr_inj_ffn_,
                                                q4_dc->hc_}
                        : gm::ImmaU4DownCombine{};
                bool down_combined = false;
                const void* const* layer_slots = musa_layer_slots(e, index);
#if defined(STRATA_USE_HIP)
                const auto* plan = g_moe_xn_cache.plan && tp3_eng_mc && already_routed && pq
                    ? take_rocm_route_plan(g_moe_xn_cache, e, index, rows, parity_rank_mc, *u4e, ds, ds_bytes)
                    : nullptr;
#endif
                bool ok = layer_slots != nullptr && gm::imma_u4_moe_decode(
                    *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                    x_sc, half, h_sc, work_bytes - half,
                    rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app,
                    can_inline_route ? &inl_rt : nullptr,
                    can_down_combine ? &dc_desc : nullptr, &down_combined
#if defined(STRATA_USE_HIP)
                    , plan
#endif
                );
                if (!ok && layer_slots && can_inline_route) {
                    // Fail-closed fallback: run standalone route before retry or upstream fallback.
                    bool rt_fb = gm::musa_route_top8(e->rl_, e->n_expert_, rows, e->d_ids_, e->d_wts_, e->st_,
#if defined(STRATA_USE_HIP)
                                                     tp3_eng_mc ? -1 : parity_rank_mc);
                    if (rt_fb && tp3_eng_mc) {
                        (void)gm::sym_tp3_filter_experts_mod3(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                              exp_rem_mc, e->st_);
                    }
#else
                                                     parity_rank_mc);
#endif
                    if (!rt_fb) {
                        rt_fb = e->route_card(index, rows, e->d_ids_, e->d_wts_);
                        if (rt_fb && tp2_eng_mc) {
                            (void)gm::sym_tp2_filter_parity_ids(e->d_ids_, e->d_wts_, rows * e->n_used_,
                                                                tp2_eng_mc->rank, e->st_);
                        }
                    }
                    if (rt_fb) {
                        down_combined = false;
                        ok = gm::imma_u4_moe_decode(
                            *u4e, layer_slots, e->d_ids_, e->xn_, e->h_, e->d_,
                            x_sc, half, h_sc, work_bytes - half,
                            rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_, pq, sh_app, nullptr,
                            can_down_combine ? &dc_desc : nullptr, &down_combined);
                    }
                }
                const gm::ImmaCompactX pq_snapshot = pq ? *pq : gm::ImmaCompactX{};
                g_moe_xn_cache = {};
                if (sh_app && !ok) {
                    // Fail-closed fallback: materialize deferred shared expert if combined launch declined.
                    const auto sa = *sh_app;
                    g_deferred_shared = {};
                    if (!sa.gu_already_done) {
                        gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                          rows, sa.clamp_limit, ds, work_bytes, e->st_,
                                                          sa.gate_scale, sa.up_scale, pq ? &pq_snapshot : nullptr);
                    }
                    gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, rows, e->st_,
                                             ds, work_bytes, nullptr, sa.down_scale);
                } else {
                    g_deferred_shared = {};
                }
                if (ok) {
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
#if defined(STRATA_USE_HIP)
                    const bool _mb_on = (rows == 4 && tp3_eng_mc && tp3_eng_mc->rank == 0 && ::herd::env_flag_01("HERD_ROCM_TP3_VERIFY_PROF", false));
                    static int _mb_dc = 0, _mb_sl = 0, _mb_mc = 0, _mb_tot = 0, _mb_beat = 0;
                    if (_mb_on) {
                        if (down_combined) ++_mb_dc;
                        else if (e->moe_sum_later(rows)) ++_mb_sl;
                        else ++_mb_mc;
                        if (++_mb_tot == 40) {
                            if (_mb_beat < 3) { std::fprintf(stderr, "[moe-br] beat=%d rows=%d down_combined=%d moe_sum_later=%d tp3_eng_mc=%d\n", _mb_beat, rows, _mb_dc, _mb_sl, _mb_mc); std::fflush(stderr); }
                            _mb_dc = _mb_sl = _mb_mc = _mb_tot = 0; ++_mb_beat;
                        }
                    }
#endif
                    if (down_combined) {
                        g_moe_combine_already_done = {e, q4_dc->r_, rows, e->st_, true};
                        e->moe_left_ = true;
                    } else if (e->moe_sum_later(rows)) {
                        g_moe_combine_already_done = {};
                        e->moe_left_ = true;
#if defined(STRATA_USE_HIP)
                    } else if (tp3_eng_mc) {
                        g_moe_combine_already_done = {};
                        const int pf_mc_idx = tp3_pp_prof_begin(tp3_eng_mc->rank, kTp3ProfMoeAr, e->st_);
                        (void)gm::sym_tp3_moe_sum_allreduce_f32(tp3_eng_mc->rank, e->d_, e->d_ids_, e->d_wts_,
                                                                e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                        tp3_pp_prof_end(tp3_eng_mc->rank, kTp3ProfMoeAr, pf_mc_idx, e->st_);
#endif
                    } else if (tp2_eng_mc) {
                        g_moe_combine_already_done = {};
                        (void)gm::sym_tp2_moe_sum_allreduce_f32(tp2_eng_mc->rank, e->d_, e->d_ids_, e->d_wts_,
                                                                e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    } else {
                        g_moe_combine_already_done = {};
                        moe_sum(e->d_, e->d_wts_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
                    }
                    return true;
                }
            }
        }
    }
    if (g_deferred_shared.valid) {
        const auto sa = g_deferred_shared.app;
        const int sr = g_deferred_shared.rows;
        g_deferred_shared = {};
        size_t ds_bytes = 0;
        void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
        if (ds && sa.w_down && (sa.gu_already_done || (sa.w_gate && sa.w_up))) {
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            if (!sa.gu_already_done) {
                gm::imma_u4_shared_gate_up_swiglu(*sa.w_gate, *sa.w_up, e->xn_, nullptr, sa.sh_h_buf,
                                                  sr, sa.clamp_limit, ds, work_bytes, e->st_,
                                                  sa.gate_scale, sa.up_scale, nullptr);
            }
            gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, sr, e->st_,
                                     ds, work_bytes, nullptr, sa.down_scale);
        }
    }
#endif
    const int count = rows * e->n_used_;
#if !defined(STRATA_USE_HIP)
    const auto model = family(e);
    if (model == Family::none)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
#endif
#if defined(__MUSA_BUILD__)
    // On MTT S80 (warpSize=128), rows==1 in upstream bx=32 wastes 75% of SIMD lanes;
    // route singleton decode through 128-lane fused gate/up and tiled expert kernels.
    const bool native_scalar = false;
#elif defined(STRATA_USE_HIP)
    const bool native_scalar = rows == 1;
#else
    const bool native_scalar = rows == 1;
#endif
    if (native_scalar || rows < 1 || rows > gm::max_rows || count > gm::max_assignments)
        return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
    // A one-row route cannot reuse weights between token rows. Keep its
    // native reduction and avoid building an empty-reuse expert grouping.
#if defined(__MUSA_BUILD__)
    void* buffer = count >= 2 ? e->d_grp_ : nullptr;
#else
    void* buffer = rows >= 2 && count >= 2 ? e->d_grp_ : nullptr;
#endif
    const bool group_consumer = buffer &&
        (gm::routed_supported(layer.gu_type, e->n_embd_, (layer.mixed() ? 1 : 2) * e->n_ff_exp_, e->n_used_, count) ||
         (layer.mixed() && gm::routed_supported(layer.u_type, e->n_embd_, e->n_ff_exp_, e->n_used_, count)) ||
         gm::routed_supported(layer.d_type, e->n_ff_exp_, e->n_embd_, 1, count));
    RouteCohort current{e, buffer, e->d_ids_, group_consumer};
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool allow_fused = !e->lane_slots_ || dynamic_cast<Qwen4*>(e) != nullptr;
    if (e->n_used_ == 8 && allow_fused && !(e->situ_beta_ > 0) && !e->gelu_ &&
        (layer.mixed() ? gm::mixed_gate_up_supported(layer.gu_type, layer.u_type, e->n_embd_, e->n_ff_exp_, count) :
                        gm::routed_gate_up_supported(layer.gu_type, e->n_embd_, e->n_ff_exp_, count))) {
        current.fused_layer = &layer;
        current.layer_index = index;
        current.assignments = count;
    }
#endif
#if !defined(STRATA_USE_HIP)
    current.model = model;
#endif
    struct Restore {
        RouteCohort* previous;
        ~Restore() { current_route = previous; }
    } restore{current_route};
    current_route = &current;
    return original_moe(e, layer, index, rows, defer_active, prev_il, prev_pass, defer_cur);
}

bool route_card(Qwen35* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ <= 128 || e->n_expert_ > 256 ||
        (e->block_pass_ && e->coreset_ > 0.0f))
        return original_route_card(e, il, rows, ids, weights);
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    // Qwen4 has the same normalized softmax here, but no Sage coreset.
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ < 128 || e->n_expert_ > 256) {
#if defined(HERD_IMMA_REPACK_ENGINE)
        if (
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
            imma_repack_active() &&
#endif
            e && e->n_used_ == 8 && e->n_expert_ >= 8 && e->n_expert_ <= 256) {
#if defined(STRATA_USE_HIP)
            if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                if (gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_, -1)) {
                    (void)gm::sym_tp3_filter_experts_mod3(ids, weights, rows * e->n_used_, tp3_eng->geom.expert_rem, e->st_);
                    return true;
                }
            }
#endif
            const auto* tp2_eng = gm::sym_tp2_lookup_engine(e);
            if (gm::musa_route_top8(e->rl_, e->n_expert_, rows, ids, weights, e->st_,
                                    tp2_eng ? tp2_eng->rank : -1)) {
                return true;
            }
        }
#endif
        const bool ok = original_q4_route_card(e, il, rows, ids, weights);
#if defined(HERD_IMMA_REPACK_ENGINE)
        if (ok) {
#if defined(STRATA_USE_HIP)
            if (const auto* tp3_eng = gm::sym_tp3_lookup_engine(e)) {
                (void)gm::sym_tp3_filter_experts_mod3(ids, weights, rows * e->n_used_, tp3_eng->geom.expert_rem, e->st_);
            } else
#endif
            if (const auto* tp2_eng = gm::sym_tp2_lookup_engine(e)) {
                (void)gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, tp2_eng->rank, e->st_);
            }
        }
#endif
        return ok;
    }
    gm::route_groups(e->rl_, e->n_expert_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

bool ink_route_card(Inkling2* e, int il, int rows, int32_t* ids, float* weights) {
    auto* c = current_route;
    if (!c || c->engine != e || !c->group_consumer || c->ids != ids ||
        e->n_used_ != 8 || e->n_expert_ != 128)
        return original_ink_route_card(e, il, rows, ids, weights);
    const auto& b = e->blocks_[il].probs_b_dev;
    // A RouteCohort is at most 16 rows, below Inkling's prompt threshold of 32.
    const float* bias = e->cache_b_ ? e->cache_b_ + size_t(il) * e->n_expert_ :
                      static_cast<const float*>(b.p);
    gm::route_sigmoid_groups(e->rl_, bias, e->w_scale_, rows, ids, weights, c->buffer, e->st_);
    c->ready = true;
    return true;
}

void swiglu_rows(const float* gate_up, float* out, int width, int count, float limit,
                 void* stream, const ExpertScales* scales) {
    auto* c = current_route;
    if (!c ||
#if !defined(STRATA_USE_HIP)
        !c->ready || (c->model != Family::inkling && c->model != Family::sage && c->model != Family::qwen4) ||
#endif
        gate_up != c->engine->g_ || out != c->engine->h_ || stream != c->engine->st_ ||
        width != c->engine->n_ff_exp_ || width % 32 || (scales && (scales->gate || scales->up) && !scales->ids)) {
        original_swiglu_rows(gate_up, out, width, count, limit, stream, scales);
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    // The audited fused gate/up producer has already written Q8_1.
    if (c->gate_up_fused) c->gate_up_fused = false;
    else
#endif
        gm::routed_swiglu_q8(gate_up, out, c->engine->q8_, width, count, limit,
                            scales ? *scales : ExpertScales{}, stream);
    c->quantized_width = width * count;
}

#if !defined(STRATA_GPU_METAL)
void swiglu_q8_rows(const float* gate_up, void* q8, int width, int count, float limit,
                    void* stream, const ExpertScales* scales) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    auto* c = current_route;
    if (c && c->gate_up_fused && gate_up == c->engine->g_ && q8 == c->engine->q8_ &&
        stream == c->engine->st_ && width == c->engine->n_ff_exp_) {
        c->gate_up_fused = false;
        return;
    }
#endif
    original_swiglu_q8_rows(gate_up, q8, width, count, limit, stream, scales);
}
#endif

void quantize(const float* x, void* q, int width, int cols, void* stream) {
    auto* c = current_route;
    // In the pinned moe_card, the only other operation between these calls
    // changes routing weights, not the activation or Q8 scratch.
    if (c && c->quantized_width && c->quantized_width == width && x == c->engine->h_ && q == c->engine->q8_ &&
        cols == 1 && stream == c->engine->st_) {
        c->quantized_width = 0;
        return;
    }
#if defined(__MUSA_BUILD__)
    g_musa_last_q8_1_src = {q, x, width, cols, stream};
    if (gm::quantize_q8_1_musa(x, q, width, cols, stream)) return;
#endif
    original_quantize(x, q, width, cols, stream);
}

#if defined(__MUSA_BUILD__)
void musa_native_mmvq(int type, const void* w, const void* xq, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    const auto* u4_full = gm::imma_lookup_u4_dense(w);
    const bool u3_shape = u4_full != nullptr && u4_full->is_u3 && u4_full->n_in == 2048 &&
                          n_in == 2048 && n_out > 0 && n_out <= u4_full->n_out &&
                          (n_out % 64) == 0 && u4_full->asym_group == 0;
    const bool u3_shape_full = u3_shape && n_out == u4_full->n_out &&
                               u4_full->scales_off == gm::imma_u3_meta_off(2048, u4_full->n_out_padded > 0 ? u4_full->n_out_padded : u4_full->n_out);
    const bool u3_shape_slice = u3_shape && n_out < u4_full->n_out &&
                                u4_full->n_out_padded == u4_full->n_out &&
                                u4_full->scales_off == gm::imma_u3_meta_off(2048, u4_full->n_out);
    gm::ImmaU4DenseMeta u4_slice_storage{};
    const gm::ImmaU4DenseMeta* u4 = nullptr;
    if (u3_shape_full) {
        u4 = u4_full;
    } else if (u3_shape_slice) {
        u4_slice_storage = *u4_full;
        u4_slice_storage.n_out = n_out;
        u4_slice_storage.n_out_padded = n_out;
        u4 = &u4_slice_storage;
    }
    if (u3_shape && !u4) {
        std::fprintf(stderr, "[herd-df2] FATAL: refusing U3 head rows=%d for full rows=%d padded=%d meta_off=%zu expected=%zu\n",
                     n_out, u4_full->n_out, u4_full->n_out_padded, u4_full->scales_off,
                     gm::imma_u3_meta_off(2048, u4_full->n_out_padded > 0 ? u4_full->n_out_padded : u4_full->n_out));
        std::abort();
    }
    if (u4 && ncols >= 1 && ncols <= 32 && xq && y && stream) {
        const size_t q8_bytes = strata::kernels::native_q8_1_bytes(n_in, ncols);
        const float* src_x =
            (g_musa_last_q8_1_src.q == xq && g_musa_last_q8_1_src.width == n_in &&
             g_musa_last_q8_1_src.cols == ncols && g_musa_last_q8_1_src.stream == stream)
                ? g_musa_last_q8_1_src.x
                : nullptr;
        if (src_x && gm::imma_u4_dense_decode(*u4, src_x, y, ncols, stream,
                                              const_cast<void*>(xq), q8_bytes, nullptr, 1.0f)) {
            return;
        }
        // Fail-closed Poka-Yoke: never pass U3_g256-repacked bytes into raw GGUF native_mmvq.
        static void* fb_scratch[8] = {};
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if (dev >= 0 && dev < 8) {
            constexpr size_t kFbBytes = 65536u;
            if (!fb_scratch[dev]) (void)cudaMalloc(&fb_scratch[dev], kFbBytes);
            if (fb_scratch[dev] &&
                gm::imma_u4_dense_decode(*u4, nullptr, y, ncols, stream, fb_scratch[dev], kFbBytes, xq, 1.0f)) {
                return;
            }
        }
    }
    original_native_mmvq(type, w, xq, y, n_in, n_out, ncols, stream);
}
#endif

#if defined(STRATA_USE_HIP)
void fp32(const float* w, const float* x, float* y, int k, int n, int per, int rows, void* stream) {
    if (k == gm::fp32_k && per == n && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(w, x, y, n, rows, stream);
    else original_fp32(w, x, y, k, n, per, rows, stream);
}

void fp32_pair(int type, const void* w, const void* w2, const float* x, float* y, float* y2,
               int k, int n, int n2, int rows, void* stream) {
    if (type == 0 && k == gm::fp32_k && rows >= 1 && rows <= gm::max_rows)
        gm::fp32(static_cast<const float*>(w), x, y, n, rows, stream, static_cast<const float*>(w2), y2, n2);
    else original_fp32_pair(type, w, w2, x, y, y2, k, n, n2, rows, stream);
}

#endif

void make_groups(const int32_t* ids, int count, void* scratch, void* stream) {
    const auto* c = current_route;
#if !defined(STRATA_USE_HIP)
    if (!c || !c->group_consumer || c->ids != ids || c->buffer != scratch)
        original_group(ids, count, scratch, stream);
#else
    if (c && c->ids == ids && c->buffer == scratch) return;
    if (scratch && ids && stream && count >= 2 && count <= gm::max_assignments)
        gm::group(ids, count, scratch, stream);
#endif
}

bool routed(int type, const MmvqIds& a, int count, int k, int n, void* stream) {
    const auto fallback = [&] {
#if !defined(STRATA_USE_HIP)
        // CUDA's IdsGroups has a different layout from our Groups and a
        // previous supported call may have overwritten the shared buffer.
        if (current_route && current_route->group_consumer && a.group_buf &&
            current_route->ids == a.ids && current_route->buffer == a.group_buf) {
            MmvqIds plain = a;
            plain.group_buf = nullptr;
            plain.group_ready = false;
            return original_ids(type, plain, count, k, n, stream);
        }
#endif
        return original_ids(type, a, count, k, n, stream);
    };
#if !defined(STRATA_USE_HIP)
    // The CUDA grouping ABI is private to the audited moe_card scope.
    if (!current_route) return original_ids(type, a, count, k, n, stream);
#endif
    if (!gm::routed_supported(type, k, n, a.x_every, count) || count < 2 || count > gm::max_assignments || n <= 0 || k <= 0 ||
#if defined(STRATA_USE_HIP)
        k % 256 ||
#endif
        a.x_every < 1 || a.x_stride % 36 || !a.table || !a.ids || !a.x || !a.y || !stream)
        return fallback();
    auto* cohort = current_route && current_route->ids == a.ids ? current_route : nullptr;
#if !defined(STRATA_USE_HIP)
    if (!cohort || !cohort->group_consumer || (a.group_buf && a.group_buf != cohort->buffer)) return fallback();
#endif
    void* buffer = a.group_buf ? a.group_buf : cohort ? cohort->buffer : nullptr;
    if (cohort && cohort->buffer != buffer) cohort = nullptr;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const auto* layer = cohort ? cohort->fused_layer : nullptr;
    auto* e = cohort ? cohort->engine : nullptr;
    const bool gate_up = layer && count == cohort->assignments && (buffer || count == 8) &&
        stream == e->st_ && a.x == e->xq_ && a.x_every == 8 &&
        a.x_stride == native_q8_1_bytes(e->n_embd_) && k == e->n_embd_ && a.y_stride == size_t(2 * e->n_ff_exp_);
    // The pinned mixed path calls gate then up with the same expert table.
    // A fused gate launch already consumed both matrices from that table.
    if (gate_up && cohort->gate_up_fused && layer->mixed() && a.y == e->g_ + e->n_ff_exp_ &&
        a.offset == layer->gu_bytes && n == e->n_ff_exp_ && int(layer->u_type) == type) return true;
    const bool fused = gate_up && a.y == e->g_ && a.offset == 0 && int(layer->gu_type) == type &&
        n == (layer->mixed() ? e->n_ff_exp_ : 2 * e->n_ff_exp_);
    if (!buffer && !fused) return fallback();
#else
    if (!buffer) return fallback();
#endif
    MmvqIds grouped = a;
    grouped.group_buf = buffer;
    if (buffer && !(cohort ? cohort->ready : a.group_ready)) {
        gm::group(a.ids, count, buffer, stream);
        if (cohort) cohort->ready = true;
    }
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (fused) {
        const auto scales = e->expert_scales(*layer, a.ids);
        const float limit = e->clamp_exp_[cohort->layer_index];
        if (layer->mixed())
            gm::mixed_gate_up_q8(type, layer->u_type, grouped, count, e->n_ff_exp_, layer->gu_bytes,
                                  e->q8_, limit, scales.gate, scales.up, stream);
        else
            gm::routed_gate_up_q8(type, grouped, count, e->n_ff_exp_, e->q8_, limit, scales.gate, scales.up, stream);
        cohort->gate_up_fused = true;
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 1, type, count);
#else
        trace_launch(cohort->model, 0, type, count);
#endif
        return true;
    }
#endif
    if (!gm::routed(type, grouped, count, k, n, stream)) return fallback();
#if !defined(STRATA_USE_HIP)
    trace_launch(cohort->model, 0, type, count);
#else
    trace_launch_hip(cohort ? family(cohort->engine) : Family::none, 0, type, count);
#endif
    return true;
}

bool dense_ok(const void* w, int k, int n, int rows) {
    return w && n > 0 && k > 0 && k % 32 == 0 &&
#if defined(__MUSA_BUILD__)
           rows >= 1 &&
#else
           rows >= 2 &&
#endif
           rows <= gm::max_rows &&
           native_mmvq_multi_exact() && !native_q8_0_packed_lookup(w, nullptr, nullptr, nullptr, nullptr);
}

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream) {
    if (x && y && stream && dense_ok(w, k, n, rows)) gm::dense(w, x, y, k, n, rows, stream);
    else original_dense(w, x, y, k, n, rows, stream);
}

bool pair(int type, const void* a, const void* b, const void* x, float* ya, float* yb,
          int k, int n, int rows, void* stream, int n2) {
    const int n_second = n2 > 0 ? n2 : n;
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if ((type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        a && b && x && ya && yb && stream &&
#if defined(__MUSA_BUILD__)
        rows >= 1 && rows <= gm::max_rows &&
#else
        rows >= 2 && rows <= gm::max_rows &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(type, k, n, rows) && gm::kquant_supported(type, k, n_second, rows)) {
        gm::dense_typed(type, a, x, ya, k, n, rows, stream, b, yb, n_second);
        return true;
    }
#endif
    if (type != ggml_q8_0 || !x || !ya || !yb || !stream ||
        !dense_ok(a, k, n, rows) || !dense_ok(b, k, n_second, rows))
        return original_pair(type, a, b, x, ya, yb, k, n, rows, stream, n2);
    gm::dense(a, x, ya, k, n, rows, stream, b, yb, n_second);
    return true;
}

template<class E, class Orig>
void shared_impl(E* e, const Layer& layer, int index, int rows, Orig orig, bool defer_sum) {
    const auto& down = layer.sh_down;
    const auto& gate = e->blocks_[index].sh_gate_inp;
    const auto& sh_gate = layer.sh_gate;
    const auto& sh_up = layer.sh_up;
#if defined(HERD_IMMA_REPACK_ENGINE)
    const bool imma_sh_on = imma_repack_active();
    const auto* g_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(sh_gate.p) : nullptr;
    const auto* u_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(sh_up.p) : nullptr;
    const auto* d_u4 = imma_sh_on ? gm::imma_lookup_u4_dense(down.p) : nullptr;
    const auto* g_u8 = imma_sh_on ? gm::imma_lookup_u8(sh_gate.p) : nullptr;
    const auto* u_u8 = imma_sh_on ? gm::imma_lookup_u8(sh_up.p) : nullptr;
    const auto* d_u8 = imma_sh_on ? gm::imma_lookup_u8(down.p) : nullptr;
    if (d_u8 || g_u8 || u_u8 || d_u4 || g_u4 || u_u4) {
        const float limit = e->clamp_shexp_[index];
        // Wave F4 / Wave K: When defer_sum is active and routed experts run U4 imma_u4_moe_decode immediately next,
        // append the Shared Expert as assignment(s) [rr .. rr + rows - 1] inside moe_card (eliminates 80 launches!).
        // If Wave K 33-CTA Router+Shared_GU already produced sh_h_buf in e->g_, mark gu_already_done so MoE_GU
        // runs 128 CTAs (4.0 full waves) and MoE_DOWN still computes Shared_DOWN.
        const bool sh_gu_already_done =
            (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e && g_moe_xn_cache.rows == rows &&
             g_moe_xn_cache.sh_gu_done_layer == index && g_moe_xn_cache.sh_h_buf == e->g_);
        if constexpr (std::is_same_v<E, Qwen4>) {
            const int sh_ff = e->n_ff_shexp_;
            const bool sh_ff_ok = (sh_ff == 512 || sh_ff == 256);
            const bool can_append_sh =
                defer_sum && g_u4 && u_u4 && d_u4 && rows >= 1 && rows <= 31 &&
                e->xn_ && e->g_ && e->fo_ && e->all_cached() && !e->bell_ && !e->card_far_ &&
                !e->opt_.dump &&
                rows * e->n_used_ <= e->card_rows() && sh_ff_ok &&
                gm::imma_lookup_u4_experts(e, index) != nullptr &&
                g_u4->n_in == e->n_embd_ && g_u4->n_out == sh_ff &&
                u_u4->n_in == e->n_embd_ && u_u4->n_out == sh_ff &&
                d_u4->n_in == sh_ff && d_u4->n_out == e->n_embd_ &&
                ((reinterpret_cast<uintptr_t>(e->g_) & 15u) == 0u);
            if (can_append_sh) {
                const bool sh_already_done =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
                if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                    e->lin(gate, e->xn_, e->sg_, rows, nullptr);
                size_t ds_b_sh = 0;
                void* ds_sh = gm::imma_lookup_decode_scratch(e, &ds_b_sh);
                uint32_t* slot_bar = imma_moe_slot_bar_in_scratch(ds_sh, ds_b_sh);
                g_deferred_shared = {};
                g_deferred_shared.eng = e;
                g_deferred_shared.layer = index;
                g_deferred_shared.rows = rows;
                g_deferred_shared.app = {g_u4, u_u4, d_u4, e->g_, e->fo_, limit,
                                         sh_gate.scale, sh_up.scale, down.scale, sh_gu_already_done, slot_bar};
                g_deferred_shared.valid = true;
                return;
            }
        }
        bool fused_gu = false;
        const float* down_in_h = e->h_;
        if (sh_gu_already_done && e->g_) {
            fused_gu = true;
            down_in_h = e->g_;
        } else if (g_u4 && u_u4 && rows >= 1 && rows < 32 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds) {
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                const gm::ImmaCompactX* pq =
                    (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                     g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                        ? &g_moe_xn_cache.cx
                        : nullptr;
                fused_gu = gm::imma_u4_shared_gate_up_swiglu(
                    *g_u4, *u_u4, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        } else if (g_u8 && u_u8 && rows >= 1 && rows <= 4 && e->xn_ && e->h_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = ds ? imma_work_scratch_bytes(ds_bytes) : 0;
            const gm::ImmaCompactX* pq =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.xn == e->xn_ && g_moe_xn_cache.rows == rows)
                    ? &g_moe_xn_cache.cx
                    : nullptr;
            if (pq || ds) {
                fused_gu = gm::imma_u8_shared_gate_up_swiglu(
                    *g_u8, *u_u8, e->xn_, nullptr, e->h_, rows, limit, ds, work_bytes, e->st_,
                    sh_gate.scale, sh_up.scale, pq);
            }
        }
        if (!fused_gu) {
            e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, nullptr);
            swiglu_clamp(e->g_, e->u_, e->h_, rows * down.n_in, limit, e->st_);
        }
        bool fused_down = false;
        if (d_u8 && rows >= 1 && rows <= 4 && down.n_in == 512 && down_in_h && e->fo_) {
            fused_down = gm::imma_u8_shared_down_inline_q512(
                *d_u8, down_in_h, e->fo_, rows, e->st_, down.scale);
        }
        if (!fused_down) {
            e->lin(down, down_in_h, e->fo_, rows, nullptr);
        }
        if constexpr (std::is_same_v<E, Qwen4>) {
            const bool sh_already_done =
                (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                 g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gate_done_layer == index);
            if (!sh_already_done && !e->fuse_sh_gate(layer, index, rows))
                e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        } else {
            e->lin(gate, e->xn_, e->sg_, rows, nullptr);
        }
        if (!defer_sum) mul_sigmoid(e->fo_, e->sg_, down.n_out, rows, 1, true, e->st_);
        return;
    }
#endif
    const bool q5_down = down.type == ggml_q5_K;
    const bool q8_down = down.type == ggml_q8_0;
    const bool gate_f32 = gate.type == ggml_f32;
    const bool gate_bf16 = gate.type == ggml_bf16;
#if defined(__MUSA_BUILD__)
    constexpr int kSharedMaxRows = 8;
#else
    constexpr int kSharedMaxRows = gm::max_rows;
#endif
    if (rows < 1 || rows > kSharedMaxRows || (!q8_down && !q5_down) || (q8_down && defer_sum) ||
        down.n_in != 512 || down.scale != 1.0f || (!gate_f32 && !gate_bf16) || gate.n_in != gm::fp32_k ||
        gate.n_out != 1 || gate.scale != 1.0f || e->n_ff_shexp_ != down.n_in || !native_mmvq_multi_exact() ||
        (q8_down && native_q8_0_packed_lookup(down.p, nullptr, nullptr, nullptr, nullptr))) {
        orig(e, layer, index, rows);
        return;
    }
    const bool geom_ok = e->xq_ && sh_gate.p && sh_up.p &&
        sh_gate.n_in == gm::fp32_k && sh_up.n_in == gm::fp32_k &&
        sh_gate.n_out == down.n_in && sh_up.n_out == down.n_in &&
        sh_gate.scale == 1.0f && sh_up.scale == 1.0f;
    const bool pair_q5 = q5_down && geom_ok && sh_gate.type == ggml_q5_K && sh_up.type == ggml_q5_K;
    if (q5_down && !pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (!pair_q5) {
        orig(e, layer, index, rows);
        return;
    }
#endif
    const float limit = e->clamp_shexp_[index];
    const void* gate_weight = gate.p;
    if (pair_q5) {
        gm::shared_gate_up_typed(ggml_q5_K, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, defer_sum, gate_bf16);
        gm::gated_down_typed(ggml_q5_K, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows,
                             defer_sum ? nullptr : e->sg_, e->st_);
#if defined(STRATA_USE_HIP)
        trace_launch_hip(family(e), 3, down.type, rows);
#endif
        return;
    }
#if defined(STRATA_USE_HIP)
    const bool pair_q8 = q8_down && geom_ok && sh_gate.type == ggml_q8_0 && sh_up.type == ggml_q8_0 &&
        !native_q8_0_packed_lookup(sh_gate.p, nullptr, nullptr, nullptr, nullptr) &&
        !native_q8_0_packed_lookup(sh_up.p, nullptr, nullptr, nullptr, nullptr);
    if (!pair_q8 && gate_bf16) {
        orig(e, layer, index, rows);
        return;
    }
    if (pair_q8) {
        gm::shared_gate_up_typed(ggml_q8_0, sh_gate.p, sh_up.p, e->xq_, e->q8_, rows, limit, e->st_,
                                 gate_weight, e->xn_, e->sg_, false, gate_bf16);
    } else {
        e->lin_pair(sh_gate, sh_up, e->xn_, e->g_, e->u_, rows, e->xq_);
        gm::shared_swiglu_q8(e->g_, e->u_, e->q8_, down.n_in, rows, limit, e->st_,
                             static_cast<const float*>(gate_weight), e->xn_, e->sg_);
    }
    gm::gated_down_typed(ggml_q8_0, down.p, e->q8_, e->fo_, down.n_in, down.n_out, rows, e->sg_, e->st_);
    trace_launch_hip(family(e), 3, down.type, rows);
#endif
}

#if defined(STRATA_USE_HIP)
void shared(Qwen35* e, const Layer& layer, int index, int rows) {
    shared_impl(e, layer, index, rows, original_shared, false);
}
#endif

#if defined(HERD_IMMA_REPACK_ENGINE)
bool q4_moe_sum_later(const Qwen4* e, int n) {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return original_q4_moe_sum_later(e, n);
#endif
    if (e && gm::sym_tp2_lookup_engine(e) != nullptr) {
        return e->all_cached() && !e->card_far_ && !e->bell_ && !e->opt_.dump && !e->block_pass_ &&
               n >= 1 && n <= 31 && (n * e->n_used_ <= e->card_rows()) &&
               (e->n_ff_shexp_ == 256 || e->n_ff_shexp_ == 512);
    }
    if (original_q4_moe_sum_later(e, n)) return true;
    // Wave X19-A1: Unlock deferred expert sum + SharedAppend for rows in [1..16] (upstream
    // Qwen4::moe_sum_later caps at n <= 8, which forced 40x standalone Shared + 40x moe_sum at
    // B=16 true-R16) under whole_rec_ (packed graph capture/replay) or --no-graphs sequential exec.
    return e && (e->whole_rec_ || (!e->opt_.graphs && !e->recording_)) &&
           e->all_cached() && !e->card_far_ && !e->bell_ && !e->rows_of_ &&
           !e->opt_.dump && !e->block_pass_ &&
           n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows()) &&
           e->n_ff_shexp_ == 512;
}
#endif

void q4_shared(Qwen4* e, const Layer& layer, int index, int rows) {
#if !defined(STRATA_USE_HIP) && !defined(__MUSA_BUILD__)
    // On CUDA (sm_86+), the 17-CTA shared Q5_K kernel (13.2 us) is ~3x slower than
    // upstream native_mmvq_pair + native_mmvq (4.5 us) for rows=1..8.
    original_q4_shared(e, layer, index, rows);
#elif defined(HERD_IMMA_REPACK_ENGINE)
    shared_impl(e, layer, index, rows, original_q4_shared, q4_moe_sum_later(e, rows));
#else
    shared_impl(e, layer, index, rows, original_q4_shared, e->moe_sum_later(rows));
#endif
}

#include "seams_qwen4_gr_attn.inl"

#if defined(STRATA_USE_HIP)
bool routed_prefill(int type, const void* w, size_t stride, int n, int k, const void* x, int64_t rows,
                    const int32_t* bounds, int matrices, int max_rows, const int32_t* ids, float* y, int64_t ld,
                    void* stream, const int32_t* from, const int64_t* offsets) {
    const bool gate_up = k == 2048 && (n == 1024 || n == 512);
    const bool down = k == 512 && n == 2048;
    const bool iq3 = (type == 18 || type == 21) && (gate_up || down);
    const bool iq2 = (type == 17 || type == 22) && (gate_up || down);
    // RX 6800 (gfx1030) A/B verified bitwise-identical 1.09x-1.43x wins on dense K-quant backbone/shared/HC matrices.
    const bool kq_dense = (type == ggml_q4_K || type == ggml_q5_K || type == ggml_q6_K) &&
        matrices == 1 && k >= 256 && k % 256 == 0 &&
        ((n >= 2048 && max_rows >= 64) || (n >= 512 && max_rows >= 512));
    // These tiles keep the stock accumulation order without its LDS/VGPR pressure.
    if ((((iq3 || iq2) && bounds && max_rows > 16) || kq_dense) &&
        gemm_iq_i8_takes(type, k) &&
        gm::prefill_i8(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets)) {
        trace_launch_hip(prompt_family(stream), 2, type, 0);
        return true;
    }
    return original_prefill(type, w, stride, n, k, x, rows, bounds, matrices, max_rows, ids, y, ld, stream, from, offsets);
}

#endif

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq,
             int rows_per_x, bool xq_is_half) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    // Wave M10-S2C: Consume deferred q4_mtp_eh_concat directly into fused eh_concat + CompactX(4096) + U8 d_proj!
    if (g_pending_eh_concat.valid) {
        if (!xq_is_half && !xq && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_eh_concat.eh_in == x &&
            g_pending_eh_concat.rows * g_pending_eh_concat.hc == rows &&
            2 * g_pending_eh_concat.n_embd == w.n_in &&
            g_pending_eh_concat.stream == e->st_) {
            if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_eh_concat;
                g_pending_eh_concat = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (ds &&
                    gm::imma_u8_eh_concat_compact_4096(p.e, p.h, p.w_enorm, p.w_hnorm,
                                                       p.n_embd, p.hc, p.rows, p.eps,
                                                       ds, work_bytes, e->st_, &cx) &&
                    gm::imma_u8_decode_prequant(*u8, cx, y, e->st_, w.scale)) {
                    return;
                }
                g_pending_eh_concat = p;
            }
        }
        flush_pending_eh_concat();
    }
    // Wave X4-A: Consume zero-alloc PerHead128 U8 activation from GDN/QSA directly into
    // 256-CTA 0-shfl U4 `wo` decode. Unconditionally clears flag at top so stale flags never leak.
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        clear_pending_ph128();
        if (p.expected_x == x && p.stream == e->st_) {
            if (!e->opt_.dump && !xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
                p.q8 != nullptr && p.rows == rows && p.n_in == w.n_in) {
                const auto* u4 = gm::imma_lookup_u4_dense(w.p);
                if (u4 != nullptr &&
                    (u4->n_in == 2048 || u4->n_in == 4096) && u4->smooth_off == 0u &&
                    u4->asym_group == 0 && !u4->is_u3 && rows >= 1 && rows <= 16) {
                    const gm::ImmaPerHead128X px = gm::imma_ph128_view_from_q8(p.q8, u4->n_in, rows);
                    if (gm::imma_u4_dense_decode_perhead128(*u4, px, y, e->st_, w.scale)) {
                        return;
                    }
                }
            }
            // Wave X41-D Poka-Yoke: upstream GDN/QSA skipped writing `e->att_` and handed off
            // PerHead128 activation in `p.q8`; silently falling back to stale `e->att_` corrupts output.
            std::fprintf(stderr,
                         "[herd-musa] FATAL: pending PerHead128 wo dispatch rejected "
                         "(rows=%d n_in=%d)\n",
                         rows, w.n_in);
            std::abort();
        }
    }
    // Wave G3 + Wave M10-S2A: Consume deferred QSA q4_mul_sigmoid_q8_1 directly inside
    // U4 (40 backbone layers) or U8 (blk.40) 64x512T SK4 inline-mulsig attn_output!
    if (g_pending_mulsig.valid) {
        if (!xq_is_half && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            g_pending_mulsig.att == x && g_pending_mulsig.q8 == xq &&
            g_pending_mulsig.rows == rows && g_pending_mulsig.stream == e->st_) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u4_dense_decode_mulsig(*u4, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            } else if (const auto* u8 = gm::imma_lookup_u8(w.p)) {
                const auto p = g_pending_mulsig;
                g_pending_mulsig = {};
                size_t ds_bytes = 0;
                void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                if (gm::imma_u8_dense_decode_mulsig(*u8, p.att, p.qg, y, rows, e->st_, w.scale, ds, work_bytes)) {
                    return;
                }
                g_pending_mulsig = p;
            }
        }
        flush_pending_mulsig();
    }
#endif
    if (xq_is_half) {
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
#if defined(HERD_IMMA_REPACK_ENGINE)
    const bool imma_lin_on = imma_repack_active();
    if (const auto* u4 = imma_lin_on ? gm::imma_lookup_u4_dense(w.p) : nullptr) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            // Only treat xq as authoritative when xq != e->xq_ (e.g., e->q8_ from mul_sigmoid);
            // when x == e->xn_ && xq == e->xq_, or Qwen4 GDN ssm_out (x == q4->gated_ && xq == e->q8_,
            // where GDN already wrote exact gated RMSNorm FP32 into gated_), FP32 is strictly higher
            // precision (skips double-quant) and unlocks the 31.46 us FP32-inline 32x512T SK2 kernel!
            auto* q4_lin_e = dynamic_cast<Qwen4*>(e);
            const bool is_gdn_gated = (q4_lin_e && x && x == q4_lin_e->gated_ && xq == e->q8_);
            const void* imma_xq = ((x && x == e->xn_ && xq == e->xq_) || is_gdn_gated) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                gm::ImmaU4DenseMeta u4_view = *u4;
                if (w.n_out > 0 && w.n_out < u4_view.n_out) {
                    const int pad = gm::imma_pad64(w.n_out);
                    if (pad <= (u4_view.n_out_padded > 0 ? u4_view.n_out_padded : u4_view.n_out)) {
                        u4_view.n_out = w.n_out;
                        u4_view.n_out_padded = pad;
                    }
                }
                if (ds && gm::imma_u4_dense_decode(u4_view, x, y, rows, e->st_, ds, work_bytes, imma_xq, w.scale)) {
                    return;
                }
            } else if (rows >= 32) {
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u4_x_per256_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u4_x_per256_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u4_dense_prefill(*u4, x + size_t(r0) * size_t(w.n_in),
                                                      y + size_t(r0) * size_t(w.n_out),
                                                      m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u4_dense_decode(*u4, x + size_t(r0) * size_t(w.n_in),
                                                 y + size_t(r0) * size_t(w.n_out),
                                                 m, e->st_, ds, work_bytes, nullptr, w.scale);
                    }
                    return;
                }
            }
        }
    }
    if (const auto* imma = imma_lin_on ? gm::imma_lookup_u8(w.p) : nullptr) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
            const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
            if (rows >= 1 && rows < 32) {
                // Wave F3: In Qwen4-35B-A3B, L.gate_inp is F32 while B.sh_gate_inp is BF16, so upstream
                // Qwen4::fuse_sh_gate() returns false and calls lin(L.gate_inp, xn_, rl_, n) directly.
                // Intercept here to fuse Router + sh_gate_inp into 1 launch AND populate isolated top-128 KiB
                // g_moe_xn_cache so moe_shared & moe_card reuse CompactX(xn_) with ZERO redundant quant!
                if (x && x == e->xn_ && y == e->rl_ && ds && ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10)) {
                    if (auto* q4 = dynamic_cast<Qwen4*>(e)) {
                        const int il_lo = std::max(0, q4->lo_);
                        const int hi_cap = (q4->draft_ && q4->hi_ == q4->n_layer_) ? (q4->n_layer_ + 1) : q4->hi_;
                        const int il_hi = std::min<int>(int(q4->layers_.size()), hi_cap);
                        for (int il = il_lo; il < il_hi; ++il) {
                            if (q4->layers_[size_t(il)].gate_inp.p == w.p && il < int(q4->blocks_.size())) {
                                const Dev& shg = q4->blocks_[size_t(il)].sh_gate_inp;
                                if (shg.p && shg.n_out == 1 && shg.n_in == w.n_in && shg.scale == 1.0f &&
                                    (shg.type == ggml_bf16 || shg.type == ggml_f32) && q4->sg_) {
                                    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
                                    gm::ImmaCompactX cx{};
                                    const auto* sym_tp2_eng_rt = gm::sym_tp2_lookup_engine(e);
#if defined(STRATA_USE_HIP)
                                    const auto* sym_tp3_eng_rt = gm::sym_tp3_lookup_engine(e);
                                    const int exp_rem_rt = sym_tp3_eng_rt ? sym_tp3_eng_rt->geom.expert_rem : -1;
                                    const int parity_rank_rt = sym_tp3_eng_rt ? ((gm::kSymTp3World << 4) | exp_rem_rt)
                                                                              : (sym_tp2_eng_rt ? sym_tp2_eng_rt->rank : -1);
#else
                                    const int parity_rank_rt = sym_tp2_eng_rt ? sym_tp2_eng_rt->rank : -1;
#endif
                                    const bool want_fused_top8 =
                                        rows >= 2 && rows <= 16 && q4->n_used_ == 8 &&
                                        rows * q4->n_used_ <= q4->card_rows() &&
                                        q4->n_expert_ >= 8 && q4->n_expert_ <= 256 &&
                                        q4->d_ids_ != nullptr && q4->d_wts_ != nullptr && !q4->opt_.dump;
                                    bool routed_in_router = false;
#if defined(__MUSA_BUILD__)
                                    bool sh_gu_pre_ok = false;
                                    // Wave X98c Campaign 1 Steelman (Small-First Pair 1): when OVERLAP=2,
                                    // launch sh_gu_r2 (16x128T) right after quant_u8 and BEFORE router_128cta
                                    // via pre_router_fn hook so (sh_gu_r2, router_128cta) runs Zero-Fence.
                                    gm::ImmaU4SharedAppend sh_ov_pre{};
                                    bool (*pre_rt_fn)(void*, const gm::ImmaCompactX&, void*) = nullptr;
                                    const void* pre_rt_kfn = nullptr;
                                    const int sh_ov_mode = gm::imma_musa_moe_256_sh16_overlap_mode();
                                    if ((sh_ov_mode == 2 || sh_ov_mode == 3) && rows == 2 &&
                                        q4->n_embd_ == 2048 && q4->n_ff_shexp_ == 512 &&
                                        q4->g_ && ((reinterpret_cast<uintptr_t>(q4->g_) & 15u) == 0u) &&
                                        q4->all_cached() && !q4->bell_ && !q4->card_far_ && !q4->opt_.dump) {
                                        const Layer& L_mo = q4->layers_[size_t(il)];
                                        const auto* g_u4 = gm::imma_lookup_u4_dense(L_mo.sh_gate.p);
                                        const auto* u_u4 = gm::imma_lookup_u4_dense(L_mo.sh_up.p);
                                        const auto* d_u4 = gm::imma_lookup_u4_dense(L_mo.sh_down.p);
                                        if (g_u4 && u_u4 && d_u4 && !g_u4->is_u3 && !u_u4->is_u3 && !d_u4->is_u3 &&
                                            g_u4->n_in == 2048 && g_u4->n_out == 512 &&
                                            u_u4->n_in == 2048 && u_u4->n_out == 512 &&
                                            d_u4->n_in == 512 && d_u4->n_out == 2048) {
                                            sh_ov_pre = gm::ImmaU4SharedAppend{
                                                g_u4, u_u4, d_u4, q4->g_, q4->fo_,
                                                q4->clamp_shexp_[size_t(il)],
                                                L_mo.sh_gate.scale, L_mo.sh_up.scale,
                                                L_mo.sh_down.scale, false, nullptr};
                                            if (sh_ov_mode == 3) {
                                                pre_rt_fn = [](void* u, const gm::ImmaCompactX& qcx, void* st) -> bool {
                                                    return gm::imma_launch_moe_shared_gu_only_r2(
                                                        *static_cast<const gm::ImmaU4SharedAppend*>(u), qcx, 2, st);
                                                };
                                                pre_rt_kfn = gm::imma_u4_shared_gu_only_r2_kernel_ptr();
                                            } else {
                                                pre_rt_fn = [](void* u, const gm::ImmaCompactX& qcx, void* st) -> bool {
                                                    return gm::imma_launch_moe_shared_gu_r2(
                                                        *static_cast<const gm::ImmaU4SharedAppend*>(u), qcx, 2, st);
                                                };
                                                pre_rt_kfn = gm::imma_u4_shared_gu_r2_kernel_ptr();
                                            }
                                        }
                                    }
#endif
#if defined(STRATA_USE_HIP)
                                    const bool r4 = want_fused_top8 && !sym_tp2_eng_rt &&
                                        rocm_route_r4(q4, sym_tp3_eng_rt, il, rows);
                                    auto* plan = r4 ? rocm_route_plan_slot(xn_slot) : nullptr;
                                    bool wrote_plan = false;
#endif
                                    if (gm::imma_u8_router_and_shgate(*imma, shg.p, shg.type == ggml_bf16,
                                            x, y, q4->sg_, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes,
                                            e->st_, w.scale, &cx,
                                            want_fused_top8 ? q4->d_ids_ : nullptr,
                                            want_fused_top8 ? q4->d_wts_ : nullptr,
                                            parity_rank_rt, &routed_in_router
#if defined(__MUSA_BUILD__)
                                            , pre_rt_fn, pre_rt_fn ? &sh_ov_pre : nullptr, pre_rt_kfn, &sh_gu_pre_ok
#elif defined(STRATA_USE_HIP)
                                            , nullptr, nullptr, nullptr, nullptr, r4, plan, &wrote_plan
#endif
                                            )) {
                                        g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, -1, nullptr,
                                                          routed_in_router ? il : -1,
                                                          routed_in_router ? parity_rank_rt : -2};
#if defined(__MUSA_BUILD__)
                                        if (sh_gu_pre_ok) {
                                            g_moe_xn_cache.sh_gu_done_layer = il;
                                            g_moe_xn_cache.sh_h_buf = q4->g_;
                                        }
#endif
#if defined(STRATA_USE_HIP)
                                        if (routed_in_router && wrote_plan) {
                                            g_moe_xn_cache.plan = plan;
                                            g_moe_xn_cache.plan_stream = e->st_;
                                            g_moe_xn_cache.plan_ids = q4->d_ids_;
                                        }
#endif
                                        return;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if (ds && gm::imma_u8_decode(*imma, x, y, rows, e->st_, ds, work_bytes,
                                             nullptr, nullptr, imma_xq, w.scale, 1.0f)) {
                    return;
                }
            } else if (rows >= 32) {
                if (e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(w.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(w.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            gm::imma_u8_prefill(*imma, x + size_t(r0) * size_t(w.n_in),
                                                y + size_t(r0) * size_t(w.n_out),
                                                m, e->mqx_, e->mqx_bytes_, e->st_, w.scale);
                        }
                        return;
                    }
                }
                if (ds) {
                    for (int r0 = 0; r0 < rows; r0 += 24) {
                        const int m = std::min(24, rows - r0);
                        gm::imma_u8_decode(*imma, x + size_t(r0) * size_t(w.n_in),
                                           y + size_t(r0) * size_t(w.n_out), m, e->st_,
                                           ds, work_bytes, nullptr, nullptr, nullptr, w.scale, 1.0f);
                    }
                    return;
                }
            }
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    // Use the prompt's planar INT8 buffer, not the decode Q8_1 image.
    const bool shape = (w.n_in == 2048 || w.n_in == 4096) && w.n_out > 0 && w.n_out % 64 == 0;
    if (w.type == ggml_q8_0 && shape && rows >= 512 && rows <= 65535 * 64 &&
        e->mmq_ && !e->prompt_lent_ && !e->work_lent_ && Mmq::int8(w.type, w.n_in)) {
        Mmq::quantize(x, nullptr, e->mqx_, w.type, w.n_in, w.n_in, rows, e->st_);
        gm::prefill_i8(w.type, w.p, 0, w.n_out, w.n_in, e->mqx_, rows, nullptr, 1, rows, nullptr, y, w.n_out, e->st_);
        return;
    }
#endif
    // Below kStageRows, the upstream path would prepare these same Q8_1
    // bytes and split the projection into an 8-row call and a remainder.
    // On CUDA, upstream native_mmvq already uses exact s26ts reduction for K-quants;
    // on HIP and MUSA (where upstream b=32 wastes 75% of 128-lane warps), route to 128-thread batched_kquant.
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool kquant = (w.type == ggml_q4_K || w.type == ggml_q5_K || w.type == ggml_q6_K) &&
                        w.scale == 1.0f && (rows_per_x == 0 || rows_per_x == w.n_out) &&
#if defined(__MUSA_BUILD__)
                        rows >= 1 && rows <= gm::max_rows &&
#else
                        rows >= 2 && rows <= gm::max_rows &&
#endif
                        native_mmvq_multi_exact() &&
                        gm::kquant_supported(w.type, w.n_in, w.n_out, rows);
#else
    constexpr bool kquant = false;
#endif
#if defined(__MUSA_BUILD__)
    const bool q8_fast = w.type == ggml_q8_0 && w.scale == 1.0f &&
                         (rows_per_x == 0 || rows_per_x == w.n_out) &&
                         dense_ok(w.p, w.n_in, w.n_out, rows);
    if (!kquant && !q8_fast) {
#else
    if (!kquant && (w.type != ggml_q8_0 || rows <= 8 || !dense_ok(w.p, w.n_in, w.n_out, rows))) {
#endif
        original_lin(e, w, x, y, rows, xq, rows_per_x, xq_is_half);
        return;
    }
    if (!xq) {
        native_quantize_q8_1(x, e->q8_, w.n_in * rows, 1, e->st_);
        xq = e->q8_;
    }
    gm::dense_typed(w.type, w.p, xq, y, w.n_in, w.n_out, rows, e->st_);
}

void lin_pair(Engine* e, const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int rows, const void* xq) {
#if defined(HERD_IMMA_REPACK_ENGINE)
    flush_pending_eh_concat();
    {
        const bool imma_pair_on = imma_repack_active();
        const auto* u4a = imma_pair_on ? gm::imma_lookup_u4_dense(a.p) : nullptr;
        const auto* u4b = imma_pair_on ? gm::imma_lookup_u4_dense(b.p) : nullptr;
        const auto* ia = imma_pair_on ? gm::imma_lookup_u8(a.p) : nullptr;
        const auto* ib = imma_pair_on ? gm::imma_lookup_u8(b.p) : nullptr;
        // Wave F2: 1-launch fused U8 Router (ffn_gate_inp) + BF16/F32 Shared Gate (sh_gate_inp, n_out=1).
        // Quantizes FP32 xn ONCE into the isolated top 128 KiB xn_slot so downstream moe_shared &
        // moe_card reuse it with ZERO redundant quantization and ZERO slow gemv_kernel<unsigned short>!
        if (ia && !u4b && !ib && b.p && b.n_out == 1 && b.scale == 1.0f &&
            (b.type == ggml_bf16 || b.type == ggml_f32) && a.n_in == b.n_in &&
            rows >= 1 && rows < 32 && x && ya && yb && e->st_) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            if (ds && ds_bytes >= (size_t(256) << 10)) {
                const bool cache_xn = (x == e->xn_) && (ds_bytes >= kMoeXnCacheBytes + (size_t(128) << 10));
                void* q_buf = cache_xn ? static_cast<void*>(static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes))
                                       : ds;
                const size_t q_bytes = cache_xn ? (kMoeXnCacheBytes - kMoeSlotBarBytes) : imma_work_scratch_bytes(ds_bytes);
                gm::ImmaCompactX cx{};
                if (gm::imma_u8_router_and_shgate(*ia, b.p, b.type == ggml_bf16, x, ya, yb,
                                                  rows, q_buf, q_bytes, e->st_, a.scale, &cx)) {
                    if (cache_xn) {
                        g_moe_xn_cache = {e, e->xn_, rows, cx, true};
                    }
                    return;
                }
            }
        }
        if (u4a || u4b || ia || ib) {
            if ((u4a || ia) && (u4b || ib) && a.n_in == b.n_in && ya && yb && e->st_) {
                const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
                const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * size_t(rows) * sizeof(float);
                const bool disjoint = (first <= second ? second - first : first - second) >= bytes;
                if (disjoint && rows >= 1 && rows < 32) {
                    const void* imma_xq = (x && x == e->xn_ && xq == e->xq_) ? nullptr : xq;
                    // Wave L2A (P1-3): Coalesce 2-matrix n_in==2048 pairs (e.g., GPU0 L1 PLE key+value: 3 -> 1 launch!)
                    // directly into 1-launch inline-quant imma_mixed_u4u8_decode (160x256T, 0 LMEM!).
                    if (rows <= 2 && a.n_in == 2048 && x && !imma_xq) {
                        auto make_desc = [](const gm::ImmaU4DenseMeta* u4, const gm::ImmaU8Meta* u8,
                                            float oscale) -> gm::ImmaGrMatDesc {
                            if (u4) {
                                return {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                                        (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out,
                                        !u4->is_u3, oscale, u4->is_u3, u4->smooth_off};
                            }
                            return {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                                    (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out,
                                    false, oscale, false, 0u};
                        };
                        gm::ImmaGrMatDesc mats[2] = {make_desc(u4a, ia, a.scale), make_desc(u4b, ib, b.scale)};
                        float* ys[2] = {ya, yb};
                        if (gm::imma_mixed_u4u8_decode(mats, ys, 2, x, rows, e->st_)) return;
                    }
                    size_t ds_bytes = 0;
                    void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
                    const size_t work_bytes = imma_work_scratch_bytes(ds_bytes);
                    gm::ImmaCompactX cx{};
                    const bool have_cx = ds && gm::imma_quant_compact_u8(x, imma_xq, a.n_in, rows, ds, work_bytes, e->st_, &cx);
                    if (have_cx) {
                        const bool ok1 = u4a ? gm::imma_u4_dense_decode_prequant(*u4a, cx, ya, e->st_, a.scale)
                                             : gm::imma_u8_decode_prequant(*ia, cx, ya, e->st_, a.scale);
                        const bool ok2 = u4b ? gm::imma_u4_dense_decode_prequant(*u4b, cx, yb, e->st_, b.scale)
                                             : gm::imma_u8_decode_prequant(*ib, cx, yb, e->st_, b.scale);
                        if (ok1 && ok2) return;
                    }
                } else if (disjoint && ia && ib && rows >= 32 && x && e->mqx_ &&
                           !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                    const gm::ImmaU8Meta* metas[2] = {ia, ib};
                    const float oscales[2] = {a.scale, b.scale};
                    const size_t per_row = gm::imma_u8_x_scratch_bytes(a.n_in, 64) / 64u + 64u;
                    const int cap_rows = int(std::min<size_t>(size_t(rows), e->mqx_bytes_ / std::max<size_t>(per_row, 1u)));
                    const int step = std::max(64, (cap_rows / 64) * 64);
                    if (step > 0 && gm::imma_u8_x_scratch_bytes(a.n_in, std::min(rows, step)) <= e->mqx_bytes_) {
                        for (int r0 = 0; r0 < rows; r0 += step) {
                            const int m = std::min(step, rows - r0);
                            float* ys_off[2] = {
                                ya + size_t(r0) * size_t(a.n_out),
                                yb + size_t(r0) * size_t(b.n_out),
                            };
                            gm::imma_u8_prefill_multi(metas, ys_off, 2,
                                                      x + size_t(r0) * size_t(a.n_in), m,
                                                      e->mqx_, e->mqx_bytes_, e->st_, oscales);
                        }
                        return;
                    }
                }
            }
            e->lin(a, x, ya, rows, xq);
            e->lin(b, x, yb, rows, xq);
            return;
        }
    }
#endif
    // The audited callers provide Q8_1 for the common input. Keep the
    // original quantization and scaling paths for all other calls.
    static_assert(gm::max_rows == 16); // below the pinned upstream kStageRows (32)
    const bool same_q8 = a.type == ggml_q8_0 && b.type == ggml_q8_0 &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows > 8 &&
#endif
        dense_ok(a.p, a.n_in, a.n_out, rows) && dense_ok(b.p, b.n_in, b.n_out, rows);
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    const bool same_kq = (a.type == ggml_q4_K || a.type == ggml_q5_K || a.type == ggml_q6_K) &&
        a.type == b.type &&
#if defined(__MUSA_BUILD__)
        rows >= 1 &&
#else
        rows >= 2 &&
#endif
        native_mmvq_multi_exact() &&
        gm::kquant_supported(a.type, a.n_in, a.n_out, rows) &&
        gm::kquant_supported(b.type, b.n_in, b.n_out, rows);
#else
    constexpr bool same_kq = false;
#endif
    if (rows <= gm::max_rows && xq && ya && yb && e->st_ && a.n_in == b.n_in &&
        a.scale == 1.0f && b.scale == 1.0f && (same_q8 || same_kq) &&
        a.n_out <= std::numeric_limits<int>::max() - b.n_out) {
        const auto first = reinterpret_cast<uintptr_t>(ya), second = reinterpret_cast<uintptr_t>(yb);
        const auto bytes = size_t(first <= second ? a.n_out : b.n_out) * rows * sizeof(float);
        if ((first <= second ? second - first : first - second) >= bytes) {
            gm::dense_typed(a.type, a.p, xq, ya, a.n_in, a.n_out, rows, e->st_, b.p, yb, b.n_out);
            return;
        }
    }
    original_lin_pair(e, a, b, x, ya, yb, rows, xq);
}

#if defined(HERD_IMMA_REPACK_ENGINE)
void (*original_sym_step3)(Engine*, const int*, const int32_t*, int) = nullptr;
void (*original_sym_step4)(Engine*, const int*, const int32_t*, int, const int32_t*) = nullptr;
void (*original_sym_draft_many)(Engine*, const int*, const int32_t*, int, int32_t*) = nullptr;
void (*original_sym_keep_step)(Engine*, const int*) = nullptr;
void (*original_sym_eval)(Engine*, const int32_t*, int, bool) = nullptr;
bool (*original_sym_read)(Engine*, const int32_t*, int, const Engine::Mark*, int,
                          const std::function<bool(int, int)>*, const Engine::CoRead*, int) = nullptr;
void (*original_sym_window)(Engine*, const int32_t*, int) = nullptr;
int32_t (*original_sym_draft)(Engine*, int32_t, int, float*) = nullptr;
#if defined(STRATA_USE_HIP)
void (*original_sym_keep)(Engine*, int) = nullptr;
#endif
int (*original_most_likely)(const float*, int) = nullptr;
void (*original_q4_draft_step)(Qwen4*, int32_t, int) = nullptr;
void (*original_q4_draft_rows)(Qwen4*, const int32_t*, int, int) = nullptr;

// Wave L5: Single-stream MTP fast_picks — audited main.cpp Session::generate ABI
// (verified via CUDA & S80 objdump: Session::follow @ 0xc28, Session::reads_logits @ 0xc38).
struct SymSamplingAbi {
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
};

struct SymGenResultAbi {
    int64_t produced, resume, read, gave_way, guessed, guessed_right;
    double prompt_ms, decode_ms;
    const char* finish;
};

struct SymOnceOnTokenAbi {
    void* a;
    void* b;
    void* c;
};
struct SymOnceOnProgressAbi {};

using SymGenerateServeFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, void*, void*,
    const std::function<bool(int64_t)>*, bool);
using SymGenerateOnceFn = SymGenResultAbi (*)(
    void*, const std::vector<int32_t>&, const void*, int32_t, int64_t, int64_t,
    const SymSamplingAbi&, const std::atomic<bool>&, SymOnceOnTokenAbi, SymOnceOnProgressAbi,
    const std::function<bool(int64_t)>*, bool);

constexpr char kSymGenerateServeSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L5serveERS0_EUliE1_ZNS_L5serveES2_EUllldbE_EENS0_6ResultERKSt6vectorIiSaIiEERKNS_8PicturesEillRKNS_8SamplingERKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr char kSymGenerateOnceSymbol[] =
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L4onceERS0_RKSt6vectorIiSaIiEERKNS_8PicturesEixRKNS_8SamplingEiEUliE_ZNS_L4onceES2_S7_SA_ixSD_iEUllldbE_EENS0_6ResultES7_SA_illSD_RKSt6atomicIbET_T0_PKSt8functionIFblEEb";
constexpr size_t kSymSessionFollowOffset = 0xc28;
constexpr size_t kSymSessionReadsLogitsOffset = 0xc38;

SymGenerateServeFn original_generate_serve = nullptr;
SymGenerateOnceFn original_generate_once = nullptr;

inline bool sym_sampling_is_greedy(const SymSamplingAbi& s) noexcept {
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}

struct SymFastPicksCtx {
    bool eligible = false;
    const float* base_ptr = nullptr;
    int vocab = 0;
    int valid_rows = 0;
    const Likeliest* picks_ptr = nullptr;
};

thread_local SymFastPicksCtx g_fast_picks{};

inline void sym_fast_picks_clear_window() noexcept {
    g_fast_picks.base_ptr = nullptr;
    g_fast_picks.vocab = 0;
    g_fast_picks.valid_rows = 0;
    g_fast_picks.picks_ptr = nullptr;
}

struct SymFastPicksGuard {
    bool prev_eligible;
    explicit SymFastPicksGuard(bool eligible) noexcept : prev_eligible(g_fast_picks.eligible) {
        g_fast_picks = {};
        g_fast_picks.eligible = eligible;
    }
    ~SymFastPicksGuard() noexcept {
        // Restore ONLY outer eligibility and ALWAYS clear window ticket so nested/re-entrant calls
        // can never resurrect stale picks from a clobbered h_picks_ buffer.
        g_fast_picks = {};
        g_fast_picks.eligible = prev_eligible;
    }
};

inline bool sym_session_fast_picks_eligible(const void* session_self, const SymSamplingAbi& s,
                                            bool prefill_only) noexcept {
    if (!session_self || prefill_only || !sym_sampling_is_greedy(s)) {
        return false;
    }
    const auto* base = static_cast<const uint8_t*>(session_self);
    const void* follow_ptr = nullptr;
    bool reads_logits = false;
    std::memcpy(&follow_ptr, base + kSymSessionFollowOffset, sizeof(follow_ptr));
    std::memcpy(&reads_logits, base + kSymSessionReadsLogitsOffset, sizeof(reads_logits));
    return (follow_ptr == nullptr) && !reads_logits;
}

SymGenResultAbi musa_generate_serve(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                    int32_t pad, int64_t turn_at, int64_t max_new,
                                    const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                    void* on_token, void* on_progress,
                                    const std::function<bool(int64_t)>* between, bool prefill_only) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env()) {
        return original_generate_serve(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                       on_token, on_progress, between, prefill_only);
    }
#endif
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_serve(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                   on_token, on_progress, between, prefill_only);
}

SymGenResultAbi musa_generate_once(void* self, const std::vector<int32_t>& ids, const void* pictures,
                                   int32_t pad, int64_t turn_at, int64_t max_new,
                                   const SymSamplingAbi& s, const std::atomic<bool>& stop,
                                   SymOnceOnTokenAbi on_token, SymOnceOnProgressAbi on_progress,
                                   const std::function<bool(int64_t)>* between, bool prefill_only) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env()) {
        return original_generate_once(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                      on_token, on_progress, between, prefill_only);
    }
#endif
    SymFastPicksGuard guard(sym_session_fast_picks_eligible(self, s, prefill_only));
    return original_generate_once(self, ids, pictures, pad, turn_at, max_new, s, stop,
                                  on_token, on_progress, between, prefill_only);
}

int musa_most_likely(const float* logits, int n) {
#if defined(STRATA_USE_HIP)
    if (!gm::sym_tp2_enabled_by_env() && !gm::sym_tp3_enabled_by_env()) {
        return original_most_likely(logits, n);
    }
#endif
    if (g_fast_picks.valid_rows > 0 && g_fast_picks.base_ptr && g_fast_picks.picks_ptr &&
        logits && g_fast_picks.vocab > 0 && n == g_fast_picks.vocab) {
        const uintptr_t p_addr = reinterpret_cast<uintptr_t>(logits);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(g_fast_picks.base_ptr);
        const size_t stride_bytes = size_t(g_fast_picks.vocab) * sizeof(float);
        const size_t total_bytes = size_t(g_fast_picks.valid_rows) * stride_bytes;
        if (p_addr >= base_addr) {
            const size_t byte_off = size_t(p_addr - base_addr);
            if (byte_off < total_bytes && (byte_off % stride_bytes) == 0u) {
                const int row = int(byte_off / stride_bytes);
                return g_fast_picks.picks_ptr[row].token;
            }
        }
    }
    return original_most_likely(logits, n);
}
#endif

#include "seams_musa_sym_pp.inl"


#if defined(__MUSA_BUILD__)

std::unique_ptr<Engine> musa_engine_open(const Options& o) {
    struct DraftReqGuard {
        int prev;
        ~DraftReqGuard() { g_sym_tp2_open_draft_req = prev; }
    } drg{g_sym_tp2_open_draft_req};
    g_sym_tp2_open_draft_req = o.draft ? 1 : 0;
    auto eng = original_engine_open(o);
    return eng;
}

void musa_engine_load(Engine* e, const Options& o) {
#if defined(__MUSA_BUILD__)
    const bool pinned = gm::MusaWeightUpload::enabled();
#endif
    if (e && e->split_ && gm::sym_tp2_enabled_by_env() && dynamic_cast<Qwen4*>(e) != nullptr) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        if ((dev == 0 || dev == 1) && gm::sym_tp2_init_runtime()) {
            e->lo_ = 0;
            e->end_ = -1;
            Options so = o;
            if (g_sym_tp2_open_draft_req >= 0) {
                so.draft = (g_sym_tp2_open_draft_req != 0);
            }
            gm::SymTp2EngineInfo pre{};
            pre.engine = e;
            pre.stream = nullptr;
            pre.rank = dev;
            (void)gm::sym_tp2_register_engine(pre);
            try {
                original_engine_load(e, so);
            } catch (...) {
                gm::sym_tp2_unregister_engine(e);
                throw;
            }
            gm::sym_tp2_update_engine_stream(e, e->st_);
            return;
        }
    }
    // Wave X42-B: Single-GPU compact U3 load slimming (stage_mib 128->1 saves 127 MiB;
    // prompt_batch > 256 -> 256 halves draft state_floats rows_*dh on <= 18 GiB cards).
    if (e && !e->split_ && !e->next_ && dynamic_cast<Qwen4*>(e) != nullptr) {
        const char* u3_env = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
        const bool u3_req = u3_env &&
            ((u3_env[0] == '1' && u3_env[1] == '\0') ||
             std::strcmp(u3_env, "main") == 0 || std::strcmp(u3_env, "MAIN") == 0 ||
             std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0);
        if (u3_req) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                total_b > 0 && total_b <= (size_t(18) << 30)) {
                Options so = o;
                bool trimmed = false;
                if (so.stage_mib == 0) {
                    so.stage_mib = 1;
                    trimmed = true;
                }
                if (so.draft && so.batch > 0 && so.prompt_batch > 256) {
                    so.prompt_batch = 256;
                    trimmed = true;
                }
                if (trimmed) {
                    std::fprintf(stderr,
                                 "[herd-musa] single-GPU U3 compact load on dev=%d (total=%zu MiB): "
                                 "stage_mib=%d->%d prompt_batch=%d->%d\n",
                                 e->device_, total_b >> 20,
                                 o.stage_mib, so.stage_mib, o.prompt_batch, so.prompt_batch);
                    original_engine_load(e, so);
                    return;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
    }
#if defined(__MUSA_BUILD__)
    if (e && e->split_ && dynamic_cast<Qwen4*>(e) &&
        imma_repack_active() && !gm::sym_tp2_enabled_by_env()) {
        // Wave S80-2M: Split-PP (e->split_) disables lend/widens in upstream engine.cpp,
        // causing default stage_mib==0 to dmalloc 2048 MiB capped to 1 full layer (~502/562 MiB/GPU)
        // of unused expert staging buffer even though U3 packs 100% of routed experts into VRAM.
        // Mirror Wave X42-B on <= 18 GiB MUSA cards when HERD_MUSA_U3_EXPERTS is active.
        Options so = o;
        if (so.stage_mib == 0) {
            const char* u3_env = ::herd::env_str("HERD_MUSA_U3_EXPERTS");
            const bool u3_req = u3_env &&
                ((u3_env[0] == '1' && u3_env[1] == '\0') ||
                 std::strcmp(u3_env, "main") == 0 || std::strcmp(u3_env, "MAIN") == 0 ||
                 std::strcmp(u3_env, "auto") == 0 || std::strcmp(u3_env, "AUTO") == 0);
            if (u3_req) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    total_b > 0 && total_b <= (size_t(18) << 30)) {
                    so.stage_mib = 1;
                    int cur_dev = e->device_;
                    if (cur_dev < 0) (void)cudaGetDevice(&cur_dev);
                    std::fprintf(stderr,
                                 "[herd-musa] split-PP U3 compact stage on dev=%d (total=%zu MiB): "
                                 "stage_mib=0->1\n",
                                 cur_dev, total_b >> 20);
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        if (pinned) {
            gm::MusaWeightUpload upload(e, pinned);
            original_engine_load(e, so);
            upload.finish(e->device_);
            return;
        }
        original_engine_load(e, so);
        return;
    }
#endif
    original_engine_load(e, o);
}
#endif

#include "seams_rocm_dispatch.inl"

int register_seams() {
    enum class Pad { none, clang, compiler };
    bool prompt_only = false;
#if !defined(STRATA_USE_HIP)
    prompt_only = ::herd::env_flag_01("HERD_GROUPED_MOE_INKLING_PREFILL_ONLY", false);
#endif
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
        Pad pad = Pad::none;
        bool grouped_prompt = false;
        bool enabled = true;
    } seams[] = {
        {"_ZN6strata4poly6Engine8lin_pairERKNS0_3DevES4_PKfPfS7_iPKv", "grouped-moe.wide-q8-pair", herd::raw(&lin_pair), reinterpret_cast<void**>(&original_lin_pair), Pad::compiler},
        {"_ZN6strata7kernels21native_mmvq_ids_groupEPKiiPvS3_", "grouped-moe.assignments", herd::raw(&make_groups), reinterpret_cast<void**>(&original_group), Pad::clang},
        {"_ZN6strata7kernels15native_mmvq_idsEiRKNS0_7MmvqIdsEiiiPv", "grouped-moe.routed", herd::raw(&routed), reinterpret_cast<void**>(&original_ids), Pad::clang},
        {"_ZN6strata7kernels16native_q8_0_mmvqEPKvS2_PfiiiPv", "grouped-moe.q8", herd::raw(&dense), reinterpret_cast<void**>(&original_dense), Pad::clang},
        {"_ZN6strata7kernels16native_mmvq_pairEiPKvS2_S2_PfS3_iiiPvi", "grouped-moe.q8-pair", herd::raw(&pair), reinterpret_cast<void**>(&original_pair), Pad::clang},
        {"_ZN6strata4poly6Engine8moe_cardERNS0_5LayerEiibiib", "grouped-moe.wide-route", herd::raw(&moe_card), reinterpret_cast<void**>(&original_moe)},
        {"_ZN6strata4poly6Engine7lin_rawERKNS0_3DevEPKfPfiPKvib", "grouped-moe.wide-q8", herd::raw(&lin_raw), reinterpret_cast<void**>(&original_lin), Pad::compiler},
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly11q4_qsa_topkEPKfiPiiS3_iiliPvPKx", "grouped-moe.rocm-qsa-topk",
         herd::raw(&rocm_qsa_topk_hook), reinterpret_cast<void**>(&original_rocm_qsa_topk),
         Pad::compiler, false, true},
        {"_ZN6strata4poly13q4_qsa_attendEPKfPKtS4_NS0_4Kvq8ES5_PKiiS7_PfS8_miiiifiPv", "grouped-moe.rocm-qsa-attend",
         herd::raw(&rocm_qsa_attend_hook), reinterpret_cast<void**>(&original_rocm_qsa_attend),
         Pad::compiler, false, true},
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.routed-prefill", herd::raw(&routed_prefill), reinterpret_cast<void**>(&original_prefill), Pad::compiler},
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.fp32", herd::raw(&fp32), reinterpret_cast<void**>(&original_fp32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.fp32-pair", herd::raw(&fp32_pair), reinterpret_cast<void**>(&original_fp32_pair), Pad::clang},
        {"_ZN6strata4poly6Qwen3510moe_sharedERKNS0_5LayerEii", "grouped-moe.shared-decode", herd::raw(&shared), reinterpret_cast<void**>(&original_shared)},
#endif
        {"_ZN6strata4poly5Qwen410moe_sharedERKNS0_5LayerEii", "grouped-moe.qwen4-shared-decode", herd::raw(&q4_shared), reinterpret_cast<void**>(&original_q4_shared)},
#if defined(HERD_IMMA_REPACK_ENGINE)
        {"_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i", "grouped-moe.qwen4-gr-finish", herd::raw(&q4_gr_finish), reinterpret_cast<void**>(&original_q4_gr_finish)},
        {"_ZN6strata4poly5Qwen47gr_readERKNS1_9GrWeightsEPKfPfPvS7_i", "grouped-moe.qwen4-gr-read", herd::raw(&q4_gr_read_musa), reinterpret_cast<void**>(&original_q4_gr_read), Pad::compiler},
        {"_ZN6strata4poly5Qwen419gr_read_after_writeERKNS1_9GrWeightsEPfPKfS7_S5_PvS5_i", "grouped-moe.qwen4-gr-read-after-write", herd::raw(&q4_gr_read_after_write_musa), reinterpret_cast<void**>(&original_q4_gr_read_after_write), Pad::compiler},
#if defined(STRATA_USE_HIP)
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1), Pad::compiler},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat), Pad::compiler},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write), Pad::compiler},
        {"_ZN6strata4poly11q4_gr_writeEPfPKfS3_iiiPv", "grouped-moe.qwen4-gr-write", herd::raw(&q4_gr_write_seam), reinterpret_cast<void**>(&original_q4_gr_write), Pad::compiler},
#else
        {"_ZN6strata4poly19q4_mul_sigmoid_q8_1EPKfS2_PviiiS3_", "grouped-moe.qwen4-mul-sigmoid-q8", herd::raw(&q4_mul_sigmoid_q8_1_seam), reinterpret_cast<void**>(&original_q4_mul_sigmoid_q8_1)},
        {"_ZN6strata4poly16q4_mtp_eh_concatEPKfS2_S2_S2_PfiiifPv", "grouped-moe.qwen4-mtp-eh-concat", herd::raw(&q4_mtp_eh_concat_seam), reinterpret_cast<void**>(&original_q4_mtp_eh_concat), Pad::compiler},
        {"_ZN6strata4poly23q4_moe_combine_gr_writeEPfPKfS3_S3_S3_S3_PKiS3_S1_liiiiPv", "grouped-moe.qwen4-moe-combine-gr-write", herd::raw(&q4_moe_combine_gr_write_seam), reinterpret_cast<void**>(&original_q4_moe_combine_gr_write)},
#endif
        {"_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii", "grouped-moe.qwen4-lin-mixed", herd::raw(&q4_lin_mixed), reinterpret_cast<void**>(&original_q4_lin_mixed)},
        {"_ZNK6strata4poly5Qwen413moe_sum_laterEi", "grouped-moe.qwen4-moe-sum-later", herd::raw(&q4_moe_sum_later), reinterpret_cast<void**>(&original_q4_moe_sum_later)},
        {"_ZN6strata4poly6Engine9upload_asEPKNS_10TensorInfoERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEllNS1_4WantEPFffE", "grouped-moe.musa-imma-upload-as", herd::raw(&musa_upload_as), reinterpret_cast<void**>(&original_upload_as), Pad::compiler},
        {"_ZN6strata4poly6Engine17fill_expert_cacheEv", "grouped-moe.musa-imma-fill-experts", herd::raw(&musa_fill_expert_cache), reinterpret_cast<void**>(&original_fill_expert_cache), Pad::compiler},
        {"_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE", "grouped-moe.musa-imma-moe-host", herd::raw(&musa_moe_host), reinterpret_cast<void**>(&original_moe_host), Pad::compiler},
        {"_ZN6strata4poly6Engine10moe_routerERKNS0_5LayerEi", "grouped-moe.musa-moe-router", herd::raw(&musa_moe_router), reinterpret_cast<void**>(&original_moe_router), Pad::compiler},
#endif
#if defined(__MUSA_BUILD__)
        {"_ZN6strata4poly8gemv_f32EPKfS2_PfiiiiPv", "grouped-moe.musa-fp32", herd::raw(&musa_gemv_f32_seam), reinterpret_cast<void**>(&original_musa_gemv_f32), Pad::clang},
        {"_ZN6strata4poly9gemv_pairEiPKvS2_PKfPfS5_iiiiPv", "grouped-moe.musa-fp32-pair", herd::raw(&musa_gemv_pair_seam), reinterpret_cast<void**>(&original_musa_gemv_pair), Pad::clang},
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.musa-sym-pp-step3", herd::raw(&musa_sym_pp_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "grouped-moe.musa-sym-pp-step4", herd::raw(&musa_sym_pp_step4), reinterpret_cast<void**>(&original_sym_step4), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.musa-sym-pp-draft-many", herd::raw(&musa_sym_pp_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine9keep_stepEPKi", "grouped-moe.musa-sym-pp-keep-step", herd::raw(&musa_sym_pp_keep_step), reinterpret_cast<void**>(&original_sym_keep_step), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.musa-sym-pp-eval", herd::raw(&musa_sym_pp_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.musa-sym-pp-read", herd::raw(&musa_sym_pp_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.musa-sym-pp-window", herd::raw(&musa_sym_pp_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.musa-sym-pp-draft", herd::raw(&musa_sym_pp_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.musa-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.musa-engine-open", herd::raw(&musa_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.musa-engine-load", herd::raw(&musa_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly6Engine3h2dEPvPKvm", "grouped-moe.musa-engine-h2d", herd::raw(&musa_engine_h2d), reinterpret_cast<void**>(&original_engine_h2d), Pad::compiler},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.musa-engine-destroy", herd::raw(&musa_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#elif defined(STRATA_USE_HIP)
        {"_ZN6strata4poly6Engine4stepEPKiS3_i", "grouped-moe.rocm-sym-tp2-step3", herd::raw(&rocm_sym_tp2_step3), reinterpret_cast<void**>(&original_sym_step3), Pad::compiler},
        {"_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "grouped-moe.rocm-sym-tp2-step4", herd::raw(&rocm_sym_tp2_step4), reinterpret_cast<void**>(&original_sym_step4), Pad::compiler},
        {"_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "grouped-moe.rocm-sym-tp2-draft-many", herd::raw(&rocm_sym_tp2_draft_many), reinterpret_cast<void**>(&original_sym_draft_many), Pad::compiler},
        {"_ZN6strata4poly6Engine9keep_stepEPKi", "grouped-moe.rocm-sym-tp2-keep-step", herd::raw(&rocm_sym_tp2_keep_step), reinterpret_cast<void**>(&original_sym_keep_step), Pad::compiler},
        {"_ZN6strata4poly6Engine4evalEPKiib", "grouped-moe.rocm-sym-tp2-eval", herd::raw(&rocm_sym_tp2_eval), reinterpret_cast<void**>(&original_sym_eval), Pad::compiler},
        {"_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi", "grouped-moe.rocm-sym-tp2-read", herd::raw(&rocm_sym_tp2_read), reinterpret_cast<void**>(&original_sym_read), Pad::compiler},
        {"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.rocm-sym-tp2-window", herd::raw(&rocm_sym_tp2_window), reinterpret_cast<void**>(&original_sym_window), Pad::compiler},
        {"_ZN6strata4poly6Engine4keepEi", "grouped-moe.rocm-sym-tp2-keep", herd::raw(&rocm_sym_tp2_keep), reinterpret_cast<void**>(&original_sym_keep), Pad::compiler},
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.rocm-sym-tp2-draft", herd::raw(&rocm_sym_tp2_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.qwen4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen410draft_rowsEPKiii", "grouped-moe.qwen4-draft-rows", herd::raw(&musa_q4_draft_rows), reinterpret_cast<void**>(&original_q4_draft_rows), Pad::compiler},
        {rocm_gdn_symbol, "grouped-moe.qwen4-gdn-prof",
         herd::raw(&rocm_gdn_hook),
         reinterpret_cast<void**>(&original_q4_gdn_prof), Pad::compiler},
        {"_ZN6strata4poly16gdn_step_sigmoidEPfS1_S1_PKfS3_S1_S3_S3_S1_iiiifPvS1_mj", "grouped-moe.rocm-gdn-step-sigmoid-split", herd::raw(&rocm_gdn_step_sigmoid_seam), reinterpret_cast<void**>(&original_gdn_step_sigmoid), Pad::compiler},
        {"_ZN6strata4poly21gdn_step_seqs_sigmoidEPfS1_S1_PKfS3_RKNS0_9SeqStatesES3_S3_S1_iiiifPv", "grouped-moe.rocm-gdn-step-seqs-sigmoid-split", herd::raw(&rocm_gdn_step_seqs_sigmoid_seam), reinterpret_cast<void**>(&original_gdn_step_seqs_sigmoid), Pad::compiler},
        {"_ZN6strata4poly5Qwen44attnERNS1_5BlockEili", "grouped-moe.qwen4-attn-prof", herd::raw(&q4_attn_prof_seam), reinterpret_cast<void**>(&original_q4_attn_prof), Pad::compiler},
        {"_ZN6strata4poly11most_likelyEPKfi", "grouped-moe.rocm-most-likely", herd::raw(&musa_most_likely), reinterpret_cast<void**>(&original_most_likely), Pad::compiler},
        {"_ZN6strata4poly6Engine4openERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-open", herd::raw(&rocm_sym_tp2_engine_open), reinterpret_cast<void**>(&original_engine_open), Pad::compiler},
        {"_ZN6strata4poly6Engine4loadERKNS0_7OptionsE", "grouped-moe.rocm-sym-tp2-engine-load", herd::raw(&rocm_sym_tp2_engine_load), reinterpret_cast<void**>(&original_engine_load), Pad::compiler},
        {"_ZN6strata4poly5Qwen413load_geometryEv", "grouped-moe.rocm-sym-tp2-q4-geometry", herd::raw(&rocm_sym_tp2_q4_load_geometry), reinterpret_cast<void**>(&original_q4_load_geometry), Pad::compiler},
        {"_ZN6strata4poly6EngineD2Ev", "grouped-moe.rocm-engine-destroy", herd::raw(&rocm_engine_destroy), reinterpret_cast<void**>(&original_musa_engine_destroy), Pad::compiler},
#endif
        {"_ZN6strata4poly6Qwen3510route_cardEiiPiPf", "grouped-moe.route-group", herd::raw(&route_card), reinterpret_cast<void**>(&original_route_card)},
        {"_ZN6strata4poly5Qwen410route_cardEiiPiPf", "grouped-moe.qwen4-route-group", herd::raw(&q4_route_card), reinterpret_cast<void**>(&original_q4_route_card)},
        {"_ZN6strata4poly8Inkling210route_cardEiiPiPf", "grouped-moe.inkling-route-group", herd::raw(&ink_route_card), reinterpret_cast<void**>(&original_ink_route_card)},
        {"_ZN6strata4poly6Engine8moe_rowsERNS0_5LayerEii", "grouped-moe.prompt", herd::raw(&moe_rows), reinterpret_cast<void**>(&original_moe_rows), Pad::compiler, true},
#if !defined(STRATA_USE_HIP)
        {"_ZN6strata7kernels17native_mmvq_slotsEiRKNS0_9MmvqSlotsEiiiPv", "grouped-moe.inkling-slots", herd::raw(&slots), reinterpret_cast<void**>(&original_slots), Pad::compiler},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels16gemm_iq_i8_takesEii", "grouped-moe.musa-i8-takes", herd::raw(&musa_i8_takes), reinterpret_cast<void**>(&original_i8_takes), Pad::compiler, true},
        {"_ZN6strata4poly8gemm_f32EPvPKfS3_Pfiiii", "grouped-moe.musa-gemm-f32", herd::raw(&musa_gemm_f32_seam), reinterpret_cast<void**>(&original_gemm_f32), Pad::compiler, true},
#endif
        {"_ZN6strata7kernels18gemm_iq_i8_groupedEiPKvmiiS2_lPKiiiS4_PflPvS4_PKl", "grouped-moe.prompt-i8", herd::raw(&i8_prefill), reinterpret_cast<void**>(&original_i8_prefill), Pad::compiler, true},
        {"_ZN6strata7kernels19gemm_iq_f16_groupedEiPKvmiiS2_iPKiiiPfiPv", "grouped-moe.prompt-product", herd::raw(&f16_prefill), reinterpret_cast<void**>(&original_f16_prefill), Pad::compiler, true},
#endif
        {"_ZN6strata4poly17swiglu_clamp_rowsEPKfPfiifPvPKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu", herd::raw(&swiglu_rows), reinterpret_cast<void**>(&original_swiglu_rows), Pad::clang},
#if !defined(STRATA_GPU_METAL)
        {"_ZN6strata4poly20swiglu_clamp_q8_rowsEPKfPviifS3_PKNS0_12ExpertScalesE", "grouped-moe.routed-swiglu-q8", herd::raw(&swiglu_q8_rows), reinterpret_cast<void**>(&original_swiglu_q8_rows), Pad::clang},
#endif
        {"_ZN6strata7kernels20native_quantize_q8_1EPKfPviiS3_", "grouped-moe.routed-quantize", herd::raw(&quantize), reinterpret_cast<void**>(&original_quantize), Pad::clang},
#if defined(__MUSA_BUILD__)
        {"_ZN6strata7kernels11native_mmvqEiPKvS2_PfiiiPv", "grouped-moe.musa-native-mmvq-u3", herd::raw(&musa_native_mmvq), reinterpret_cast<void**>(&original_native_mmvq), Pad::compiler},
#endif
    };
    // Qualify the CUDA prompt products without changing resident decode math.
    int registered = 0;
    for (const auto& seam : seams) {
        if (!seam.enabled) continue;
        if (prompt_only && !seam.grouped_prompt) continue;
        void* target = herd::resolve(seam.symbol);
        if (!target) {
            std::fprintf(stderr, "[herd] grouped-moe: required symbol %s not found\n", seam.symbol);
            std::abort();
        }
        if (seam.pad != Pad::none)
            gm::prepare_hook_pad(target, seam.symbol,
#if defined(STRATA_USE_HIP)
                                 seam.pad == Pad::compiler
#else
                                 true
#endif
            );
        (void)herd::add_for(module, seam.name, target, seam.replacement, seam.original, nullptr);
        ++registered;
    }
#if defined(HERD_IMMA_REPACK_ENGINE)
    // Wave L5 + Wave R3-A: Optional single-stream Session::generate hooks (serve & once) for MTP fast_picks.
    // Resolved optionally so engine-only test binaries without main.cpp never abort.
    const struct {
        const char* symbol;
        const char* name;
        void* replacement;
        void** original;
    } opt_seams[] = {
        {kSymGenerateServeSymbol, "grouped-moe.musa-generate-serve", herd::raw(&musa_generate_serve),
         reinterpret_cast<void**>(&original_generate_serve)},
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        {kRocmAttendSymbol, "grouped-moe.rocm-attend-split", herd::raw(&rocm_attend_hook),
         reinterpret_cast<void**>(&original_rocm_attend)},
#endif
        {kSymGenerateOnceSymbol, "grouped-moe.musa-generate-once", herd::raw(&musa_generate_once),
         reinterpret_cast<void**>(&original_generate_once)},
    };
    for (const auto& opt : opt_seams) {
        if (void* target = herd::resolve(opt.symbol)) {
            gm::prepare_hook_pad(target, opt.symbol, true);
            (void)herd::add_for(module, opt.name, target, opt.replacement, opt.original, nullptr);
            ++registered;
        }
    }
#endif
    return registered;
}
} // namespace

#include "seams_musa_bgen_tp3.inl"

#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_sym_cleanup_all() noexcept __attribute__((weak));
extern "C" void herd_musa_free_prefill_scratches(int dev) noexcept __attribute__((weak));

// Wave L5 (Mystery 2 fix): Safe MUSA Engine pre-destructor sequence invoked before ~Engine():
//   1. Tear down sym_pp P2P allocations while both Engines are still alive (before next_.reset());
//   2. Synchronize streams and destroy ALL GraphExecs BEFORE ~Engine() calls cudaFree(dev_allocs_),
//      eliminating mtgpu 5.2.0 BO reference retention on GPU1 e1->dense_ (720 / 772 MiB leak!);
//   3. Reclaim grouped-moe per-Engine static GPU allocations (g_draft_slots);
//   4. Optionally suppress ~Engine() cudaStreamDestroy(st_) on P2P-touched streams to avoid
//      mtgpu 5.2.0 / libmusart glibc `corrupted double-linked list` SIGABRT on process exit.
extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
    if (!e) return;

    static std::atomic<bool> s_sym_pp_ever_active{false};
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);

    // Step 1: When tearing down the head engine (e->next_ != nullptr), drain both devices and release
    // cross-card P2P inbox/flag allocations BEFORE next_.reset() tears down GPU1 Engine.
    if (e->next_ && herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
    } else if (herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    if (e->next_ && herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->next_->st_));
        herd::grouped_moe::sym_tp2_cleanup_all();
    } else if (herd::grouped_moe::sym_tp2_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
    }
    herd::grouped_moe::sym_tp2_unregister_engine(e);

    // Step 2: Synchronize streams and destroy every captured GraphExec BEFORE ~Engine() calls cudaFree(dev_allocs_)!
    (void)cudaSetDevice(e->device_);
    if (e->swap_st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->swap_st_));
    if (e->up_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->up_));
    if (e->rs_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->rs_));
    if (e->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& lru = sym_graph_lru(dev_idx);
    lru.erase(std::remove_if(lru.begin(), lru.end(),
                             [e](const SymGraphLruSlot& s) { return s.eng == e; }),
              lru.end());

    try {
        ++e->rec_call_;
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    } catch (...) {
    }
    for (void* g : e->graphs_) {
        if (g) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
    }
    e->graphs_.clear();
    e->step_passes_.clear();
    e->rec_made_.clear();
    (void)cudaGetLastError();

    // Step 3: Free per-Engine resident device slot tables allocated by grouped-moe.
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) {
            if (g_draft_slots[i].dev_slots) {
                (void)cudaFree(g_draft_slots[i].dev_slots);
                g_draft_slots[i].dev_slots = nullptr;
            }
            g_draft_slots[i].eng = nullptr;
            g_draft_slots[i].n_expert = 0;
            break;
        }
    }
    g_draft_slots_lock.store(false, std::memory_order_release);
    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);
    gm::imma_release_u4_scratch(e->device_);
    gm::imma_release_repack_scratch(e->device_);
    gm::sym_pp_dev_embed_cleanup();

    // Step 4: Guard against mtgpu 5.2.0 / libmusart heap corruption (`corrupted double-linked list`)
    // when ~Engine() calls cudaStreamDestroy on P2P-touched e->st_ during process shutdown.
    if (s_sym_pp_ever_active.load(std::memory_order_relaxed)) {
        e->st_ = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}
#endif // __MUSA_BUILD__

#if defined(HERD_IMMA_REPACK_ENGINE)
// Wave M1 (O-07 / P0-1) + Wave R3-C: Zero-coupling weak-linkable C ABI for leapquant-v3 to fuse 30-layer GDN
// wqkv_gate(U4) + beta_alpha(U8) with inline conv4 + SiLU + past/snap_past + alpha/beta epilogue (0 barriers!).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r1(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r2(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave M10-D: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in {1..4}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x || rows < 1 || rows > 4) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_rN(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave X40-2a: Zero-coupling weak-linkable C ABI for single-seq GDN causal windows (rows in [5..8]).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    if (!wqkv_gate_p || !ba_p || !x || rows < 5 || rows > 8) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    return gm::imma_mixed2_gdn_conv_gates_r8(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}

// Wave M10-S4B + Wave CDM-9C2: Zero-coupling weak-linkable C ABI for multi-seq GDN O-07 fusion (rows in 2..8, n_seq in 1..4).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
#if defined(STRATA_USE_HIP) || defined(__MUSA_BUILD__)
    if (!imma_repack_active()) return false;
#endif
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (rows < 2 || rows > 8 || n_seq < 1 || n_seq > 4) return false;
    if (!seq_first || !seq_rows || !seq_past || !seq_snap) return false;
    // Per-sequence value gate (fail-closed -> upstream fallback, never abort:
    // these are runtime slice data, not operator config). The callee also
    // re-validates the exact disjoint partition; this early exit keeps absurd
    // slices out of descriptor packing on the weak-link boundary.
    for (int i = 0; i < n_seq; ++i) {
        if (seq_first[i] < 0 || seq_rows[i] < 1 || seq_rows[i] > 2 || seq_first[i] + seq_rows[i] > rows) return false;
    }
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    gm::ImmaGdnSeqConv4 sc{};
    sc.n_seq = n_seq;
    if (n_seq > 0) { sc.first0 = seq_first[0]; sc.rows0 = seq_rows[0]; sc.past0 = seq_past[0]; sc.snap0 = seq_snap[0]; }
    if (n_seq > 1) { sc.first1 = seq_first[1]; sc.rows1 = seq_rows[1]; sc.past1 = seq_past[1]; sc.snap1 = seq_snap[1]; }
    if (n_seq > 2) { sc.first2 = seq_first[2]; sc.rows2 = seq_rows[2]; sc.past2 = seq_past[2]; sc.snap2 = seq_snap[2]; }
    if (n_seq > 3) { sc.first3 = seq_first[3]; sc.rows3 = seq_rows[3]; sc.past3 = seq_past[3]; sc.snap3 = seq_snap[3]; }
#if defined(__MUSA_BUILD__)
    if (g_packed_dparity.active && g_packed_dparity.d_parity) {
        sc.d_parity = g_packed_dparity.d_parity;
    }
#endif
    if (rows <= 4 && gm::imma_mixed2_u4u8_inline_gdn_conv_seqs4(
            d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, sc,
            qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream)) {
        return true;
    }
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
        d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}

#if defined(STRATA_USE_HIP)
// Wave R12-C: Zero-coupling weak-linkable C ABI for ROCm HIP multi-seq GDN O-07 fusion (rows in 2..16, n_seq in 1..8).
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs8(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
    if (!imma_repack_active()) return false;
    if (!wqkv_gate_p || !ba_p || !x) return false;
    if (rows < 2 || rows > 16 || n_seq < 1 || n_seq > 8) return false;
    if (!seq_first || !seq_rows || !seq_past || !seq_snap) return false;
    for (int i = 0; i < n_seq; ++i) {
        if (seq_first[i] < 0 || seq_rows[i] < 1 || seq_rows[i] > 2 || seq_first[i] + seq_rows[i] > rows) {
            return false;
        }
    }
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    const gm::ImmaGrMatDesc d_wqkv{
        u4_wqkv->base, u4_wqkv->scales_off, u4_wqkv->wsums_off,
        u4_wqkv->n_in, u4_wqkv->n_out,
        (u4_wqkv->n_out_padded > 0) ? u4_wqkv->n_out_padded : u4_wqkv->n_out,
        true, wqkv_scale, false};
    const gm::ImmaGrMatDesc d_ba{
        u8_ba->base, u8_ba->scales_off, u8_ba->wsums_off,
        u8_ba->n_in, u8_ba->n_out,
        (u8_ba->n_out_padded > 0) ? u8_ba->n_out_padded : u8_ba->n_out,
        false, ba_scale, false};
    gm::ImmaGdnSeqConv8 sc{};
    sc.n_seq = n_seq;
    for (int i = 0; i < n_seq; ++i) {
        sc.first[i] = seq_first[i];
        sc.rows[i] = seq_rows[i];
        sc.past[i] = seq_past[i];
        sc.snap[i] = seq_snap[i];
    }
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8_gdn_scratch(x, 2048, rows, stream, &cx)) return false;
    return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
        d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
        qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}
#endif // STRATA_USE_HIP
#endif // HERD_IMMA_REPACK_ENGINE

#if defined(__MUSA_BUILD__)
// Wave M6-C: Zero-coupling weak-linkable C ABI for turboquant-kv to fuse 10+1 QSA layers
// (imma_mixed3/4 projection + q4_prep_5in1 into 1x 87/86-CTA U8-first kernel, rows in {1, 2}).
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream) noexcept {
    (void)wq_p; (void)wq_scale; (void)wq_n_in; (void)wq_n_out;
    (void)wk_p; (void)wk_scale; (void)wk_n_in; (void)wk_n_out;
    (void)wv_p; (void)wv_scale; (void)wv_n_in; (void)wv_n_out;
    (void)widx_p; (void)widx_scale; (void)widx_n_in; (void)widx_n_out;
    (void)x; (void)qg_out; (void)q_out; (void)q_norm; (void)k_norm;
    (void)k_codes; (void)k_scales; (void)v_codes; (void)v_scales;
    (void)idx_k_norm; (void)idx_raw_ring; (void)idx_pool;
    (void)idx_block; (void)n_rot; (void)theta_scale;
    (void)pos; (void)turn0; (void)rows; (void)eps;
    (void)at; (void)hot_k; (void)hot_v; (void)stream;
    return false;
}

// RC-5: Format-aware companion to herd_imma_qsa_mixed_prep_rN (preserves locked 39-param C ABI above).
// Delegates to herd_imma_qsa_mixed_prep_rN when idx_fmt == 0; supports quantized idx_pool (1=Q4G32, 2=Q8G16)
// via imma_qsa_mixed_prep_rN + herd::idx_pool_quant::encode_block_128_smem on SMEM sm.saw.sv[1].
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN_fmt(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream, int idx_fmt) noexcept {
    if (idx_fmt == 0) {
        return herd_imma_qsa_mixed_prep_rN(
            wq_p, wq_scale, wq_n_in, wq_n_out,
            wk_p, wk_scale, wk_n_in, wk_n_out,
            wv_p, wv_scale, wv_n_in, wv_n_out,
            widx_p, widx_scale, widx_n_in, widx_n_out,
            x, qg_out, q_out, q_norm, k_norm,
            k_codes, k_scales, v_codes, v_scales,
            idx_k_norm, idx_raw_ring, idx_pool,
            idx_block, n_rot, theta_scale,
            pos, turn0, rows, eps,
            at, hot_k, hot_v, stream);
    }
    if (idx_fmt != 1 && idx_fmt != 2) return false;
#if defined(HERD_IMMA_REPACK_ENGINE)
    if (!imma_repack_active()) return false;
    if (!wq_p || !wk_p || !wv_p || !x || !qg_out || !q_out ||
        !k_codes || !k_scales || !v_codes || !v_scales || !stream) {
        return false;
    }
    if ((rows < 1 || rows > 3) || wq_n_in != 2048 || wk_n_in != 2048 || wv_n_in != 2048) return false;
    if (wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    const bool has_idx = (idx_block > 0 && widx_p != nullptr);
    if (idx_block > 0) {
        if (!has_idx || widx_n_in != 2048 || widx_n_out != 128 || idx_block > 31) return false;
        if (!idx_k_norm || !idx_raw_ring || !idx_pool) return false;
    }
    auto resolve_mat = [](const void* p, float scale, int n_in, int n_out, gm::ImmaGrMatDesc& out) -> bool {
        if (!p) return false;
        if (const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0 || u4->n_in != n_in || u4->n_out != n_out) return false;
            out = {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                   (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out, true, scale, false};
            return true;
        }
        if (const gm::ImmaU8Meta* u8 = gm::imma_lookup_u8(p)) {
            if (u8->n_in != n_in || u8->n_out != n_out) return false;
            out = {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                   (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out, false, scale, false};
            return true;
        }
        return false;
    };
    gm::ImmaQsaMixedPrepDesc desc{};
    if (!resolve_mat(wq_p, wq_scale, wq_n_in, wq_n_out, desc.wq)) return false;
    if (!resolve_mat(wk_p, wk_scale, wk_n_in, wk_n_out, desc.wk)) return false;
    if (!resolve_mat(wv_p, wv_scale, wv_n_in, wv_n_out, desc.wv)) return false;
    if (has_idx && !resolve_mat(widx_p, widx_scale, widx_n_in, widx_n_out, desc.widx)) return false;
    desc.has_idx = has_idx;
    desc.x = x;
    desc.qg_out = qg_out;
    desc.q_out = q_out;
    desc.q_norm = q_norm;
    desc.k_norm = k_norm;
    desc.k_codes = static_cast<uint8_t*>(k_codes);
    desc.k_scales = k_scales;
    desc.v_codes = static_cast<uint8_t*>(v_codes);
    desc.v_scales = v_scales;
    desc.idx_k_norm = idx_k_norm;
    desc.idx_raw_ring = idx_raw_ring;
    desc.idx_pool = idx_pool;
    desc.idx_block = idx_block;
    desc.n_rot = n_rot;
    desc.theta_scale = theta_scale;
    desc.pos = pos;
    desc.turn0 = turn0;
    desc.rows = rows;
    desc.eps = eps;
    desc.at = at;
    desc.hot_k = hot_k;
    desc.hot_v = hot_v;
    desc.idx_pool_fmt = idx_fmt;
    if (rows == 3) {
        desc.rows = 2;
        if (!gm::imma_qsa_mixed_prep_rN(desc, stream)) return false;
        desc.rows = 1;
        desc.x = x + size_t(2) * 2048;
        desc.qg_out = qg_out + 16384;
        desc.q_out = q_out + 8192;
        desc.pos = pos + 2;
        desc.turn0 = turn0 + 2;
        desc.at = at ? at + 4 : nullptr;
        return gm::imma_qsa_mixed_prep_rN(desc, stream);
    }
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
#else
    (void)wq_p; (void)wq_scale; (void)wq_n_in; (void)wq_n_out;
    (void)wk_p; (void)wk_scale; (void)wk_n_in; (void)wk_n_out;
    (void)wv_p; (void)wv_scale; (void)wv_n_in; (void)wv_n_out;
    (void)widx_p; (void)widx_scale; (void)widx_n_in; (void)widx_n_out;
    (void)x; (void)qg_out; (void)q_out; (void)q_norm; (void)k_norm;
    (void)k_codes; (void)k_scales; (void)v_codes; (void)v_scales;
    (void)idx_k_norm; (void)idx_raw_ring; (void)idx_pool;
    (void)idx_block; (void)n_rot; (void)theta_scale;
    (void)pos; (void)turn0; (void)rows; (void)eps;
    (void)at; (void)hot_k; (void)hot_v; (void)stream;
    return false;
#endif
}

// Wave M10-Q3: Zero-coupling Poka-Yoke C ABI for leapquant-v3 Split-V GDN + wo scalar inv_rms fusion.
// Both probe and decode share resolve_u4_gdn_scale_wo so an eligible probe guarantees decode acceptance.
static const gm::ImmaU4DenseMeta* resolve_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 4 || (n_in != 4096 && n_in != 2048) || n_out < 1024) return nullptr;
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || !u4->base || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return nullptr;
    if (u4->n_in != n_in || u4->n_out != n_out) return nullptr;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    if (n_pad < 1024 || !gm::imma_u4_eligible_shape(n_in, n_pad)) return nullptr;
    return u4;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_has_u4_gdn_scale_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    return resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows) != nullptr;
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_scaled, const float* ss, float* y,
    int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_scaled || !ss || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(*u4, x_scaled, ss, y, rows, eps, stream, out_scale);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_u4_dense_gdn_scale_gate_decode(
    const void* wo_p, float out_scale, int n_in, int n_out,
    const float* x_raw, const float* ss, const float* o_norm,
    const float* z_base, size_t z_row_stride, bool output_sigmoid,
    float* y, int rows, float eps, void* stream) noexcept {
    const gm::ImmaU4DenseMeta* u4 = resolve_u4_gdn_scale_wo(wo_p, n_in, n_out, rows);
    if (!u4 || !x_raw || !ss || !o_norm || !z_base || !y || !stream) return false;
    return gm::imma_u4_dense_decode_gdn_scale(
        *u4, x_raw, ss, y, rows, eps, stream, out_scale,
        o_norm, z_base, z_row_stride, output_sigmoid);
}

extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept {
    (void)engine;
    (void)out_cur_base;
    (void)out_alt_base;
    return false;
}

#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_imma_packed_dparity_ptr(
    const void* engine, const uint8_t** out_d_parity) noexcept {
    if (!g_packed_dparity.active || engine == nullptr || engine != g_packed_dparity.engine ||
        g_packed_dparity.d_parity == nullptr) {
        return false;
    }
    if (out_d_parity) *out_d_parity = g_packed_dparity.d_parity;
    return true;
}
#endif

// Wave M10-R4B (Bug #1): Report whether grouped-moe's musa_sym_pp_step4 hook is actively installed
// so outer turboquant-kv::batch_step_cuda yields hot_tail prepare_single/batch routing to step4/step3
// (and still runs prepare_batch when grouped-moe is disabled or unhooked).
extern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {
    return original_sym_step4 != nullptr;
}
#endif

#if defined(__MUSA_BUILD__) || (defined(STRATA_USE_HIP) && defined(HERD_IMMA_REPACK_ENGINE))
// Wave X4-A + Wave R18-B2: Cross-module C ABI for GDN/QSA PerHead128 U4 wo fusion
// (MUSA/HIP: rows <= 16).
extern "C" __attribute__((visibility("default"))) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
#if defined(STRATA_USE_HIP)
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
    if (n_in == 4096 && rows >= 9) return false;
#else
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
#endif
    const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(wo_p);
    if (!u4 || u4->is_u3 || u4->smooth_off != 0u || u4->asym_group != 0) return false;
    if (u4->n_in != n_in || u4->n_out != n_out) return false;
    const int n_pad = (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out;
    return n_pad >= 1024 && n_pad <= 4096 && gm::imma_u4_eligible_shape(n_in, n_pad);
}

extern "C" __attribute__((visibility("default"))) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept {
#if defined(STRATA_USE_HIP)
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#else
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
#endif
        clear_pending_ph128();
        return;
    }
    g_pending_ph128 = {expected_x, q8_buf, n_in, rows, stream, true};
}
#endif

HERD_MODULE(grouped_moe, "grouped-moe", "Grouped experts, fused routing and batched products on HIP and CUDA", nullptr,
            false, preflight, register_seams, nullptr)
