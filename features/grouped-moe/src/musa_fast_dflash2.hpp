#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace herd::grouped_moe {

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)

// Wave X15-A / Wave R21-A: MUSA MTT S80 (mp_21) & ROCm HIP (gfx1030) zero-spill
// IMMA U8/U4 / 0-shfl DFlash-2 drafter.
bool musa_fast_dflash2_enabled() noexcept;
inline bool fast_df2_parse_u4_env_value(const char* v, bool default_val) noexcept {
    if (!v || v[0] == '\0') return default_val;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_U4='%s' (expected unset, \"\", 0, or 1)\n",
                 v);
    std::abort();
}

struct MusaFastDflash2Config {
    int hidden_size = 2048;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int intermediate_size = 6144;
    int64_t vocab_size = 248320;
    int block_size = 8;
    int sliding_window = 2048;
    bool use_sliding_window = true;
    bool is_causal = true;
    bool use_gemma_norm = false;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 0;
    float output_multiplier = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> tap_layers;
};

class MusaFastDflash2 {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxDrafts = 7;
    static constexpr int kRing = 2064;
    static constexpr int kTopK = 16;
    static constexpr int kSlots = 2;

    MusaFastDflash2();
    ~MusaFastDflash2();
    MusaFastDflash2(const MusaFastDflash2&) = delete;
    MusaFastDflash2& operator=(const MusaFastDflash2&) = delete;

    bool load(const std::string& dir, int device, std::string& err);
    bool clone_shared_weights_from(const MusaFastDflash2& master, std::string& err);
    void release() noexcept;

    bool bind_host_embed(std::function<void(int32_t, float*)> fn, std::string& err);
    bool bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows, float head_scale,
                   std::string& err);

    void reset();
    void reset_slot(int slot);

    bool context(const float* taps_dev, int64_t n, int64_t pos0, void* stream, std::string& err);
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
               int32_t* drafts, float* probs, void* stream, std::string& err);
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                      void* wait_stream, std::string& err);
    bool draft_finish(int ndraft, int32_t* drafts, float* probs, std::string& err);

    // Dual-slot surface (slot 0 = legacy B=1 behaviour; slot 1 gets its own
    // KV ring / scratch / stream / pending state while sharing read-only
    // weights). Calls on one object must not run concurrently.
    bool context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, void* stream,
                      std::string& err);
    bool draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                    int32_t* drafts, float* probs, void* stream, std::string& err);
    bool draft_launch_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                           int ndraft, void* wait_stream, std::string& err);
    bool draft_finish_slot(int slot, int ndraft, int32_t* drafts, float* probs, std::string& err);
    void* stream_slot(int slot) const noexcept;
    size_t vram_bytes_slot(int slot) const noexcept;

    static void tap_hc_mean(const float* r, float* out, int64_t out_stride,
                            int n_embd, int hc, int rows, void* stream) {
        (void)r; (void)out; (void)out_stride; (void)n_embd; (void)hc; (void)rows; (void)stream;
    }

    bool loaded() const noexcept;
    const MusaFastDflash2Config& config() const noexcept;
    void* stream() const noexcept;
    size_t vram_bytes() const noexcept;

private:
    struct Impl;
    Impl* impl_;
    Impl* slot1_impl_ = nullptr;
    bool ensure_slot1(std::string& err);
    bool sync_slot1_from_shared_(std::string& err);
    void release_impl_resources_(Impl& im) noexcept;
};

#else

inline bool musa_fast_dflash2_enabled() noexcept { return false; }

inline bool fast_df2_parse_u4_env_value(const char* v, bool default_val) noexcept {
    if (!v || v[0] == '\0') return default_val;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_U4='%s' (expected unset, \"\", 0, or 1)\n",
                 v);
    std::abort();
}

struct MusaFastDflash2Config {
    int hidden_size = 2048;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int intermediate_size = 6144;
    int64_t vocab_size = 248320;
    int block_size = 8;
    int sliding_window = 2048;
    bool use_sliding_window = true;
    bool is_causal = true;
    bool use_gemma_norm = false;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 0;
    float output_multiplier = 1.0f;
    float logit_softcap = 0.0f;
    std::vector<int> tap_layers;
};

class MusaFastDflash2 {
public:
    static constexpr int kMaxRows = 8;
    static constexpr int kMaxDrafts = 7;
    static constexpr int kRing = 2064;
    static constexpr int kTopK = 16;
    static constexpr int kSlots = 2;

    MusaFastDflash2() = default;
    ~MusaFastDflash2() = default;
    MusaFastDflash2(const MusaFastDflash2&) = delete;
    MusaFastDflash2& operator=(const MusaFastDflash2&) = delete;

    bool load(const std::string&, int, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool clone_shared_weights_from(const MusaFastDflash2&, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    void release() noexcept {}

    bool bind_host_embed(std::function<void(int32_t, float*)>, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool bind_head(const void*, uint32_t, int64_t, float, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    void reset() {}
    void reset_slot(int) {}

    bool context(const float*, int64_t, int64_t, void*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft(const float*, int, int64_t, int32_t, int, int32_t*, float*, void*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft_launch(const float*, int, int64_t, int32_t, int, void*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft_finish(int, int32_t*, float*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool context_slot(int, const float*, int64_t, int64_t, void*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft_slot(int, const float*, int, int64_t, int32_t, int, int32_t*, float*, void*,
                    std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft_launch_slot(int, const float*, int, int64_t, int32_t, int, void*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    bool draft_finish_slot(int, int, int32_t*, float*, std::string& err) {
        err = "MusaFastDflash2: unsupported build";
        return false;
    }
    void* stream_slot(int) const noexcept { return nullptr; }
    size_t vram_bytes_slot(int) const noexcept { return 0; }

    static void tap_hc_mean(const float*, float*, int64_t, int, int, int, void*) {}

    bool loaded() const noexcept { return false; }
    const MusaFastDflash2Config& config() const noexcept {
        static MusaFastDflash2Config c;
        return c;
    }
    void* stream() const noexcept { return nullptr; }
    size_t vram_bytes() const noexcept { return 0; }
};

#endif

} // namespace herd::grouped_moe
