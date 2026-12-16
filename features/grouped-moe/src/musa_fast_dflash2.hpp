#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace herd::grouped_moe {

#if defined(__MUSA_BUILD__)

// Wave X15-A: MUSA MTT S80 (mp_21) zero-spill IMMA U8 / 0-shfl DFlash-2 drafter.
// Replaces upstream scalar/DP4A kernels (254 VGPR + 468 B/thread LMEM spill in attn_part_f32_kernel,
// 172-222 VGPR + 32-128 B spill in gemm8_rows_kernel) with IMMA U8 linear layers and a compact
// single-CTA-per-(row, head) online-softmax attention kernel (512 B SMEM, <=40 VGPR, 0 LMEM).
bool musa_fast_dflash2_enabled() noexcept;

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

    bool context(const float* taps_dev, int64_t n, int64_t pos0, void* stream, std::string& err);
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
               int32_t* drafts, float* probs, void* stream, std::string& err);
    bool draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                      void* wait_stream, std::string& err);
    bool draft_finish(int ndraft, int32_t* drafts, float* probs, std::string& err);

    bool loaded() const noexcept;
    const MusaFastDflash2Config& config() const noexcept;
    void* stream() const noexcept;
    size_t vram_bytes() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

#else

inline bool musa_fast_dflash2_enabled() noexcept { return false; }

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

    MusaFastDflash2() = default;
    ~MusaFastDflash2() = default;
    MusaFastDflash2(const MusaFastDflash2&) = delete;
    MusaFastDflash2& operator=(const MusaFastDflash2&) = delete;

    bool load(const std::string&, int, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    bool clone_shared_weights_from(const MusaFastDflash2&, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    void release() noexcept {}

    bool bind_host_embed(std::function<void(int32_t, float*)>, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    bool bind_head(const void*, uint32_t, int64_t, float, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    void reset() {}

    bool context(const float*, int64_t, int64_t, void*, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    bool draft(const float*, int, int64_t, int32_t, int, int32_t*, float*, void*, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    bool draft_launch(const float*, int, int64_t, int32_t, int, void*, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }
    bool draft_finish(int, int32_t*, float*, std::string& err) {
        err = "MusaFastDflash2: non-MUSA build";
        return false;
    }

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
