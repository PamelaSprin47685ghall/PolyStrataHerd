#pragma once

#include "vmm_kv_plane.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace herd::qsa_compress {

enum class IdxMode : int {
    off = 0,
    scb = 1,
    q8 = 2,
    q4 = 3,
    hybrid = 4,
};

enum class KvMode : int {
    off = 0,
    scb_q8 = 1,
    scb_q4 = 2,
};

struct Config {
    IdxMode idx_mode = IdxMode::off;
    int idx_rank = 48;
    int idx_nope_rank = 32;
    KvMode kv_mode = KvMode::off;
    int kv_rank_k = 32;
    int kv_rank_v = 32;
    int segment_tokens = 16384;
    int keep_tail_tokens = 512;
};

Config parse_config_from_env();

struct IdxSegment {
    IdxMode mode = IdxMode::off;
    int block_start = 0;
    int block_end = 0;
    int idx_dim = 128;
    int rope_dim = 64;
    int rank = 0;
    int device = 0;
    size_t slab_bytes = 0;

    std::unique_ptr<herd::vmm::VmmBlock> vmm_slab;
    void* raw_slab = nullptr;

    float* d_mu = nullptr;
    float* d_u = nullptr;
    int8_t* d_codes = nullptr;
    uint16_t* d_scales = nullptr;
    uint8_t* d_q4_codes = nullptr;
    uint16_t* d_mins = nullptr;
    uint8_t* d_rope_codes = nullptr;
    uint16_t* d_rope_scales = nullptr;
    uint16_t* d_rope_mins = nullptr;

    IdxSegment() = default;
    ~IdxSegment();
    IdxSegment(IdxSegment&& other) noexcept;
    IdxSegment& operator=(IdxSegment&& other) noexcept;
    IdxSegment(const IdxSegment&) = delete;
    IdxSegment& operator=(const IdxSegment&) = delete;

    void release() noexcept;
};

struct IdxBank {
    std::vector<IdxSegment> segments;
    int sealed_blocks = 0;
    int idx_dim = 128;
    int idx_block = 4;
    int device = 0;

    size_t allocated_bytes() const;
    void reset();
    void release() { reset(); }
};

struct KvSegment {
    KvMode mode = KvMode::off;
    int token_start = 0;
    int token_end = 0;
    int n_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    int rank_k = 0;
    int rank_v = 0;
    int device = 0;
    size_t slab_bytes = 0;

    std::unique_ptr<herd::vmm::VmmBlock> vmm_slab;
    void* raw_slab = nullptr;

    float* d_mu_k = nullptr;
    float* d_u_k = nullptr;
    float* d_mu_v = nullptr;
    float* d_u_v = nullptr;
    uint8_t* d_k_rope_codes = nullptr;
    uint16_t* d_k_rope_scales = nullptr;
    uint8_t* d_k_nope_codes = nullptr;
    uint16_t* d_k_nope_scales = nullptr;
    uint8_t* d_v_codes = nullptr;
    uint16_t* d_v_scales = nullptr;

    KvSegment() = default;
    ~KvSegment();
    KvSegment(KvSegment&& other) noexcept;
    KvSegment& operator=(KvSegment&& other) noexcept;
    KvSegment(const KvSegment&) = delete;
    KvSegment& operator=(const KvSegment&) = delete;

    void release() noexcept;
};

struct KvBank {
    std::vector<KvSegment> segments;
    int sealed_tokens = 0;
    int n_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    int device = 0;

    size_t allocated_bytes() const;
    void reset();
    void release() { reset(); }
};

bool seal_idx_segment(
    IdxBank& bank,
    const Config& cfg,
    const float* d_idx_pool,
    int block_start,
    int block_end,
    int idx_dim,
    int idx_block,
    int device,
    void* stream);

bool score_idx_bank(
    const IdxBank& bank,
    const float* d_idx_q,
    const float* d_idx_pool,
    float* d_scores,
    int rows,
    int idx_heads,
    int idx_dim,
    int idx_block,
    int score_stride,
    int64_t pos,
    const int* d_at,
    void* stream);

bool reconstruct_idx_range(
    const IdxBank& bank,
    int block_start,
    int block_end,
    float* d_out_idx_pool,
    void* stream);

bool seal_kv_segment(
    KvBank& bank,
    const Config& cfg,
    const uint8_t* d_k_codes,
    const uint16_t* d_k_scales,
    const uint8_t* d_v_codes,
    const uint16_t* d_v_scales,
    int token_start,
    int token_end,
    int n_kv,
    int head_dim,
    int rope_dim,
    int device,
    void* stream);

bool attend_selected_kv_bank(
    const KvBank& bank,
    const float* d_q,
    const uint8_t* d_k_codes,
    const uint16_t* d_k_scales,
    const uint8_t* d_v_codes,
    const uint16_t* d_v_scales,
    const uint16_t* d_hot_k,
    const uint16_t* d_hot_v,
    const int* d_sel_ids,
    const int* d_sel_count,
    int sel_cap,
    float* d_out,
    int rows,
    int n_head,
    int n_kv,
    int head_dim,
    float attn_scale,
    int64_t hot_cold_end,
    void* stream);

bool reconstruct_kv_range(
    const KvBank& bank,
    int token_start,
    int token_end,
    uint8_t* d_out_k_codes,
    uint16_t* d_out_k_scales,
    uint8_t* d_out_v_codes,
    uint16_t* d_out_v_scales,
    void* stream);

}  // namespace herd::qsa_compress
