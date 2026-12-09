#include "../include/hachi_gpu.hpp"
#include "../include/attention_gpu.hpp"
#include "../include/saw4_gpu.hpp"
#include "../include/turbo3_gpu.hpp"
#include "../include/turbo4_gpu.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

constexpr int kDim = 256;
constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kWidth = kKvHeads * kDim;
constexpr float kScale = 0.0625f;

void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP FAIL (%s): %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

void require(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) : n(count) {
        if (count > 0) hip_check(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipFree(p);
            p = o.p;
            n = o.n;
            o.p = nullptr;
            o.n = 0;
        }
        return *this;
    }
};

void upload(void* dst, const void* src, size_t bytes, hipStream_t stream = nullptr) {
    if (bytes > 0) hip_check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream), "H2D");
}

void download(void* dst, const void* src, size_t bytes, hipStream_t stream = nullptr) {
    if (bytes > 0) {
        hip_check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream), "D2H");
        hip_check(hipStreamSynchronize(stream), "D2H sync");
    }
}

uint16_t float_to_fp16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xffu) - 127;
    uint32_t mant = bits & 0x7fffffu;
    if (exp == 128) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    if (exp > 15) return uint16_t(sign | 0x7bffu);
    if (exp >= -14) {
        const uint32_t e = uint32_t(exp + 15) << 10;
        const uint32_t round = (mant + 0x1000u) >> 13;
        return uint16_t(sign | (e + round));
    }
    if (exp < -24) return uint16_t(sign);
    mant |= 0x800000u;
    const int shift = -1 - exp;
    return uint16_t(sign | ((mant + (1u << (shift - 1))) >> shift));
}

float fp16_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = sign | (uint32_t(e + 127) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Plain device-memory KV buffer (hipMalloc, zero VmmKvPlane dependency).
struct PlainKv {
    herd::turbo3::KvCodec codec;
    int capacity = 0;
    DevBuf<int8_t> k_codes;
    DevBuf<uint16_t> k_scales;
    DevBuf<uint8_t> v_blocks;
    DevBuf<uint16_t> v_scales;
    std::vector<float> k_dec;
    std::vector<float> v_dec;

    PlainKv(herd::turbo3::KvCodec c, int cap)
        : codec(c),
          capacity(cap),
          k_codes(size_t(cap) *
                  (c == herd::turbo3::KvCodec::kSaw4K4V
                       ? size_t(herd::saw4::row_code_bytes(kWidth))
                       : (c == herd::turbo3::KvCodec::kTurbo4K3V ? size_t((kWidth / 128) * 66)
                                                                 : size_t(kWidth)))),
          k_scales(c == herd::turbo3::KvCodec::kSaw4K4V
                       ? size_t(cap) * size_t(herd::saw4::row_scale_count(kWidth))
                       : (c == herd::turbo3::KvCodec::kTurbo3V ? size_t(cap) * (kWidth / 32) : 0)),
          v_blocks(size_t(cap) *
                   (c == herd::turbo3::KvCodec::kSaw4K4V
                        ? size_t(herd::saw4::row_code_bytes(kWidth))
                        : size_t((kWidth / 128) * 50))),
          v_scales(c == herd::turbo3::KvCodec::kSaw4K4V
                       ? size_t(cap) * size_t(herd::saw4::row_scale_count(kWidth))
                       : 0),
          k_dec(size_t(cap) * kWidth, 0.0f),
          v_dec(size_t(cap) * kWidth, 0.0f) {}

    void fill(int rows, uint32_t seed, hipStream_t stream) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.45f);
        std::vector<float> kh(size_t(rows) * kWidth);
        std::vector<float> vh(size_t(rows) * kWidth);
        for (int r = 0; r < rows; ++r) {
            const float gain = (r % 29 == 0) ? 1.8f : 1.0f;
            for (int d = 0; d < kWidth; ++d) {
                kh[size_t(r) * kWidth + d] = dist(rng) * gain;
                vh[size_t(r) * kWidth + d] = dist(rng);
            }
        }
        DevBuf<float> dk(kh.size()), dv(vh.size()), ddec(kh.size());
        upload(dk.p, kh.data(), kh.size() * sizeof(float), stream);
        upload(dv.p, vh.data(), vh.size() * sizeof(float), stream);

        if (codec == herd::turbo3::KvCodec::kSaw4K4V) {
            auto* uk = reinterpret_cast<uint8_t*>(k_codes.p);
            herd::saw4::store_key(dk.p, uk, k_scales.p, kWidth, 0, rows, nullptr, stream);
            herd::saw4::store_value(dv.p, v_blocks.p, v_scales.p, kWidth, 0, rows, nullptr, stream);
            herd::saw4::gather_key(uk, k_scales.p, ddec.p, kWidth, 0, rows, stream);
            download(k_dec.data(), ddec.p, kh.size() * sizeof(float), stream);
            herd::saw4::gather_value(v_blocks.p, v_scales.p, ddec.p, kWidth, 0, rows, stream);
            download(v_dec.data(), ddec.p, vh.size() * sizeof(float), stream);
        } else if (codec == herd::turbo3::KvCodec::kTurbo4K3V) {
            herd::turbo4::store_key(dk.p, k_codes.p, kWidth, 0, rows, nullptr, stream);
            herd::turbo3::store(dv.p, v_blocks.p, kWidth, 0, rows, nullptr, 0, stream);
            herd::turbo4::gather(k_codes.p, ddec.p, kWidth, 0, rows, stream);
            download(k_dec.data(), ddec.p, kh.size() * sizeof(float), stream);
            herd::turbo3::gather(v_blocks.p, ddec.p, kWidth, 0, rows, stream);
            download(v_dec.data(), ddec.p, vh.size() * sizeof(float), stream);
        } else {
            // kTurbo3V: split Q8_0 K (256 int8 codes + 8 FP16 scales per head) + Turbo3 V.
            constexpr int kGroupsPerRow = kWidth / 32;
            std::vector<int8_t> hkc(size_t(rows) * kWidth);
            std::vector<uint16_t> hks(size_t(rows) * kGroupsPerRow);
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < kGroupsPerRow; ++g) {
                    const size_t base = size_t(r) * kWidth + size_t(g) * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(kh[base + i]));
                    const uint16_t sb = amax > 0.0f ? float_to_fp16(amax / 127.0f) : 0x0001u;
                    const float sc = fp16_to_float(sb);
                    hks[size_t(r) * kGroupsPerRow + g] = sb;
                    for (int i = 0; i < 32; ++i) {
                        const int q = sc > 0.0f
                            ? std::clamp(int(std::llrint(kh[base + i] / sc)), -127, 127)
                            : 0;
                        hkc[base + i] = int8_t(q);
                        k_dec[base + i] = float(q) * sc;
                    }
                }
            }
            upload(k_codes.p, hkc.data(), hkc.size(), stream);
            upload(k_scales.p, hks.data(), hks.size() * sizeof(uint16_t), stream);
            herd::turbo3::store(dv.p, v_blocks.p, kWidth, 0, rows, nullptr, 0, stream);
            herd::turbo3::gather(v_blocks.p, ddec.p, kWidth, 0, rows, stream);
            download(v_dec.data(), ddec.p, vh.size() * sizeof(float), stream);
        }
        hip_check(hipStreamSynchronize(stream), "fill PlainKv");
    }

    herd::turbo3::Turbo3SeqsRow describe(const float* q, float* out, const long long* at,
                                         int tokens, int room) const {
        herd::turbo3::Turbo3SeqsRow row{};
        row.q = q;
        row.out = out;
        row.k_codes = k_codes.p;
        row.k_scales = k_scales.p;
        row.v_blocks = v_blocks.p;
        row.v_scales = v_scales.p;
        row.at = at;
        row.keys = room;
        row.tokens = tokens;
        row.codec = codec;
        return row;
    }
};

void dense_oracle(const std::vector<float>& q, const std::vector<float>& k_dec,
                  const std::vector<float>& v_dec, int vis, std::vector<double>& out) {
    out.assign(size_t(kHeads) * kDim, 0.0);
    const int hpb = kHeads / kKvHeads;
    for (int h = 0; h < kHeads; ++h) {
        const int kh = h / hpb;
        const size_t qb = size_t(h) * kDim;
        std::vector<double> scores(size_t(vis), 0.0);
        double mx = -INFINITY;
        for (int r = 0; r < vis; ++r) {
            const size_t kb = size_t(r) * kWidth + size_t(kh) * kDim;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(q[qb + d]) * double(k_dec[kb + d]);
            scores[size_t(r)] = dot * double(kScale);
            if (scores[size_t(r)] > mx) mx = scores[size_t(r)];
        }
        double denom = 0.0;
        for (int r = 0; r < vis; ++r) {
            scores[size_t(r)] = std::exp(scores[size_t(r)] - mx);
            denom += scores[size_t(r)];
        }
        for (int r = 0; r < vis; ++r) {
            const double w = scores[size_t(r)] / denom;
            const size_t vb = size_t(r) * kWidth + size_t(kh) * kDim;
            for (int d = 0; d < kDim; ++d) out[qb + d] += w * double(v_dec[vb + d]);
        }
    }
}

void rotate_q_for_codec(float* dq, int tokens, herd::turbo3::KvCodec codec, hipStream_t stream) {
    if (codec == herd::turbo3::KvCodec::kSaw4K4V) {
        herd::saw4::rotate_query_h128(dq, kHeads * kDim, tokens, stream);
    } else if (codec == herd::turbo3::KvCodec::kTurbo4K3V) {
        herd::turbo4::rotate_query(dq, kHeads * kDim, tokens, stream);
    }
}

uint64_t fnv1a_layer(const herd::hachi::LayerState& b, hipStream_t stream) {
    uint64_t h = 14695981039346656037ull;
    std::vector<uint8_t> host;
    auto feed = [&](const void* ptr, size_t bytes) {
        if (!ptr || bytes == 0) return;
        host.resize(bytes);
        download(host.data(), ptr, bytes, stream);
        for (uint8_t v : host) h = (h ^ v) * 1099511628211ull;
    };
    auto feed_factors = [&](const int8_t* p, int rank) {
        if (!p || rank <= 0) return;
        const int full = (b.mid_len / 32) * 32;
        feed(p, size_t(full) * size_t(rank));
        for (int c = 0; c < rank; c += 4) {
            feed(p + herd::hachi::factor_code_offset(full, rank, c), size_t(b.mid_len - full) * 4);
        }
    };
    feed(b.d_vk, size_t(kDim - b.rope_n_rot) * size_t(b.scb_rank_k) * sizeof(float));
    feed(b.d_vv, size_t(kDim) * size_t(b.scb_rank_v) * sizeof(float));
    feed(b.d_mu_k, size_t(kDim) * sizeof(float));
    feed(b.d_mu_v, size_t(kDim) * sizeof(float));
    feed_factors(b.d_ak_q, b.scb_rank_k);
    feed_factors(b.d_av_q, b.scb_rank_v);
    feed_factors(reinterpret_cast<const int8_t*>(b.d_rope_codes), b.rope_n_rot);
    feed(b.d_ak_scale, size_t(b.mid_len) * sizeof(uint16_t));
    feed(b.d_av_scale, size_t(b.mid_len) * sizeof(uint16_t));
    feed(b.d_rope_scales, size_t(b.mid_len) * sizeof(uint16_t));
    feed(b.d_eb_rows, size_t(b.eb_kept) * sizeof(int32_t));
    feed(b.d_eb_k_codes, size_t(b.eb_kept) * size_t(b.eb_k_code_stride));
    feed(b.d_eb_k_scales, size_t(b.eb_kept) * size_t(b.eb_k_scale_stride) * sizeof(uint16_t));
    feed(b.d_eb_v_blocks, size_t(b.eb_kept) * size_t(b.eb_v_block_stride));
    feed(b.d_eb_v_scales, size_t(b.eb_kept) * size_t(b.eb_v_scale_stride) * sizeof(uint16_t));
    const int exact_rows = b.sink + b.exact_recent;
    feed(b.d_exact_k_codes, size_t(exact_rows) * size_t(b.exact_k_code_stride));
    feed(b.d_exact_k_scales, size_t(exact_rows) * size_t(b.exact_k_scale_stride) * sizeof(uint16_t));
    feed(b.d_exact_v_blocks, size_t(exact_rows) * size_t(b.exact_v_block_stride));
    feed(b.d_exact_v_scales, size_t(exact_rows) * size_t(b.exact_v_scale_stride) * sizeof(uint16_t));
    return h;
}

struct PtrSnapshot {
    const void* ptrs[16]{};
    void capture(const herd::hachi::LayerState& s) {
        ptrs[0] = s.d_vk;
        ptrs[1] = s.d_vv;
        ptrs[2] = s.d_ak_q;
        ptrs[3] = s.d_ak_scale;
        ptrs[4] = s.d_av_q;
        ptrs[5] = s.d_av_scale;
        ptrs[6] = s.d_mu_k;
        ptrs[7] = s.d_mu_v;
        ptrs[8] = s.d_eb_rows;
        ptrs[9] = s.d_eb_k_codes;
        ptrs[10] = s.d_eb_v_blocks;
        ptrs[11] = s.d_exact_k_codes;
        ptrs[12] = s.d_exact_v_blocks;
        ptrs[13] = s.d_rope_codes;
        ptrs[14] = s.d_rope_scales;
        ptrs[15] = s.d_seal_end;
    }
    bool equal(const PtrSnapshot& o) const {
        return std::memcmp(ptrs, o.ptrs, sizeof(ptrs)) == 0;
    }
};

enum class RopeMode { Split64, Nope0, Mixed };
enum class ObsMode { PromptEnd, Energy, Mixed };
enum class RouteMode { FixedAdaptive, AutoAdaptive, FixedFullEb };
enum class ResMode { ExternalScratchProj, InternalNull };

struct CohortCase {
    const char* name;
    herd::turbo3::KvCodec codec;
    int seal_end;
    int rank_k;
    int rank_v;
    RopeMode rope;
    ObsMode obs;
    RouteMode route;
    ResMode res;
    bool want_grouped_decode;
    bool want_unseal;
};

// Constrained Combinatorial Testing (N=6 ordered dimensions, error-prone first):
// covers codec x context boundary x Split-RoPE (incl. per-layer mixed) x
// EB observation mode (incl. per-layer mixed) x routing x external resource reuse.
const CohortCase kCohortMatrix[] = {
    // 1. Mixed RoPE + Mixed Obs + AutoRoute at 4096 boundary: layer 0 (Split64, rankK=80) supports grouped decode,
    // while layer 1 (Nope0) is declined below.
    {"saw4_4096_mixed_rope_obs_auto_ext", herd::turbo3::KvCodec::kSaw4K4V, 4096, 80, 96,
     RopeMode::Mixed, ObsMode::Mixed, RouteMode::AutoAdaptive, ResMode::ExternalScratchProj, true, false},
    // 2. Full grouped-decode eligible cohort at 4096 (SAW4, rankK=64, rankV=96, Split64)
    {"saw4_4096_rk64_split64_obs_ext", herd::turbo3::KvCodec::kSaw4K4V, 4096, 64, 96,
     RopeMode::Split64, ObsMode::PromptEnd, RouteMode::FixedAdaptive, ResMode::ExternalScratchProj, true, false},
    // 3. Full-retention cohort with rankK=48, no external scratch/streams (allocates internal work)
    {"saw4_4096_rk48_fulleb_internal", herd::turbo3::KvCodec::kSaw4K4V, 4096, 48, 96,
     RopeMode::Split64, ObsMode::Energy, RouteMode::FixedFullEb, ResMode::InternalNull, true, true},
    // 4. Short sealed context (512 >= 128): seal_cohort AND plan_decode_slots must succeed with exact parity
    {"saw4_512_short_grouped_eligible", herd::turbo3::KvCodec::kSaw4K4V, 512, 80, 96,
     RopeMode::Split64, ObsMode::PromptEnd, RouteMode::FixedAdaptive, ResMode::ExternalScratchProj, true, false},
    // 5. Turbo4K3V cohort with AutoRoute + Energy fallback + Mixed RoPE
    {"turbo4_4096_autoroute_mixed_rope", herd::turbo3::KvCodec::kTurbo4K3V, 4096, 64, 96,
     RopeMode::Mixed, ObsMode::Energy, RouteMode::AutoAdaptive, ResMode::ExternalScratchProj, false, false},
    // 6. Turbo3V (Q8_0 K + Turbo3 V) cohort with Split-RoPE 64 + Full EB unseal check
    {"turbo3_512_split64_fulleb_unseal", herd::turbo3::KvCodec::kTurbo3V, 512, 64, 96,
     RopeMode::Split64, ObsMode::PromptEnd, RouteMode::FixedFullEb, ResMode::InternalNull, false, true},
    // 7. NoPE-only (rope=0) SAW4 cohort with energy fallback
    {"saw4_512_nope0_energy_ext", herd::turbo3::KvCodec::kSaw4K4V, 512, 64, 96,
     RopeMode::Nope0, ObsMode::Energy, RouteMode::AutoAdaptive, ResMode::ExternalScratchProj, false, false},
};

herd::hachi::Config make_cfg(const CohortCase& tc) {
    herd::hachi::Config cfg;
    cfg.enabled = true;
    cfg.min_seal_keys = 512;
    cfg.sink = 64;
    cfg.recent = 128;
    cfg.scb_rank_k = tc.rank_k;
    cfg.scb_rank_v = tc.rank_v;
    cfg.auto_route = (tc.route == RouteMode::AutoAdaptive);
    cfg.eb_keep_ratio = (tc.route == RouteMode::FixedFullEb) ? 1.0f : 0.0f;
    cfg.scb_head = 0;
    cfg.eb_head = 1;
    return cfg;
}

herd::hachi::RoPEParams rope_for_layer(RopeMode mode, size_t layer) {
    const auto split = herd::hachi::RoPEParams::from_freq_base(64, 10000.0f);
    if (mode == RopeMode::Split64) return split;
    if (mode == RopeMode::Nope0) return herd::hachi::RoPEParams{};
    return (layer % 2 == 0) ? split : herd::hachi::RoPEParams{};
}

int obs_for_layer(ObsMode mode, size_t layer) {
    if (mode == ObsMode::PromptEnd) return 4;
    if (mode == ObsMode::Energy) return 0;
    return (layer % 2 == 0) ? 4 : 0;
}

std::vector<float> make_queries(uint32_t seed, int count) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::vector<float> h(size_t(count) * kHeads * kDim);
    for (float& x : h) x = dist(rng);
    return h;
}

void run_combinatorial_case(const CohortCase& tc, hipStream_t stream, hipStream_t other_stream) {
    constexpr int kSlots = 3;
    constexpr int kLayers = 3;
    const auto cfg = make_cfg(tc);
    const int cap = tc.seal_end + 8;

    const auto q_host = make_queries(0x55aa00u + uint32_t(tc.seal_end), 4 * kSlots);
    DevBuf<float> dq_orig(q_host.size()), dq_rot(q_host.size());
    upload(dq_orig.p, q_host.data(), q_host.size() * sizeof(float), stream);
    upload(dq_rot.p, q_host.data(), q_host.size() * sizeof(float), stream);
    rotate_q_for_codec(dq_rot.p, 4 * kSlots, tc.codec, stream);

    std::array<std::array<std::unique_ptr<PlainKv>, kLayers>, kSlots> caches;
    std::array<std::array<herd::hachi::LayerState, kLayers>, kSlots> states;
    std::array<std::array<herd::hachi::SealInput, kLayers>, kSlots> inputs{};
    std::array<herd::hachi::SealSlot, kSlots> slots{};

    for (int j = 0; j < kSlots; ++j) {
        for (int il = 0; il < kLayers; ++il) {
            caches[j][il] = std::make_unique<PlainKv>(tc.codec, cap);
            caches[j][il]->fill(tc.seal_end + 4, 0x1000u + uint32_t(j * 31 + il * 7), stream);
            const int obs_n = obs_for_layer(tc.obs, size_t(il));
            const float* obs_ptr = obs_n > 0 ? dq_rot.p + size_t(j * 4) * kHeads * kDim : nullptr;
            inputs[j][il] = {
                &states[j][il],
                caches[j][il]->k_codes.p,
                caches[j][il]->k_scales.p,
                caches[j][il]->v_blocks.p,
                caches[j][il]->v_scales.p,
                rope_for_layer(tc.rope, size_t(il)),
                obs_ptr,
                obs_n,
                obs_n > 0 ? tc.seal_end - obs_n : -1,
            };
        }
        slots[j] = {inputs[j].data(), kLayers, tc.seal_end};
    }

    struct RetireLog {
        std::vector<int> slots;
        std::vector<size_t> slab_bytes;
    } log;

    DevBuf<float> ext_scratch(tc.res == ResMode::ExternalScratchProj ? (size_t(16) << 20) : 0);
    herd::hachi::SealProjectionStreams ext_proj;
    if (tc.res == ResMode::ExternalScratchProj) ext_proj.reserve(4);

    herd::hachi::seal_cohort(
        slots.data(), slots.size(), kDim, kKvHeads, tc.codec, cfg, stream, kHeads, kScale,
        [](void* ctx, size_t slot, size_t slab_bytes) {
            auto* l = static_cast<RetireLog*>(ctx);
            l->slots.push_back(int(slot));
            l->slab_bytes.push_back(slab_bytes);
        },
        &log,
        tc.res == ResMode::ExternalScratchProj ? ext_scratch.p : nullptr,
        tc.res == ResMode::ExternalScratchProj ? (size_t(16) << 20) : 0,
        tc.res == ResMode::ExternalScratchProj ? &ext_proj : nullptr,
        /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), tc.name);

    require(log.slots.size() == size_t(kSlots), "retire called once per slot");
    for (int j = 0; j < kSlots; ++j) {
        require(log.slots[size_t(j)] == j, "retire order matches slot index");
        require(log.slab_bytes[size_t(j)] == 0, "use_vmm=false must report slab_bytes == 0");
    }

    // Verify zero VmmBlock retention, decode_workspace stream ownership,
    // and bit-exact FNV-1a parity against solo seal_layer().
    for (int j = 0; j < kSlots; ++j) {
        for (int il = 0; il < kLayers; ++il) {
            const auto& in = inputs[j][il];
            const auto& st = states[j][il];
            require(in.succeeded && st.sealed, "cohort novmm layer sealed");
            require(st.slab == nullptr, "use_vmm=false must not allocate a VmmBlock slab");
            require(st.decode_workspace != nullptr,
                    "use_vmm=false must lease decode_workspace");
            require(st.d_seal_end != nullptr, "use_vmm=false must allocate d_seal_end");

            herd::hachi::LayerState solo;
            require(herd::hachi::seal_layer(
                        solo, in.k, in.ks, in.v, in.vs, kDim, kKvHeads, tc.seal_end,
                        tc.codec, cfg, stream, in.obs, in.obs_count, kHeads, kScale,
                        in.rope, in.obs_start),
                    "solo seal_layer baseline");
            hip_check(hipStreamSynchronize(stream), "solo baseline sync");
            require(st.decode_workspace == solo.decode_workspace,
                    "use_vmm=false must lease owning-stream decode_workspace");
            require(fnv1a_layer(st, stream) == fnv1a_layer(solo, stream),
                    "seal_cohort(use_vmm=false) must be bit-identical to solo seal_layer");
        }
    }

    // Verify single-layer decode accuracy on tail pos = seal_end + 1 (not in sealed prefix).
    {
        DevBuf<float> dout(size_t(kHeads) * kDim);
        const auto& st = states[1][0];
        const auto& kv = *caches[1][0];
        require(herd::hachi::decode_layer(
                    st, dq_rot.p, kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p,
                    dout.p, kDim, kHeads, kKvHeads, tc.seal_end + 1, 1, false, kScale,
                    nullptr, cap, tc.codec, stream, rope_for_layer(tc.rope, 0)),
                "decode_layer after novmm cohort seal");
        std::vector<float> got(size_t(kHeads) * kDim);
        download(got.data(), dout.p, got.size() * sizeof(float), stream);
        for (float v : got) require(std::isfinite(v), "finite decode_layer output");
        if (tc.route == RouteMode::FixedFullEb) {
            std::vector<double> want;
            const std::vector<float> q0(q_host.begin(), q_host.begin() + kHeads * kDim);
            dense_oracle(q0, kv.k_dec, kv.v_dec, tc.seal_end + 2, want);
            const int hpb = kHeads / kKvHeads;
            double eb_err = 0.0;
            for (int h = 0; h < kHeads; ++h) {
                if (h / hpb != cfg.eb_head) continue;
                for (int d = 0; d < kDim; ++d) {
                    const size_t idx = size_t(h) * kDim + size_t(d);
                    eb_err = std::max(eb_err, std::abs(double(got[idx]) - want[idx]));
                }
            }
            require(eb_err < 1e-3, "FixedFullEb EB head must match dense FP64 oracle");
        }
    }

    // Verify grouped decode_slots / plan_decode_slots eligibility & cross-stream guard.
    {
        DevBuf<float> scratch(size_t(16) << 20);
        DevBuf<long long> dev_at(kSlots);
        DevBuf<float> dout_group(size_t(kSlots) * kHeads * kDim);
        DevBuf<float> dout_solo(size_t(kSlots) * kHeads * kDim);
        std::array<long long, kSlots> host_at{};
        for (int j = 0; j < kSlots; ++j) host_at[j] = tc.seal_end + (j % 2);
        upload(dev_at.p, host_at.data(), sizeof(host_at), stream);

        std::array<herd::hachi::DecodeSlot, kSlots> dslots{};
        for (int j = 0; j < kSlots; ++j) {
            auto row = caches[j][0]->describe(
                dq_rot.p + size_t(j) * kHeads * kDim,
                dout_group.p + size_t(j) * kHeads * kDim,
                dev_at.p + j, 1, cap);
            dslots[j] = {&states[j][0], row};
        }
        herd::hachi::SkinnyCohort cohort{};
        herd::hachi::SkinnyLaunch launch{};
        int queries = 0;
        const bool planned = herd::hachi::plan_decode_slots(
            dslots.data(), kSlots, scratch.p, size_t(16) << 20, stream, cohort, launch, queries);
        if (planned != tc.want_grouped_decode) {
            const auto& s0 = states[0][0];
            std::fprintf(stderr,
                         "DEBUG %s: planned=%d want=%d codec=%d initial_seal_end=%lld mid_len=%d "
                         "rank_k=%d rank_v=%d rope=%d eb_kept=%d scb_head=%d eb_head=%d auto=%d\n",
                         tc.name, int(planned), int(tc.want_grouped_decode), int(s0.codec),
                         (long long) s0.initial_seal_end, s0.mid_len, s0.scb_rank_k, s0.scb_rank_v,
                         s0.rope_n_rot, s0.eb_kept, s0.scb_head, s0.eb_head,
                         int(tc.route == RouteMode::AutoAdaptive));
        }
        require(planned == tc.want_grouped_decode,
                "plan_decode_slots eligibility mismatch on novmm cohort");
        if (planned) {
            require(!herd::hachi::plan_decode_slots(
                        dslots.data(), kSlots, scratch.p, size_t(16) << 20, other_stream, cohort, launch, queries),
                    "plan_decode_slots must decline mismatched stream");
            require(herd::hachi::decode_slots(dslots.data(), kSlots, scratch.p, size_t(16) << 20, kScale, stream),
                    "decode_slots on novmm cohort");
            for (int j = 0; j < kSlots; ++j) {
                const auto& r = dslots[j].rows;
                require(herd::hachi::decode_layer(
                            *dslots[j].seal, r.q, r.k_codes, r.k_scales, r.v_blocks, r.v_scales,
                            dout_solo.p + size_t(j) * kHeads * kDim, kDim, kHeads, kKvHeads,
                            0, 1, false, kScale, r.at, r.keys, tc.codec, stream),
                        "solo decode_layer reference for grouped check");
            }
            std::vector<float> got(size_t(kSlots) * kHeads * kDim);
            std::vector<float> ref(size_t(kSlots) * kHeads * kDim);
            download(got.data(), dout_group.p, got.size() * sizeof(float), stream);
            download(ref.data(), dout_solo.p, ref.size() * sizeof(float), stream);
            float max_diff = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                require(std::isfinite(got[i]), "finite grouped decode output");
                max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
            }
            require(max_diff < 1e-4f, "grouped decode_slots matches solo decode_layer");
        }
        if (tc.rope == RopeMode::Mixed) {
            std::array<herd::hachi::DecodeSlot, kSlots> l1_slots{};
            for (int j = 0; j < kSlots; ++j) l1_slots[j] = {&states[j][1], dslots[j].rows};
            require(!herd::hachi::plan_decode_slots(
                        l1_slots.data(), kSlots, scratch.p, size_t(16) << 20, stream, cohort, launch, queries),
                    "plan_decode_slots must decline Nope0 layer 1 in mixed RoPE cohort");
        }
    }

    // Verify unseal_layer contract on novmm LayerState (exact when EB kept=100%, declined when diluted).
    {
        PlainKv restored(tc.codec, tc.seal_end);
        const bool ok = herd::hachi::unseal_layer(
            states[0][0], restored.k_codes.p, restored.k_scales.p, restored.v_blocks.p, restored.v_scales.p,
            kDim, kKvHeads, tc.codec, 0, size_t(tc.seal_end), stream, rope_for_layer(tc.rope, 0));
        require(ok == tc.want_unseal, "unseal_layer dilution guard on novmm LayerState");
    }

    std::printf("PASS: %s\n", tc.name);
}

// Adversarial Case A: Partial slot & per-layer fault isolation inside one novmm seal_cohort call.
void test_partial_fault_isolation(hipStream_t stream) {
    constexpr int kEnd = 512;
    const auto cfg = make_cfg(kCohortMatrix[3]);
    const auto q_host = make_queries(0x7711u, 4);
    DevBuf<float> dq(q_host.size());
    upload(dq.p, q_host.data(), q_host.size() * sizeof(float), stream);
    rotate_q_for_codec(dq.p, 4, herd::turbo3::KvCodec::kSaw4K4V, stream);

    PlainKv kv0(herd::turbo3::KvCodec::kSaw4K4V, kEnd);
    PlainKv kv1(herd::turbo3::KvCodec::kSaw4K4V, kEnd);
    PlainKv kv3(herd::turbo3::KvCodec::kSaw4K4V, kEnd);
    kv0.fill(kEnd, 101u, stream);
    kv1.fill(kEnd, 202u, stream);
    kv3.fill(kEnd, 303u, stream);

    // Slot 0: healthy (2 layers)
    // Slot 1: layer 0 has null k_codes (fault!), layer 1 healthy
    // Slot 2: whole slot too short (end = 100 -> mid_len < 32 decline)
    // Slot 3: healthy after failed slots, with mixed RoPE
    std::array<herd::hachi::LayerState, 6> st{};
    const auto rope64 = herd::hachi::RoPEParams::from_freq_base(64, 10000.0f);
    std::array<herd::hachi::SealInput, 2> in0{{
        {&st[0], kv0.k_codes.p, kv0.k_scales.p, kv0.v_blocks.p, kv0.v_scales.p, rope64, dq.p, 4, kEnd - 4},
        {&st[1], kv0.k_codes.p, kv0.k_scales.p, kv0.v_blocks.p, kv0.v_scales.p, {}, nullptr, 0, -1},
    }};
    std::array<herd::hachi::SealInput, 2> in1{{
        {&st[2], nullptr, kv1.k_scales.p, kv1.v_blocks.p, kv1.v_scales.p, rope64, dq.p, 4, kEnd - 4},
        {&st[3], kv1.k_codes.p, kv1.k_scales.p, kv1.v_blocks.p, kv1.v_scales.p, rope64, dq.p, 4, kEnd - 4},
    }};
    std::array<herd::hachi::SealInput, 1> in2{{
        {&st[4], kv3.k_codes.p, kv3.k_scales.p, kv3.v_blocks.p, kv3.v_scales.p, rope64, nullptr, 0, -1},
    }};
    std::array<herd::hachi::SealInput, 1> in3{{
        {&st[5], kv3.k_codes.p, kv3.k_scales.p, kv3.v_blocks.p, kv3.v_scales.p, rope64, dq.p, 4, kEnd - 4},
    }};
    std::array<herd::hachi::SealSlot, 4> slots{{
        {in0.data(), in0.size(), kEnd},
        {in1.data(), in1.size(), kEnd},
        {in2.data(), in2.size(), 100},
        {in3.data(), in3.size(), kEnd},
    }};

    std::vector<int> retired;
    herd::hachi::seal_cohort(
        slots.data(), slots.size(), kDim, kKvHeads, herd::turbo3::KvCodec::kSaw4K4V,
        cfg, stream, kHeads, kScale,
        [](void* ctx, size_t slot, size_t bytes) {
            require(bytes == 0, "fault-isolation novmm retire slab_bytes == 0");
            static_cast<std::vector<int>*>(ctx)->push_back(int(slot));
        },
        &retired, nullptr, 0, nullptr, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "fault isolation sync");

    require((retired == std::vector<int>{0, 1, 2, 3}), "all 4 slots retired in order despite faults");
    require(in0[0].succeeded && st[0].sealed && st[0].slab == nullptr, "slot0 layer0 healthy");
    require(in0[1].succeeded && st[1].sealed && st[1].slab == nullptr, "slot0 layer1 healthy");
    require(!in1[0].succeeded && !st[2].sealed && st[2].slab == nullptr &&
            in1[0].declined == herd::hachi::SealDecline::Other, "slot1 layer0 failed cleanly");
    require(in1[1].succeeded && st[3].sealed && st[3].slab == nullptr, "slot1 layer1 isolated from sibling fault");
    require(!in2[0].succeeded && !st[4].sealed && st[4].slab == nullptr, "slot2 short slot failed cleanly");
    require(in3[0].succeeded && st[5].sealed && st[5].slab == nullptr, "slot3 after failed slot still seals");

    // Verify slot 3 matches solo seal_layer (no stale plan bleed from slot 2 or slot 1).
    herd::hachi::LayerState solo3;
    require(herd::hachi::seal_layer(
                solo3, in3[0].k, in3[0].ks, in3[0].v, in3[0].vs, kDim, kKvHeads, kEnd,
                herd::turbo3::KvCodec::kSaw4K4V, cfg, stream, in3[0].obs, in3[0].obs_count,
                kHeads, kScale, in3[0].rope, in3[0].obs_start),
            "solo baseline for slot 3");
    require(fnv1a_layer(st[5], stream) == fnv1a_layer(solo3, stream),
            "slot 3 digest matches solo after prior slot faults");
    std::puts("PASS: novmm partial slot/layer fault isolation");
}

// Adversarial Case B: Re-seal pointer stability (same capacity) & safe capacity growth on novmm.
void test_reseal_pointer_stability_and_growth(hipStream_t stream) {
    constexpr int kSmall = 512;
    constexpr int kLarge = 4096;
    const auto cfg = make_cfg(kCohortMatrix[1]);
    const auto rope64 = herd::hachi::RoPEParams::from_freq_base(64, 10000.0f);
    const auto q_host = make_queries(0x8822u, 4);
    DevBuf<float> dq(q_host.size()), dout_old(size_t(kHeads) * kDim), dout_new(size_t(kHeads) * kDim),
        dout_cold(size_t(kHeads) * kDim);
    upload(dq.p, q_host.data(), q_host.size() * sizeof(float), stream);
    rotate_q_for_codec(dq.p, 4, herd::turbo3::KvCodec::kSaw4K4V, stream);

    PlainKv kv(herd::turbo3::KvCodec::kSaw4K4V, kLarge + 4);
    kv.fill(kSmall + 2, 1111u, stream);

    std::array<herd::hachi::LayerState, 2> st{};
    std::array<herd::hachi::SealInput, 2> in{{
        {&st[0], kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p, rope64, dq.p, 4, kSmall - 4},
        {&st[1], kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p, rope64, dq.p, 4, kSmall - 4},
    }};
    herd::hachi::SealSlot slot{in.data(), in.size(), kSmall};
    herd::hachi::seal_cohort(&slot, 1, kDim, kKvHeads, herd::turbo3::KvCodec::kSaw4K4V, cfg, stream,
                             kHeads, kScale, nullptr, nullptr, nullptr, 0, nullptr, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "initial reseal sync");

    std::array<PtrSnapshot, 2> ptrs_before{};
    ptrs_before[0].capture(st[0]);
    ptrs_before[1].capture(st[1]);
    require(herd::hachi::decode_layer(
                st[0], dq.p, kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p,
                dout_old.p, kDim, kHeads, kKvHeads, kSmall - 1, 1, false, kScale,
                nullptr, kLarge + 4, herd::turbo3::KvCodec::kSaw4K4V, stream, rope64),
            "decode before reseal");

    // Reset and overwrite KV with a distinct distribution at the same seal_end.
    for (auto& s : st) s.reset();
    for (auto& e : in) {
        e.succeeded = false;
        e.declined = herd::hachi::SealDecline::Other;
    }
    kv.fill(kSmall + 2, 9999u, stream);
    herd::hachi::seal_cohort(&slot, 1, kDim, kKvHeads, herd::turbo3::KvCodec::kSaw4K4V, cfg, stream,
                             kHeads, kScale, nullptr, nullptr, nullptr, 0, nullptr, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "same-cap reseal sync");
    for (const auto& e : in) require(e.succeeded, "same-cap reseal sets succeeded");

    std::array<PtrSnapshot, 2> ptrs_after{};
    ptrs_after[0].capture(st[0]);
    ptrs_after[1].capture(st[1]);
    require(ptrs_before[0].equal(ptrs_after[0]) && ptrs_before[1].equal(ptrs_after[1]),
            "same-capacity novmm reseal must preserve every device pointer (HIP Graph safe)");

    // Cold fresh LayerState on the new KV must produce identical bank digest & decode output.
    herd::hachi::LayerState cold;
    require(herd::hachi::seal_layer(
                cold, kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p,
                kDim, kKvHeads, kSmall, herd::turbo3::KvCodec::kSaw4K4V, cfg, stream,
                dq.p, 4, kHeads, kScale, rope64, kSmall - 4),
            "cold baseline after KV rewrite");
    require(fnv1a_layer(st[0], stream) == fnv1a_layer(cold, stream),
            "same-capacity novmm reseal must not retain stale data");

    require(herd::hachi::decode_layer(
                st[0], dq.p, kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p,
                dout_new.p, kDim, kHeads, kKvHeads, kSmall - 1, 1, false, kScale,
                nullptr, kLarge + 4, herd::turbo3::KvCodec::kSaw4K4V, stream, rope64),
            "decode after same-cap reseal");
    require(herd::hachi::decode_layer(
                cold, dq.p, kv.k_codes.p, kv.k_scales.p, kv.v_blocks.p, kv.v_scales.p,
                dout_cold.p, kDim, kHeads, kKvHeads, kSmall - 1, 1, false, kScale,
                nullptr, kLarge + 4, herd::turbo3::KvCodec::kSaw4K4V, stream, rope64),
            "decode cold baseline");
    std::vector<float> v_old(kHeads * kDim), v_new(kHeads * kDim), v_cold(kHeads * kDim);
    download(v_old.data(), dout_old.p, v_old.size() * sizeof(float), stream);
    download(v_new.data(), dout_new.p, v_new.size() * sizeof(float), stream);
    download(v_cold.data(), dout_cold.p, v_cold.size() * sizeof(float), stream);
    require(std::memcmp(v_new.data(), v_cold.data(), v_new.size() * sizeof(float)) == 0,
            "resealed decode must be bit-identical to cold baseline");
    float diff_old = 0.0f;
    for (size_t i = 0; i < v_old.size(); ++i) diff_old = std::max(diff_old, std::fabs(v_old[i] - v_new[i]));
    require(diff_old > 1e-2f, "rewritten KV must change decoded output");

    // Capacity growth (512 -> 4096) after reset() must reallocate cleanly and unlock decode_slots.
    for (auto& s : st) s.reset();
    kv.fill(kLarge + 2, 4242u, stream);
    for (auto& e : in) {
        e.obs_start = kLarge - 4;
        e.succeeded = false;
        e.declined = herd::hachi::SealDecline::Other;
    }
    slot.end = kLarge;
    herd::hachi::seal_cohort(&slot, 1, kDim, kKvHeads, herd::turbo3::KvCodec::kSaw4K4V, cfg, stream,
                             kHeads, kScale, nullptr, nullptr, nullptr, 0, nullptr, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "growth reseal sync");
    for (size_t i = 0; i < st.size(); ++i) {
        require(in[i].succeeded && st[i].sealed && st[i].seal_end == kLarge && st[i].slab == nullptr,
                "grown novmm sealed");
    }
    DevBuf<float> scratch(size_t(16) << 20);
    DevBuf<long long> dat(1);
    const long long pos_large = kLarge;
    upload(dat.p, &pos_large, sizeof(pos_large), stream);
    auto row = kv.describe(dq.p, dout_new.p, dat.p, 1, kLarge + 4);
    const herd::hachi::DecodeSlot dslot{&st[0], row};
    require(herd::hachi::decode_slots(&dslot, 1, scratch.p, size_t(16) << 20, kScale, stream),
            "decode_slots enabled after growth to >=4096");
    hip_check(hipStreamSynchronize(stream), "growth decode_slots sync");

    std::puts("PASS: novmm reseal pointer stability and capacity growth");
}

// Verify mixed cohort (multi-draft rank-64 slots interleaved with rank=0 sparse slots
// when compact_queries < total batch queries, matching qwen4_hip::q4rows + plan_batch_graph).
void test_mixed_empty_and_multidraft_slots(hipStream_t stream) {
    constexpr int kSealEnd = 4096;
    constexpr int kCap = kSealEnd + 16;
    const auto cfg = make_cfg({"mixed_empty_md", herd::turbo3::KvCodec::kSaw4K4V, kSealEnd, 64, 96,
                               RopeMode::Split64, ObsMode::PromptEnd, RouteMode::AutoAdaptive,
                               ResMode::ExternalScratchProj, true, false});
    const auto rope = rope_for_layer(RopeMode::Split64, 0);
    const auto q_host = make_queries(0x7711u, 6);
    DevBuf<float> dq(q_host.size());
    upload(dq.p, q_host.data(), q_host.size() * sizeof(float), stream);
    rotate_q_for_codec(dq.p, 6, herd::turbo3::KvCodec::kSaw4K4V, stream);

    std::array<std::unique_ptr<PlainKv>, 2> kvs;
    std::array<herd::hachi::LayerState, 2> st;
    std::array<herd::hachi::SealInput, 2> in{};
    std::array<herd::hachi::SealSlot, 2> seal_slots{};
    for (int s = 0; s < 2; ++s) {
        kvs[s] = std::make_unique<PlainKv>(herd::turbo3::KvCodec::kSaw4K4V, kCap);
        kvs[s]->fill(kSealEnd + 6, 0x3300u + unsigned(s * 19), stream);
        in[s] = {&st[s], kvs[s]->k_codes.p, kvs[s]->k_scales.p, kvs[s]->v_blocks.p, kvs[s]->v_scales.p,
                 rope, dq.p + size_t(s * 3) * kHeads * kDim, 3, kSealEnd - 3};
        seal_slots[s] = {&in[s], 1, kSealEnd};
    }
    DevBuf<float> scratch(size_t(16) << 20);
    herd::hachi::SealProjectionStreams proj;
    proj.reserve(4);
    herd::hachi::seal_cohort(seal_slots.data(), seal_slots.size(), kDim, kKvHeads,
                             herd::turbo3::KvCodec::kSaw4K4V, cfg, stream, kHeads, kScale,
                             nullptr, nullptr, scratch.p, size_t(16) << 20, &proj, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "mixed multidraft seal sync");
    require(in[0].succeeded && in[1].succeeded, "mixed multidraft seal");

    // 2 sealed slots: slot 0 tokens=3 (pos=4096), slot 1 tokens=2 with second_room wrap.
    const long long host_at[2]{kSealEnd, kSealEnd};
    DevBuf<long long> dat(2);
    upload(dat.p, host_at, sizeof(host_at), stream);
    DevBuf<float> dout_cohort(5 * kHeads * kDim), dout_solo(5 * kHeads * kDim);
    std::array<herd::hachi::DecodeSlot, 2> dslots{};
    dslots[0] = {&st[0], kvs[0]->describe(dq.p, dout_cohort.p, dat.p, 3, kSealEnd + 3)};
    auto row1 = kvs[1]->describe(dq.p + 3 * kHeads * kDim, dout_cohort.p + 3 * kHeads * kDim, dat.p + 1, 2, kSealEnd + 1);
    row1.second_room = kSealEnd + 2;
    row1.room_change = 1;
    dslots[1] = {&st[1], row1};

    herd::hachi::SkinnyCohort cohort{};
    herd::hachi::SkinnyLaunch launch{};
    int compact_queries = 0;
    require(herd::hachi::plan_decode_slots(dslots.data(), 2, scratch.p, size_t(16) << 20, stream,
                                           cohort, launch, compact_queries), "plan mixed multidraft");
    require(compact_queries == 5, "compact_queries must equal 3+2");
    DevBuf<herd::hachi::SkinnyCohort> dcohort(1);
    upload(dcohort.p, &cohort, sizeof(cohort), stream);
    // Deliberately pass total_queries = 7 > compact_queries (simulating 2 dense queries in the same batch).
    herd::hachi::decode_slots_device(dcohort.p, 7, launch, kScale, stream);
    for (int s = 0; s < 2; ++s) {
        const auto& r = dslots[s].rows;
        for (int t = 0; t < r.tokens; ++t) {
            require(herd::hachi::decode_layer(
                        *dslots[s].seal, r.q + size_t(t) * kHeads * kDim, r.k_codes, r.k_scales,
                        r.v_blocks, r.v_scales, dout_solo.p + size_t(s * 3 + t) * kHeads * kDim,
                        kDim, kHeads, kKvHeads, kSealEnd + t, 1, false, kScale, nullptr, r.room(t),
                        herd::turbo3::KvCodec::kSaw4K4V, stream, rope),
                    "solo decode baseline for mixed multidraft");
        }
    }
    hip_check(hipStreamSynchronize(stream), "mixed multidraft decode sync");
    std::vector<float> got(5 * kHeads * kDim), want(5 * kHeads * kDim);
    download(got.data(), dout_cohort.p, got.size() * sizeof(float), stream);
    download(want.data(), dout_solo.p, want.size() * sizeof(float), stream);
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "finite mixed multidraft decode");
        max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
    }
    require(max_diff < 2e-4f, "decode_slots_device with total_queries > compact_queries diverged");
    std::puts("PASS: mixed empty and multidraft SkinnyCohort decode_slots_device");
}

// Verify plan_decode_slots + decode_slots_device accept short/medium sealed contexts
// (< 4096 keys, e.g. 1279 keys under explicit HERD_HACHI_MIN_KEYS=128) so parameterized
// batch graphs never fall back to legacy capture or per-slot solo decode loops.
void test_short_seal_1279_plan_decode_slots(hipStream_t stream) {
    constexpr int kSealEnd = 1279;
    constexpr int kCap = kSealEnd + 16;
    const auto cfg = make_cfg({"short_seal_1279", herd::turbo3::KvCodec::kSaw4K4V, kSealEnd, 64, 96,
                               RopeMode::Split64, ObsMode::PromptEnd, RouteMode::AutoAdaptive,
                               ResMode::ExternalScratchProj, true, false});
    const auto rope = rope_for_layer(RopeMode::Split64, 0);
    const auto q_host = make_queries(0x8821u, 6);
    DevBuf<float> dq(q_host.size());
    upload(dq.p, q_host.data(), q_host.size() * sizeof(float), stream);
    rotate_q_for_codec(dq.p, 6, herd::turbo3::KvCodec::kSaw4K4V, stream);

    std::array<std::unique_ptr<PlainKv>, 2> kvs;
    std::array<herd::hachi::LayerState, 2> st;
    std::array<herd::hachi::SealInput, 2> in{};
    std::array<herd::hachi::SealSlot, 2> seal_slots{};
    for (int s = 0; s < 2; ++s) {
        kvs[s] = std::make_unique<PlainKv>(herd::turbo3::KvCodec::kSaw4K4V, kCap);
        kvs[s]->fill(kSealEnd + 6, 0x4400u + unsigned(s * 23), stream);
        in[s] = {&st[s], kvs[s]->k_codes.p, kvs[s]->k_scales.p, kvs[s]->v_blocks.p, kvs[s]->v_scales.p,
                 rope, dq.p + size_t(s * 3) * kHeads * kDim, 3, kSealEnd - 3};
        seal_slots[s] = {&in[s], 1, kSealEnd};
    }
    DevBuf<float> scratch(size_t(16) << 20);
    herd::hachi::SealProjectionStreams proj;
    proj.reserve(4);
    herd::hachi::seal_cohort(seal_slots.data(), seal_slots.size(), kDim, kKvHeads,
                             herd::turbo3::KvCodec::kSaw4K4V, cfg, stream, kHeads, kScale,
                             nullptr, nullptr, scratch.p, size_t(16) << 20, &proj, /*use_vmm=*/false);
    hip_check(hipStreamSynchronize(stream), "short seal 1279 sync");
    require(in[0].succeeded && in[1].succeeded, "short seal 1279 failed");

    const long long host_at[2]{kSealEnd, kSealEnd};
    DevBuf<long long> dat(2);
    upload(dat.p, host_at, sizeof(host_at), stream);
    DevBuf<float> dout_cohort(4 * kHeads * kDim), dout_solo(4 * kHeads * kDim);
    std::array<herd::hachi::DecodeSlot, 2> dslots{};
    dslots[0] = {&st[0], kvs[0]->describe(dq.p, dout_cohort.p, dat.p, 2, kSealEnd + 2)};
    dslots[1] = {&st[1], kvs[1]->describe(dq.p + 2 * kHeads * kDim, dout_cohort.p + 2 * kHeads * kDim, dat.p + 1, 2, kSealEnd + 2)};

    herd::hachi::SkinnyCohort cohort{};
    herd::hachi::SkinnyLaunch launch{};
    int compact_queries = 0;
    require(herd::hachi::plan_decode_slots(dslots.data(), 2, scratch.p, size_t(16) << 20, stream,
                                           cohort, launch, compact_queries),
            "plan_decode_slots must accept short sealed context (1279 keys)");
    require(compact_queries == 4, "short seal compact_queries must equal 4");
    DevBuf<herd::hachi::SkinnyCohort> dcohort(1);
    upload(dcohort.p, &cohort, sizeof(cohort), stream);
    herd::hachi::decode_slots_device(dcohort.p, 4, launch, kScale, stream);
    for (int s = 0; s < 2; ++s) {
        const auto& r = dslots[s].rows;
        for (int t = 0; t < r.tokens; ++t) {
            require(herd::hachi::decode_layer(
                        *dslots[s].seal, r.q + size_t(t) * kHeads * kDim, r.k_codes, r.k_scales,
                        r.v_blocks, r.v_scales, dout_solo.p + size_t(s * 2 + t) * kHeads * kDim,
                        kDim, kHeads, kKvHeads, kSealEnd + t, 1, false, kScale, nullptr, r.room(t),
                        herd::turbo3::KvCodec::kSaw4K4V, stream, rope),
                    "solo decode baseline for short seal 1279");
        }
    }
    hip_check(hipStreamSynchronize(stream), "short seal 1279 decode sync");
    std::vector<float> got(4 * kHeads * kDim), want(4 * kHeads * kDim);
    download(got.data(), dout_cohort.p, got.size() * sizeof(float), stream);
    download(want.data(), dout_solo.p, want.size() * sizeof(float), stream);
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "finite short seal 1279 decode");
        max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
    }
    require(max_diff < 2e-4f, "short seal 1279 decode_slots_device diverged from decode_layer");
    std::puts("PASS: short seal (1279 keys) plan_decode_slots + decode_slots_device");
}

}  // namespace

int main() {
    hipStream_t stream = nullptr;
    hipStream_t other_stream = nullptr;
    hip_check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
    hip_check(hipStreamCreateWithFlags(&other_stream, hipStreamNonBlocking), "create other_stream");

    test_partial_fault_isolation(stream);
    test_reseal_pointer_stability_and_growth(stream);
    test_mixed_empty_and_multidraft_slots(stream);
    test_short_seal_1279_plan_decode_slots(stream);
    for (const auto& tc : kCohortMatrix) run_combinatorial_case(tc, stream, other_stream);

    hip_check(hipStreamDestroy(other_stream), "destroy other_stream");
    hip_check(hipStreamDestroy(stream), "destroy stream");
    hip_check(hipDeviceSynchronize(), "final device sync");
    std::puts("PASS: all Hachi novmm cohort combinatorial tests");
    return 0;
}
