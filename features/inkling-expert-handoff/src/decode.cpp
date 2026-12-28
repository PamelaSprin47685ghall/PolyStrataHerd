#include <herd/env.hpp>
#include <herd/patch.hpp>
#include "cpu_experts.hpp"
#include <strata/quant/act.hpp>
#include <strata/quant/dot.hpp>
#include <strata/quant/types.hpp>
#define GGML_COMMON_DECL_CPP
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <immintrin.h>

namespace herd::inkling_expert {
namespace {
using namespace strata::poly;
namespace q = strata::quant;
constexpr auto owner = "inkling-expert-handoff";
constexpr int width = 2304, top = 8;
decltype(&cpu_experts) original;
int decode_hits;
uint64_t decode_multi_hits, decode_shared_uses;
bool trace_batch;

struct Rows {
    const q::DotKernel* dot;
    const q::DotX4Kernel* x4;
    const q::ActKernel* quant;
    size_t stride, qbytes;

    void four(int k, float* out, const uint8_t* w, const void* a) const {
        if (x4) x4->fn(k, out, w, stride, a);
        else for (int j = 0; j < 4; ++j) dot->fn(k, out + j, w + j * stride, a);
    }
};

Rows rows(int type, int k) {
    const auto t = static_cast<q::Type>(type);
    const auto arith = q::default_arith();
    const auto* dot = q::dot_kernel(t, arith);
    if (!dot) return {};
    const auto* x4 = q::dot_x4_kernel(t, arith, dot->isa);
    if (x4 && x4->isa != dot->isa) x4 = nullptr;
    return {dot, x4, q::act_kernel(dot->act, arith), q::row_bytes(type, k), q::row_bytes(int(dot->act), k)};
}

// Four independent rows, sharing the Q8_0 plane transform. VNNI computes
// unsigned (code+0) × signed activation; subtract sum(a) for code-1. Keep the
// original two activation scales, one weight scale, and serial block sum.
struct Q2Input {
    struct Block { __m512i planes; int s0, s1; float d0, d1; };
    Block blocks[width / QK2_0];
};

[[gnu::target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]]
void prepare(Q2Input& p, const block_q8_0* a, int k) {
    const auto shuffle = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    const auto ones = _mm512_set1_epi8(1);
    for (int i = 0; i < k / QK2_0; ++i) {
        const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2 * i].qs));
        const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2 * i + 1].qs));
        auto& b = p.blocks[i];
        b.planes = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuffle);
        const auto sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, b.planes);
        b.s0 = _mm512_mask_reduce_add_epi32(0x00ff, sum);
        b.s1 = _mm512_mask_reduce_add_epi32(0xff00, sum);
        b.d0 = _cvtsh_ss(a[2 * i].d);
        b.d1 = _cvtsh_ss(a[2 * i + 1].d);
    }
}

template<int Uses>
[[gnu::target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]]
void q2_four(int k, float* out, const uint8_t* w, size_t stride, const Q2Input& a,
             float* other = nullptr, const Q2Input* b = nullptr) {
    const auto idx = _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    const auto shift = _mm512_broadcast_i32x4(_mm_setr_epi32(0,2,4,6));
    const auto mask = _mm512_set1_epi8(3);
    __m128 scores[Uses]{};
    for (int i = 0; i < k / QK2_0; ++i) {
        __m512i x[Uses][4];
        uint16_t scale[4];
        for (int j = 0; j < 4; ++j) {
            const auto& z = reinterpret_cast<const block_q2_0*>(w + j * stride)[i];
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(z.qs));
            const auto unpack = _mm512_srlv_epi32(_mm512_permutexvar_epi32(idx, _mm512_castsi128_si512(packed)), shift);
            const auto code = _mm512_and_si512(unpack, mask);
            x[0][j] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code, a.blocks[i].planes);
            if constexpr (Uses == 2) x[1][j] = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code, b->blocks[i].planes);
            scale[j] = z.d;
        }
        const auto d = _mm_cvtph_ps(_mm_setr_epi16(scale[0], scale[1], scale[2], scale[3], 0, 0, 0, 0));
        for (int u = 0; u < Uses; ++u) {
            const auto& v = (u == 0 ? a : *b).blocks[i];
            // Sum eight lanes per half, independently for each weight row.
            const auto a01 = _mm512_unpacklo_epi32(x[u][0], x[u][1]);
            const auto b01 = _mm512_unpackhi_epi32(x[u][0], x[u][1]);
            const auto a23 = _mm512_unpacklo_epi32(x[u][2], x[u][3]);
            const auto b23 = _mm512_unpackhi_epi32(x[u][2], x[u][3]);
            const auto a02 = _mm512_add_epi32(a01, b01), a13 = _mm512_add_epi32(a23, b23);
            const auto parts = _mm512_add_epi32(_mm512_unpacklo_epi64(a02, a13), _mm512_unpackhi_epi64(a02, a13));
            const auto low = _mm_add_epi32(_mm512_castsi512_si128(parts), _mm512_extracti32x4_epi32(parts, 1));
            const auto high = _mm_add_epi32(_mm512_extracti32x4_epi32(parts, 2), _mm512_extracti32x4_epi32(parts, 3));
            const auto s0 = _mm_mul_ps(_mm_set1_ps(v.d0), _mm_cvtepi32_ps(_mm_sub_epi32(low, _mm_set1_epi32(v.s0))));
            const auto s1 = _mm_mul_ps(_mm_set1_ps(v.d1), _mm_cvtepi32_ps(_mm_sub_epi32(high, _mm_set1_epi32(v.s1))));
            scores[u] = _mm_add_ps(scores[u], _mm_mul_ps(d, _mm_add_ps(s0, s1)));
        }
    }
    _mm_storeu_ps(out, scores[0]);
    if constexpr (Uses == 2) _mm_storeu_ps(other, scores[1]);
}

// Keep the two original 8-lane accumulation chains, but do both blocks'
// nibble lookup and dot in one vector. The unsigned IQ4 table is biased by
// +128; VNNI starts with -128*sum(q8) in each lane to cancel that bias.
struct IQ4Input {
    struct Pair { __m512i bytes, correction; float d[2]; };
    Pair pairs[width / 64];
};

[[gnu::target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c")]]
void prepare(IQ4Input& p, const block_q8_0* a, int k) {
    const auto bias = _mm512_set1_epi8(128);
    for (int i = 0; i < k / 64; ++i) {
        auto& b = p.pairs[i];
        const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2 * i].qs));
        const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2 * i + 1].qs));
        b.bytes = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        b.correction = _mm512_sub_epi32(_mm512_setzero_si512(),
                                        _mm512_dpbusd_epi32(_mm512_setzero_si512(), bias, b.bytes));
        b.d[0] = _cvtsh_ss(a[2 * i].d);
        b.d[1] = _cvtsh_ss(a[2 * i + 1].d);
    }
}

template<int Uses>
[[gnu::target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,f16c,fma")]]
float iq4_dot(int k, const uint8_t* w, const IQ4Input& a, float* other = nullptr, const IQ4Input* b = nullptr) {
    const auto table = _mm512_broadcast_i32x4(_mm_setr_epi8(1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241));
    const auto mask = _mm512_set1_epi8(15);
    const auto idx = _mm512_setr_epi32(0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7);
    const auto* weight = reinterpret_cast<const block_iq4_nl*>(w);
    __m512 sum[Uses]{};
    for (int i = 0; i < k / 64; ++i) {
        const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight[2 * i].qs));
        const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight[2 * i + 1].qs));
        const auto dup = _mm512_permutexvar_epi32(idx, _mm512_castsi256_si512(_mm256_set_m128i(hi, lo)));
        const auto nib = _mm512_mask_srli_epi16(dup, 0xff00ff00, dup, 4);
        const auto codes = _mm512_shuffle_epi8(table, _mm512_and_si512(nib, mask));
        const float sd0 = _cvtsh_ss(weight[2 * i].d), sd1 = _cvtsh_ss(weight[2 * i + 1].d);
        for (int u = 0; u < Uses; ++u) {
            const auto& v = (u == 0 ? a : *b).pairs[i];
            const auto dot = _mm512_dpbusd_epi32(v.correction, codes, v.bytes);
            const auto d0 = _mm256_set1_ps(v.d[0] * sd0), d1 = _mm256_set1_ps(v.d[1] * sd1);
            sum[u] = _mm512_fmadd_ps(_mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1), _mm512_cvtepi32_ps(dot), sum[u]);
        }
    }
    float out[Uses];
    for (int u = 0; u < Uses; ++u) {
        const auto p = _mm256_add_ps(_mm512_castps512_ps256(sum[u]), _mm512_extractf32x8_ps(sum[u], 1));
        auto t = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
        t = _mm_add_ps(t, _mm_movehl_ps(t, t));
        out[u] = _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
    }
    if constexpr (Uses == 2) *other = out[1];
    return out[0];
}

bool gate_up(int type) {
    switch (static_cast<q::Type>(type)) {
        case q::Type::IQ1_S: case q::Type::IQ1_M:
        case q::Type::IQ2_XXS: case q::Type::IQ2_XS: case q::Type::IQ2_S:
        case q::Type::Q2_0: case q::Type::IQ4_NL: case q::Type::Q2_K:
        case q::Type::IQ3_XXS: case q::Type::IQ3_S: case q::Type::IQ4_XS: return true;
        default: return false;
    }
}

// A batch groups the same weight tuple across its independent token rows.
// Hidden rows stay indexed by use: never sum in weight-group order.
constexpr int batch_rows = 8, batch_uses = batch_rows * top;
template<int K> constexpr size_t quant_bytes = std::max((K / QK_K) * sizeof(block_q8_K),
                                                          (K / QK8_0) * sizeof(block_q8_0));
template<int K, int H> struct BatchScratch {
    alignas(64) uint8_t act[batch_rows][quant_bytes<K>], up[batch_rows][quant_bytes<K>];
    alignas(64) float hidden[batch_uses][H];
    alignas(64) uint8_t quant[batch_uses][quant_bytes<H>];
    Q2Input q2[batch_uses];
    IQ4Input iq4[batch_uses];
};

template<int width, int ff>
void decode_batch(Workers& workers, const CpuExpert* e, int n, int nr, const Rows& g, const Rows& u,
                  const Rows& d, q::DotRowsFn gg, q::DotRowsFn uu, bool q2d, bool iq4d,
                  const float* x, float limit, float* out, const std::function<void()>* meanwhile,
                  const uint8_t* late, const std::function<void(int)>* wait, float beta, float lb) {
    static thread_local BatchScratch<width, ff> scratch;
    auto& s = scratch;
    const bool own_up = g.dot->act != u.dot->act;
    for (int row = 0; row < nr; ++row) {
        g.quant->fn(x + row * width, s.act[row], width);
        if (own_up) u.quant->fn(x + row * width, s.up[row], width);
    }
    struct Group {
        int uses[batch_rows], count = 0, delayed = -1;
        alignas(64) std::atomic<int> left;
    };
    std::array<Group, batch_uses> groups;
    int group_count = 0;
    std::array<int, batch_rows + 1> begin{};
    for (int j = 0; j < n; ++j) {
        const auto& a = e[j];
        ++begin[a.row + 1];
        int k = 0;
        for (; k < group_count; ++k) {
            const auto& b = e[groups[k].uses[0]];
            if (a.gate == b.gate && a.up == b.up && a.down == b.down && groups[k].count < batch_rows) break;
        }
        if (k == group_count) ++group_count;
        auto& p = groups[k];
        p.uses[p.count++] = j;
        if (late && late[j] && p.delayed < 0) p.delayed = j;
    }
    for (int row = 0; row < nr; ++row) begin[row + 1] += begin[row];
    std::array<int, batch_uses> order;
    int m = 0;
    for (int k = 0; k < group_count; ++k) if (groups[k].delayed < 0) order[m++] = k;
    for (int k = 0; k < group_count; ++k) if (groups[k].delayed >= 0) order[m++] = k;
    constexpr int activation_tile = 16, down_tile = 64;
    const int tiles = std::clamp((workers.threads() * 4 + group_count - 1) / group_count, 4, ff / 64);
    for (int k = 0; k < group_count; ++k) groups[k].left.store(tiles, std::memory_order_relaxed);
    const auto gate = [&](int task) {
        auto& p = groups[order[task / tiles]];
        if (p.delayed >= 0) (*wait)(p.delayed);
        const int t = task % tiles;
        const int first = t * (ff / activation_tile) / tiles * activation_tile;
        const int end = (t + 1) * (ff / activation_tile) / tiles * activation_tile;
        const auto& w = e[p.uses[0]];
        const void *a[batch_rows], *b[batch_rows];
        for (int i = 0; i < p.count; ++i) {
            const int row = e[p.uses[i]].row;
            a[i] = s.act[row];
            b[i] = own_up ? s.up[row] : s.act[row];
        }
        const auto project = [&](const Rows& f, q::DotRowsFn many, float (&dst)[batch_rows][4],
                                 const uint8_t* bytes, const void* const* act) {
            if (p.count == 1 || !many) {
                for (int i = 0; i < p.count; ++i) f.four(width, dst[i], bytes, act[i]);
            } else {
                for (int r = 0; r < 4; ++r) {
                    float v[batch_rows];
                    many(width, p.count, v, bytes + r * f.stride, act);
                    for (int i = 0; i < p.count; ++i) dst[i][r] = v[i];
                }
            }
        };
        for (int r = first; r < end; r += 4) {
            float gv[batch_rows][4], uv[batch_rows][4];
            project(g, gg, gv, w.gate + r * g.stride, a);
            project(u, uu, uv, w.up + r * u.stride, b);
            for (int i = 0; i < p.count; ++i) {
                const int j = p.uses[i];
                for (int f = 0; f < 4; ++f) {
                    float av = gv[i][f] * w.gate_scale, bv = uv[i][f] * w.up_scale;
                    if (beta > 0.f) {
                        if (lb > 0.f) bv = lb * std::tanh(bv / lb);
                        s.hidden[j][r + f] = beta * std::tanh(av / beta) / (1.f + std::exp(-av)) * bv;
                    } else {
                        av = std::min(av, limit);
                        bv = std::clamp(bv, -limit, limit);
                        s.hidden[j][r + f] = av / (1.f + std::exp(-av)) * bv;
                    }
                }
            }
        }
        if (p.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int i = 0; i < p.count; ++i) {
                const int j = p.uses[i];
                d.quant->fn(s.hidden[j], s.quant[j], ff);
                if (q2d) prepare(s.q2[j], reinterpret_cast<const block_q8_0*>(s.quant[j]), ff);
                if (iq4d) prepare(s.iq4[j], reinterpret_cast<const block_q8_0*>(s.quant[j]), ff);
            }
            p.left.store(-1, std::memory_order_release);
        }
    };
    const auto down = [&](int t) {
        for (int k = 0; k < group_count; ++k)
            while (groups[k].left.load(std::memory_order_acquire) != -1) _mm_pause();
        for (int r = t * down_tile; r < (t + 1) * down_tile; r += 4) {
            float products[batch_uses][4];
            for (int k = 0; k < group_count; ++k) {
                const auto& p = groups[k];
                const auto* w = e[p.uses[0]].down + r * d.stride;
                int i = 0;
                if (q2d || iq4d) for (; i + 1 < p.count; i += 2) {
                    const int j = p.uses[i], l = p.uses[i + 1];
                    if (q2d) q2_four<2>(ff, products[j], w, d.stride, s.q2[j], products[l], &s.q2[l]);
                    else for (int f = 0; f < 4; ++f)
                        products[j][f] = iq4_dot<2>(ff, w + f * d.stride, s.iq4[j], &products[l][f], &s.iq4[l]);
                }
                for (; i < p.count; ++i) {
                    const int j = p.uses[i];
                    if (q2d) q2_four<1>(ff, products[j], w, d.stride, s.q2[j]);
                    else if (iq4d) for (int f = 0; f < 4; ++f)
                        products[j][f] = iq4_dot<1>(ff, w + f * d.stride, s.iq4[j]);
                    else d.four(ff, products[j], w, s.quant[j]);
                }
            }
            for (int row = 0; row < nr; ++row) {
                float sum[4]{};
                for (int j = begin[row]; j < begin[row + 1]; ++j)
                    for (int f = 0; f < 4; ++f) sum[f] += e[j].weight * products[j][f];
                std::copy_n(sum, 4, out + row * width + r);
            }
        }
    };
    const int launch = meanwhile ? 1 : 0, gates = group_count * tiles;
    workers.run(launch + gates + width / down_tile, [&](int t) {
        if (t < launch) return (*meanwhile)();
        t -= launch;
        if (t < gates) gate(t);
        else down(t - gates);
    });
    if (trace_batch && nr > 1) {
        std::atomic_ref(decode_multi_hits).fetch_add(1, std::memory_order_relaxed);
        std::atomic_ref(decode_shared_uses).fetch_add(n - group_count, std::memory_order_relaxed);
    }
}

template<int width, int ff>
void decode_geometry(Workers& workers, const CpuExpert* e, int n, int nr, int gt, int ut, int dt, int k, int h,
            const float* x, float limit, bool gelu, float* out, const std::function<void()>* meanwhile,
            const uint8_t* late, const std::function<void(int)>* wait, float beta, float lb) {
    const auto format = static_cast<q::Type>(dt);
    const bool down_supported = width == 2304 ? format == q::Type::Q2_0 || format == q::Type::IQ4_NL :
        format == q::Type::Q2_K || format == q::Type::IQ2_S || format == q::Type::IQ3_XXS ||
        format == q::Type::IQ3_S || format == q::Type::IQ4_XS;
    if (!down_supported || !gate_up(gt) || !gate_up(ut))
        return original(workers, e, n, nr, gt, ut, dt, k, h, x, limit, gelu, out, meanwhile, late, wait, beta, lb);
    for (int i = 0; i < n; ++i)
        if (e[i].tmac_gate || e[i].tmac_up || e[i].tmac_down)
            return original(workers, e, n, nr, gt, ut, dt, k, h, x, limit, gelu, out, meanwhile, late, wait, beta, lb);
    const Rows g = rows(gt, k), u = gt == ut ? g : rows(ut, k), d = rows(dt, h);
    if (!g.quant || !u.quant || !d.quant || !g.stride || !u.stride || !d.stride ||
        !g.qbytes || !u.qbytes || !d.qbytes || g.qbytes > quant_bytes<width> ||
        u.qbytes > quant_bytes<width> || d.qbytes > quant_bytes<ff>)
        return original(workers, e, n, nr, gt, ut, dt, k, h, x, limit, gelu, out, meanwhile, late, wait, beta, lb);
    // Keep an explicit ISA cap, and replace only the accumulation orders
    // these kernels match: AVX2 Q2_0 and AVX-512 IQ4_NL.
    const bool vnni = q::isa_ok(q::Isa::Avx512) && q::caps().avx512_vnni && q::caps().avx2;
    const auto q2 = [vnni](int type, const Rows& r) {
        return vnni && type == int(q::Type::Q2_0) && r.dot->isa == q::Isa::Avx2;
    };
    const auto iq4 = [vnni](int type, const Rows& r) {
        return vnni && type == int(q::Type::IQ4_NL) && r.dot->isa == q::Isa::Avx512;
    };
    const bool q2g = q2(gt, g), q2u = q2(ut, u), q2d = q2(dt, d);
    const bool iq4g = iq4(gt, g), iq4u = iq4(ut, u), iq4d = iq4(dt, d);
    if (nr > 1 || meanwhile || late) {
        const auto arith = q::default_arith();
        decode_batch<width, ff>(workers, e, n, nr, g, u, d, q::dot_rows_kernel(static_cast<q::Type>(gt), arith),
                     q::dot_rows_kernel(static_cast<q::Type>(ut), arith), q2d, iq4d, x, limit, out,
                     meanwhile, late, wait, beta, lb);
        std::atomic_ref(decode_hits).fetch_add(1, std::memory_order_relaxed);
        return;
    }
    alignas(64) std::array<uint8_t, quant_bytes<width>> aq, uq;
    const bool own_up = g.dot->act != u.dot->act;
    const auto* ua = own_up ? uq.data() : aq.data();
    alignas(64) std::array<float, top * ff> hidden;
    alignas(64) std::array<uint8_t, top * quant_bytes<ff>> hq;
    std::array<Q2Input, top> down_input;
    Q2Input input;
    std::array<IQ4Input, top> down_iq4;
    IQ4Input in_iq4;
    g.quant->fn(x, aq.data(), k);
    if (own_up) u.quant->fn(x, uq.data(), k);
    // Both special formats use Q8_0. If only one matrix uses it,
    // prepare its own activation rather than the other Q8_K row.
    if (q2g || q2u) prepare(input, reinterpret_cast<const block_q8_0*>(q2g ? aq.data() : ua), k);
    if (iq4g || iq4u) prepare(in_iq4, reinterpret_cast<const block_q8_0*>(iq4g ? aq.data() : ua), k);
    // Workers claim increasing task indices. A down stripe is claimed
    // only after every gate/up stripe has a worker, so waiting for their
    // activations cannot starve the producers. Keep expert summation order.
    constexpr int activation_tile = 16, down_tile = 128;
    struct alignas(64) Pending { std::atomic<int> tiles; };
    std::array<Pending, top> left;
    const int tiles = std::clamp((workers.threads() * 4 + n - 1) / n, 4, ff / 64);
    for (int j = 0; j < n; ++j) left[j].tiles.store(tiles, std::memory_order_relaxed);
    const auto gate = [&](int task) {
        const int j = task % n, t = task / n;
        const int first = t * (ff / activation_tile) / tiles * activation_tile;
        const int end = (t + 1) * (ff / activation_tile) / tiles * activation_tile;
        const auto& ex = e[j];
        const auto project = [&](const Rows& f, bool q2, bool iq4, float* dst, const uint8_t* w, const void* a, int r) {
            w += r * f.stride;
            if (q2) q2_four<1>(k, dst, w, f.stride, input);
            else if (iq4) for (int i = 0; i < 4; ++i) dst[i] = iq4_dot<1>(k, w + i * f.stride, in_iq4);
            else f.four(k, dst, w, a);
        };
        for (int r = first; r < end; r += activation_tile) {
            float gv[activation_tile], uv[activation_tile];
            for (int i = 0; i < activation_tile; i += 4) {
                project(g, q2g, iq4g, gv + i, ex.gate, aq.data(), r + i);
                project(u, q2u, iq4u, uv + i, ex.up, ua, r + i);
            }
            auto* dst = hidden.data() + j * ff + r;
            for (int i = 0; i < activation_tile; ++i) {
                float a = gv[i] * ex.gate_scale, b = uv[i] * ex.up_scale;
                if (beta > 0.f) {
                    if (lb > 0.f) b = lb * std::tanh(b / lb);
                    dst[i] = beta * std::tanh(a / beta) / (1.f + std::exp(-a)) * b;
                } else {
                    a = std::min(a, limit);
                    b = std::clamp(b, -limit, limit);
                    dst[i] = a / (1.f + std::exp(-a)) * b;
                }
            }
        }
        if (left[j].tiles.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            auto* p = hq.data() + j * d.qbytes;
            d.quant->fn(hidden.data() + j * ff, p, h);
            if (q2d) prepare(down_input[j], reinterpret_cast<const block_q8_0*>(p), h);
            if (iq4d) prepare(down_iq4[j], reinterpret_cast<const block_q8_0*>(p), h);
            left[j].tiles.store(-1, std::memory_order_release);
        }
    };
    const auto down = [&](int t) {
        for (int j = 0; j < n; ++j)
            while (left[j].tiles.load(std::memory_order_acquire) != -1) _mm_pause();
        for (int r = t * down_tile; r < (t + 1) * down_tile; r += 4) {
            float sum[4]{};
            for (int j = 0; j < n; ++j) {
                float v[4];
                const auto* w = e[j].down + r * d.stride;
                if (q2d) q2_four<1>(h, v, w, d.stride, down_input[j]);
                else if (iq4d) for (int i = 0; i < 4; ++i) v[i] = iq4_dot<1>(h, w + i * d.stride, down_iq4[j]);
                else d.four(h, v, w, hq.data() + j * d.qbytes);
                for (int i = 0; i < 4; ++i) sum[i] += e[j].weight * v[i];
            }
            for (int i = 0; i < 4; ++i) out[r + i] = sum[i];
        }
    };
    const int gate_count = n * tiles;
    workers.run(gate_count + width / down_tile, [&](int t) {
        if (t < gate_count) gate(t);
        else down(t - gate_count);
    });
    std::atomic_ref(decode_hits).fetch_add(1, std::memory_order_relaxed);
}

void decode(Workers& workers, const CpuExpert* e, int n, int nr, int gt, int ut, int dt, int k, int h,
            const float* x, float limit, bool gelu, float* out, const std::function<void()>* meanwhile,
            const uint8_t* late, const std::function<void(int)>* wait, float beta, float lb) {
    const auto product = k == 2304 && h == 1152 ? &decode_geometry<2304, 1152> :
                         k == 2048 && h == 512 ? &decode_geometry<2048, 512> : nullptr;
    if (!product || nr < 1 || nr > batch_rows || n < 1 || n > nr * top || gelu)
        return original(workers, e, n, nr, gt, ut, dt, k, h, x, limit, gelu, out, meanwhile, late, wait, beta, lb);
    product(workers, e, n, nr, gt, ut, dt, k, h, x, limit, gelu, out, meanwhile, late, wait, beta, lb);
}

[[gnu::destructor]] void report_batch() {
    if (decode_multi_hits)
        std::fprintf(stderr, "[herd] %s: batch calls=%llu shared expert uses=%llu\n", owner,
                     static_cast<unsigned long long>(decode_multi_hits), static_cast<unsigned long long>(decode_shared_uses));
}
}

void register_decode() {
    trace_batch = herd::seam_trace_enabled();
    constexpr auto symbol = "_ZN6strata4poly11cpu_expertsERNS0_7WorkersEPKNS0_9CpuExpertEiiiiiiiPKffbPfPKSt8functionIFvvEEPKhPKS9_IFviEEff";
    void* target = herd::resolve(symbol);
    if (!target) { std::fprintf(stderr, "[herd] %s: unresolved %s\n", owner, symbol); std::abort(); }
    (void)herd::add_for(owner, "inkling-expert-handoff.decode", target, herd::raw(&decode),
                        reinterpret_cast<void**>(&original), &decode_hits);
}

#if defined(HERD_EXPERT_DECODE_TEST)
decltype(&cpu_experts) decode_for_test() {
    original = &cpu_experts;
    return &decode;
}
#endif
}
