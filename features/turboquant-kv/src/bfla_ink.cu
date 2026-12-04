#include "bfla_ink_gpu.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>

namespace herd::bfla_ink {
namespace {
constexpr int block_rows = 64, subblock_rows = 16;
__global__ void score(Attention a, float* scores) {
    const int row = blockIdx.y, head = blockIdx.z, pos = a.first_position + row;
    const int k = blockIdx.x * 4 + threadIdx.x / 32;
    const bool visible = k <= pos;
    const int lane = threadIdx.x % 32, kh = head / (a.heads / a.kv_heads);
    const auto h = size_t(row) * a.heads + head;
    const auto key = (size_t(k) * a.kv_heads + kh) * head_width;
    float qk = 0, rb = 0;
    const int dist = pos - k;
    if (visible) for (int d = lane; d < head_width; d += 32) {
        qk = fmaf(a.q[h * head_width + d], a.k[key + d], qk);
        if (d < a.relative_dim && dist < a.relative_extent)
            rb = fmaf(a.r[h * a.relative_dim + d], a.relative_bias[size_t(dist) * a.relative_dim + d], rb);
    }
    float s = qk * rsqrtf(float(head_width)) + rb;
    for (int hop = 16; hop; hop /= 2) s += __shfl_down_sync(0xffffffff, s, hop);
    if (visible && !lane) scores[h * (a.first_position + a.rows) + k] = s;
}
__global__ void select(Attention a, Policy p, Scratch scratch) {
    const int row = blockIdx.y, head = blockIdx.x, d = threadIdx.x;
    const int pos = a.first_position + row, kh = head / (a.heads / a.kv_heads);
    const auto h = size_t(row) * a.heads + head;
    const float* s = scratch.logits + h * (a.first_position + a.rows);
    __shared__ float maxima[head_width], denom, mass, weight;
    float m = a.sink[h];
    for (int k = d; k <= pos; k += head_width) m = fmaxf(m, s[k]);
    maxima[d] = m;
    __syncthreads();
    for (int hop = 64; hop; hop /= 2) {
        if (d < hop) maxima[d] = fmaxf(maxima[d], maxima[d + hop]);
        __syncthreads();
    }
    m = maxima[0];
    if (!d) denom = mass = expf(a.sink[h] - m);
    float value = 0;
    for (int b = 0; b <= pos; b += block_rows) {
        const int end = min(pos + 1, b + block_rows);
        float bm = -CUDART_INF_F;
        if (!d) for (int k = b; k < end; ++k) bm = fmaxf(bm, s[k]);
        for (int sub = b; sub < end; sub += subblock_rows) {
            const int last = min(end, sub + subblock_rows);
            float sm = -CUDART_INF_F;
            if (!d) for (int k = sub; k < last; ++k) sm = fmaxf(sm, s[k]);
            for (int k = sub; k < last; ++k) {
                if (!d) {
                    bool keep = (bm >= m - p.block_log_margin && sm >= bm - p.subblock_log_margin) ||
                                k == pos || pos - (end - 1) < p.local_rows;
                    for (int i = 0; !keep && i < a.image_count; ++i) {
                        const auto span = a.image_spans[i];
                        keep = k >= span.first && k - span.first < span.count;
                    }
                    const float w = expf(s[k] - m);
                    denom += w;
                    weight = keep ? w : 0.f;
                    mass += weight;
                }
                __syncthreads();
                if (weight != 0.f) value = fmaf(weight, a.v[(size_t(k) * a.kv_heads + kh) * head_width + d], value);
                __syncthreads();
            }
        }
    }
    const auto i = h * head_width + d;
    a.output[i] = (value / mass) / (1.f + expf(-a.gate[i]));
    if (!d && scratch.retained_mass) scratch.retained_mass[h] = mass / denom;
}
}
Result validate(const Attention& a) noexcept {
    if (a.head_dim != head_width) return Result::bad_head_dim;
    if (!a.q || !a.r || !a.relative_bias || !a.sink || !a.gate || !a.k || !a.v || !a.output ||
        a.first_position < 0 || a.rows < 1 || a.rows > 65535 || a.capacity < a.rows ||
        a.first_position > a.capacity - a.rows || a.heads < 1 || a.heads > 65535 ||
        a.kv_heads < 1 || a.heads % a.kv_heads || a.relative_dim < 1 || a.relative_dim > head_width ||
        a.relative_extent < 1 || a.image_count < 0 || (a.image_count && !a.image_spans)) return Result::invalid;
    return Result::ok;
}
const Visit* Index::find(const Visit& v) const {
    for (const auto& s : slots_) if (s.sequence == v.sequence && s.visit_slot == v.visit_slot) return &s;
    return nullptr;
}
Result Index::replace(const Visit& v) {
    for (auto& s : slots_) if (s.sequence == v.sequence && s.visit_slot == v.visit_slot) { s = v; return Result::ok; }
    slots_.push_back(v);
    return Result::ok;
}
Result Index::on_commit(const Visit& v) {
    if (const auto* old = find(v); old && (v.image != old->image ||
        v.commit_epoch.layout_generation != old->commit_epoch.layout_generation ||
        v.commit_epoch.revision <= old->commit_epoch.revision ||
        v.commit_epoch.committed < old->commit_epoch.committed)) return Result::stale;
    return replace(v);
}
Result Index::on_rollback(const Visit& v, std::uint64_t keep) {
    const auto* old = find(v);
    if (!old || old->image != v.image || v.commit_epoch.committed != keep ||
        v.commit_epoch.layout_generation != old->commit_epoch.layout_generation ||
        v.commit_epoch.revision <= old->commit_epoch.revision) return Result::stale;
    return replace(v);
}
Result Index::on_image_change(const Visit& v) {
    if (const auto* old = find(v); old && v.commit_epoch.revision <= old->commit_epoch.revision) return Result::stale;
    return replace(v);
}
void Index::on_reset(kv::SeqKey sequence) {
    std::erase_if(slots_, [&](const Visit& v) { return v.sequence == sequence; });
}
Result Index::save(const Visit& v, Snapshot& out) const {
    const auto* old = find(v);
    if (!old || old->image != v.image || !(old->commit_epoch == v.commit_epoch)) return Result::stale;
    out = {*old};
    return Result::ok;
}
Result Index::load(const Visit& v, const Snapshot& saved) {
    if (!(v.sequence == saved.visit.sequence) || v.image != saved.visit.image ||
        v.visit_slot != saved.visit.visit_slot || v.commit_epoch.revision < saved.visit.commit_epoch.revision ||
        v.commit_epoch.committed != saved.visit.commit_epoch.committed ||
        v.commit_epoch.layout_generation != saved.visit.commit_epoch.layout_generation) return Result::stale;
    if (const auto* old = find(v); old && v.commit_epoch.revision <= old->commit_epoch.revision) return Result::stale;
    return replace(v);
}
Result Index::attend(const Visit& v, const Attention& a, Policy p, Scratch scratch, cudaStream_t stream) const {
    if (auto result = validate(a); result != Result::ok) return result;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok) return Result::stale;
    if (!scratch.logits || p.local_rows < 0 || !(p.block_log_margin >= 0) || !(p.subblock_log_margin >= 0) ||
        uint64_t(a.first_position) + a.rows > v.commit_epoch.committed) return Result::invalid;
    const unsigned keys = a.first_position + a.rows;
    score<<<dim3((keys + 3) / 4, a.rows, a.heads), 128, 0, stream>>>(a, scratch.logits);
    if (cudaGetLastError() != cudaSuccess) return Result::cuda_failure;
    select<<<dim3(a.heads, a.rows), 128, 0, stream>>>(a, p, scratch);
    return cudaGetLastError() == cudaSuccess ? Result::ok : Result::cuda_failure;
}
}
