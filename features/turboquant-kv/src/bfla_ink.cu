#include "bfla_ink_gpu.hpp"
#include <cuda_runtime.h>
#include "ink_attention_tile.cuh"
#if !defined(__MUSA_BUILD__)
#include "ink_flash_prefill.cuh"
#include "ink_dense_prefill.cuh"
#endif
#include <math_constants.h>
#include <algorithm>
#include <cmath>

namespace herd::bfla_ink {
namespace {
constexpr int block_rows = 64, subblock_rows = 16;
constexpr int summary_rows = 32;

template<int Layout>
__global__ void summarize(Attention a, float* mean, int tiles) {
    const int tile=blockIdx.x, kh=blockIdx.y, d=threadIdx.x;
    const int first=tile*summary_rows, count=min(summary_rows,a.first_position+a.rows-first);
    float x=0.f;
    for (int j=0;j<count;++j) {
        if constexpr (Layout==0) x+=a.k[(size_t(first+j)*a.kv_heads+kh)*128+d];
        else x+=ink_codec::key_component<Layout>(reinterpret_cast<const uint8_t*>(a.k),first+j,a.kv_heads,kh,d);
    }
    mean[(size_t(kh)*tiles+tile)*128+d]=x/count;
}

#if !defined(__MUSA_BUILD__)
// One plane per GQA group. Score means using the mean query and the maximum
// individual head score; parent 64-row relevance guides the 32-row ranking.
template<int Layout,int Group>
__global__ void shortlist(Attention a, Policy p, const float* mean, int tiles, unsigned char* keep) {
    using namespace ink_tile;
    constexpr int QR=mma_queries/Group, candidates=128;
    const int qr=blockIdx.y*QR, kh=blockIdx.x, d=threadIdx.x;
    const int lo=a.first_position+qr, hi=a.first_position+min(a.rows,qr+QR)-1;
    const int n=hi/summary_rows+1, lane=d%warp, w=d/warp;
    auto* out=keep+(size_t(blockIdx.y)*a.kv_heads+kh)*tiles;
    __shared__ float q[Group][width], rel[Group][width];
    __shared__ float scores[candidates];
    __shared__ int selected[candidates];
    for (int head=w;head<Group;head+=4) {
        float accum[4]{}, relative[4]{};
        for (int row=qr;row<min(a.rows,qr+QR);++row) {
            const size_t h=size_t(row)*a.heads+kh*Group+head;
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int ix=lane+j*warp;
                accum[j]+=a.q[h*width+ix];
                if (ix<a.relative_dim) relative[j]+=a.r[h*a.relative_dim+ix];
            }
        }
        if constexpr (Layout>=2) rotate(accum,ink_codec::s1,ink_codec::s2);
        const float inv=1.f/(hi-lo+1);
        #pragma unroll
        for (int j=0;j<4;++j) {
            q[head][lane+j*warp]=accum[j]*(inv*0.08838834764831845f);
            rel[head][lane+j*warp]=relative[j]*inv;
        }
    }
    __syncthreads();
    // Each CTA owns the complete causal tile list. Four warps compute four
    // GQA-shared summary scores concurrently, then select in bounded groups.
    for (int batch=0;batch<n;batch+=candidates) {
        const int valid=min(candidates,n-batch);
        for (int z=w;z<candidates;z+=4) {
            const int b=batch+z, start=b*summary_rows, end=start+summary_rows;
            float best=-CUDART_INF_F;
            bool force=z<valid && (b==0 || end>lo-p.local_rows);
            for (int j=0;z<valid && !force && j<a.image_count;++j) {
                const auto span=a.image_spans[j];
                force=span.count && span.first<unsigned(min(hi+1,end)) &&
                    (span.first>=unsigned(start) || span.count>unsigned(start)-span.first);
            }
            if (z<valid && !force) {
                const auto* key=mean+(size_t(kh)*tiles+b)*width;
                const int dist=(lo+(hi-lo)/2)-(start+summary_rows/2);
                const float* bias= dist>=0 && dist<a.relative_extent ? a.relative_bias+size_t(dist)*a.relative_dim : nullptr;
                for (int h=0;h<Group;++h) {
                    float s=0.f;
                    #pragma unroll
                    for (int j=0;j<4;++j) {
                        const int ix=lane+j*warp;
                        s=fmaf(q[h][ix],key[ix],s);
                        if (bias && ix<a.relative_dim) s=fmaf(rel[h][ix],bias[ix],s);
                    }
                    best=fmaxf(best,warp_sum(s));
                }
            }
            if (!lane) { scores[z]=best; selected[z]=force; }
        }
        __syncthreads();
        // Rank by the child score and its 64-row parent's mean score when
        // both children are available. Mandatory spans never consume budget.
        float own=scores[d], peer=scores[d^1];
        if (isfinite(own) && isfinite(peer)) own=0.75f*own+0.25f*peer;
        __syncthreads();
        scores[d]=own;
        __syncthreads();
        // A bounded remote fraction, spread over history instead of letting
        // one prefix region take the entire shortlist. Index breaks ties.
        const int budget=min(valid,max(1,(p.remote_tiles*valid+n-1)/n));
        if (d<valid) {
            int greater=0;
            if (isfinite(own)) for (int j=0;j<valid && greater<budget;++j)
                greater+=scores[j]>own || (scores[j]==own && j<d);
            out[batch+d]=selected[d] || (isfinite(own) && greater<budget);
        }
        __syncthreads();
    }
}
#endif
using namespace herd::ink_tile;
using namespace herd::ink_codec;

// One KV tile is decoded into shared memory once for four query rows and all
// heads of the group. Causally empty key tiles never get CTAs.
template<int Layout, int Group>
__global__ void score_scalar(Attention a, float* scores) {
    constexpr int query_rows = 4, key_rows = 16;
    const int row0 = blockIdx.y * query_rows, kh = blockIdx.z;
    const int base = blockIdx.x * key_rows;
    const int last = min(a.rows, row0 + query_rows) - 1;
    if (base > a.first_position + last) return;
    const int count = min(key_rows,a.first_position + last - base + 1);
    const int lane = threadIdx.x % warp, w = threadIdx.x / warp;
    __shared__ float tile[key_rows][width];
    for (int j = 0; j < count; ++j) {
        const int d = threadIdx.x, k = base + j;
        if constexpr (Layout == 0) tile[j][d] = a.k[(size_t(k) * a.kv_heads + kh) * width + d];
        else tile[j][d] = key_component<Layout>(reinterpret_cast<const uint8_t*>(a.k),k,a.kv_heads,kh,d);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Group; ++i) {
        const int pair = w + i * 4, row = row0 + pair / Group;
        if (row >= a.rows) continue;
        const int pos = a.first_position + row;
        const size_t h = size_t(row) * a.heads + kh * Group + pair % Group;
        float q[4], r[4]{};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + j * warp;
            q[j] = a.q[h * width + d] * 0.08838834764831845f;
            if (d < a.relative_dim) r[j] = a.r[h * a.relative_dim + d];
        }
        if constexpr (Layout >= 2) rotate(q,s1,s2);
        for (int k = 0; k < count && base + k <= pos; ++k) {
            const int dist = pos - base - k;
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + j * warp;
                s = fmaf(q[j],tile[k][d],s);
                if (dist < a.relative_extent && d < a.relative_dim)
                    s = fmaf(r[j],a.relative_bias[size_t(dist)*a.relative_dim+d],s);
            }
            s = warp_sum(s);
            if (!lane) scores[h * (a.first_position + a.rows) + base + k] = s;
        }
    }
}

#if !defined(__MUSA_BUILD__)
// Query tile and key tile share a single unpack of each stored K vector.
constexpr int score_rows = mma_queries, score_keys = mma_keys;
template<int Layout, int Group>
__global__ void score(Attention a, float* scores) {
    constexpr int QR = score_rows / Group;
    const int row0 = blockIdx.y * QR, kh = blockIdx.z;
    const int base = blockIdx.x * score_keys;
    const int last = min(a.rows,row0 + QR) - 1;
    if (base > a.first_position + last) return;
    const int count = min(score_keys,a.first_position + last - base + 1);
    const int t = threadIdx.x, lane = t % warp, w = t / warp;
    __shared__ __align__(32) __half qtile[score_rows][width], ktile[score_keys][width];
    __shared__ __align__(32) float dot[score_rows][score_keys];
    #pragma unroll
    for (int pair = w; pair < score_rows; pair += 4) {
        const int row = row0 + pair / Group;
        const size_t h = size_t(row) * a.heads + kh * Group + pair % Group;
        const bool valid = pair < QR * Group && row < a.rows;
        float q[4];
        #pragma unroll
        for (int d=0;d<4;++d) q[d] = valid ? a.q[h*width+lane+d*warp] * 0.08838834764831845f : 0.f;
        if constexpr (Layout >= 2) rotate(q,s1,s2);
        #pragma unroll
        for (int d=0;d<4;++d) qtile[pair][lane+d*warp]=__float2half(q[d]);
    }
    for (int j=0;j<score_keys;++j) {
        const int k=base+j;
        float x=0.f;
        if (j<count) {
            if constexpr (Layout==0) x=a.k[(size_t(k)*a.kv_heads+kh)*width+t];
            else x=key_component<Layout>(reinterpret_cast<const uint8_t*>(a.k),k,a.kv_heads,kh,t);
        }
        ktile[j][t]=__float2half(x);
    }
    __syncthreads();
    qk_tile(qtile,ktile,dot,w);
    __syncthreads();
    #pragma unroll
    for (int pair=w;pair<QR*Group;pair+=4) {
        const int row=row0+pair/Group, dist=a.first_position+row-base-lane;
        if (row>=a.rows || dist<0) continue;
        const size_t h=size_t(row)*a.heads+kh*Group+pair%Group;
        float s=dot[pair][lane];
        if (dist<a.relative_extent) {
            const float* rr=a.r+h*a.relative_dim;
            const float* rb=a.relative_bias+size_t(dist)*a.relative_dim;
            for (int d=0;d<a.relative_dim;++d) s=fmaf(rr[d],rb[d],s);
        }
        scores[h*(a.first_position+a.rows)+base+lane]=s;
    }
}
#endif

__device__ float warp_max(float x) {
    constexpr unsigned mask = 0xffffffffu;
    for (int d = 16; d; d >>= 1) x = fmaxf(x,__shfl_xor_sync(mask,x,d));
    return x;
}

// Four independent 64-key selections per CTA. Overwrite scores with weights;
// zero means a V row need not be decoded unless another query uses it.
__global__ void select(Attention a, Policy p, Scratch scratch) {
    const int row = blockIdx.y, h = blockIdx.x, t = threadIdx.x;
    const int pos = a.first_position + row;
    const size_t head = size_t(row) * a.heads + h;
    float* weights = scratch.logits + head * (a.first_position + a.rows);
    const int lane = t % warp, w = t / warp;
    __shared__ float reduce[4], peak;
    float max_score = a.sink[head];
    for (int k = t; k <= pos; k += threads) max_score = fmaxf(max_score,weights[k]);
    max_score = warp_max(max_score);
    if (!lane) reduce[w] = max_score;
    __syncthreads();
    if (!t) peak = fmaxf(fmaxf(reduce[0],reduce[1]),fmaxf(reduce[2],reduce[3]));
    __syncthreads();
    const float m = peak;
    float kept = 0.f, full = 0.f;
    for (int base = w * block_rows; base <= pos; base += 4 * block_rows) {
        const int rows = min(block_rows,pos - base + 1);
        const float x = lane < rows ? weights[base + lane] : -CUDART_INF_F;
        const float y = lane + warp < rows ? weights[base + lane + warp] : -CUDART_INF_F;
        const float bm = warp_max(fmaxf(x,y));
        float sx = x, sy = y;
        constexpr unsigned mask = 0xffffffffu;
        for (int hop = 8; hop; hop >>= 1) {
            sx = fmaxf(sx,__shfl_xor_sync(mask,sx,hop,subblock_rows));
            sy = fmaxf(sy,__shfl_xor_sync(mask,sy,hop,subblock_rows));
        }
        const bool local = pos - (base + rows - 1) < p.local_rows;
        const bool qualified = bm >= m - p.block_log_margin;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = lane + i * warp, k = base + d;
            if (d >= rows) continue;
            bool keep = local || k == pos || (qualified && (i ? sy : sx) >= bm - p.subblock_log_margin);
            for (int j = 0; !keep && j < a.image_count; ++j) {
                const auto span = a.image_spans[j];
                keep = unsigned(k) >= span.first && unsigned(k) - span.first < span.count;
            }
            const float weight = __expf((i ? y : x) - m);
            if (scratch.retained_mass) full += weight;
            weights[k] = keep ? weight : 0.f;
            kept += weights[k];
        }
    }
    kept = warp_sum(kept);
    if (!lane) reduce[w] = kept;
    __syncthreads();
    const float sink = __expf(a.sink[head] - m);
    const float mass = sink + ((reduce[0] + reduce[1]) + (reduce[2] + reduce[3]));
    const float scale = 1.f / mass;
    for (int k = t; k <= pos; k += threads) weights[k] *= scale;
    if (scratch.retained_mass) {
        __syncthreads();
        full = warp_sum(full);
        if (!lane) reduce[w] = full;
        __syncthreads();
        if (!t) scratch.retained_mass[head] = mass / (sink + ((reduce[0]+reduce[1])+(reduce[2]+reduce[3])));
    }
}

template<int Layout, int Group>
__global__ void values(Attention a, const float* weights) {
    constexpr int query_rows = 4, key_rows = 16;
    const int row0 = blockIdx.y * query_rows, kh = blockIdx.x;
    const int d = threadIdx.x, lane = d % warp, w = d / warp;
    const int last = min(a.rows,row0 + query_rows) - 1;
    const int stride = a.first_position + a.rows;
    constexpr int pairs = query_rows * Group, mask_width = 16;
    __shared__ float sv[key_rows][width], sw[key_rows][mask_width];
    __shared__ unsigned needed[key_rows];
    const int pair_lane = d % mask_width;
    const int query = row0 + pair_lane / Group;
    const size_t h = size_t(query) * a.heads + kh * Group + pair_lane % Group;
    float acc[Group][4]{};
    for (int base = 0; base <= a.first_position + last; base += key_rows) {
        #pragma unroll
        for (int k = d / mask_width; k < key_rows; k += threads / mask_width) {
            const float weight = pair_lane < pairs && query < a.rows && base+k <= a.first_position+query ?
                weights[h * stride + base + k] : 0.f;
            sw[k][pair_lane] = weight;
        }
        __syncthreads();
        // needed[] rebuilt from sw[] (replaces warp ballot: on mp_21 a
        // ballot expands to a 16-256BB serial branch tree, CF-07).
        // Bit p set iff sw[j][p] != 0 -- identical to the old ballot mask.
        // Static SMEM unchanged: needed stays 64 B. Prefill path.
        if (d < key_rows) {
            unsigned m = 0;
            #pragma unroll
            for (int p = 0; p < mask_width; ++p) m |= (sw[d][p] != 0.f) ? (1u << p) : 0u;
            needed[d] = m;
        }
        __syncthreads();
        for (int j = 0; j < key_rows; ++j) if (needed[j]) {
            if constexpr (Layout == 0) sv[j][d] = a.v[(size_t(base+j)*a.kv_heads+kh)*width+d];
            else sv[j][d] = value_component<Layout>(reinterpret_cast<const uint8_t*>(a.v),base+j,a.kv_heads,kh,d);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < Group; ++i) {
            const int pair = w + i * 4;
            for (int j = 0; j < key_rows; ++j) if (needed[j] & (1u << pair)) {
                const float weight = sw[j][pair];
                #pragma unroll
                for (int z = 0; z < 4; ++z) acc[i][z] = fmaf(weight,sv[j][lane + z * warp],acc[i][z]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < Group; ++i) {
        const int pair = w + i * 4, row = row0 + pair / Group;
        if (row >= a.rows) continue;
        const size_t h = size_t(row) * a.heads + kh * Group + pair % Group;
        finish<Layout != 0>(acc[i],1.f,a.gate + h * width,a.output + h * width);
    }
}
}
Result validate(const Attention& a) noexcept {
    if (a.head_dim != head_width) return Result::bad_head_dim;
    if (a.layout < 0 || a.layout > 3 || !a.q || !a.r || !a.relative_bias || !a.sink || !a.gate || !a.k || !a.v || !a.output ||
        a.first_position < 0 || a.rows < 1 || a.rows > 65535 || a.capacity < a.rows ||
        a.first_position > a.capacity - a.rows || a.heads < 1 || a.heads > 65535 ||
        a.kv_heads < 1 || a.heads % a.kv_heads || a.heads / a.kv_heads > 4 || a.relative_dim < 1 || a.relative_dim > head_width ||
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
Result attend_bounded(const Index& index, const Visit& v, const Attention& a, cudaStream_t stream) {
#if defined(__MUSA_BUILD__)
    (void) index; (void) v; (void) a; (void) stream;
    return Result::invalid;
#else
    if (auto result=validate(a); result!=Result::ok) return result;
    Snapshot snapshot;
    if (index.save(v,snapshot)!=Result::ok) return Result::stale;
    if (uint64_t(a.first_position)+a.rows>v.commit_epoch.committed || a.layout==0)
        return Result::invalid;
    const auto run=[&]<int L,int G>() {
        constexpr int tile=16;
        ink_tile::dense_prefill<L,G,true><<<dim3(a.kv_heads,(a.rows+tile-1)/tile),G*32,0,stream>>>(
            {a.k,a.v},a.q,a.r,a.relative_bias,a.sink,a.gate,a.output,a.first_position,a.rows,
            a.heads,a.kv_heads,a.relative_dim,a.relative_extent,a.image_spans,a.image_count);
    };
    const auto layout=[&]<int L>() {
        switch (a.heads/a.kv_heads) {
        case 1: run.template operator()<L,1>(); break;
        case 2: run.template operator()<L,2>(); break;
        case 3: run.template operator()<L,3>(); break;
        default: run.template operator()<L,4>(); break;
        }
    };
    switch (a.layout) {
    case 1: layout.template operator()<1>(); break;
    case 2: layout.template operator()<2>(); break;
    case 3: layout.template operator()<3>(); break;
    default: return Result::invalid;
    }
    return cudaGetLastError()==cudaSuccess ? Result::ok : Result::cuda_failure;
#endif
}
Result Index::attend(const Visit& v, const Attention& a, Policy p, Scratch scratch, cudaStream_t stream) const {
    if (auto result = validate(a); result != Result::ok) return result;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok) return Result::stale;
    if (!scratch.logits || p.local_rows < 0 || p.remote_tiles < 0 || p.remote_tiles > 128 ||
        (p.remote_tiles && scratch.retained_mass) || !(p.block_log_margin >= 0) || !(p.subblock_log_margin >= 0) ||
        uint64_t(a.first_position) + a.rows > v.commit_epoch.committed) return Result::invalid;
    const unsigned keys = a.first_position + a.rows;
    const auto launch=[&]<int L>() {
        const auto group=[&]<int G>() {
#if !defined(__MUSA_BUILD__)
            if (p.remote_tiles) {
                constexpr int qr=mma_queries/G;
                const int tiles=(keys+summary_rows-1)/summary_rows;
                const size_t means=size_t(tiles)*a.kv_heads*width;
                const size_t bytes=size_t(tiles)*a.kv_heads*((a.rows+qr-1)/qr);
                if (scratch.floats<means+(bytes+sizeof(float)-1)/sizeof(float)) return false;
                auto* keep=reinterpret_cast<unsigned char*>(scratch.logits+means);
                summarize<L><<<dim3(tiles,a.kv_heads),threads,0,stream>>>(a,scratch.logits,tiles);
                if (cudaGetLastError()!=cudaSuccess) return false;
                const dim3 grid(a.kv_heads,(a.rows+qr-1)/qr);
                shortlist<L,G><<<grid,threads,0,stream>>>(a,p,scratch.logits,tiles,keep);
                if (cudaGetLastError()!=cudaSuccess) return false;
                flash_prefill<L,G,true><<<grid,threads,0,stream>>>({a.k,a.v},a.q,a.r,a.relative_bias,a.sink,a.gate,
                    a.output,a.first_position,a.rows,a.heads,a.kv_heads,a.relative_dim,a.relative_extent,keep,tiles);
                return true;
            }
            if constexpr (L != 0) {
                if (a.rows >= score_rows) {
                    constexpr int tile = score_rows / G;
                    score<L,G><<<dim3((keys+score_keys-1)/score_keys,(a.rows+tile-1)/tile,a.kv_heads),threads,0,stream>>>(a,scratch.logits);
                } else score_scalar<L,G><<<dim3((keys+15)/16,(a.rows+3)/4,a.kv_heads),threads,0,stream>>>(a,scratch.logits);
            } else
#else
            if (p.remote_tiles) return false;
#endif
            score_scalar<L,G><<<dim3((keys+15)/16,(a.rows+3)/4,a.kv_heads),threads,0,stream>>>(a,scratch.logits);
            if (cudaGetLastError()!=cudaSuccess) return false;
            select<<<dim3(a.heads,a.rows),threads,0,stream>>>(a,p,scratch);
            if (cudaGetLastError()!=cudaSuccess) return false;
            values<L,G><<<dim3(a.kv_heads,(a.rows + 3) / 4),threads,0,stream>>>(a,scratch.logits);
            return true;
        };
        switch (a.heads / a.kv_heads) {
        case 1: return group.template operator()<1>();
        case 2: return group.template operator()<2>();
        case 3: return group.template operator()<3>();
        default: return group.template operator()<4>();
        }
    };
    const bool ok=a.layout==0 ? launch.operator()<0>() : a.layout==1 ? launch.operator()<1>() :
        a.layout==2 ? launch.operator()<2>() : launch.operator()<3>();
    if (!ok) return Result::cuda_failure;
    return cudaGetLastError() == cudaSuccess ? Result::ok : Result::cuda_failure;
}
}
