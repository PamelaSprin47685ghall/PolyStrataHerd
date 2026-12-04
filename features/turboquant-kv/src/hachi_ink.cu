#include "hachi_ink_gpu.hpp"
#include "vmm_kv_plane.hpp"
#include <cuda_runtime.h>
#include "ink_attention_tile.cuh"
#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace herd::hachi_ink {
namespace {
constexpr int D = bfla_ink::head_width;
struct Packed {
    const float *means, *basis, *exact, *values;
    const __half* coeff;
    const int* offsets;
    int rows, rank, layout;
};
using namespace herd::ink_codec;
template<int Layout>
struct Sealed {
    Packed bank;
    const void* live_k;
    const void* live_v;
    static constexpr bool rotate_key = Layout >= 2, rotate_value = Layout != 0;

    __device__ float prepare(const float* q, const float (&scaled)[4], float (&projected)[4], int lane, int kh) const {
        float m = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) m = fmaf(scaled[i],bank.means[kh * D + lane + i * 32],m);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int axis = lane + i * 32;
            if (axis < bank.rank) {
                const float* b = bank.basis + (size_t(kh) * bank.rank + axis) * D;
                float p = 0.f;
                for (int j = 0; j < D; ++j) p = fmaf(b[j],q[j],p);
                projected[i] = p * 0.08838834764831845f;
            }
        }
        return m;
    }
    __device__ void load(int k, int heads, int kh, int d, float& x, float& y) const {
        const size_t key = size_t(k) * heads + kh;
        const bool sealed = k < bank.rows;
        if (sealed) {
            const int exact = bank.offsets[key];
            x = exact >= 0 ? bank.exact[size_t(exact)*D+d] :
                d < bank.rank ? __half2float(bank.coeff[key * bank.rank + d]) : 0.f;
        } else if constexpr (Layout == 0) x = static_cast<const float*>(live_k)[key*D+d];
        else x = key_component<Layout>(static_cast<const uint8_t*>(live_k),k,heads,kh,d);
        const void* v = sealed ? bank.values : live_v;
        if constexpr (Layout == 0) y = static_cast<const float*>(v)[key*D+d];
        else y = value_component<Layout>(static_cast<const uint8_t*>(v),k,heads,kh,d);
    }
    __device__ float dot(int k, int heads, int kh, int lane, const float* key, const float (&q)[4],
                         const float (&transformed)[4], const float (&projected)[4], float mean) const {
        const bool scb = k < bank.rows && bank.offsets[size_t(k)*heads+kh] < 0;
        const float* query = scb ? projected : (rotate_key && k >= bank.rows ? transformed : q);
        float s = scb ? mean : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s = fmaf(query[i],key[lane + i * 32],s);
        return s;
    }
};

// Compute a centered covariance and use pivoted Cholesky to choose
// independent covariance columns. Orthogonalize those columns for SCB.
__device__ float seal_key(bfla_ink::Attention a,int k,int h,int d,float* w) {
    if (!a.layout) return a.k[(size_t(k)*a.kv_heads+h)*D+d];
    const auto* keys=reinterpret_cast<const uint8_t*>(a.k);
    if (a.layout==1) return key_component<1>(keys,k,a.kv_heads,h,d);
    const float x=a.layout==2 ? key_component<2>(keys,k,a.kv_heads,h,d) : key_component<3>(keys,k,a.kv_heads,h,d);
    return sign(wht(sign(x,s2,d),w,d),s1,d);
}
__global__ void unpack_tile(bfla_ink::Attention a,int first,float* tile) {
    const int k=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    __shared__ float w[D];
    tile[(size_t(k)*a.kv_heads+h)*D+d]=seal_key(a,first+k,h,d,w);
}
__global__ void center(const float* keys,float* mean,int n,int heads,int total,bool last) {
    const int h=blockIdx.x, d=threadIdx.x;
    float sum=0;
    for (int k=0;k<n;++k) sum+=keys[(size_t(k)*heads+h)*D+d];
    auto& m=mean[h*D+d];
    m+=sum;
    if (last) m/=total;
}
__global__ void covariance(const float* keys,const float* mean,float* gram,int n,int heads) {
    const int h=blockIdx.y,i=blockIdx.x,j=threadIdx.x;
    if (j>i) return;
    const auto* m=mean+h*D;
    float sum=0;
    for (int k=0;k<n;++k) {
        const auto* x=keys+(size_t(k)*heads+h)*D;
        sum=fmaf(x[i]-m[i],x[j]-m[j],sum);
    }
    auto* g=gram+size_t(h)*D*D;
    g[i*D+j]+=sum;
    if (i!=j) g[j*D+i]+=sum;
}
__global__ void factor(float* gram,float* basis,int rank) {
    const int h=blockIdx.x,d=threadIdx.x;
    auto* g=gram+size_t(h)*D*D;
    auto* b=basis+size_t(h)*rank*D;
    __shared__ float column[D], diag[D], factor[D], sum;
    __shared__ int pivot;
    diag[d]=g[d*D+d];
    __syncthreads();
    for (int r=0;r<rank;++r) {
        if (!d) {
            pivot=0;
            for (int i=1;i<D;++i) if (diag[i]>diag[pivot]) pivot=i;
        }
        __syncthreads();
        const float p=diag[pivot];
        column[d]=g[pivot*D+d];
        factor[d]=p>0 ? column[d]*rsqrtf(p) : 0.f;
        __syncthreads();
        for (int j=0;j<D;++j) g[d*D+j]=fmaf(-factor[d],factor[j],g[d*D+j]);
        __syncthreads();
        diag[d]=g[d*D+d];
        float value=column[d];
        for (int prev=0;prev<r;++prev) {
            column[d]=value*b[prev*D+d];
            __syncthreads();
            if (!d) {
                sum=0;
                for (int j=0;j<D;++j) sum+=column[j];
            }
            __syncthreads();
            value=fmaf(-sum,b[prev*D+d],value);
            __syncthreads();
        }
        column[d]=value*value;
        __syncthreads();
        if (!d) {
            sum=0;
            for (int j=0;j<D;++j) sum+=column[j];
        }
        __syncthreads();
        b[r*D+d]=sum>0 ? value*rsqrtf(sum) : 0.f;
        __syncthreads();
    }
}
__global__ void project(bfla_ink::Attention a,int rank,const float* means,const float* basis,
                        __half* coeff,float* residual,int* offsets) {
    const int k=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    const size_t ix=size_t(k)*a.kv_heads+h;
    __shared__ float part[D];
    const float x=seal_key(a,k,h,d,part)-means[h*D+d];
    const float* b=basis+size_t(h)*rank*D;
    float error=x*x;
    for (int r=0;r<rank;++r) {
        part[d]=x*b[r*D+d];
        __syncthreads();
        for (int hop=D/2;hop;hop/=2) {
            if (d<hop) part[d]+=part[d+hop];
            __syncthreads();
        }
        const float c=part[0];
        if (!d) { coeff[ix*rank+r]=__float2half(c); error=fmaf(-c,c,error); }
        __syncthreads();
    }
    part[d]=d ? x*x : error;
    __syncthreads();
    if (!d) {
        for (int j=1;j<D;++j) error+=part[j];
        residual[ix]=error;
        bool forced=k==0;
        for (int i=0;!forced && i<a.image_count;++i) {
            const auto span=a.image_spans[i];
            forced=unsigned(k)>=span.first && unsigned(k)-span.first<span.count;
        }
        offsets[ix]=forced ? -2 : -1;
    }
}
__global__ void exceptions(int n,int heads,int recent,int budget,const float* residual,int* offsets,int* count) {
    const int h=blockIdx.x;
    for (int pass=0;pass<budget;++pass) {
        int best=-1;
        for (int k=1;k<n-recent;++k) {
            const auto ix=size_t(k)*heads+h;
            if (offsets[ix]==-1 && (best<0 || residual[ix]>residual[size_t(best)*heads+h])) best=k;
        }
        if (best<0) break;
        offsets[size_t(best)*heads+h]=-2;
    }
    for (int k=0;k<n;++k) {
        auto& i=offsets[size_t(k)*heads+h];
        if (i==-2 || k>=n-recent) i=atomicAdd(count,1);
    }
}
__global__ void copy_exceptions(bfla_ink::Attention a,const int* offsets,float* exact) {
    const auto ix=size_t(blockIdx.x)*a.kv_heads+blockIdx.y;
    const int dest=offsets[ix];
    __shared__ float w[D];
    if (dest>=0) exact[size_t(dest)*D+threadIdx.x]=seal_key(a,blockIdx.x,blockIdx.y,threadIdx.x,w);
}
bool same_slot(const Visit& a, const Visit& b) {
    return a.sequence == b.sequence && a.visit_slot == b.visit_slot;
}
Result geometry(const bfla_ink::Attention& a, bool swa) {
    return swa ? Result::swa_unsupported : bfla_ink::validate(a);
}
}
struct Bank::Impl {
    cudaStream_t stream;
    vmm::VmmKvPlane plane;
    Snapshot state{};
    Packed packed{};
    const float *native_k = nullptr, *native_v = nullptr;
    bool initialized = false, needs_rebuild = false;
    std::uint64_t graph = 0;

    Result outside_capture() const {
        if (!stream) return Result::invalid;
        cudaStreamCaptureStatus capturing;
        if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess) return Result::cuda_failure;
        return capturing == cudaStreamCaptureStatusNone ? Result::ok : Result::capture_active;
    }
    Result mutable_now() const {
        if (auto r = outside_capture(); r != Result::ok) return r;
        if (graph) return Result::graph_live;
        return cudaStreamSynchronize(stream) == cudaSuccess ? Result::ok : Result::cuda_failure;
    }
    void discard() {
        if (plane.valid()) {
            plane.punch_hole(0, plane.max_rows(), stream, true);
            plane.release();
        }
        packed = {};
        native_k = native_v = nullptr;
    }
    Result build(const Visit& v, const bfla_ink::Attention& a, bool swa, Policy p) {
        if (auto r = geometry(a, swa); r != Result::ok) return r;
        if (p.rank < 1 || p.rank >= D || p.exact_rows < 0 || p.recent_rows < 0 ||
            v.commit_epoch.committed > unsigned(a.capacity)) return Result::invalid;
        if (auto r = mutable_now(); r != Result::ok) return r;
        const int n = int(v.commit_epoch.committed), heads = a.kv_heads;
        if (!n) {
            discard();
            state = {v, p, heads}; initialized = true; needs_rebuild = false;
            return Result::ok;
        }
        const size_t count = size_t(n) * heads;
        if (count > INT_MAX) return Result::invalid;
        const int tile_rows=a.layout ? std::min(n,128) : 0;
        const size_t floats=size_t(heads)*D*(1+p.rank+D+tile_rows)+count;
        const size_t coeff_words=(count*p.rank+1)/2;
        struct Scratch { void* data=nullptr; ~Scratch() { if (data) cudaFree(data); } } scratch;
        if (cudaMalloc(&scratch.data,(floats+coeff_words)*sizeof(float)+(count+1)*sizeof(int))!=cudaSuccess)
            return Result::cuda_failure;
        auto* means=static_cast<float*>(scratch.data);
        auto* basis=means+heads*D;
        auto* coeff_storage=basis+size_t(heads)*p.rank*D;
        auto* coeff=reinterpret_cast<__half*>(coeff_storage);
        auto* gram=coeff_storage+coeff_words;
        auto* residual=gram+size_t(heads)*D*D;
        auto* tile=residual+count;
        auto* offsets=reinterpret_cast<int*>(tile+size_t(tile_rows)*heads*D);
        auto* exact_count=offsets+count;
        if (cudaMemsetAsync(exact_count,0,sizeof(int),stream)!=cudaSuccess) return Result::cuda_failure;
        if (cudaMemsetAsync(means,0,size_t(heads)*D*sizeof(float),stream)!=cudaSuccess ||
            cudaMemsetAsync(gram,0,size_t(heads)*D*D*sizeof(float),stream)!=cudaSuccess) return Result::cuda_failure;
        const int step=tile_rows ? tile_rows : n;
        for (int first=0;first<n;first+=step) {
            const int len=std::min(n-first,step);
            if (tile_rows) unpack_tile<<<dim3(len,heads),D,0,stream>>>(a,first,tile);
            center<<<heads,D,0,stream>>>(tile_rows ? tile : a.k,means,len,heads,n,first+len==n);
        }
        for (int first=0;first<n;first+=step) {
            const int len=std::min(n-first,step);
            if (tile_rows) unpack_tile<<<dim3(len,heads),D,0,stream>>>(a,first,tile);
            covariance<<<dim3(D,heads),D,0,stream>>>(tile_rows ? tile : a.k,means,gram,len,heads);
        }
        factor<<<heads,D,0,stream>>>(gram,basis,p.rank);
        project<<<dim3(n,heads),D,0,stream>>>(a,p.rank,means,basis,coeff,residual,offsets);
        exceptions<<<heads,1,0,stream>>>(n,heads,p.recent_rows,p.exact_rows,residual,offsets,exact_count);
        int exact_rows;
        if (cudaGetLastError()!=cudaSuccess ||
            cudaMemcpyAsync(&exact_rows,exact_count,sizeof(int),cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
            cudaStreamSynchronize(stream)!=cudaSuccess) return Result::cuda_failure;
        const size_t value_bytes=count*(a.layout==0 ? D*sizeof(float) : a.layout==3 ? 66 : 50);
        const size_t bytes=(size_t(heads)*D*(1+p.rank)+coeff_words+size_t(exact_rows)*D)*sizeof(float)
                            +count*sizeof(int)+value_bytes;
        vmm::VmmKvPlane next;
        int device;
        if (cudaGetDevice(&device)!=cudaSuccess) return Result::cuda_failure;
        size_t granularity;
        if (!vmm::query_vmm_support(device,&granularity)) return Result::vmm_failure;
        const size_t pages=(bytes-1)/granularity+1;
        if (!next.reserve(pages,granularity,device,stream) || !next.ensure_mapped(0,pages,stream))
            return Result::vmm_failure;
        auto* m=static_cast<float*>(next.data());
        auto* b=m+heads*D;
        auto* c=b+size_t(heads)*p.rank*D;
        auto* x=c+coeff_words;
        auto* o=reinterpret_cast<int*>(x+size_t(exact_rows)*D);
        auto* values=reinterpret_cast<float*>(o+count);
        const size_t projection_bytes=reinterpret_cast<char*>(gram)-reinterpret_cast<char*>(means);
        const bool copied=cudaMemcpyAsync(m,means,projection_bytes,cudaMemcpyDeviceToDevice,stream)==cudaSuccess &&
            cudaMemcpyAsync(values,a.v,value_bytes,cudaMemcpyDeviceToDevice,stream)==cudaSuccess &&
            cudaMemcpyAsync(o,offsets,count*sizeof(int),cudaMemcpyDeviceToDevice,stream)==cudaSuccess;
        if (copied) copy_exceptions<<<dim3(n,heads),D,0,stream>>>(a,offsets,x);
        const auto launch=cudaGetLastError();
        if (cudaStreamSynchronize(stream)!=cudaSuccess || !copied || launch!=cudaSuccess) return Result::cuda_failure;
        const Packed built{m,b,x,values,reinterpret_cast<const __half*>(c),o,n,p.rank,a.layout};
        discard();
        plane = std::move(next); packed = built;
        native_k = a.k; native_v = a.v;
        state = {v, p, heads}; initialized = true; needs_rebuild = false;
        return Result::ok;
    }
};
Bank::Bank(cudaStream_t s) : impl_(new Impl{}) { impl_->stream=s; }
Bank::~Bank() {
    if (impl_->plane.valid()) {
        if (impl_->mutable_now() != Result::ok) std::terminate();
        impl_->discard();
    }
}
Result Bank::on_commit(const Visit& v, const bfla_ink::Attention& a, bool swa, Policy p) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    if (impl_->initialized) {
        const auto& old = impl_->state.visit;
        if (!same_slot(old, v) || old.image != v.image ||
            v.commit_epoch.layout_generation != old.commit_epoch.layout_generation ||
            (v.commit_epoch.revision <= old.commit_epoch.revision &&
             !(impl_->needs_rebuild && v.commit_epoch == old.commit_epoch)) ||
            v.commit_epoch.committed < old.commit_epoch.committed) return Result::stale;
    }
    return impl_->build(v, a, false, p);
}
Result Bank::advance(const Visit& v) {
    const auto& old=impl_->state.visit;
    if (!impl_->plane.valid() || !same_slot(old,v) || old.image!=v.image ||
        old.commit_epoch.layout_generation!=v.commit_epoch.layout_generation ||
        v.commit_epoch.revision<=old.commit_epoch.revision ||
        v.commit_epoch.committed<old.commit_epoch.committed) return Result::stale;
    // Graph decode may publish a newly committed tail, but may not replace
    // the revision of the same captured frontier.
    if (impl_->graph && v.commit_epoch.committed==old.commit_epoch.committed) return Result::graph_live;
    impl_->state.visit=v;
    return Result::ok;
}
Result Bank::on_rollback(const Visit& v, std::uint64_t keep) {
    const auto& old = impl_->state.visit;
    if (!impl_->initialized || !same_slot(old, v) || old.image != v.image || v.commit_epoch.committed != keep ||
        v.commit_epoch.layout_generation != old.commit_epoch.layout_generation ||
        v.commit_epoch.revision <= old.commit_epoch.revision) return Result::stale;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    // The basis and EB selection depend on every committed row, not just the
    // rows physically truncated. Invalidate all derived data after keep().
    impl_->discard(); impl_->state.visit = v; impl_->needs_rebuild = true;
    return Result::ok;
}
Result Bank::on_image_change(const Visit& v) {
    if (!impl_->initialized || !same_slot(impl_->state.visit, v) ||
        v.commit_epoch.revision <= impl_->state.visit.commit_epoch.revision) return Result::stale;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    impl_->discard(); impl_->state.visit = v; impl_->needs_rebuild = true;
    return Result::ok;
}
Result Bank::on_reset() {
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    impl_->discard(); impl_->initialized = false;
    return Result::ok;
}
Result Bank::save(const Visit& v, Snapshot& out) const {
    const auto& old = impl_->state.visit;
    if (!impl_->initialized || !same_slot(old, v) || old.image != v.image || !(old.commit_epoch == v.commit_epoch))
        return Result::stale;
    out = impl_->state;
    return Result::ok;
}
Result Bank::load(const Visit& v, const Snapshot& saved, const bfla_ink::Attention& a, bool swa) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    if (!same_slot(v, saved.visit) || v.image != saved.visit.image ||
        v.commit_epoch.revision < saved.visit.commit_epoch.revision ||
        v.commit_epoch.layout_generation != saved.visit.commit_epoch.layout_generation ||
        v.commit_epoch.committed != saved.visit.commit_epoch.committed || a.kv_heads != saved.kv_heads ||
        (impl_->initialized && (!same_slot(v, impl_->state.visit) ||
         v.commit_epoch.revision <= impl_->state.visit.commit_epoch.revision))) return Result::stale;
    return impl_->build(v, a, false, saved.policy);
}
Result Bank::copy_seq(const Visit& v, const Bank& source, const Visit& src,
                      const bfla_ink::Attention& a, bool swa) {
    Snapshot saved;
    if (auto r = source.save(src, saved); r != Result::ok) return r;
    if (this == &source || v.sequence == src.sequence) return Result::invalid;
    // Transfer only the rebuild recipe; destination owns its revision history.
    saved.visit.sequence = v.sequence;
    saved.visit.commit_epoch.revision = v.commit_epoch.revision;
    return load(v, saved, a, swa);
}
Result Bank::punch_native(const Visit& v, vmm::VmmKvPlane& k, vmm::VmmKvPlane& values,
                         std::size_t& bytes) {
    bytes = 0;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok || !impl_->plane.valid()) return Result::stale;
    const size_t width = size_t(snapshot.kv_heads) * D * sizeof(float);
    const size_t end = impl_->packed.rows;
    if (impl_->packed.layout || k.data() != impl_->native_k || values.data() != impl_->native_v ||
        &k == &values || k.device() != impl_->plane.device() || values.device() != k.device() ||
        k.row_bytes() != width || values.row_bytes() != width || k.max_rows() < end || values.max_rows() < end)
        return Result::invalid;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    bytes = k.punch_hole(0, end, impl_->stream, true);
    bytes += values.punch_hole(0, end, impl_->stream, true);
    return Result::ok;
}
std::size_t Bank::mapped_bytes() const noexcept { return impl_->plane.mapped_bytes(); }
Result Bank::acquire_graph(std::uint64_t epoch) {
    if (!epoch) return Result::invalid;
    if (auto r = impl_->outside_capture(); r != Result::ok) return r;
    if (impl_->graph) return Result::graph_live;
    impl_->graph = epoch;
    return Result::ok;
}
Result Bank::retire_graph(std::uint64_t epoch) {
    if (!epoch || impl_->graph != epoch) return Result::stale;
    if (auto r = impl_->outside_capture(); r != Result::ok) return r;
    if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) return Result::cuda_failure;
    impl_->graph = 0;
    return Result::ok;
}
Result Bank::attend(const Visit& v, const bfla_ink::Attention& a, bool swa, std::uint64_t epoch) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok) return Result::stale;
    cudaStreamCaptureStatus status;
    if (cudaStreamIsCapturing(impl_->stream, &status) != cudaSuccess) return Result::cuda_failure;
    if ((!epoch && status != cudaStreamCaptureStatusNone) || (epoch && epoch != impl_->graph)) return Result::graph_live;
    if (!impl_->plane.valid()) return Result::stale;
    if (a.kv_heads != snapshot.kv_heads || a.layout!=impl_->packed.layout ||
        uint64_t(a.first_position) + a.rows > v.commit_epoch.committed) return Result::invalid;
    const auto run = [&]<int L>() {
        return ink_tile::launch(Sealed<L>{impl_->packed,a.k,a.v},a.q,a.r,a.relative_bias,a.sink,a.gate,
            a.output,a.device_positions,a.first_position,a.rows,a.heads,a.kv_heads,a.relative_dim,
            a.relative_extent,a.capacity,a.decode_work,a.decode_work_floats,impl_->stream);
    };
    const bool ok=a.layout==0 ? run.operator()<0>() : a.layout==1 ? run.operator()<1>() :
        a.layout==2 ? run.operator()<2>() : run.operator()<3>();
    return ok ? Result::ok : Result::cuda_failure;
}
}
