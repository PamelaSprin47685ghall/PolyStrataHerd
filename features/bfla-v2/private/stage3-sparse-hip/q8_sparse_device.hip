#include "q8_sparse_device.hpp"

#include <cfloat>
#include <string>
#include <limits>

namespace herd::bfla_v2::stage3::hip_sparse_witness {
namespace {
constexpr Index cap=524288;

void hip_ok(hipError_t r,const char* where) {
    if (r!=hipSuccess) throw std::runtime_error(std::string(where)+": "+hipGetErrorString(r));
}
struct Range { std::uintptr_t lo,hi; };
template<typename T> Range range(const T* p,std::size_t elements) {
    const auto lo=reinterpret_cast<std::uintptr_t>(p), max=std::numeric_limits<std::uintptr_t>::max();
    if (!p || lo%alignof(T) || elements>(max-lo)/sizeof(T))
        throw std::invalid_argument("invalid device range");
    return {lo,lo+elements*sizeof(T)};
}
bool overlaps(Range a,Range b) { return a.lo < b.hi && b.lo < a.hi; }

__device__ double component(Plane plane, Index row, unsigned group, unsigned j, int* invalid) {
    const auto b=plane.scales[row*scale_stride+group*groups+j/32];
    const unsigned e=(b>>10)&31, m=b&1023;
    const auto c=plane.codes[row*code_stride+group*width+j];
    if ((b&0x8000) || e==31 || c==-128) {
        atomicOr(invalid,1);
        return 0.0; // discard all tentative heads after observing the flag
    }
    return c*(e ? ::ldexp(1024.0+m,static_cast<int>(e)-25) : ::ldexp(double(m),-24));
}

// Uniform validation before any block can use its K/V planes.
template<bool Tiled>
__device__ bool valid_spans(const stage2::Occupancy* spans,Index count,Index visible,
                            Index rows_per_block,Index sink,Index local) {
    const Index current=(visible-1)/rows_per_block;
    Index prefix=0, suffix=local, prev=0;
    for (Index i=0;i<count;++i) {
        const auto entry=spans[i];
        const auto block=entry.block;
        if (block>current || (i && block<=prev) ||
            (Tiled && block!=i+(count==3 && i>0 ? 1 : 0))) {
            return false;
        }
        const auto first=block*rows_per_block;
        const auto remaining=visible-first;
        const auto end=first+(remaining<rows_per_block ? remaining : rows_per_block);
        if (entry.first!=first || entry.exclusive!=end) {
            return false;
        }
        if (block==prefix && prefix<sink) ++prefix;
        if (block==suffix) ++suffix;
        prev=block;
    }
    return prefix==sink && suffix==current+1;
}
template<bool Tiled,bool Count>
__global__ void sparse_kernel(Backing backing,const float* q,Index visible,Index rows_per_block,Index sink,Index local,
                            const stage2::Occupancy* spans,Index count,float* tentative,int* invalid,std::uint64_t* counts) {
    const unsigned head=blockIdx.x, j=threadIdx.x;
    const unsigned group=head/(q_heads/kv_heads);
    Index tile=0;
    if constexpr(Tiled) { tile=blockIdx.y; visible+=tile; spans+=tile*4; }
    const auto column=(tile*q_heads+head)*width+j;
    __shared__ double scores[width];
    const double input=q[column];
    if (!::isfinite(input)) atomicOr(invalid,1);
    const double query=::isfinite(input)?input:0.0;

    if (!valid_spans<Tiled>(spans,count,visible,rows_per_block,sink,local)) {
        if (!j) atomicOr(invalid,1);
        return;
    }
    double peak=-INFINITY,mass=0,acc=0;
    std::uint64_t visited=0;
    for (Index i=0;i<count;++i) {
        const auto first=spans[i].first, end=spans[i].exclusive;
        for (Index row=first;row<end;++row) {
            scores[j]=query*component(backing.key,row,group,j,invalid);
            __syncthreads();
            for (unsigned n=width/2;n;n/=2) {
                if (j<n) scores[j]+=scores[j+n];
                __syncthreads();
            }
            const double score=scores[0]/16.0;
            __syncthreads(); // all threads read before next row writes scores[]
            if (!::isfinite(score)) {
                if (!j) atomicOr(invalid,1);
                return;
            }
            const double maximum=peak>score?peak:score;
            const double alpha=::exp(peak-maximum), beta=::exp(score-maximum);
            mass=alpha*mass+beta;
            acc=alpha*acc+beta*component(backing.value,row,group,j,invalid);
            peak=maximum;
            if constexpr(Count) if (!j) ++visited;
        }
    }
    const auto result=acc/mass;
    if (!::isfinite(mass) || mass<=0 || !::isfinite(result) || ::fabs(result)>FLT_MAX) {
        atomicOr(invalid,1);
        return;
    }
    tentative[column]=static_cast<float>(result);
    if constexpr(Count) if (!j) counts[tile*q_heads+head]=visited;
}

#include "q8_sparse_grouped_kernel.inc"

Status evaluate_impl(const Backing& b,const float* q,
                const stage2::Occupancy* spans,std::size_t count,Workspace w,float* out,hipStream_t stream,
                bool tiled,Index visible,Index sink,Index local,std::uint64_t* counts,bool grouped=false) {
    constexpr Index block_rows=stage1::Shadow::block_rows;
    const std::size_t cells=(tiled?tile_rows:1)*q_heads*width;
    if (!stream || !b.ready_exclusive || b.ready_exclusive>cap || visible>=b.ready_exclusive ||
        !count || (tiled && (visible!=tile_begin || b.ready_exclusive!=tile_end || (count!=3 && count!=4))))
        throw std::invalid_argument("invalid Stage3 HIP fixed geometry");
    const auto nc=b.ready_exclusive*code_stride, ns=b.ready_exclusive*scale_stride;
    if (b.key.code_count<nc || b.value.code_count<nc || b.key.scale_count<ns || b.value.scale_count<ns)
        throw std::invalid_argument("Stage3 HIP short Q8 planes");
    const Range sources[]{range(b.key.codes,nc),range(b.key.scales,ns),range(b.value.codes,nc),
                          range(b.value.scales,ns),range(q,cells),range(spans,tiled?tile_rows*4:count)};
    const Range targets[]{range(w.tentative,cells),range(w.invalid,1),range(out,cells)};
    for (std::size_t i=0;i<3;++i) {
        for (const auto x:sources) if (overlaps(targets[i],x))
            throw std::invalid_argument("Stage3 HIP input/output alias");
        for (std::size_t j=0;j<i;++j) if (overlaps(targets[i],targets[j]))
            throw std::invalid_argument("Stage3 HIP workspace/output alias");
    }
    if (counts) {
        const auto c=range(counts,tile_rows*q_heads);
        for (const auto x:sources) if (overlaps(c,x)) throw std::invalid_argument("counter/input alias");
        for (const auto x:targets) if (overlaps(c,x)) throw std::invalid_argument("counter/output alias");
    }
    hipStreamCaptureStatus capture{};
    hip_ok(hipStreamIsCapturing(stream,&capture),"Stage3 HIP capture status");
    if (capture!=hipStreamCaptureStatusNone) throw std::invalid_argument("Stage3 HIP rejects graph capture");

    // On enqueue failure attempt to drain the stream before returning. Use
    // a synchronous status copy only after the kernel fence; never lend a
    // stack address to potentially still-running device work.
    int invalid=1;
    bool live=false;
    try {
        hip_ok(hipPeekAtLastError(),"Stage3 HIP prior failure");
        live=true;
        hip_ok(hipMemsetAsync(w.invalid,0,sizeof(int),stream),"Stage3 HIP reset status");
        if (grouped)
            grouped_tile_kernel<<<dim3(kv_heads,tile_rows),width,0,stream>>>(b,q,spans,count,w.tentative,w.invalid);
        else if (counts)
            sparse_kernel<true,true><<<dim3(q_heads,tile_rows),width,0,stream>>>(b,q,visible+1,block_rows,sink,local,spans,count,w.tentative,w.invalid,counts);
        else if (tiled)
            sparse_kernel<true,false><<<dim3(q_heads,tile_rows),width,0,stream>>>(b,q,visible+1,block_rows,sink,local,spans,count,w.tentative,w.invalid,nullptr);
        else
            sparse_kernel<false,false><<<q_heads,width,0,stream>>>(b,q,visible+1,block_rows,sink,local,spans,count,w.tentative,w.invalid,nullptr);
        hip_ok(hipPeekAtLastError(),"Stage3 HIP launch");
        hip_ok(hipStreamSynchronize(stream),"Stage3 HIP validate");
        live=false;
        hip_ok(hipMemcpy(&invalid,w.invalid,sizeof(invalid),hipMemcpyDeviceToHost),"Stage3 HIP copy status");
        if (invalid) return Status::rejected;
        live=true;
        hip_ok(hipMemcpyAsync(out,w.tentative,cells*sizeof(float),hipMemcpyDeviceToDevice,stream),
               "Stage3 HIP publish");
        hip_ok(hipStreamSynchronize(stream),"Stage3 HIP publication completion");
        live=false;
        return Status::pass;
    } catch (...) {
        if (live) (void)hipStreamSynchronize(stream);
        throw;
    }
}
} // namespace
Status evaluate(const Backing& b,const float* q,Index position,const stage2::Policy& p,
                const stage2::Occupancy* spans,std::size_t count,Workspace w,float* out,hipStream_t stream) {
    constexpr Index block_rows=stage1::Shadow::block_rows;
    if (!stream || !b.ready_exclusive || b.ready_exclusive>cap || position>=b.ready_exclusive ||
        p.block_rows!=block_rows || p.packed_group!=8 || !p.local_alignment || !p.local_windows ||
        count!=index_reference::quota(position+1,block_rows,p.keep,p.min_tokens,p.max_tokens))
        throw std::invalid_argument("invalid Stage3 HIP sparse synthetic geometry");
    const auto current=position/block_rows, aligned=position/p.local_alignment, back=p.local_windows-1;
    const auto local=(aligned>=back?(aligned-back)*p.local_alignment:0)/block_rows;
    const auto sink=std::min(current+1,index_reference::ceil_div(p.sink_tokens,block_rows));
    if (!count || count<std::min(sink,local)+(current+1-local))
        throw std::invalid_argument("Stage3 HIP sparse synthetic impossible mandatory quota");
    return evaluate_impl(b,q,spans,count,w,out,stream,false,position,sink,local,nullptr);
}
Status evaluate_tile(const Backing& b,const float* q,const stage2::Occupancy* spans,bool missing,
                     Workspace w,float* out,std::uint64_t* counts,hipStream_t stream) {
    return evaluate_impl(b,q,spans,missing?3:4,w,out,stream,true,tile_begin,1,3,counts);
}
Status evaluate_tile_grouped(const Backing& b,const float* q,const stage2::Occupancy* spans,bool missing,
                             Workspace w,float* out,hipStream_t stream) {
    return evaluate_impl(b,q,spans,missing?3:4,w,out,stream,true,tile_begin,1,3,nullptr,true);
}
} // namespace herd::bfla_v2::stage3::hip_sparse_witness
