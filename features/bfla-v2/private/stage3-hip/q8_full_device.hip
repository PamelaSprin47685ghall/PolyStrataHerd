#include "q8_full_device.hpp"

#include <cfloat>
#include <string>
#include <limits>

namespace herd::bfla_v2::stage3::hip_reference {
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

__global__ void full_kernel(Backing backing,const float* q,Index visible,Index rows_per_block,
                            const stage2::Occupancy* spans,Index count,float* tentative,int* invalid) {
    const unsigned head=blockIdx.x, j=threadIdx.x;
    const unsigned group=head/(q_heads/kv_heads);
    const auto column=head*width+j;
    __shared__ double scores[width];
    const double input=q[column];
    if (!::isfinite(input)) atomicOr(invalid,1);
    const double query=::isfinite(input)?input:0.0;

    double peak=-INFINITY,mass=0,acc=0;
    for (Index block=0;block<count;++block) {
        const auto entry=spans[block];
        const auto first=block*rows_per_block;
        const auto remaining=visible-first;
        const auto end=first+(remaining<rows_per_block ? remaining : rows_per_block);
        // Same branch for every thread in the CTA; never dereference rows
        // chosen from malformed, sparse, future-containing or padded spans.
        if (entry.block!=block || entry.first!=first || entry.exclusive!=end) {
            if (!j) atomicOr(invalid,1);
            return;
        }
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
        }
    }
    const auto result=acc/mass;
    if (!::isfinite(mass) || mass<=0 || !::isfinite(result) || ::fabs(result)>FLT_MAX) {
        atomicOr(invalid,1);
        return;
    }
    tentative[column]=static_cast<float>(result);
}
} // namespace

Status evaluate(const Backing& b,const float* q,Index position,Index block_rows,
                const stage2::Occupancy* spans,std::size_t count,Workspace w,float* out,hipStream_t stream) {
    if (!stream || b.ready_exclusive==0 || b.ready_exclusive>cap || position>=b.ready_exclusive ||
        block_rows==0 || block_rows>cap || count!=index_reference::ceil_div(position+1,block_rows))
        throw std::invalid_argument("Stage3 HIP expects valid full-support geometry and a private stream");
    const auto nc=b.ready_exclusive*code_stride, ns=b.ready_exclusive*scale_stride;
    if (b.key.code_count<nc || b.value.code_count<nc || b.key.scale_count<ns || b.value.scale_count<ns)
        throw std::invalid_argument("Stage3 HIP short Q8 planes");
    const Range sources[]{range(b.key.codes,nc),range(b.key.scales,ns),range(b.value.codes,nc),
                          range(b.value.scales,ns),range(q,q_heads*width),range(spans,count)};
    const Range targets[]{range(w.tentative,q_heads*width),range(w.invalid,1),range(out,q_heads*width)};
    for (std::size_t i=0;i<3;++i) {
        for (const auto x:sources) if (overlaps(targets[i],x))
            throw std::invalid_argument("Stage3 HIP input/output alias");
        for (std::size_t j=0;j<i;++j) if (overlaps(targets[i],targets[j]))
            throw std::invalid_argument("Stage3 HIP workspace/output alias");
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
        full_kernel<<<q_heads,width,0,stream>>>(b,q,position+1,block_rows,spans,count,w.tentative,w.invalid);
        hip_ok(hipPeekAtLastError(),"Stage3 HIP launch");
        hip_ok(hipStreamSynchronize(stream),"Stage3 HIP validate");
        live=false;
        hip_ok(hipMemcpy(&invalid,w.invalid,sizeof(invalid),hipMemcpyDeviceToHost),"Stage3 HIP copy status");
        if (invalid) return Status::rejected;
        live=true;
        hip_ok(hipMemcpyAsync(out,w.tentative,q_heads*width*sizeof(float),hipMemcpyDeviceToDevice,stream),
               "Stage3 HIP publish");
        hip_ok(hipStreamSynchronize(stream),"Stage3 HIP publication completion");
        live=false;
        return Status::pass;
    } catch (...) {
        if (live) (void)hipStreamSynchronize(stream);
        throw;
    }
}
} // namespace herd::bfla_v2::stage3::hip_reference
