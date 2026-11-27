#include <dflash2/selector_gpu.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(std::string("selector GPU: ") + hipGetErrorString(e)); }
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { if (n) check(hipMalloc(&p, n * sizeof(T))); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
__device__ bool better(float a, int ai, float b, int bi) {
    return bi < 0 || a > b || (a == b && ai < bi);
}
// Each lane owns its list, so equal scores have deterministic ID ordering.
__global__ void local_top(const float* logits, int n, int k, int* lists) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int begin = lane * 256;
    if (begin >= n) return;
    int* out = lists + size_t(lane) * k;
    for (int i = 0; i < k; ++i) out[i] = -1;
    int end = min(begin + 256, n);
    for (int id = begin; id < end; ++id) {
        int at = k - 1;
        if (!better(logits[id], id, out[at] < 0 ? 0 : logits[out[at]], out[at])) continue;
        while (at > 0 && better(logits[id], id, out[at-1] < 0 ? 0 : logits[out[at-1]], out[at-1])) { out[at] = out[at-1]; --at; }
        out[at] = id;
    }
}
__global__ void merge_top(const float* logits, int lanes, int k, const int* lists, int* result) {
    if (blockIdx.x || threadIdx.x) return;
    for (int i=0;i<k;++i) result[i]=-1;
    for (int lane=0;lane<lanes;++lane) for (int j=0;j<k;++j) {
        int id=lists[size_t(lane)*k+j];
        if (id<0) break;
        int at=k-1;
        if (!better(logits[id],id,result[at]<0?0:logits[result[at]],result[at])) continue;
        while (at>0 && better(logits[id],id,result[at-1]<0?0:logits[result[at-1]],result[at-1])) { result[at]=result[at-1]; --at; }
        result[at]=id;
    }
}
// The reference sums products in double, in increasing hidden-index order.
__global__ void project(const float* weights,const float* hidden,int rank,int width,float* result) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=rank) return;
    double sum=0;
    for(int j=0;j<width;++j) sum=__dadd_rn(sum,__dmul_rn(double(weights[size_t(r)*width+j]),double(hidden[j])));
    result[r]=float(sum);
}
}
struct SelectorGpuContext::Impl {
    int vocab, k, rank, width, lanes, device;
    Buffer<float> logits, weights, hidden, projection;
    Buffer<int> lists, out;
    Impl(const float* w, int r, int h, int v, int top, int d)
        : vocab(v), k(top), rank(r), width(h), lanes((v+255)/256), device(d),
          logits(v), weights(size_t(r)*h), hidden(h), projection(r),
          lists(size_t(lanes)*top), out(top) {
        check(hipMemcpy(weights.p,w,size_t(r)*h*sizeof(float),hipMemcpyHostToDevice));
    }
};
SelectorGpuContext::SelectorGpuContext(const float* weights, int rank, int width, int vocab, int k)
    : impl_(nullptr) {
    if (!weights || vocab<=0 || k<=0 || k>vocab || rank<=0 || width<=0)
        throw std::invalid_argument("selector GPU: invalid dimensions");
    int device; check(hipGetDevice(&device));
    impl_=new Impl(weights,rank,width,vocab,k,device);
}
SelectorGpuContext::~SelectorGpuContext() {
    if (!impl_) return;
    int current;
    if (hipGetDevice(&current) == hipSuccess && current != impl_->device) {
        if (hipSetDevice(impl_->device) == hipSuccess) {
            delete impl_; (void)hipSetDevice(current); return;
        }
    }
    delete impl_;
}
SelectorGpuResult SelectorGpuContext::prepare(const float* logits, const float* hidden) {
    auto& s=*impl_;
    int current; check(hipGetDevice(&current));
    if (current!=s.device) throw std::runtime_error("selector GPU: wrong device");
    if (!logits || !hidden) throw std::invalid_argument("selector GPU: invalid inputs");
    check(hipMemcpy(s.logits.p,logits,size_t(s.vocab)*sizeof(float),hipMemcpyHostToDevice));
    check(hipMemcpy(s.hidden.p,hidden,size_t(s.width)*sizeof(float),hipMemcpyHostToDevice));
    hipLaunchKernelGGL(local_top,dim3((s.lanes+127)/128),dim3(128),0,0,s.logits.p,s.vocab,s.k,s.lists.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(merge_top,dim3(1),dim3(1),0,0,s.logits.p,s.lanes,s.k,s.lists.p,s.out.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(project,dim3((s.rank+127)/128),dim3(128),0,0,s.weights.p,s.hidden.p,s.rank,s.width,s.projection.p);
    check(hipGetLastError());
    SelectorGpuResult result; result.candidates.resize(s.k); result.projection.resize(s.rank);
    check(hipMemcpy(result.candidates.data(),s.out.p,size_t(s.k)*sizeof(int),hipMemcpyDeviceToHost));
    check(hipMemcpy(result.projection.data(),s.projection.p,size_t(s.rank)*sizeof(float),hipMemcpyDeviceToHost));
    return result;
}
SelectorGpuResult selector_gpu_prepare(const float* logits,int vocab,int k,const float* weights,int rank,int width,const float* hidden) {
    if (!logits || !weights || !hidden || vocab<=0 || k<=0 || k>vocab || rank<=0 || width<=0)
        throw std::invalid_argument("selector GPU: invalid inputs");
    for(int i=0;i<vocab;++i) if(!std::isfinite(logits[i])) throw std::invalid_argument("selector GPU: nonfinite logits");
    for(int i=0;i<width;++i) if(!std::isfinite(hidden[i])) throw std::invalid_argument("selector GPU: nonfinite hidden");
    const int lanes=(vocab+255)/256;
    Buffer<float> dl(vocab),dw(size_t(rank)*width),dh(width),dp(rank);
    Buffer<int> lists(size_t(lanes)*k),out(k);
    check(hipMemcpy(dl.p,logits,size_t(vocab)*sizeof(float),hipMemcpyHostToDevice));
    check(hipMemcpy(dw.p,weights,size_t(rank)*width*sizeof(float),hipMemcpyHostToDevice));
    check(hipMemcpy(dh.p,hidden,size_t(width)*sizeof(float),hipMemcpyHostToDevice));
    hipLaunchKernelGGL(local_top,dim3((lanes+127)/128),dim3(128),0,0,dl.p,vocab,k,lists.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(merge_top,dim3(1),dim3(1),0,0,dl.p,lanes,k,lists.p,out.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(project,dim3((rank+127)/128),dim3(128),0,0,dw.p,dh.p,rank,width,dp.p);
    check(hipGetLastError());
    SelectorGpuResult result; result.candidates.resize(k); result.projection.resize(rank);
    check(hipMemcpy(result.candidates.data(),out.p,size_t(k)*sizeof(int),hipMemcpyDeviceToHost));
    check(hipMemcpy(result.projection.data(),dp.p,size_t(rank)*sizeof(float),hipMemcpyDeviceToHost));
    return result;
}
}
