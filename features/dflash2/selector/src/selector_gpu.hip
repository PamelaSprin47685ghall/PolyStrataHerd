#include <dflash2/selector_gpu.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
// A proposal carries at most seven rows; the scratch below is sized once for
// the largest accepted batch so a batch round allocates nothing.
constexpr int kMaxRows = 7;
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
// blockIdx.y selects the row, which makes the same kernel serve one row and
// the whole proposal.
__global__ void local_top(const float* logits, int n, int k, int lanes, int* lists, int* bad) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const float* l = logits + size_t(blockIdx.y) * size_t(n);
    int* out = lists + (size_t(blockIdx.y) * size_t(lanes) + size_t(lane)) * size_t(k);
    for (int i = 0; i < k; ++i) out[i] = -1;
    int begin = lane * 256;
    int end = min(begin + 256, n);
    for (int id = begin; id < end; ++id) {
        const float v = l[id];
        if (!isfinite(v)) atomicOr(bad, 1);
        int at = k - 1;
        if (!better(v, id, out[at] < 0 ? 0.0f : l[out[at]], out[at])) continue;
        while (at > 0 && better(v, id, out[at-1] < 0 ? 0.0f : l[out[at-1]], out[at-1])) { out[at] = out[at-1]; --at; }
        out[at] = id;
    }
}
// One thread per row merges ascending lane order, so the tie-break matches a
// full ascending scan of the vocabulary. The selected raw logits are written
// alongside, which is all the caller needs from the vocabulary.
__global__ void merge_top(const float* logits, int n, int k, int lanes, const int* lists, int* result, float* values) {
    const int row = blockIdx.x;
    const float* l = logits + size_t(row) * size_t(n);
    const int* ls = lists + (size_t(row) * size_t(lanes)) * size_t(k);
    int* res = result + size_t(row) * size_t(k);
    float* val = values + size_t(row) * size_t(k);
    for (int i = 0; i < k; ++i) res[i] = -1;
    for (int lane = 0; lane < lanes; ++lane) for (int j = 0; j < k; ++j) {
        int id = ls[size_t(lane) * size_t(k) + size_t(j)];
        if (id < 0) break;
        int at = k - 1;
        if (!better(l[id], id, res[at] < 0 ? 0.0f : l[res[at]], res[at])) continue;
        while (at > 0 && better(l[id], id, res[at-1] < 0 ? 0.0f : l[res[at-1]], res[at-1])) { res[at] = res[at-1]; --at; }
        res[at] = id;
    }
    for (int i = 0; i < k; ++i) val[i] = res[i] < 0 ? 0.0f : l[res[i]];
}
// The reference sums products in double, in increasing hidden-index order.
// blockIdx.y selects the row.
__global__ void project(const float* weights, const float* hidden, int rank, int width, float* result, int* bad) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank) return;
    const float* h = hidden + size_t(blockIdx.y) * size_t(width);
    double sum = 0;
    for (int j = 0; j < width; ++j) {
        if (!isfinite(h[j])) atomicOr(bad, 1);
        sum = __dadd_rn(sum, __dmul_rn(double(weights[size_t(r) * size_t(width) + size_t(j)]), double(h[j])));
    }
    result[size_t(blockIdx.y) * size_t(rank) + size_t(r)] = float(sum);
}
}
struct SelectorGpuContext::Impl {
    int vocab, k, rank, width, lanes, device;
    Buffer<float> logits, weights, hidden, projection, values;
    Buffer<int> lists, out, bad;
    Impl(const float* w, int r, int h, int v, int top, int d)
        : vocab(v), k(top), rank(r), width(h), lanes((v+255)/256), device(d),
          logits(v), weights(size_t(r)*h), hidden(h),
          projection(size_t(kMaxRows)*size_t(r)), values(size_t(kMaxRows)*size_t(top)),
          lists(size_t(kMaxRows)*size_t((v+255)/256)*size_t(top)),
          out(size_t(kMaxRows)*size_t(top)), bad(1) {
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
    check(hipMemset(s.bad.p,0,sizeof(int)));
    hipLaunchKernelGGL(local_top,dim3((s.lanes+127)/128,1),dim3(128),0,0,s.logits.p,s.vocab,s.k,s.lanes,s.lists.p,s.bad.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(merge_top,dim3(1),dim3(1),0,0,s.logits.p,s.vocab,s.k,s.lanes,s.lists.p,s.out.p,s.values.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(project,dim3((s.rank+127)/128,1),dim3(128),0,0,s.weights.p,s.hidden.p,s.rank,s.width,s.projection.p,s.bad.p);
    check(hipGetLastError());
    SelectorGpuResult result; result.candidates.resize(s.k); result.projection.resize(s.rank);
    check(hipMemcpy(result.candidates.data(),s.out.p,size_t(s.k)*sizeof(int),hipMemcpyDeviceToHost));
    check(hipMemcpy(result.projection.data(),s.projection.p,size_t(s.rank)*sizeof(float),hipMemcpyDeviceToHost));
    return result;
}
SelectorGpuBatch SelectorGpuContext::prepare_many(const float* device_logits, const float* device_hidden,
    int rows, void* stream) {
    auto& s=*impl_;
    int current; check(hipGetDevice(&current));
    if (current!=s.device) throw std::runtime_error("selector GPU: wrong device");
    if (!device_logits || !device_hidden || !stream || rows<1 || rows>kMaxRows)
        throw std::invalid_argument("selector GPU: invalid batch");
    auto st = static_cast<hipStream_t>(stream);
    check(hipMemsetAsync(s.bad.p,0,sizeof(int),st));
    hipLaunchKernelGGL(local_top,dim3((s.lanes+127)/128,rows),dim3(128),0,st,device_logits,s.vocab,s.k,s.lanes,s.lists.p,s.bad.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(merge_top,dim3(rows),dim3(1),0,st,device_logits,s.vocab,s.k,s.lanes,s.lists.p,s.out.p,s.values.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(project,dim3((s.rank+127)/128,rows),dim3(128),0,st,s.weights.p,device_hidden,s.rank,s.width,s.projection.p,s.bad.p);
    check(hipGetLastError());
    SelectorGpuBatch batch;
    batch.ids.resize(size_t(rows)*size_t(s.k));
    batch.logits.resize(size_t(rows)*size_t(s.k));
    batch.projection.resize(size_t(rows)*size_t(s.rank));
    check(hipMemcpyAsync(batch.ids.data(),s.out.p,batch.ids.size()*sizeof(int),hipMemcpyDeviceToHost,st));
    check(hipMemcpyAsync(batch.logits.data(),s.values.p,batch.logits.size()*sizeof(float),hipMemcpyDeviceToHost,st));
    check(hipMemcpyAsync(batch.projection.data(),s.projection.p,batch.projection.size()*sizeof(float),hipMemcpyDeviceToHost,st));
    int bad=0;
    check(hipMemcpyAsync(&bad,s.bad.p,sizeof(int),hipMemcpyDeviceToHost,st));
    check(hipStreamSynchronize(st));
    if (bad) throw std::invalid_argument("selector GPU: nonfinite inputs");
    return batch;
}
SelectorGpuResult selector_gpu_prepare(const float* logits,int vocab,int k,const float* weights,int rank,int width,const float* hidden) {
    if (!logits || !weights || !hidden || vocab<=0 || k<=0 || k>vocab || rank<=0 || width<=0)
        throw std::invalid_argument("selector GPU: invalid inputs");
    for(int i=0;i<vocab;++i) if(!std::isfinite(logits[i])) throw std::invalid_argument("selector GPU: nonfinite logits");
    for(int i=0;i<width;++i) if(!std::isfinite(hidden[i])) throw std::invalid_argument("selector GPU: nonfinite hidden");
    const int lanes=(vocab+255)/256;
    Buffer<float> dl(vocab),dw(size_t(rank)*width),dh(width),dp(rank),dv(k);
    Buffer<int> lists(size_t(lanes)*k),out(k),bad(1);
    check(hipMemset(bad.p,0,sizeof(int)));
    check(hipMemcpy(dl.p,logits,size_t(vocab)*sizeof(float),hipMemcpyHostToDevice));
    check(hipMemcpy(dw.p,weights,size_t(rank)*width*sizeof(float),hipMemcpyHostToDevice));
    check(hipMemcpy(dh.p,hidden,size_t(width)*sizeof(float),hipMemcpyHostToDevice));
    hipLaunchKernelGGL(local_top,dim3((lanes+127)/128,1),dim3(128),0,0,dl.p,vocab,k,lanes,lists.p,bad.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(merge_top,dim3(1),dim3(1),0,0,dl.p,vocab,k,lanes,lists.p,out.p,dv.p);
    check(hipGetLastError());
    hipLaunchKernelGGL(project,dim3((rank+127)/128,1),dim3(128),0,0,dw.p,dh.p,rank,width,dp.p,bad.p);
    check(hipGetLastError());
    SelectorGpuResult result; result.candidates.resize(k); result.projection.resize(rank);
    check(hipMemcpy(result.candidates.data(),out.p,size_t(k)*sizeof(int),hipMemcpyDeviceToHost));
    check(hipMemcpy(result.projection.data(),dp.p,size_t(rank)*sizeof(float),hipMemcpyDeviceToHost));
    return result;
}
}
