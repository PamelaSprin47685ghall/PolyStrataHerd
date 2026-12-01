#include "qwen35_projection_tracepoint.hpp"
#include "strata/poly/kernels.hpp"
#include <hip/hip_runtime.h>
#include <type_traits>

namespace herd::leapquant::sage::probe {
namespace {
using Qwen=Qwen35ProjectionTracepoint::Qwen;
static_assert(std::is_same_v<Qwen35ProjectionTracepoint::NativeConv,
                            decltype(&strata::poly::conv4_silu)>);
void check(hipError_t status) {
    if (status!=hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
// runtime.hpp::fp extracts this native pointer from Dev; the pinned
// GDN loads conv, dt, a and o_norm as float32.
const float* f32(const strata::poly::Dev& d) { return static_cast<const float*>(d.p); }
std::uint64_t identity(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }
projection::Origin origin(Qwen& q,std::size_t layer,std::uint64_t run,std::uint64_t gen,std::uint64_t rec) {
    if (layer>=40 || q.device_<0) throw std::invalid_argument("invalid projection layer or device");
    return {run,gen,identity(&q),identity(q.st_),rec,
            static_cast<std::uint32_t>(q.device_),static_cast<std::uint32_t>(layer)};
}
}
Qwen35ProjectionTracepoint::Qwen35ProjectionTracepoint(
    Qwen& q,std::size_t layer,std::uint64_t run,std::uint64_t generation,std::uint64_t capture_serial,
    NativeGdn gdn,NativeConv conv)
  : engine_(q),stream_(q.st_),gdn_(gdn),conv_(conv),
    capture_(origin(q,layer,run,generation,capture_serial)),device_(q.device_) {
    if (!gdn_ || !conv_ || !stream_ || q.pos()!=0)
        throw std::invalid_argument("projection observer requires originals and cold native engine");
    check_runtime();
    check(hipHostMalloc(&staging_,projection::packed_floats*sizeof(float)));
}
Qwen35ProjectionTracepoint::~Qwen35ProjectionTracepoint() {
    if (staging_ && (!pending_ ||
        hipStreamSynchronize(static_cast<hipStream_t>(stream_))==hipSuccess))
        (void)hipHostFree(staging_);
}
void Qwen35ProjectionTracepoint::check_runtime() const {
    const auto& q=engine_;
    const auto& o=q.opt_;
    int device=-1;
    check(hipGetDevice(&device));
    if (device!=device_ || q.device_!=device_ || q.st_!=stream_ ||
        q.n_vocab()!=248320 || q.n_layer_!=40 || q.n_attn_!=10 || q.n_gdn_!=30 ||
        q.s_dim_!=128 || q.k_heads_!=16 || q.v_heads_!=32 || q.d_inner_!=4096 || q.conv_dim_!=8192 ||
        q.blocks_.size()!=40 || q.sequences()!=1 || q.max_context()!=128 || q.max_rows()!=128 ||
        q.rows_of_ || q.recording_ || q.snap_bits_ || q.win_ || q.next_ || q.split_ || q.draft_ ||
        q.kv_ring() || !q.images_.empty() || o.batch || o.graphs || o.draft || o.window!=1 ||
        o.prompt_batch!=128 || o.kv_format!=strata::poly::KvFmt::kQ8_0 || !o.kv_grow ||
        o.kv_resident || o.expert_swaps || o.cpu_share!=0 || q.total_experts()!=10240 ||
        q.cached_experts()!=9500 || q.expert_cap_!=9500 || !q.freeze_experts_)
        throw std::logic_error("unsupported native projection capture configuration");
    hipStreamCaptureStatus status{};
    check(hipStreamIsCapturing(static_cast<hipStream_t>(stream_),&status));
    if (status!=hipStreamCaptureStatusNone) throw std::logic_error("projection observer forbids graphs");
}
projection::View Qwen35ProjectionTracepoint::eval57(const std::int32_t* ids) {
    try {
        check_runtime();
        if (!ids || engine_.pos()!=0) throw std::logic_error("expected cold bounded projected input call");
        capture_.begin(0);
        engine_.eval(ids,static_cast<int>(projection::rows),false);
        check_runtime();
        if (engine_.pos()!=static_cast<int>(projection::rows) || !pending_)
            throw std::logic_error("incomplete selected projection DMA");
        return capture_.finish(static_cast<std::uint32_t>(engine_.pos()),
                               staging_,projection::packed_floats,[&] {
            check(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
            pending_=false;
        });
    } catch (...) {
        capture_.poison();
        throw;
    }
}
void Qwen35ProjectionTracepoint::gdn(Qwen* q,Block& b,int n) {
    try {
        if (q!=&engine_ || !b.gdn || running_ || q->pos()!=0 || q->st_!=stream_ ||
            q->rows_of_ || q->recording_ || q->snap_bits_ || q->win_ ||
            n!=static_cast<int>(projection::rows))
            throw std::logic_error("unexpected native GDN before projection capture");
        std::uint32_t layer=0;
        for (; layer<q->blocks_.size(); ++layer) if (&b==&q->blocks_[layer]) break;
        capture_.gdn({identity(q),identity(stream_),layer,0,static_cast<std::uint32_t>(n)},[&] {
            running_=&b;
            running_layer_=layer;
            try { gdn_(q,b,n); } catch (...) {running_=nullptr; throw;}
            running_=nullptr;
        });
    } catch (...) {
        capture_.poison();
        throw;
    }
}
void Qwen35ProjectionTracepoint::conv(const float* x,float* s,const float* w,float* out,
                                     int channels,int n,void* stream,float* snap,std::size_t stride,
                                     unsigned snaps) {
    try {
        auto& q=engine_;
        if (!running_ || !running_->gdn || q.pos()!=0 || stream!=stream_ ||
            channels!=8192 || n!=static_cast<int>(projection::rows) ||
            snap || snaps || stride!=q.rec_n_ || x!=q.proj_ || s!=running_->past ||
            w!=f32(running_->conv) || out!=q.qkv_)
            throw std::logic_error("seam is not exact ordinary Qwen35 convolution");
        const projection::Resident data{x,q.z_,q.alpha_,q.beta_,w,f32(running_->dt),
                                        f32(running_->a),f32(running_->o_norm)};
        capture_.conv({identity(&q),identity(stream_),running_layer_,0,static_cast<std::uint32_t>(n)},
            data,[&](auto region) {
                pending_=true;
                const auto at=projection::offset(static_cast<std::size_t>(region.field));
                check(hipMemcpyAsync(staging_+at,region.data,region.floats*sizeof(float),
                                     hipMemcpyDeviceToHost,static_cast<hipStream_t>(stream_)));
            },[&] {conv_(x,s,w,out,channels,n,stream,snap,stride,snaps);});
    } catch (...) {
        capture_.poison();
        throw;
    }
}
}
