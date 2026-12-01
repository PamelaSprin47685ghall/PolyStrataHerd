#include "qwen35_p19_observation.hpp"
#include "strata/poly/kernels.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace herd::leapquant::sage::probe {
namespace {
void req(bool valid,const char* why) {if (!valid) throw std::logic_error(why);}
void check(hipError_t s) {if (s!=hipSuccess) throw std::runtime_error(hipGetErrorString(s));}
auto stream(void* p) {return static_cast<hipStream_t>(p);}
auto event(void* p) {return static_cast<hipEvent_t>(p);}
std::uintptr_t identity(const void* p) {return reinterpret_cast<std::uintptr_t>(p);}
const float* f32(const strata::poly::Dev& d) {return static_cast<const float*>(d.p);}
static_assert(std::is_same_v<Qwen35P19Observation::NativeConv,decltype(&strata::poly::conv4_silu)>);
}

Qwen35P19Observation::Qwen35P19Observation(Qwen& q,std::uint64_t generation,std::int32_t approved_token,
                                         NativeGdn gdn,NativeConv conv)
    :q_(q),stream_(q.st_),generation_(generation),token_(approved_token),
     native_gdn_(gdn),native_conv_(conv),device_(q.device_) {
    req(stream_ && generation_ && token_>=0 && token_<q_.n_vocab() && gdn && conv && q_.pos()==19,
        "p19 observer requires approved ordinary token and exclusive native originals");
    profile();
    canonical_pair();
    try {
        hipEvent_t a{},b{};
        check(hipEventCreateWithFlags(&a,hipEventDisableTiming));
        source_event_=a;
        check(hipEventCreateWithFlags(&b,hipEventDisableTiming));
        terminal_event_=b;
        req(source_event_!=terminal_event_,"p19 observation event alias");
        check(hipHostMalloc(&staging_,offset(count)*sizeof(float)));
    } catch (...) {cleanup(); throw;}
}
Qwen35P19Observation::~Qwen35P19Observation() noexcept {cleanup();}

void Qwen35P19Observation::cleanup() noexcept {
    if (pending_ && hipStreamSynchronize(stream(stream_))!=hipSuccess) {
        std::fputs("p19 observation: unknown DMA retirement; refusing destruction\n",stderr);
        std::_Exit(3);
    }
    if (staging_) (void)hipHostFree(staging_);
    if (source_event_) (void)hipEventDestroy(event(source_event_));
    if (terminal_event_ && terminal_event_!=source_event_) (void)hipEventDestroy(event(terminal_event_));
}

void Qwen35P19Observation::profile() const {
    int d=-1;
    check(hipGetDevice(&d));
    const auto& o=q_.opt_;
    req(d>=0 && d==device_ && d==q_.device_ && q_.st_==stream_ && q_.n_vocab()==248320 &&
        q_.n_layer_==40 && q_.n_attn_==10 && q_.n_gdn_==30 && q_.blocks_.size()==40 &&
        q_.s_dim_==128 && q_.k_heads_==16 && q_.v_heads_==32 &&
        q_.d_inner_==4096 && q_.conv_dim_==8192 && q_.sequences()==1 &&
        q_.max_context()==128 && q_.max_rows()==128 &&
        std::bit_cast<std::uint32_t>(q_.rms_eps_)==0x358637bd &&
        !q_.gdn_mma_.enabled() && !q_.rows_of_ && !q_.recording_ && !q_.snap_bits_ && !q_.win_ &&
        !q_.next_ && !q_.split_ && !q_.draft_ && !q_.kv_ring() && q_.images_.empty() &&
        !o.batch && !o.graphs && !o.draft && o.window==1 && o.prompt_batch==128 &&
        o.kv_format==strata::poly::KvFmt::kQ8_0 && o.kv_grow &&
        !o.kv_resident && !o.expert_swaps && o.cpu_share==0 && q_.total_experts()==10240 &&
        q_.cached_experts()==9500 && q_.expert_cap_==9500 && q_.freeze_experts_,
        "unsupported private p19 ordinary profile");
    hipStreamCaptureStatus s{};
    check(hipStreamIsCapturing(stream(stream_),&s));
    req(s==hipStreamCaptureStatusNone,"private p19 observation forbids graph capture");
}
void Qwen35P19Observation::canonical_pair() const {
    constexpr auto pair=lengths[start_past]+lengths[start_matrix];
    const auto& b=q_.blocks_[0];
    req(q_.state_ && q_.rec_n_==30*pair && q_.state_n_>=q_.rec_n_ &&
        b.gdn && b.past==q_.state_ && b.s==q_.state_+lengths[start_past],
        "native p19 state_ backing changed");
}
void Qwen35P19Observation::copy(Plane plane,const float* p) {
    const auto bytes=lengths[plane]*sizeof(float);
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t extent=0;
    req(p && hipPointerGetAttributes(&attr,p)==hipSuccess && attr.type==hipMemoryTypeDevice &&
        !attr.isManaged && attr.device==device_ &&
        hipMemGetAddressRange(&base,&extent,const_cast<float*>(p))==hipSuccess && base &&
        identity(p)%alignof(float)==0 && identity(p)>=identity(base) &&
        identity(p)-identity(base)<=extent && bytes<=extent-(identity(p)-identity(base)),
        "unattributed p19 source range");
    pending_=true;
    check(hipMemcpyAsync(staging_+offset(plane),p,bytes,hipMemcpyDeviceToHost,stream(stream_)));
}

Qwen35P19Observation::Loan Qwen35P19Observation::eval(std::int32_t requested) {
    req(!used_ && !active_ && !pending_ && q_.pos()==19 && requested==token_,
        "refuse different or repeated p19 eval");
    profile();
    canonical_pair();
    used_=active_=true;
    std::fill_n(staging_,offset(count),std::numeric_limits<float>::quiet_NaN());
    try {
        q_.eval(&requested,1,false);
        profile();
        canonical_pair();
        req(seen_conv_ && seen_gdn_ && !in_gdn_ && !selected_ && pending_ && q_.pos()==20,
            "native p19 observations or accepted p20 missing");
        check(hipEventSynchronize(event(source_event_)));
        check(hipEventSynchronize(event(terminal_event_)));
        check(hipStreamSynchronize(stream(stream_)));
        pending_=active_=false;
        req(std::all_of(staging_,staging_+offset(count),[](float f){return std::isfinite(f);}),
            "p19 observation incomplete or nonfinite");
        auto sealed=Loan(new const Evidence(generation_,identity(&q_),identity(stream_),identity(source_event_),
            identity(terminal_event_),token_,static_cast<std::uint32_t>(device_),staging_,native_conv_));
        evidence_=sealed;
        return sealed;
    } catch (...) {active_=false; throw;}
}

void Qwen35P19Observation::gdn(Qwen* q,Block& b,int n) {
    req(active_ && !in_gdn_ && q==&q_ && b.gdn && n==1 && q_.pos()==19 && q_.st_==stream_,
        "unexpected ordinary p19 GDN call");
    in_gdn_=true;
    selected_=&b==&q_.blocks_[0];
    try {
        if (selected_) {
            req(!seen_gdn_ && !seen_conv_,"duplicate selected p19 GDN");
            canonical_pair();
        }
        native_gdn_(q,b,n);
        if (selected_) {
            req(seen_conv_,"ordinary p19 GDN did not call selected convolution");
            canonical_pair();
            copy(end_past,b.past);
            copy(end_matrix,b.s);
            copy(gated,q_.gated_);
            check(hipEventRecord(event(terminal_event_),stream(stream_)));
            seen_gdn_=true;
        }
        selected_=in_gdn_=false;
    } catch (...) {selected_=in_gdn_=false; throw;}
}

void Qwen35P19Observation::conv(const float* x,float* s,const float* w,float* y,int channels,int n,
                              void* st,float* snap,std::size_t stride,unsigned flags) {
    req(active_ && in_gdn_,"foreign convolution during private p19 observation");
    if (selected_) {
        const auto& b=q_.blocks_[0];
        req(!seen_conv_ && q_.pos()==19 && st==stream_ && channels==8192 && n==1 &&
            !snap && !flags && stride==q_.rec_n_ && x==q_.proj_ && s==b.past &&
            w==f32(b.conv) && y==q_.qkv_,"wrong exact ordinary p19 convolution");
        copy(start_past,b.past);
        copy(start_matrix,b.s);
        copy(proj,x);
        copy(z,q_.z_);
        copy(alpha,q_.alpha_);
        copy(beta,q_.beta_);
        copy(conv_weight,w);
        copy(dt,f32(b.dt));
        copy(a,f32(b.a));
        copy(norm,f32(b.o_norm));
        check(hipEventRecord(event(source_event_),stream(stream_)));
        seen_conv_=true;
    }
    native_conv_(x,s,w,y,channels,n,st,snap,stride,flags);
}

} // namespace herd::leapquant::sage::probe
