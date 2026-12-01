#include "native_saw_nearfour_q128_glue.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace herd::kv::p1 {
namespace {
void require(bool b,const char* why) { if (!b) throw std::logic_error(why); }
[[noreturn]] void fail(const char* why) noexcept { std::fputs(why,stderr); std::_Exit(1); }
constexpr std::size_t row_bytes=16*256*sizeof(float);
constexpr unsigned frontier=129;
NativeCaptureOwner identify(strata::poly::Qwen35& q) {
    int device=-1;
    require(q.st_ && hipGetDevice(&device)==hipSuccess && device>=0,"SAW NearFour owner");
    return {&q,q.st_,device};
}
struct RangeBytes { const void* ptr; std::size_t size; };
bool private_device_range(RangeBytes r,int device) noexcept {
    hipPointerAttribute_t a{};
    void* start=nullptr; std::size_t cap=0;
    if (!r.ptr || !r.size || hipPointerGetAttributes(&a,r.ptr)!=hipSuccess ||
        a.type!=hipMemoryTypeDevice || a.isManaged || a.device!=device ||
        hipMemGetAddressRange(&start,&cap,const_cast<void*>(r.ptr))!=hipSuccess) return false;
    const auto p=reinterpret_cast<std::uintptr_t>(r.ptr), b=reinterpret_cast<std::uintptr_t>(start);
    return start && p>=b && p-b<=cap && r.size<=cap-(p-b) && r.size<=UINTPTR_MAX-p;
}
bool disjoint(RangeBytes a,RangeBytes b) noexcept {
    const auto x=reinterpret_cast<std::uintptr_t>(a.ptr),y=reinterpret_cast<std::uintptr_t>(b.ptr);
    return x<=y ? y-x>=a.size : x-y>=b.size;
}
void drain(hipStream_t s) noexcept {
    if (hipStreamSynchronize(s)!=hipSuccess) fail("SAW NearFour unknown native stream retirement\n");
}
} // namespace

void verify_native_saw_nearfour_qwen(strata::poly::Qwen35& q) {
    require(q.st_ && q.n_head_==16 && q.n_kv_==2 && q.head_dim_==256 &&
        q.n_layer_==40 && q.n_attn_==10 && q.n_gdn_==30 && q.n_vocab()==248320 &&
        q.max_context()==640 && q.max_rows()==128 && q.total_experts()==10240 &&
        q.cached_experts()==9500 && q.expert_cap_==9500 && q.freeze_experts_ &&
        q.sequences()==1 && !q.split_ && !q.next_ && !q.draft_ && !q.recording_ &&
        !q.rows_of_ && !q.fattn_ && !q.fdec_ && q.images_.empty() && !q.kv_ring() &&
        q.opt_.kv_format==strata::poly::KvFmt::kQ8_0 && !q.opt_.batch && !q.opt_.graphs &&
        !q.opt_.draft && q.opt_.window==1 && q.opt_.kv_grow && !q.opt_.kv_resident &&
        q.opt_.prompt_batch==128 && !q.opt_.expert_swaps && !q.opt_.cpu_share,
        "SAW NearFour exact ordinary Q8 profile");
    hipStreamCaptureStatus s{};
    require(hipStreamIsCapturing(static_cast<hipStream_t>(q.st_),&s)==hipSuccess &&
            s==hipStreamCaptureStatusNone,"SAW NearFour requires uncaptured native stream");
}
NativeSawNearfourQ128::NativeSawNearfourQ128(Qwen& q,SeqKey seq,std::uint64_t generation,Attn a,Store s,
        SawObserverStorage backing,void* workspace,std::size_t bytes,float* detached,const void* native)
    :q_(q),seq_(seq),attn_(a),store_(s),backing_(backing),workspace_(workspace),bytes_(bytes),
     detached_(detached),native_attn_(native),owner_(identify(q)),
     capture_(owner_,seq,generation,NativeSawCapture::FormalSingle640{}) {
    verify_native_saw_nearfour_qwen(q);
    require(!q.pos() && seq.engine_generation && seq.sequence_generation && !seq.slot && generation &&
        a && s && saw_prework_exact_link_site(native) && backing_.layout.rows()==long_g64::Layout::min_rows &&
        backing_.arena && backing_.arena_bytes==backing_.layout.arena_bytes() &&
        backing_.arena_bytes<=64*1024*1024 && backing_.stage && backing_.flags &&
        backing_.stage_floats==128*NativeSawCapture::channels && backing_.flag_count==128 &&
        workspace && bytes && bytes==nearfour::workspace_bytes(frontier) && detached,
        "SAW NearFour bounded backing/link identity");
}
NativeSawNearfourQ128::Accepted NativeSawNearfourQ128::eval(const std::int32_t* input,int n,bool logits) {
    verify_native_saw_nearfour_qwen(q_);
    require(identify(q_)==owner_ && !active_ && !block_ && input &&
        ((q_.pos()==0 && n==128 && !logits)||(q_.pos()==128 && n==1 && logits)),"SAW NearFour exact spans");
    first_=q_.pos(); n_=n; visited_=selected_=0;
    require(capture_.begin(first_,n)==Status::ok,"SAW NearFour outer lease");
    active_=true;
    try {
        q_.eval(input,n,logits);
        NativeAcceptedEndpoint ep{};
        auto st=qwen35_capture_endpoint_formal640(q_,seq_,ep);
        if (st==Status::poisoned) fail("SAW NearFour endpoint retirement unknown\n");
        require(!block_ && visited_==(n==1?1023u:0u) && st==Status::ok &&
            ep.accepted==static_cast<std::uint64_t>(first_+n) && capture_.publish(ep)==Status::ok,
            "SAW NearFour exact outer acceptance");
        active_=false;
        return {static_cast<std::uint64_t>(first_),ep.accepted,logits,selected_};
    } catch (...) {
        drain(static_cast<hipStream_t>(q_.st_));
        active_=false;
        (void)capture_.cancel(true);
        throw;
    }
}
void NativeSawNearfourQ128::attend(Qwen* q,Block& b,int layer,std::int64_t pos,int n) {
    require(active_ && q==&q_ && !block_ && layer>=3 && layer<=39 && layer%4==3 &&
        !b.gdn && &b==&q_.blocks_.at(static_cast<std::size_t>(layer)) &&
        pos==first_ && n==n_,"SAW NearFour original attn identity");
    block_=&b; layer_=layer; packed_=false;
    if (n==1) {
        using Gate=NativeSawPreworkAttend;
        const auto bit=1u<<((layer-3)/4);
        require(!(visited_&bit),"SAW NearFour duplicate layer");
        Gate decision(capture_,backing_.layout,{reinterpret_cast<std::uintptr_t>(native_attn_),
            owner_,seq_,capture_.ledger().epoch(),layer,q_.q_,q_.score_,q_.att_,q_.chunk_,
            static_cast<std::size_t>(q_.chunk_)*16*640,
            {b.k_codes,b.k_scales,q_.kv_rs_,0},{b.v_codes,b.v_scales,q_.kv_rs_,0}},
            this,preflight,submit);
        NativeSawPreworkScope scope(decision);
        attn_(q,b,layer,pos,n);
        const auto route=decision.observed();
        require(route==Gate::Route::packed || route==Gate::Route::stock,"SAW NearFour exact pre-work site missed");
        visited_|=bit;
        if (route==Gate::Route::packed) selected_|=bit;
    } else {
        attn_(q,b,layer,pos,n);
    }
    require(packed_,"SAW NearFour missing original store");
    block_=nullptr; layer_=-1; packed_=false;
}
void NativeSawNearfourQ128::store(Qwen* q,Block& b,std::int64_t pos,int n) {
    require(active_ && q==&q_ && block_==&b && !packed_ &&
        pos==first_ && n==n_,"SAW NearFour original store identity");
    store_(q,b,pos,n);
    NativeF32Capture v{};
    require(qwen35_capture_view_formal640(q_,b,seq_,layer_,pos,n,v)==Status::ok,"SAW NearFour store view refused");
    auto st=capture_.capture(v,[&](const auto& in) noexcept {
        return qwen35_encode_capture_formal640(in,backing_.layout,backing_.arena,backing_.arena_bytes,
            backing_.stage,backing_.stage_floats,backing_.flags,backing_.flag_count);
    });
    if (st==Status::poisoned) fail("SAW NearFour store retirement unknown\n");
    require(st==Status::ok,"SAW NearFour shadow encode refused");
    packed_=true;
}
bool NativeSawNearfourQ128::preflight(void* raw,const NativeSawPreworkAttend::Call& call,
        const NativeSawCapture::LayerSelfRead&) noexcept {
    auto& self=*static_cast<NativeSawNearfourQ128*>(raw);
    if (!self.active_ || !self.packed_ || !self.block_ || self.layer_<3 ||
        call.position!=128 || call.q!=self.q_.q_ || call.out!=self.q_.att_) return false;
    const std::array<RangeBytes,5> ranges{{{call.q,row_bytes},{call.out,row_bytes},
        {self.detached_,row_bytes},{self.workspace_,self.bytes_},
        {self.backing_.arena,self.backing_.arena_bytes}}};
    for (std::size_t i=0;i<ranges.size();++i) {
        if (!private_device_range(ranges[i],self.owner_.device)) return false;
        for (std::size_t j=0;j<i;++j) if (!disjoint(ranges[i],ranges[j])) return false;
    }
    return true;
}
NativeSawPreworkAttend::Completion NativeSawNearfourQ128::submit(void* raw,const NativeSawPreworkAttend::Call& call,
        const NativeSawCapture::LayerSelfRead& view,std::uint64_t lease) noexcept {
    auto& self=*static_cast<NativeSawNearfourQ128*>(raw);
    const auto st=nearfour::submit(self.capture_,self.owner_,self.backing_.layout,view,self.layer_,128,
        self.backing_.arena,self.backing_.arena_bytes,call.q,self.detached_,self.workspace_,self.bytes_);
    if (st!=Status::ok) return {false,false,lease,0}; // wrapper terminates; no stock retry
    auto stream=static_cast<hipStream_t>(call.stream);
    const auto ec=hipMemcpyAsync(call.out,self.detached_,row_bytes,hipMemcpyDeviceToDevice,stream);
    drain(stream);
    return {true,ec==hipSuccess,lease,frontier};
}
} // namespace herd::kv::p1
