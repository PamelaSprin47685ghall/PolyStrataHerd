#include "native_saw_staged512_glue.hpp"

#include <hip/hip_runtime.h>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace herd::kv::p1 {
namespace {
void require(bool value,const char* why) { if (!value) throw std::logic_error(why); }
thread_local NativeSawStaged512* active_projection=nullptr;
constexpr unsigned experts=9500, full_layer_mask=0x3ff;
constexpr auto cap=NativeSawCapture::staged_resident_limit;
constexpr auto append=NativeSawCapture::limit;
void require_retired(NativeCaptureOwner owner) noexcept {
    auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(owner.stream));
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW staged512 native retirement unknown\n",stderr);
    std::_Exit(1);
}
} // namespace

NativeCaptureOwner NativeSawStaged512::identify(Qwen& q) {
    int device=-1;
    require(q.st_ && hipGetDevice(&device)==hipSuccess && device>=0,"SAW staged512 owner");
    return {&q,q.st_,device};
}
NativeSawStaged512::NativeSawStaged512(Qwen& q,SeqKey seq,std::uint64_t generation,Attn attn,
        Store store,SawObserverStorage backing,void* workspace,std::size_t bytes)
    :q_(q),seq_(seq),attn_(attn),store_(store),backing_(backing),workspace_(workspace),bytes_(bytes),
     owner_(identify(q)),capture_(owner_,seq,generation,NativeSawCapture::Staged512{}) {
    require(!q_.pos() && attn_ && store_ && seq.engine_generation && seq.sequence_generation &&
        !seq.slot && generation && backing_.layout.rows()==long_g64::Layout::min_rows &&
        backing_.arena && backing_.arena_bytes==backing_.layout.arena_bytes() &&
        backing_.arena_bytes<=64*1024*1024 && backing_.stage &&
        backing_.stage_floats==append*NativeSawCapture::channels && backing_.flags &&
        backing_.flag_count==append && workspace_ && bytes_==saw_staged512_workspace_bytes(),
        "SAW staged512 fixed backing/capacity profile");
    verify();
}
void NativeSawStaged512::verify() {
    require(!failed_ && identify(q_)==owner_,"SAW staged512 owner changed");
    verify_native_saw_staged512_qwen(q_);
}
void verify_native_saw_staged512_qwen(strata::poly::Qwen35& q) {
    require(q.st_ && q.n_head_==16 && q.n_kv_==2 && q.head_dim_==256 &&
        q.n_layer_==40 && q.n_attn_==10 && q.n_gdn_==30 && q.n_vocab()==248320 &&
        q.max_context()==static_cast<int>(cap) && q.max_rows()==static_cast<int>(append) &&
        q.total_experts()==10240 && q.cached_experts()==experts && q.expert_cap_==experts &&
        q.freeze_experts_ && q.sequences()==1 && !q.split_ && !q.next_ && !q.draft_ &&
        !q.recording_ && !q.rows_of_ && !q.fattn_ && !q.fdec_ && q.images_.empty() && !q.kv_ring() &&
        q.opt_.kv_format==strata::poly::KvFmt::kQ8_0 && !q.opt_.batch && !q.opt_.graphs &&
        !q.opt_.draft && q.opt_.window==1 && q.opt_.kv_grow && !q.opt_.kv_resident &&
        q.opt_.prompt_batch==static_cast<int>(append) && !q.opt_.expert_swaps && !q.opt_.cpu_share,
        "SAW staged512 guarded stock profile");
    hipStreamCaptureStatus status{};
    require(hipStreamIsCapturing(static_cast<hipStream_t>(q.st_),&status)==hipSuccess &&
            status==hipStreamCaptureStatusNone,"SAW staged512 requires uncaptured native stream");
}

NativeSawStaged512::Accepted NativeSawStaged512::eval(const std::int32_t* ids,int n,bool logits) {
    verify();
    require(!active_ && !block_ && !active_projection && ids && n>0 &&
        q_.pos()>=0 && capture_.begin(static_cast<std::uint64_t>(q_.pos()),
        static_cast<std::uint64_t>(n))==Status::ok,"SAW staged512 outer lease");
    staged_={}; n_=n; first_=q_.pos();
    staged_.first=static_cast<std::uint64_t>(first_);
    active_=true; active_projection=this;
    try {
        q_.eval(ids,n,logits);
        unsigned mask=0;
        for (unsigned i=0;i<staged_.per_layer_batches.size();++i)
            if (staged_.per_layer_batches[i]) mask|=1u<<i;
        require(mask==(n_==1 ? full_layer_mask : 0u),"SAW staged512 singleton projection coverage");
        NativeAcceptedEndpoint native{};
        require(!block_,"SAW staged512 native attention still active");
        const auto accepted=qwen35_capture_endpoint_staged512(q_,seq_,native);
        if (accepted==Status::poisoned) {
            std::fputs("SAW staged512 endpoint retirement unknown\n",stderr);
            std::_Exit(1);
        }
        require(accepted==Status::ok && native.accepted==staged_.first+static_cast<std::uint64_t>(n_) &&
            capture_.publish(native)==Status::ok,"SAW staged512 exact accepted endpoint/all-layer commit");
        staged_.end=native.accepted;
        staged_.singleton_probed=n_==1;
        active_=false; active_projection=nullptr;
        return staged_;
    } catch (...) {
        require_retired(owner_);
        active_=false; active_projection=nullptr; failed_=true;
        (void)capture_.cancel(true);
        throw;
    }
}
void NativeSawStaged512::attend(Qwen* q,Block& b,int layer,std::int64_t pos,int n) {
    require(active_ && !failed_ && q==&q_ && !block_ && layer>=3 && layer<=39 &&
        layer%4==3 && !b.gdn && &b==&q_.blocks_.at(static_cast<std::size_t>(layer)) &&
        pos==first_ && n==n_,"SAW staged512 exact attention");
    block_=&b; layer_=layer; packed_=false;
    attn_(q,b,layer,pos,n);
    require(packed_,"SAW staged512 missing original-store receipt");
    block_=nullptr; layer_=-1; packed_=false;
}
void NativeSawStaged512::store(Qwen* q,Block& b,std::int64_t pos,int n) {
    require(active_ && !failed_ && q==&q_ && block_==&b && !packed_ && pos==first_ && n==n_,
        "SAW staged512 exact store");
    store_(q,b,pos,n);
    NativeF32Capture view{};
    require(qwen35_capture_view_staged512(q_,b,seq_,layer_,pos,n,view)==Status::ok,
        "SAW staged512 native producer span");
    const auto encode=[&](const auto& input) noexcept {
        return qwen35_encode_capture_staged512(input,backing_.layout,backing_.arena,
            backing_.arena_bytes,backing_.stage,backing_.stage_floats,backing_.flags,backing_.flag_count);
    };
    const auto s=capture_.capture(view,encode);
    if (s==Status::poisoned) {
        std::fputs("SAW staged512 pack retirement unknown\n",stderr);
        std::_Exit(1);
    }
    require(s==Status::ok,"SAW staged512 encode refused");
    packed_=true;
}
void NativeSawStaged512::observe_projection(strata::poly::Engine* engine,const strata::poly::Dev& w,
        const float* input,float* output,int n,const void* xq,int stride) {
    if (engine!=static_cast<strata::poly::Engine*>(&q_) || !active_ || !block_ || n_!=1 ||
        &w!=&block_->wo) return;
    require(!failed_ && packed_ && q_.pos()==first_ && q_.turn(first_)==first_ &&
        input==q_.att_ && output==q_.ao_ && n==1 && !xq && !stride &&
        layer_>=3 && layer_<=39 && layer_%4==3,"SAW staged512 exact projection site");
    const auto index=static_cast<std::size_t>((layer_-3)/4);
    require(!staged_.per_layer_batches[index],"SAW staged512 duplicate projection");
    verify();
    SawStaged512Read detached{};
    require(read_staged512_layer(capture_,owner_,seq_,capture_.ledger().epoch(),backing_.layout,
        backing_.arena,backing_.arena_bytes,q_.q_,layer_,static_cast<std::uint64_t>(first_),
        workspace_,bytes_,detached)==Status::ok,"SAW staged512 per-layer self-read failed");
    staged_.per_layer_batches[index]=detached.physical_batches;
    auto hash=std::uint64_t{14695981039346656037ull};
    for (float x:detached.pre_gate) {
        const auto bits=std::bit_cast<std::uint32_t>(x);
        for (unsigned j=0;j<4;++j) {
            hash^=(bits>>(8*j))&255u;
            hash*=1099511628211ull;
        }
    }
    staged_.per_layer_f32le_fnv64[index]=hash;
    staged_.last_layer=detached;
}

// Kept in this separate staged image, never linked alongside the q51 opt-in.
void staged512_dispatch(strata::poly::Engine* e,const strata::poly::Dev& w,const float* x,
        float* y,int n,const void* xq,int stride) {
    if (active_projection) active_projection->observe_projection(e,w,x,y,n,xq,stride);
}
} // namespace herd::kv::p1

#if defined(HERD_SAW_STAGED512_WRAP_LIN)
using strata::poly::Dev;
using strata::poly::Engine;
extern "C" void staged512_real(Engine*,const Dev&,const float*,float*,int,const void*,int)
    asm("__real__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void staged512_wrap(Engine* e,const Dev& w,const float* x,float* y,int n,
        const void* xq,int stride) asm("__wrap__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void staged512_wrap(Engine* e,const Dev& w,const float* x,float* y,int n,
        const void* xq,int stride) {
    herd::kv::p1::staged512_dispatch(e,w,x,y,n,xq,stride);
    staged512_real(e,w,x,y,n,xq,stride); // original authoritative projection and args
}
#endif
