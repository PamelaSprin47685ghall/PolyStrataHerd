#include "native_saw_observer_glue.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace herd::kv::p1 {
NativeCaptureOwner NativeSawObserver::owner(Qwen& q) {
    int device=-1;
    if (!q.st_ || hipGetDevice(&device)!=hipSuccess || device<0)
        throw std::invalid_argument("SAW observer missing bound device/stream");
    return {&q,q.st_,device};
}

NativeSawObserver::NativeSawObserver(Qwen& q,SeqKey seq,std::uint64_t generation,
        int experts,Attn attention,Store store,SawObserverStorage storage)
    : q_(q),seq_(seq),experts_(experts),attention_(attention),store_(store),
      storage_(storage),owner_(owner(q)),capture_(owner_,seq,generation) {
    if (!attention_ || !store_ || q_.pos()!=0 || !seq.engine_generation ||
        !seq.sequence_generation || seq.slot || !generation ||
        storage_.layout.rows()!=long_g64::Layout::min_rows ||
        !storage_.arena || !storage_.stage || !storage_.flags ||
        storage_.arena_bytes<storage_.layout.arena_bytes() ||
        storage_.stage_floats<NativeSawCapture::limit*NativeSawCapture::channels ||
        storage_.flag_count<NativeSawCapture::limit)
        throw std::invalid_argument("SAW observer missing exclusive driver/geometry/backing");
    profile();
}

void verify_native_saw_observer_qwen(strata::poly::Qwen35& q,int experts) {
    if (!q.st_ || q.n_head_!=16 || q.n_kv_!=2 ||
        q.head_dim_!=256 || q.n_layer_!=40 || q.n_attn_!=10 || q.n_gdn_!=30 ||
        q.n_vocab()!=248320 || q.max_context()!=NativeSawCapture::limit ||
        q.max_rows()!=NativeSawCapture::limit ||
        q.total_experts()!=10240 || experts<1 || q.cached_experts()!=experts ||
        q.expert_cap_!=experts || !q.freeze_experts_ ||
        q.sequences()!=1 || q.split_ || q.next_ || q.draft_ || q.recording_ ||
        q.rows_of_ || q.fattn_ || q.fdec_ || !q.images_.empty() || q.kv_ring() ||
        q.opt_.kv_format!=strata::poly::KvFmt::kQ8_0 || q.opt_.batch ||
        q.opt_.graphs || q.opt_.draft || q.opt_.window!=1 || !q.opt_.kv_grow || q.opt_.kv_resident ||
        q.opt_.prompt_batch!=NativeSawCapture::limit || q.opt_.expert_swaps ||
        q.opt_.cpu_share!=0)
        throw std::logic_error("SAW observer unexpected native profile");
    hipStreamCaptureStatus capture{};
    if (hipStreamIsCapturing(static_cast<hipStream_t>(q.st_),&capture)!=hipSuccess ||
        capture!=hipStreamCaptureStatusNone)
        throw std::logic_error("SAW observer requires explicit uncaptured native stream");
}

void NativeSawObserver::profile() const {
    if (invalid_ || !(owner(q_)==owner_))
        throw std::logic_error("SAW observer device or stream identity changed");
    verify_native_saw_observer_qwen(q_,experts_);
}

[[noreturn]] void NativeSawObserver::reject(const char* text) {
    invalid_=true;
    throw std::logic_error(text);
}

SawObserverReceipt NativeSawObserver::eval(SawReplayPhase phase,const std::int32_t* ids,int n,bool logits) {
    profile();
    if (active_ || block_ || !scope_.admit(phase,q_.pos(),ids,n,logits))
        reject("SAW observer replay span or fixture refused");
    pos_=q_.pos(); rows_=n;
    if (capture_.begin(static_cast<std::uint64_t>(pos_),static_cast<std::uint64_t>(rows_))!=Status::ok)
        reject("SAW observer lease refused");
    active_=true;
    try {
        // Only original native attention/store can produce real engine state.
        q_.eval(ids,n,logits);
        std::optional<long_g64::TiledRead::PreparedView> view;
        if (block_ || capture_.prepare(view)!=Status::ok)
            reject("SAW observer native eval did not supply all ten layer receipts");
        NativeAcceptedEndpoint endpoint{};
        if (qwen35_capture_endpoint(q_,seq_,endpoint)!=Status::ok)
            reject("SAW observer native endpoint or fence unproved");
        auto next_scope=scope_;
        if (!next_scope.accept(endpoint.accepted) || capture_.publish(endpoint)!=Status::ok)
            reject("SAW observer shadow commit refused");
        scope_=next_scope;
        active_=false;
        return {phase,static_cast<std::uint64_t>(pos_),endpoint.accepted};
    } catch (...) {
        // No exceptional path may reuse this observer. If retirement cannot
        // be demonstrated, external storage remains owned until process exit.
        (void)capture_.cancel(false);
        active_=false;
        invalid_=true;
        throw;
    }
}

void NativeSawObserver::attend(Qwen* q,Block& block,int layer,std::int64_t pos,int rows) {
    if (!active_ || invalid_ || q!=&q_ || block_ || layer<3 || layer>=40 || layer%4!=3 ||
        pos!=pos_ || rows!=rows_ || &block!=&q_.blocks_.at(static_cast<std::size_t>(layer)) || block.gdn)
        reject("SAW observer unexpected native attention call");
    block_=&block; layer_=layer; stored_=false;
    attention_(q,block,layer,pos,rows); // original route stays authoritative
    if (!stored_) reject("SAW observer native attention bypassed original store");
    block_=nullptr; layer_=-1;
}

void NativeSawObserver::store(Qwen* q,Block& block,std::int64_t pos,int rows) {
    if (!active_ || invalid_ || q!=&q_ || block_!=&block || stored_ ||
        pos!=pos_ || rows!=rows_) reject("SAW observer unexpected native store call");
    store_(q,block,pos,rows); // original store exactly once; only then borrow FP32 scratch
    stored_=true;
    NativeF32Capture views{};
    if (qwen35_capture_view(q_,block,seq_,layer_,pos,rows,views)!=Status::ok)
        reject("SAW observer native scratch profile refused");
    const auto encode=[&](const NativeF32Capture& view) noexcept {
        return qwen35_encode_capture(view,storage_.layout,storage_.arena,storage_.arena_bytes,
            storage_.stage,storage_.stage_floats,storage_.flags,storage_.flag_count);
    };
    if (capture_.capture(views,encode)!=Status::ok)
        reject("SAW observer shadow capture/encoding refused");
}
} // namespace herd::kv::p1
