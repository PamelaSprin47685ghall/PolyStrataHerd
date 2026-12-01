#include "native_saw_q51_bridge.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace herd::kv::p1 {
namespace {
void require(bool ok,const char* why) {
    if (!ok) throw std::logic_error(why);
}
bool device_span(const void* p,std::size_t bytes,int device) noexcept {
    if (!p || !bytes) return false;
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t extent=0;
    if (hipPointerGetAttributes(&attr,p)!=hipSuccess || attr.type!=hipMemoryTypeDevice ||
        attr.isManaged || attr.device!=device ||
        hipMemGetAddressRange(&base,&extent,const_cast<void*>(p))!=hipSuccess || !base)
        return false;
    const auto a=reinterpret_cast<std::uintptr_t>(p), b=reinterpret_cast<std::uintptr_t>(base);
    return a%alignof(float)==0 && a>=b && a-b<=extent && bytes<=extent-(a-b) &&
           bytes<=std::numeric_limits<std::uintptr_t>::max()-a;
}
bool disjoint(const void* a,std::size_t an,const void* b,std::size_t bn) noexcept {
    const auto i=reinterpret_cast<std::uintptr_t>(a),j=reinterpret_cast<std::uintptr_t>(b);
    return i<=j ? j-i>=an : i-j>=bn;
}
void drain_observation(hipStream_t stream) noexcept {
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW q51 observation retirement unknown\n",stderr);
    std::_Exit(1); // Do not release possible DMA destinations.
}
} // namespace

NativeCaptureOwner NativeSawQ51Bridge::identify(Qwen& q) {
    int device=-1;
    require(q.st_ && hipGetDevice(&device)==hipSuccess && device>=0,"SAW q51 invalid HIP owner");
    return {&q,q.st_,device};
}
NativeSawQ51Bridge::NativeSawQ51Bridge(Qwen& q,SeqKey seq,std::uint64_t generation,int experts,
      Attn a,Store s,SawObserverStorage storage,bool observe_lineage)
    : q_(q), experts_(experts), seq_(seq), native_attend_(a), native_store_(s),
      storage_(storage), owner_(identify(q)), ledger_(owner_,seq_,generation) {
    require(native_attend_ && native_store_ && q_.pos()==0 && experts_==9500 &&
        seq_.engine_generation && seq_.sequence_generation && !seq_.slot && generation &&
        storage_.layout.rows()==long_g64::Layout::min_rows &&
        storage_.arena_bytes==storage_.layout.arena_bytes() &&
        storage_.stage_floats==NativeSawCapture::limit*NativeSawCapture::channels &&
        storage_.flag_count==NativeSawCapture::limit,"SAW q51 exact profile/region");
    verify();
    require(device_span(storage_.arena,storage_.arena_bytes,owner_.device) &&
            device_span(storage_.stage,storage_.stage_floats*sizeof(float),owner_.device) &&
            device_span(storage_.flags,storage_.flag_count*sizeof(*storage_.flags),owner_.device),
            "SAW q51 device backing not attributed");
    if (observe_lineage) source_=std::make_unique<SourceObservation>(owner_,seq_,generation);
}
void NativeSawQ51Bridge::verify() {
    require(!failed_ && identify(q_)==owner_,"SAW q51 owner changed");
    verify_native_saw_observer_qwen(q_,experts_);
}

void NativeSawQ51Bridge::capture_q(const NativeF32Capture& input) {
    constexpr auto bytes=NativeSawCapture::channels*sizeof(float);
    const auto stream=static_cast<hipStream_t>(q_.st_);
    // At this exact original ordinary attn_store return, the same call's
    // ordinary Q norm/RoPE precedes us and native attention has not resumed.
    require(!sampled_live_ && q_.q_ && q_.turn(query)==query &&
            input.owner==owner_ && input.layer==layer &&
            input.rows.first==query && input.rows.count==1,
            "SAW q51 wrong causal post-RoPE query");
    require(device_span(q_.q_,16*bytes,owner_.device),"SAW q51 invalid full Q source span");
    const float* source=q_.q_+q_head*NativeSawCapture::channels;
    require(disjoint(source,bytes,input.post_rope_key,input.key_floats*sizeof(float)) &&
            disjoint(source,bytes,input.projected_value,input.value_floats*sizeof(float)) &&
            disjoint(source,bytes,storage_.arena,storage_.arena_bytes) &&
            disjoint(source,bytes,storage_.stage,storage_.stage_floats*sizeof(float)) &&
            disjoint(source,bytes,storage_.flags,storage_.flag_count*sizeof(*storage_.flags)),
            "SAW q51 aliased source");
    // No exception may free a DMA destination while retirement is unknown.
    // The dedicated caller must terminate without unwinding on any failure
    // after hooks install, as the independent observer already does.
    sampled_.fill(std::numeric_limits<float>::quiet_NaN());
    hipEvent_t event{};
    require(hipEventCreateWithFlags(&event,hipEventDisableTiming)==hipSuccess,
            "SAW q51 cannot bind a fresh query event");
    const auto copied=hipMemcpyAsync(sampled_.data(),source,bytes,hipMemcpyDeviceToHost,stream);
    const auto recorded=copied==hipSuccess ? hipEventRecord(event,stream) : copied;
    const auto observed=recorded==hipSuccess ? hipEventSynchronize(event) : recorded;
    const auto drained=hipStreamSynchronize(stream);
    require(drained==hipSuccess,"SAW q51 query retirement unknown");
    const auto released=hipEventDestroy(event);
    require(copied==hipSuccess && recorded==hipSuccess && observed==hipSuccess && released==hipSuccess,
            "SAW q51 query copy/fence failed");
    require(std::all_of(sampled_.begin(),sampled_.end(),[](float f){return std::isfinite(f);}),
            "SAW q51 incomplete or nonfinite query");
    sampled_live_=true;
}

void NativeSawQ51Bridge::capture_source(const NativeF32Capture& in) {
    constexpr auto cells=Q51SourceCoverage::channels;
    constexpr auto bytes=cells*sizeof(float);
    const auto height=static_cast<std::size_t>(in.rows.count);
    require(source_ && !source_->pending && in.owner==owner_ && in.seq==seq_ &&
            in.layer==layer && in.rows.first==static_cast<std::uint64_t>(first_) &&
            height==static_cast<std::size_t>(n_) && height && height<=19 &&
            in.token_stride_floats==2*cells && in.key_floats==2*cells*height &&
            in.value_floats==in.key_floats,"SAW q51 source observation identity");
    const auto whole=in.key_floats*sizeof(float);
    require(device_span(in.post_rope_key,whole,owner_.device) &&
            device_span(in.projected_value,whole,owner_.device) &&
            disjoint(in.post_rope_key,whole,in.projected_value,whole),
            "SAW q51 source observation backing");
    std::fill_n(source_->k.begin(),height*cells,std::numeric_limits<float>::quiet_NaN());
    std::fill_n(source_->v.begin(),height*cells,std::numeric_limits<float>::quiet_NaN());
    const auto stream=static_cast<hipStream_t>(q_.st_);
    auto status=hipMemcpy2DAsync(source_->k.data(),bytes,in.post_rope_key+cells,2*bytes,
                               bytes,height,hipMemcpyDeviceToHost,stream);
    if (status==hipSuccess)
        status=hipMemcpy2DAsync(source_->v.data(),bytes,in.projected_value+cells,2*bytes,
                               bytes,height,hipMemcpyDeviceToHost,stream);
    // Both copies share one fence; source scratch is still borrowed here.
    drain_observation(stream);
    require(status==hipSuccess,"SAW q51 source observation copy");
    source_->pending=in.rows;
}

std::optional<Q51SourceCoverage::Ready> NativeSawQ51Bridge::source_receipt() const noexcept {
    if (!source_ || failed_ || active_ || !receipt_ || !packed_) return std::nullopt;
    return source_->committed.ready(owner_,seq_,receipt_->epoch);
}

void NativeSawQ51Bridge::capture_packed() {
    require(source_ && !packed_ && !source_->pending &&
            source_->committed.ready(owner_,seq_,ledger_.ledger().epoch()).has_value(),
            "SAW q51 packed observation lacks exact committed source");
    verify();
    const auto cap=storage_.layout.rows();
    const auto layer_base=9*cap*816;
    auto snapshot=std::make_unique<PackedReceipt>();
    struct Plane {
        std::byte* out;
        std::size_t offset,width,stride;
    };
    const std::array<Plane,4> reads{{
        {snapshot->k_codes.data(),layer_base+136*cap,128,128},
        {snapshot->k_scales.data(),layer_base+264*cap,8,8},
        {snapshot->v_codes.data(),layer_base+272*cap+256,256,512},
        {snapshot->v_scales.data(),layer_base+784*cap+16,16,32},
    }};
    constexpr auto count=Q51SourceCoverage::rows;
    const auto* arena=static_cast<const std::byte*>(storage_.arena);
    require(device_span(arena,storage_.arena_bytes,owner_.device),
            "SAW q51 packed observation backing");
    // Check every plane before submitting any device operation.
    for (const auto& p:reads)
        require(p.offset<=storage_.arena_bytes &&
                (count-1)*p.stride+p.width<=storage_.arena_bytes-p.offset,
                "SAW q51 packed observation extent");
    const auto stream=static_cast<hipStream_t>(q_.st_);
    const auto epoch=ledger_.ledger().epoch();
    hipError_t status=hipSuccess;
    for (const auto& p:reads) {
        if (status!=hipSuccess) break;
        status=hipMemcpy2DAsync(p.out,p.width,arena+p.offset,p.stride,p.width,count,
                               hipMemcpyDeviceToHost,stream);
    }
    drain_observation(stream);
    require(status==hipSuccess && ledger_.ledger().epoch()==epoch,"SAW q51 packed observation copy");
    verify();
    packed_.emplace(std::move(*snapshot));
}

void NativeSawQ51Bridge::bind_geometry() {
    require(sampled_live_ && ledger_.ledger().epoch().committed==query+1 && !receipt_,
            "SAW q51 missing committed exact sample");
    std::optional<long_g64::TiledRead> reader;
    require(long_g64::TiledRead::make(tile_rows,64*1024,reader)==Status::ok,"SAW q51 reader budget");
    GeometryReceipt packet{seq_,ledger_.ledger().epoch(),sampled_,{}};
    std::size_t i=0;
    std::uint64_t next=0;
    const auto visit=[&](const long_g64::ReadTile& t) {
        if (i>=packet.descriptors.size() || t.layer!=layer || t.kv_head!=kv_head ||
            t.rows.first!=next || t.rows.count!=std::min<std::uint64_t>(tile_rows,query+1-next))
            return Status::invalid;
        packet.descriptors[i++]=t;
        next+=t.rows.count;
        return Status::ok;
    };
    require(reader->visit(storage_.layout,ledger_.ledger(),seq_,packet.epoch,layer,q_head,query,visit)==Status::ok &&
            i==packet.descriptors.size() && next==query+1,"SAW q51 canonical committed traversal");
    receipt_.emplace(std::move(packet));
}

SawObserverReceipt NativeSawQ51Bridge::eval(SawReplayPhase phase,const std::int32_t* ids,int n,bool logits) {
    verify();
    require(!active_ && !current_block_ && !receipt_ && schedule_.admit(phase,q_.pos(),ids,n,logits),
            "SAW q51 schedule refused");
    first_=q_.pos(); n_=n;
    require(ledger_.begin(first_,n_)==Status::ok,"SAW q51 exact lease refused");
    active_=true;
    try {
        q_.eval(ids,n,logits);
        NativeAcceptedEndpoint e{};
        require(!current_block_ && qwen35_capture_endpoint(q_,seq_,e)==Status::ok,
                "SAW q51 native endpoint unknown");
        require(schedule_.accept(e.accepted) && ledger_.publish(e)==Status::ok,"SAW q51 commit refused");
        verify();
        if (source_) {
            require(source_->pending.has_value(),"SAW q51 missing source span");
            const auto range=*source_->pending;
            const auto len=static_cast<std::size_t>(range.count)*Q51SourceCoverage::channels;
            require(source_->committed.append({owner_,seq_,layer,kv_head,range,
                {source_->k.data(),len},{source_->v.data(),len}},e,ledger_.ledger().epoch(),true)==Status::ok,
                "SAW q51 source span commit failed");
            source_->pending.reset();
        }
        if (e.accepted==query+1) {
            if (source_) capture_packed();
            bind_geometry();
#if defined(HERD_SAW_Q51_PRIVATE_DETACHED)
            if (source_) {
                Q51DetachedOutputs output{};
                require(merge_q51_detached(storage_.layout,storage_.arena,storage_.arena_bytes,
                    owner_,receipt_->epoch,receipt_->descriptors,receipt_->q,output)==Status::ok,
                    "SAW q51 exact detached merge refused");
                verify();
                require(ledger_.ledger().epoch()==receipt_->epoch,"SAW q51 detached epoch changed");
                detached_.emplace(std::move(output));
            }
#endif
        }
        active_=false;
        return {phase,static_cast<std::uint64_t>(first_),e.accepted};
    } catch (...) {
        (void)ledger_.cancel(false);
        active_=false; failed_=true;
        packed_.reset();
        detached_.reset();
        receipt_.reset();
        throw;
    }
}

void NativeSawQ51Bridge::attend(Qwen* model,Block& block,int il,std::int64_t first,int n) {
    require(active_ && !failed_ && model==&q_ && !current_block_ && il>=3 &&
            il<=layer && il%4==3 && !block.gdn &&
            &block==&q_.blocks_.at(static_cast<std::size_t>(il)) &&
            first==first_ && n==n_,"SAW q51 unexpected native attn");
    current_block_=&block; current_layer_=il; stored_=false;
    native_attend_(model,block,il,first,n);
    require(stored_,"SAW q51 original attn omitted store");
    current_block_=nullptr; current_layer_=-1;
}

void NativeSawQ51Bridge::store(Qwen* model,Block& block,std::int64_t first,int n) {
    require(active_ && !failed_ && model==&q_ && current_block_==&block && !stored_ &&
            first==first_ && n==n_,"SAW q51 unexpected native store");
    native_store_(model,block,first,n);
    stored_=true;
    NativeF32Capture input{};
    require(qwen35_capture_view(q_,block,seq_,current_layer_,first,n,input)==Status::ok,
            "SAW q51 checked native K/V unavailable");
    const auto query_bytes=static_cast<std::size_t>(n)*16*NativeSawCapture::channels*sizeof(float);
    require(device_span(q_.q_,query_bytes,owner_.device) &&
            disjoint(q_.q_,query_bytes,storage_.arena,storage_.arena_bytes) &&
            disjoint(q_.q_,query_bytes,storage_.stage,storage_.stage_floats*sizeof(float)) &&
            disjoint(q_.q_,query_bytes,storage_.flags,storage_.flag_count*sizeof(*storage_.flags)),
            "SAW q51 shadow backing overlaps live native query");
    if (source_ && current_layer_==layer) capture_source(input);
    const auto encode=[&](const NativeF32Capture& view) noexcept {
        return qwen35_encode_capture(view,storage_.layout,storage_.arena,storage_.arena_bytes,
            storage_.stage,storage_.stage_floats,storage_.flags,storage_.flag_count);
    };
    require(ledger_.capture(input,encode)==Status::ok,"SAW q51 actual K/V encode unproved");
    if (current_layer_==layer && first==query) capture_q(input);
}
}
