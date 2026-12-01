#include "native_saw_q51_lin_wrapper.hpp"
#include <hip/hip_runtime.h>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

using strata::poly::Dev;
using strata::poly::Engine;
namespace herd::kv::p1 {
namespace {
thread_local Q51NativeProjectionScope* active_projection=nullptr;

[[noreturn]] void fatal(const char* s) noexcept {
    std::fputs(s,stderr);
    std::_Exit(1);
}
} // namespace
Q51NativeProjectionScope::Q51NativeProjectionScope(NativeSawQ51Bridge& observer,bool reject)
    : observer_(observer),force_retired_reject_(reject) {
    if (active_projection) throw std::logic_error("SAW duplicate private projection scope");
    active_projection=this;
}

Q51NativeProjectionScope::~Q51NativeProjectionScope() {
    if (started_ && !completed_)
        fatal("SAW private projection last use unproved; no retry or fallback\n");
    if (candidate_ && hipFree(candidate_)!=hipSuccess)
        fatal("SAW unable to retire private projection storage\n");
    active_projection=nullptr;
}

const float* Q51NativeProjectionScope::select(Engine* engine,const Dev& weight,const float* input,
        float* output,int n,const void* xq,int xq_stride) {
    auto& b=observer_;
    auto& q=b.q_;
    if (engine!=static_cast<Engine*>(&q) || !b.active_ ||
        !b.current_block_ || b.current_layer_!=39 || b.first_!=51 || b.n_!=1 ||
        &weight!=&b.current_block_->wo)
        return nullptr;
    if (started_ || completed_ || b.failed_ || !b.stored_ || q.pos()!=51 || q.turn(51)!=51 ||
        b.current_block_!=&q.blocks_.at(39) || input!=q.att_ || output!=q.ao_ ||
        n!=1 || xq || xq_stride || !q.q_ || !q.qg_ || q.n_embd()<=0)
        fatal("SAW wrong exact private projection call or duplicate\n");
    b.verify();

    using P=Q51PreparedProjection;
    constexpr auto bytes=P::input_cells*sizeof(float);
    void* backing=nullptr;
    if (hipMalloc(&backing,bytes)!=hipSuccess)
        fatal("SAW private projection candidate allocation refused\n");
    candidate_=static_cast<float*>(backing);
    const auto before=b.ledger_.ledger().epoch();
    const P::Binding binding{b.owner_,b.seq_,before,b.current_block_,&weight,
        {input,bytes},{candidate_,bytes},{q.q_,bytes},{q.qg_,2*bytes},
        {output,static_cast<std::size_t>(q.n_embd())*sizeof(float)},
        {b.storage_.arena,b.storage_.arena_bytes}};
    selector_.emplace(b.ledger_,b.storage_.layout,binding);
    P::Geometry geometry{};
    std::uint64_t lease_id=0;
    if (selector_->collect(geometry,lease_id)!=Status::ok)
        fatal("SAW private exact prepared projection lease refused\n");
    const auto status=stage_q51_prepared_device(*selector_,binding,lease_id,readback_);
    if (force_retired_reject_ && status!=Status::ok)
        fatal("SAW private prepared device work failed; not a forced-fallback witness\n");
    auto observed=readback_.observed();
    if (force_retired_reject_) observed.work=P::Work::retired_failure;
    const auto route=selector_->select_and_start(
        {b.owner_,b.current_block_,&weight,input,output,39,51,n,xq,xq_stride},observed);
    const auto wanted=force_retired_reject_ || status!=Status::ok
        ? P::Choice::native : P::Choice::candidate;
    if (route.route!=wanted || !route.input)
        fatal("SAW private selection refused before live projection\n");
    selected_=route.route;
    started_=true;
    return route.input;
}

void Q51NativeProjectionScope::observe_accepted(const SawObserverReceipt& returned) {
    if (returned.first!=51) return;
    auto& b=observer_;
    // NativeSawQ51Bridge::eval returns this exact receipt only after a
    // qwen35_capture_endpoint owner-stream drain AND actual ledger publish.
    if (returned.phase!=SawReplayPhase::forced || returned.accepted!=52 || !started_ ||
        completed_ || !selector_ || b.active_ || b.failed_ ||
        !selector_->finish({b.owner_,b.seq_,returned.accepted,true},true))
        fatal("SAW private projection acceptance unproved; no fallback\n");
    completed_=true;
    if (hipFree(candidate_)!=hipSuccess)
        fatal("SAW private projection candidate release failed\n");
    candidate_=nullptr;
    active_projection=nullptr;
}

void Q51NativeProjectionScope::write_sealed_sidecar(const char* native_logits_path) const {
    using P=Q51PreparedProjection;
    constexpr std::size_t exact_size=108072;
    const auto accepted=observer_.ledger_.ledger().epoch();
    if (!started_ || !completed_ || candidate_ || !native_logits_path ||
        readback_.work!=P::Work::retired_ready || !readback_.lease_id ||
        accepted!=Epoch{readback_.identity.before.layout_generation,34,52})
        fatal("SAW incomplete q51 prepared sidecar witness\n");
    const auto route=used_candidate() ? 1u : force_retired_reject_ ? 2u : 0u;
    if (!route) fatal("SAW no admitted private projection route to seal\n");
    const auto path=std::string(native_logits_path)+".q51-prepared.bin";
    const int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if (fd<0) fatal("SAW q51 prepared sidecar requires exclusive creation\n");
    std::size_t total=0;
    const auto append=[&](const auto* p,std::size_t n) {
        const auto* bytes=reinterpret_cast<const unsigned char*>(p);
        while (n) {
            const auto wrote=::write(fd,bytes,n);
            if (wrote<0 && errno==EINTR) continue;
            if (wrote<=0) fatal("SAW q51 prepared sidecar write incomplete\n");
            const auto progress=static_cast<std::size_t>(wrote);
            bytes+=progress; n-=progress; total+=progress;
        }
    };
    constexpr char magic[]="SAWQ51P1";
    append(magic,8);
    const std::array<std::uint64_t,12> fields{
        route,39,51,52,16,2,256,readback_.lease_id,accepted.layout_generation,33,34,1};
    for (auto x:fields) {
        std::array<unsigned char,8> le{};
        for (unsigned j=0;j<8;++j) le[j]=static_cast<unsigned char>(x>>(8*j));
        append(le.data(),le.size());
    }
    const auto floats=[&](const auto& values) {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        std::array<unsigned char,4*P::input_cells> le{};
        std::size_t i=0;
        for (float x:values) {
            if (!std::isfinite(x)) fatal("SAW q51 prepared nonfinite sidecar plane\n");
            const auto bits=std::bit_cast<std::uint32_t>(x);
            for (unsigned j=0;j<4;++j) le[i++]=static_cast<unsigned char>(bits>>(8*j));
        }
        append(le.data(),i);
    };
    floats(readback_.query); floats(readback_.gate);
    for (const auto& head:readback_.packed) {
        append(head.key_codes.data(),head.key_codes.size());
        append(head.key_scales.data(),head.key_scales.size());
        append(head.value_codes.data(),head.value_codes.size());
        append(head.value_scales.data(),head.value_scales.size());
    }
    floats(readback_.pre_gate); floats(readback_.gated);
    struct stat stamped{};
    const int inspected=::fstat(fd,&stamped), synced=::fsync(fd), closed=::close(fd);
    if (inspected || synced || closed || total!=exact_size || !S_ISREG(stamped.st_mode) ||
        stamped.st_size!=exact_size || stamped.st_nlink!=1)
        fatal("SAW q51 prepared sidecar close or extent failure\n");
}

const float* select_q51_projection(Engine* engine,const Dev& weight,const float* input,
                                  float* output,int n,const void* xq,int stride) {
    return active_projection ? active_projection->select(engine,weight,input,output,n,xq,stride) : nullptr;
}
} // namespace herd::kv::p1

extern "C" void real_q51_lin(Engine*,const Dev&,const float*,float*,int,const void*,int)
    asm("__real__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void wrap_q51_lin(Engine* engine,const Dev& weight,const float* input,float* output,
                            int n,const void* xq,int stride)
    asm("__wrap__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void wrap_q51_lin(Engine* engine,const Dev& weight,const float* input,float* output,
                            int n,const void* xq,int stride) {
    const float* chosen=herd::kv::p1::select_q51_projection(engine,weight,input,output,n,xq,stride);
    // Exactly the original destination and weights. After this call begins,
    // failure is terminal; never enqueue another provider into live ao_.
    real_q51_lin(engine,weight,chosen ? chosen : input,output,n,xq,stride);
}
