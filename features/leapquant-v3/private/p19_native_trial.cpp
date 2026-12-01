#include "p19_native_trial.hpp"
#include "strata/poly/kernels.hpp"
#include <dobby.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace herd::leapquant::sage::probe {
namespace {
using S=Qwen35P19Observation;
using Q=S::Qwen;
namespace d=p19_owning_dispatch;
S* active=nullptr;
bool installed=false;
extern "C" void real_conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned)
    asm("__real__ZN6strata4poly10conv4_siluEPKfPfS2_S3_iiPvS3_mj");
extern "C" void wrap_conv(const float*,float*,const float*,float*,int,int,void*,float*,std::size_t,unsigned)
    asm("__wrap__ZN6strata4poly10conv4_siluEPKfPfS2_S3_iiPvS3_mj");
extern "C" void wrap_conv(const float* x,float* s,const float* w,float* y,int ch,int n,void* st,
                           float* snap,std::size_t stride,unsigned flags) {
    if (active) active->conv(x,s,w,y,ch,n,st,snap,stride,flags);
    else real_conv(x,s,w,y,ch,n,st,snap,stride,flags);
}
void gdn_hook(Q* q,S::Block& b,int n) {
    if (!active) throw std::logic_error("GDN outside private p19 transaction");
    active->gdn(q,b,n);
}
S::NativeConv volatile linked_conv=&strata::poly::conv4_silu;
auto pointer_id(const void* p) {return reinterpret_cast<std::uintptr_t>(p);}
void require(bool good,const char* why) {if (!good) throw std::logic_error(why);}
void* preflight() {
#if !defined(__x86_64__) || !defined(__GXX_ABI_VERSION) || !defined(__linux__)
#error The private trial requires Linux x86-64 Itanium member-pointer ABI
#endif
    const auto method=&Q::gdn;
    struct Encoding {std::uintptr_t code; std::ptrdiff_t adjust;} bits{};
    static_assert(sizeof(bits)==sizeof(method));
    std::memcpy(&bits,&method,sizeof(bits));
    require(!active && !installed && bits.code && !(bits.code&1) && !bits.adjust &&
            linked_conv==&wrap_conv,"private p19 GDN/Conv entry binding refused");
    const std::array<std::uintptr_t,4> targets{bits.code,reinterpret_cast<std::uintptr_t>(&gdn_hook),
        reinterpret_cast<std::uintptr_t>(&real_conv),reinterpret_cast<std::uintptr_t>(&wrap_conv)};
    for (std::size_t i=0;i<targets.size();++i)
        for (std::size_t j=0;j<i;++j)
            require(targets[i]!=targets[j],"overlapping private p19 entries");
    const auto* text=reinterpret_cast<const unsigned char*>(bits.code);
    for (unsigned i=0;i<16;++i) require(text[i]==0x90,"unqualified GDN patch entry");
    return reinterpret_cast<void*>(bits.code);
}
[[noreturn]] void stop(const char* reason) noexcept {
    std::fprintf(stderr,"private p19 transaction rejected after hook install: %s\n",reason);
    std::_Exit(3);
}
S::NativeGdn install(void* addr) {
    void* original=nullptr;
    installed=true; // do not attempt a retry after modification is possible
    if (DobbyHook(addr,reinterpret_cast<void*>(&gdn_hook),&original)!=0 || !original ||
        original==addr || original==reinterpret_cast<void*>(&gdn_hook) ||
        original==reinterpret_cast<void*>(&real_conv) || original==reinterpret_cast<void*>(&wrap_conv))
        stop("Dobby did not yield independent original");
    return reinterpret_cast<S::NativeGdn>(original);
}
struct ScopedObservation {
    explicit ScopedObservation(S& o) {active=&o;}
    ~ScopedObservation() {active=nullptr;}
};

bool same(const float* a,const float* b,std::size_t n) {
    return std::memcmp(a,b,n*sizeof(float))==0;
}
} // namespace

P19NativeTrial::Receipt P19NativeTrial::run_once(Q& q,std::uint64_t generation,
                                               std::uint64_t candidate_generation,
                                               const P19StockTransfer::Qualified& approved,
                                               const StaticWeights& weights) {
    constexpr auto P=S::lengths[S::start_past],M=S::lengths[S::start_matrix],Row=S::lengths[S::gated];
    constexpr std::array<S::Plane,4> names{S::conv_weight,S::dt,S::a,S::norm};
    require(q.pos()==19 && q.st_ && approved.native_owner==pointer_id(&q) && approved.run &&
        generation && candidate_generation>generation && approved.token>=0 && approved.token<q.n_vocab(),
        "private p19 trial owner, endpoint or token is invalid");
    for (std::size_t i=0;i<names.size();++i)
        require(weights[i].size()==S::lengths[names[i]],"private p19 static weight extent mismatch");
    const d::Key old_key{approved.experiment,approved.run,generation,pointer_id(q.st_),
        static_cast<std::uint32_t>(q.device_),0,19};
    const auto original=install(preflight());
    try {
        S observe(q,generation,approved.token,original,&real_conv);
        const auto native=[&] {ScopedObservation scope(observe); return observe.eval(approved.token);}();
        const auto* f=native->packed.data();
        for (std::size_t i=0;i<names.size();++i)
            require(same(f+S::offset(names[i]),weights[i].data(),weights[i].size()),
                "native static p19 weights do not match the exact frozen model pins");
        d::Dispatch target(old_key,{f,f+P},{f+P,f+P+M});
        auto old=target.resolve(d::Route::ordinary,old_key);
        require(bool(old),"private p19 old handoff state refused");
        auto candidate=P19StockCandidate::submit_once(observe,native,candidate_generation);

        // Negative leaf shares this one recurrence. It changes only
        // authorization and never replays a row or mutates the original.
        auto stale=approved; stale.token=stale.token==0 ? 1 : stale.token-1;
        require(P19StockTransfer::publish(target,d::Route::ordinary,old,stale,candidate)==
                d::Decision::failed_outer_commit && target.resolve(d::Route::ordinary,old_key),
            "stale private p19 trial changed the old authority");
        require(P19StockTransfer::publish(target,d::Route::ordinary,old,approved,candidate)==
                d::Decision::published,"verified private p19 publish refused");
        auto next=old_key;
        next.generation=candidate_generation; next.frontier=20;
        auto reader=target.resolve(d::Route::ordinary,next);
        require(reader && !target.resolve(d::Route::ordinary,old_key) &&
            !target.resolve(d::Route::snapshot,next) &&
            same(old.past().data(),f,P) && same(old.matrix().data(),f+P,M) &&
            same(reader.row().data(),f+S::offset(S::gated),Row) && q.pos()==20,
            "private p19 publication or old reader lifetime mismatch");
        return {std::move(candidate),std::move(old),std::move(reader)};
    } catch (const std::exception& e) {stop(e.what());}
      catch (...) {stop("unknown observer or candidate failure");}
}

} // namespace herd::leapquant::sage::probe
