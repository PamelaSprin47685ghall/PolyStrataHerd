#pragma once

#include "native_saw_capture.hpp"
#include <strata/poly/kernels.hpp>

namespace herd::kv::p1 {

// Quarantined, pinned x86-64 Qwen35 ordinary Q8 n=1 attend() only.
class NativeSawPreworkAttend final {
public:
    using Loan=NativeSawCapture::LayerSelfRead;
    using Q8=strata::poly::Kvq8;
    static constexpr std::uintptr_t ordinary_return_offset=0x9ad;
    enum class Route { unrelated, stock, packed, terminal };
    struct Call {
        const float* q;
        const std::uint16_t* f16k;
        const std::uint16_t* f16v;
        std::int64_t position;
        int rows;
        float* score;
        int chunk;
        float* out;
        int dim, heads, groups;
        float scale;
        void* stream;
        int window, ring;
        bool whole;
        const long long* at;
        int room;
        std::size_t score_floats;
        Q8 k,v;
        const float* sinks;
        std::size_t part_floats;
        float* ml_out;
    };
    struct Binding {
        std::uintptr_t native_attn;
        NativeCaptureOwner owner;
        SeqKey seq;
        Epoch before;
        int layer;
        const float* q;
        float* score;
        float* out;
        int chunk;
        std::size_t part_floats;
        Q8 k,v;
    };
    struct Completion {
        bool retired;
        bool published_complete_finite;
        std::uint64_t lease;
        std::uint64_t next;
    };
    // The preflight owns only validation, must not submit or mutate device
    // work, and also authenticates allocations and device on the live stream.
    // submit has no stock fallback. A true completion means a full detached
    // row validated and then transferred to exactly Call::out, with known
    // retirement, and no latent failure before stock sigmoid consumes it.
    using Preflight=bool(*)(void*,const Call&,const Loan&) noexcept;
    using Submit=Completion(*)(void*,const Call&,const Loan&,std::uint64_t lease) noexcept;

    NativeSawPreworkAttend(const NativeSawCapture& capture,const long_g64::Layout& layout,
                           Binding b,void* provider,Preflight preflight,Submit submit) noexcept
        :capture_(capture),layout_(layout),binding_(b),provider_(provider),
         preflight_(preflight),submit_(submit) {}
    NativeSawPreworkAttend(const NativeSawPreworkAttend&)=delete;
    NativeSawPreworkAttend& operator=(const NativeSawPreworkAttend&)=delete;

    bool same_site(std::uintptr_t pc) const noexcept {
        return binding_.native_attn &&
               binding_.native_attn<=UINTPTR_MAX-ordinary_return_offset &&
               pc==binding_.native_attn+ordinary_return_offset;
    }
    NativeCaptureOwner owner() const noexcept { return binding_.owner; }
    Route observed() const noexcept { return observed_; }

    Route route(std::uintptr_t pc,const Call& call) noexcept {
        if (!same_site(pc)) return Route::unrelated;
        if (used_) return observed_=Route::terminal;
        used_=true;
        if (capture_.ledger().poisoned()) return observed_=Route::terminal;
        if (!matches(call) || !provider_ || !preflight_ || !submit_) return observed_=Route::stock;
        std::optional<Loan> loan;
        std::uint64_t lease=0;
        const auto opened=capture_.prepare_exact_layer_self_read(binding_.owner,binding_.seq,binding_.before,
            layout_,binding_.layer,{binding_.before.committed,1},loan,lease);
        if (opened==Status::poisoned) return observed_=Route::terminal;
        if (opened!=Status::ok || !loan || !lease) return observed_=Route::stock;
        const bool admitted=preflight_(provider_,call,*loan);
        if (capture_.validate_layer_self_read(binding_.owner,layout_,*loan,binding_.layer)!=Status::ok)
            return observed_=Route::terminal; // no stock on an unknown or invalidated stream state
        if (!admitted) return observed_=Route::stock;
        const auto done=submit_(provider_,call,*loan,lease);
        if (!done.retired || !done.published_complete_finite || done.lease!=lease ||
            done.next!=binding_.before.committed+1 ||
            capture_.validate_layer_self_read(binding_.owner,layout_,*loan,binding_.layer)!=Status::ok)
            return observed_=Route::terminal;
        return observed_=Route::packed;
    }

private:
    static bool same_q8(Q8 a,Q8 b) noexcept {
        return a.codes && a.scales && a.codes==b.codes && a.scales==b.scales &&
               a.rs==b.rs && a.ss==b.ss && !a.ss && (!a.rs || (a.rs>=512 && !(a.rs%32)));
    }
    bool matches(const Call& c) const noexcept {
        const auto start=binding_.before.committed;
        return binding_.owner.engine && binding_.owner.device>=0 && binding_.owner.stream &&
               !binding_.seq.slot && start>=128 && start<NativeSawCapture::formal_single_resident_limit &&
               c.position==static_cast<std::int64_t>(start) && c.rows==1 &&
               binding_.layer>=3 && binding_.layer<=39 && binding_.layer%4==3 &&
               c.q && c.q==binding_.q && c.score && c.score==binding_.score &&
               c.out && c.out==binding_.out && c.out!=c.q && c.out!=c.score &&
               c.stream==binding_.owner.stream && c.chunk>0 && c.chunk==binding_.chunk &&
               c.part_floats && c.part_floats==binding_.part_floats && !c.score_floats &&
               c.dim==256 && c.heads==16 && c.groups==2 && c.scale==0.0625f &&
               !c.f16k && !c.f16v && !c.window && !c.ring && !c.whole && !c.at &&
               !c.room && !c.sinks && !c.ml_out && same_q8(c.k,binding_.k) && same_q8(c.v,binding_.v);
    }
    const NativeSawCapture& capture_;
    const long_g64::Layout& layout_;
    const Binding binding_;
    void* const provider_;
    const Preflight preflight_;
    const Submit submit_;
    bool used_=false;
    Route observed_=Route::unrelated;
};

// Integration must hold this exact scope over the original native attn
// call only; existing private post-store bookkeeping must have completed
// before dispatch can mint the current-layer token. No hook/registration
// is enabled unless the separate linker wrapper is linked.
bool saw_prework_exact_link_site(const void* original_attn) noexcept;
class NativeSawPreworkScope final {
public:
    explicit NativeSawPreworkScope(NativeSawPreworkAttend&) noexcept;
    ~NativeSawPreworkScope();
    NativeSawPreworkScope(const NativeSawPreworkScope&)=delete;
    NativeSawPreworkScope& operator=(const NativeSawPreworkScope&)=delete;
private:
    NativeSawPreworkAttend* wrapped_;
};

} // namespace herd::kv::p1
