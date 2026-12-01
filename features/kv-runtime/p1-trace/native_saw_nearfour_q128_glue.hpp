#pragma once
#include "native_saw_observer_glue.hpp"
#include "native_saw_nearfour.hpp"
#include "native_saw_prework_attend.hpp"

namespace herd::kv::p1 {
void verify_native_saw_nearfour_qwen(strata::poly::Qwen35&);

class NativeSawNearfourQ128 final {
public:
    using Qwen=NativeSawObserver::Qwen;
    using Block=NativeSawObserver::Block;
    using Attn=NativeSawObserver::Attn;
    using Store=NativeSawObserver::Store;
    struct Accepted {
        std::uint64_t first{},end{};
        bool singleton_probed=false;
        unsigned mask=0;
    };
    NativeSawNearfourQ128(Qwen&,SeqKey,std::uint64_t,Attn,Store,SawObserverStorage,
        void* workspace,std::size_t bytes,float* detached,const void* native_attn);
    Accepted eval(const std::int32_t*,int,bool);
    void attend(Qwen*,Block&,int,std::int64_t,int);
    void store(Qwen*,Block&,std::int64_t,int);
private:
    static bool preflight(void*,const NativeSawPreworkAttend::Call&,
                          const NativeSawCapture::LayerSelfRead&) noexcept;
    static NativeSawPreworkAttend::Completion submit(void*,const NativeSawPreworkAttend::Call&,
                          const NativeSawCapture::LayerSelfRead&,std::uint64_t) noexcept;
    Qwen& q_;
    const SeqKey seq_;
    const Attn attn_;
    const Store store_;
    SawObserverStorage backing_;
    void* const workspace_;
    const std::size_t bytes_;
    float* const detached_;
    const void* const native_attn_;
    const NativeCaptureOwner owner_;
    NativeSawCapture capture_;
    Block* block_=nullptr;
    std::int64_t first_=-1;
    int n_=0,layer_=-1;
    unsigned visited_=0,selected_=0;
    bool active_=false,packed_=false;
};
} // namespace herd::kv::p1
