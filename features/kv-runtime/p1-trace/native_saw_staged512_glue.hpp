#pragma once
#include "native_saw_observer_glue.hpp"
#include "native_saw_staged512_reader.hpp"

namespace herd::kv::p1 {

void verify_native_saw_staged512_qwen(strata::poly::Qwen35&);

// Private cap-512, one-sequence stock-output observer. Separate image and
// registrar; no production feature or changes to fixed q51 driver.
class NativeSawStaged512 final {
public:
    using Qwen=NativeSawObserver::Qwen;
    using Block=NativeSawObserver::Block;
    using Attn=NativeSawObserver::Attn;
    using Store=NativeSawObserver::Store;
    struct Accepted {
        std::uint64_t first{},end{};
        std::array<std::size_t,10> per_layer_batches{};
        std::array<std::uint64_t,10> per_layer_f32le_fnv64{};
        SawStaged512Read last_layer{};
        bool singleton_probed=false;
    };

    NativeSawStaged512(Qwen&,SeqKey,std::uint64_t generation,Attn original_attn,
        Store original_store,SawObserverStorage,void* workspace,std::size_t workspace_bytes);
    NativeSawStaged512(const NativeSawStaged512&)=delete;
    NativeSawStaged512& operator=(const NativeSawStaged512&)=delete;
    Accepted eval(const std::int32_t* ids,int n,bool logits);
    void attend(Qwen*,Block&,int layer,std::int64_t pos,int n);
    void store(Qwen*,Block&,std::int64_t pos,int n);
    void observe_projection(strata::poly::Engine*,const strata::poly::Dev&,const float*,
                            float*,int,const void*,int);

private:
    static NativeCaptureOwner identify(Qwen&);
    void verify();
    Qwen& q_;
    SeqKey seq_;
    Attn attn_;
    Store store_;
    SawObserverStorage backing_;
    void* workspace_;
    std::size_t bytes_;
    NativeCaptureOwner owner_;
    NativeSawCapture capture_;
    Accepted staged_{};
    Block* block_=nullptr;
    std::int64_t first_=-1;
    int n_=0,layer_=-1;
    bool active_=false,packed_=false,failed_=false;
};
} // namespace herd::kv::p1
