#pragma once
#include "native_saw_capture_qwen35.hpp"
#include "native_saw_replay_scope.hpp"

namespace herd::kv::p1 {
struct SawObserverStorage {
    long_g64::Layout layout;
    void* arena;
    std::size_t arena_bytes;
    float* stage;
    std::size_t stage_floats;
    saw::gpu::Status* flags;
    std::size_t flag_count;
};
void verify_native_saw_observer_qwen(strata::poly::Qwen35&,int expected_experts);
struct SawObserverReceipt { SawReplayPhase phase; std::uint64_t first, accepted; };

class NativeSawObserver final {
public:
    using Qwen = strata::poly::Qwen35;
    using Block = Qwen::Block;
    using Attn = void(*)(Qwen*,Block&,int,std::int64_t,int);
    using Store = void(*)(Qwen*,Block&,std::int64_t,int);
    // Borrowed already-resolved trampolines. Construction does not install
    // replacements. Future private registrar owns lifetime and preflight.
    NativeSawObserver(Qwen&, SeqKey, std::uint64_t layout_generation,
                      int expected_experts, Attn, Store, SawObserverStorage);
    NativeSawObserver(const NativeSawObserver&) = delete;
    NativeSawObserver& operator=(const NativeSawObserver&) = delete;
    SawObserverReceipt eval(SawReplayPhase,const std::int32_t*,int,bool);
    void attend(Qwen*,Block&,int,std::int64_t,int);
    void store(Qwen*,Block&,std::int64_t,int);
private:
    static NativeCaptureOwner owner(Qwen&);
    void profile() const;
    [[noreturn]] void reject(const char*);
    Qwen& q_;
    const SeqKey seq_;
    const int experts_;
    const Attn attention_;
    const Store store_;
    const SawObserverStorage storage_;
    const NativeCaptureOwner owner_;
    NativeSawCapture capture_;
    SawReplayScope scope_;
    Block* block_=nullptr;
    int layer_=-1, rows_=0;
    std::int64_t pos_=-1;
    bool active_=false, stored_=false, invalid_=false;
};
} // namespace herd::kv::p1
