#pragma once
#include "native_saw_q51_bridge.hpp"
#include "native_saw_q51_prepared_device.hpp"

namespace herd::kv::p1 {

// Separate private link only, never a mutable engine member or serving mode.
class Q51NativeProjectionScope final {
public:
    Q51NativeProjectionScope(NativeSawQ51Bridge&,bool force_retired_reject);
    ~Q51NativeProjectionScope();
    Q51NativeProjectionScope(const Q51NativeProjectionScope&)=delete;
    Q51NativeProjectionScope& operator=(const Q51NativeProjectionScope&)=delete;
    void observe_accepted(const SawObserverReceipt&);
    bool used_candidate() const noexcept { return selected_==Q51PreparedProjection::Choice::candidate; }
    bool completed() const noexcept { return completed_; }
    void write_sealed_sidecar(const char* native_logits_path) const;

    // Private wrapper only. Returns null for ordinary unrelated projections.
    // A nonnull answer reserves exactly one call to the real native lin.
    const float* select(strata::poly::Engine*,const strata::poly::Dev&,const float* input,
                        float* output,int n,const void* xq,int stride);

private:
    NativeSawQ51Bridge& observer_;
    bool force_retired_reject_;
    float* candidate_=nullptr;
    std::optional<Q51PreparedProjection> selector_;
    Q51PreparedStage readback_{};
    Q51PreparedProjection::Choice selected_=Q51PreparedProjection::Choice::unrelated;
    bool started_=false,completed_=false;
};

} // namespace herd::kv::p1
