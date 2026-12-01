#pragma once

// TODO(BFLA-integration): Replace the private projection witness with native
// pre-work span skipping. The existing halo/packed-copy variants lost to stock;
// do not attach an implementation that still performs dense attention first.
// Compile-only private bridge. No driver, launch, or enable switch.
#include "qwen35_stage3_pregate.hpp"
#include "stage3_q400_detached_projection.hpp"
#include <hip/hip_runtime.h>

namespace herd::bfla_v2::stage3::q400_native_projection {
class Scope final {
public:
    // A future trusted driver arms only the exact admitted prompt attention.
    Scope(strata::poly::Qwen35&, strata::poly::Qwen35::Block&, bool prompt);
    ~Scope();
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;
    // Call only after Scope's existing successful native store.
    void stored();
    // Consume at most one detached same-capture kept-Q8 pre-gate row.
    // No candidate or a nonfinite row selects exact stock before WO.
    void stage_kept(const PreGate&);
    // Forwards the exact original stock gate once; the bridge owns this call.
    void stock_gate(const pregate::Gate&);
    // Call immediately after the selected original attention returns.
    void finish();
    bool project(strata::poly::Engine*,const strata::poly::Dev&,const float*,float*,
                 int,const void*,int);
private:
    enum class State { fresh,stored,gating,gated,projecting,projected,done };
    strata::poly::Qwen35& q_;
    strata::poly::Qwen35::Block& b_;
    pregate::Call binding_;
    float* output_;
    hipStream_t stream_;
    State state_=State::fresh;
    PreGate kept_{};
    bool staged_=false, use_candidate_=false, retired_proved_=false;
    std::vector<float> stock_readback_, shadow_readback_;
    float* shadow_=nullptr;
    hipEvent_t retired_=nullptr;
};
}
