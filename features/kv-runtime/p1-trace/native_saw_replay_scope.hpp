#pragma once
#include "native_saw_capture.hpp"

namespace herd::kv::p1 {
enum class SawReplayPhase { prefill, prompt_last, forced };

struct SawReplayTargets {
    const void* native_attention;
    const void* native_store;
};

// Pure preflight. selected is the entire actual resolved hook ownership
// list before installing SAW. This function installs nothing and reserves
// nothing; a future registrar must serialize it with its install step.
inline bool exclusive_saw_targets(SawReplayTargets want, const void* const* selected,
                                  std::size_t n) noexcept {
    if (!want.native_attention || !want.native_store ||
        want.native_attention==want.native_store || (n && !selected)) return false;
    // The first observer profile disallows *any* previously selected
    // hook: even a distinct native entry can change effective behavior.
    return n==0;
}

// Exactly the exposed short engineering fixture; no arbitrary token/replay
// admission. The file-backed entry which resolves/installs targets is absent.
class SawReplayScope final {
public:
    static constexpr std::array<std::int32_t,20> prompt{{
        814,20139,1204,264,42835,20538,4757,10926,8978,73220,18959,13,20052,264,6237,3010,440,4590,5255,13}};
    static constexpr std::array<std::int32_t,32> forced{{
        271,248068,198,8160,579,264,7047,1817,421,11177,310,279,15673,314,42835,20538,
        12052,318,20682,81491,56892,8,321,279,6237,3010,25,271,16,13,220,2972}};

    bool admit(SawReplayPhase phase,std::int64_t pos,const std::int32_t* ids,int n,bool logits) const noexcept {
        if (!ids || pos<0 || static_cast<std::uint64_t>(pos)!=next_) return false;
        if (!next_) return phase==SawReplayPhase::prefill && !logits &&
            n==19 && std::equal(prompt.data(),prompt.data()+19,ids);
        if (next_==19) return phase==SawReplayPhase::prompt_last && logits && n==1 && ids[0]==prompt[19];
        if (next_<prompt.size()+forced.size())
            return phase==SawReplayPhase::forced && logits && n==1 && ids[0]==forced[next_-prompt.size()];
        return false;
    }

    // Native observer calls this only after approved eval and exact shadow
    // commit. Independently reject wrong/partial position and overshoot.
    bool accept(std::uint64_t endpoint) noexcept {
        const auto expected=next_ ? next_+1 : 19;
        if (endpoint!=expected || endpoint>prompt.size()+forced.size()) return false;
        next_=endpoint;
        return true;
    }

    std::uint64_t next() const noexcept { return next_; }
private:
    std::uint64_t next_=0;
};
} // namespace herd::kv::p1
