#pragma once

#include "p19_canonical_finish.hpp"
#include "qwen35_p19_observation.hpp"
#include <span>

namespace herd::leapquant::sage::probe {

// Dedicated isolated experiment. External launcher pins the complete
// native/codec/math capsules and remains exclusive until actual exit.
class P19CodecActivation final {
public:
    struct Controls {
        std::span<const float> native, decoded_matrix;
        std::span<const double> predicted_row;
        std::int32_t token;
    };
    struct Receipt {
        std::vector<float> canonical_past,canonical_matrix,active_row;
        std::array<std::uintptr_t,3> events{};
    };
    static Receipt run_once(Qwen35P19Observation::Qwen&, const Controls&);
};

} // namespace herd::leapquant::sage::probe
