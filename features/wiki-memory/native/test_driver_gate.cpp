#include "driver_gate.hpp"

#include <cassert>
#include <cmath>

int main() {
    // Fixture IDs: ordinary text, canonical opener, external name,
    // a maintenance name, subsequent unconstrained arguments, empty token.
    const float logits[] = {7, 4, 99, 2, 8, 14};
    herd::wiki::DriverGate disabled(false, 6);
    assert(disabled.mask(logits) == logits);
    herd::wiki::DriverGate live(true, 6);
    assert(live.mask(logits) == logits);
    live.observe(0);
    live.observe(1);
    const auto* masked = live.mask(logits);
    for (int i = 0; i < 6; ++i) {
        if (i == 3) assert(masked[i] == logits[i]);
        else assert(std::isinf(masked[i]) && masked[i] < 0);
    }
    assert(live.masked_steps() == 1);
    live.observe(3);
    assert(live.mask(logits) == logits);
    live.observe(4);
    herd::wiki::DriverGate eos(true, 6, {5});
    assert(std::isinf(eos.mask(logits)[5]));
    assert(eos.mask(logits)[0] == logits[0]);
    eos.observe(1);
    eos.observe(3);
    assert(std::isinf(eos.mask(logits)[5])); // name closed; actual call still unfinished
}
