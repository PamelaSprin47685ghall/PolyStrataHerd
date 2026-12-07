#pragma once

#include <cstdint>

namespace strata::poly {
class Engine;
}

namespace herd::turbo_kv::qwen4_hip {

enum class Mode { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };

struct Config {
    Mode mode = Mode::kUnset;
    bool bfla = false;
    bool hachi = false;
};

int register_seams(Config cfg);
void on_reset(strata::poly::Engine* e);
void on_copy_seq(strata::poly::Engine* e, int from, int to);
void on_trim_kv(strata::poly::Engine* e, int64_t end);

}  // namespace herd::turbo_kv::qwen4_hip
