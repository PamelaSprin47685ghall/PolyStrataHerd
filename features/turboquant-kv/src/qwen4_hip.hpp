#pragma once

#include <cstdint>
#include <vector>

#include "engine.hpp"

namespace strata::poly {
class Qwen4;
}

namespace herd::turbo_kv::qwen4_hip {

enum class Mode { kUnset, kTurbo3V, kTurbo4K3V, kSaw4K4V };

struct Config {
    Mode mode = Mode::kUnset;
    bool bfla = false;
    bool hachi = false;
    bool fp16_kv = false;
};

int register_seams(Config cfg);
void on_reset(strata::poly::Engine* e);
void on_copy_seq(strata::poly::Engine* e, int from, int to);
void on_vmm_swap(strata::poly::Engine* e);
void on_trim_kv(strata::poly::Engine* e, int64_t end);
bool multi_draft_active(const strata::poly::Engine& e);
void prepare_hachi_batch_step(strata::poly::Engine& e, const int* slots, int count, std::uint32_t offers_packed);
bool plan_batch_graph(strata::poly::Qwen4& e, const strata::poly::Engine::Row* rows,
                      int count, int slots, std::vector<int>& key);
void clear_batch_graph();

}  // namespace herd::turbo_kv::qwen4_hip
