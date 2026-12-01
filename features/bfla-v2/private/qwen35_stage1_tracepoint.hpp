#pragma once

// Private pinned adapter: compile only with -fno-access-control against
// d62dfacbe. No static registration or hook installation in this unit.
#include "bfla_v2/stage1_shadow.hpp"
#include <qwen35.hpp>

namespace herd::bfla_v2::stage1 {
class Qwen35Tracepoint final {
public:
    using Qwen = strata::poly::Qwen35;
    using Block = Qwen::Block;
    using NativeAttention = void (*)(Qwen*, Block&, int, std::int64_t, int);
    using NativeStore = void (*)(Qwen*, Block&, std::int64_t, int);

    Qwen35Tracepoint(Qwen&, int experts, NativeAttention, NativeStore);
    ~Qwen35Tracepoint();
    Qwen35Tracepoint(const Qwen35Tracepoint&) = delete;
    Qwen35Tracepoint& operator=(const Qwen35Tracepoint&) = delete;
    void eval(Phase, const std::int32_t* tokens, int n, bool logits);
    void attend(Qwen*, Block&, int layer, std::int64_t pos, int n);
    void store(Qwen*, Block&, std::int64_t pos, int n);
    auto full_block_snapshot(int layer) const {
        if (invalid_) throw std::logic_error("BFLA Stage1 observer invalidated");
        return shadow_.blocks(layer);
    }
private:
    void check_runtime();
    Qwen& engine_;
    const int experts_;
    const NativeAttention native_attend_;
    const NativeStore native_store_;
    Shadow shadow_;
    void* const stream_;
    int device_ = -1;
    float* capture_ = nullptr;
    bool capture_pending_ = false;
    bool invalid_ = false;
};
}  // namespace herd::bfla_v2::stage1
