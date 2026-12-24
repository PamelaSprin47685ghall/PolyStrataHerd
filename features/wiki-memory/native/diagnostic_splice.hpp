#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Diagnostic-only bridge between the private CLI and the Qwen4 state
// deserializer. Active only while loading the edited branch's state.
namespace herd_wiki_diagnostic {
inline thread_local const std::vector<std::uint8_t>* tail = nullptr;
inline thread_local bool tail_was_used = false;

class TailScope {
public:
    explicit TailScope(const std::vector<std::uint8_t>& rows) {
        if (tail) throw std::logic_error("nested Wiki diagnostic tail injection");
        tail = &rows;
        tail_was_used = false;
    }
    TailScope(const TailScope&) = delete;
    TailScope& operator=(const TailScope&) = delete;
    void require_used() const {
        if (!tail_was_used) throw std::logic_error("Wiki image requires the native Qwen4 raw-tail hook");
    }
    ~TailScope() { tail = nullptr; }
};
}
