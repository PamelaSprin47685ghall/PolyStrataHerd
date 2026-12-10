#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Diagnostic-only bridge between the private CLI and the Qwen4 state
// deserializer. Active only while loading the edited branch's state.
namespace herd_wiki_diagnostic {
inline thread_local const std::vector<std::uint8_t>* tail = nullptr;

class TailScope {
public:
    explicit TailScope(const std::vector<std::uint8_t>& rows) {
        if (tail) throw std::logic_error("nested Wiki diagnostic tail injection");
        tail = &rows;
    }
    TailScope(const TailScope&) = delete;
    TailScope& operator=(const TailScope&) = delete;
    ~TailScope() { tail = nullptr; }
};
}
