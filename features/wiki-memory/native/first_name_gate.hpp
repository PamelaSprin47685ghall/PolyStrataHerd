#ifndef HERD_WIKI_FIRST_NAME_GATE_HPP
#define HERD_WIKI_FIRST_NAME_GATE_HPP

#include <array>
#include <cstddef>
#include <string_view>

namespace herd::wiki {

// Canonical Qwen4 XML only. Transport recovery for malformed markup stays
// outside the sampler and must not expose any pre-maintenance external call.
class FirstNameGate {
    static constexpr std::string_view call = "<tool_call>";
    static constexpr std::string_view end_call = "</tool_call>";
    static constexpr std::string_view function = "<function=";
    static constexpr std::array<std::string_view, 4> names{
        "wiki__keep", "wiki__create", "wiki__replace", "wiki__delete",
    };

    enum class Phase { text, between, function_open, name, done };
    Phase phase_ = Phase::text;
    std::size_t offset_ = 0;
    std::size_t close_offset_ = 0;
    bool closed_ = false;
    unsigned choices_ = (1u << names.size()) - 1;

    static constexpr bool space(unsigned char ch) {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
    }

    bool accept_byte(unsigned char ch) {
        switch (phase_) {
        case Phase::done:
            if (!closed_) {
                if (ch == end_call[close_offset_]) {
                    if (++close_offset_ == end_call.size()) closed_ = true;
                } else {
                    close_offset_ = ch == '<' ? 1 : 0;
                }
            }
            return true;
        case Phase::text:
            if (ch == call[offset_]) {
                if (++offset_ == call.size()) {
                    phase_ = Phase::between;
                    offset_ = 0;
                }
            } else {
                // The opener has no internal '<'; its only possible
                // proper prefix that is also a suffix begins at this byte.
                offset_ = ch == '<' ? 1 : 0;
            }
            return true;
        case Phase::between:
            if (space(ch)) return true;
            if (ch == function.front()) {
                offset_ = 1;
                phase_ = Phase::function_open;
                return true;
            }
            phase_ = Phase::text;
            offset_ = 0;
            return accept_byte(ch);
        case Phase::function_open:
            if (ch == function[offset_]) {
                if (++offset_ == function.size()) {
                    phase_ = Phase::name;
                    offset_ = 0;
                }
                return true;
            }
            phase_ = Phase::text;
            // Last matched character wasn't '<' except at offset 1. In
            // that case the input may have started a new tool opener.
            offset_ = offset_ == 1 ? 1 : 0;
            return accept_byte(ch);
        case Phase::name:
            if (ch == '>') {
                for (std::size_t i = 0; i < names.size(); ++i) {
                    if ((choices_ & (1u << i)) && offset_ == names[i].size()) {
                        phase_ = Phase::done;
                        return true;
                    }
                }
                return false;
            }
            unsigned next = 0;
            for (std::size_t i = 0; i < names.size(); ++i) {
                if ((choices_ & (1u << i)) && offset_ < names[i].size()
                    && ch == names[i][offset_]) next |= 1u << i;
            }
            if (!next) return false;
            choices_ = next;
            ++offset_;
            return true;
        }
        return false;
    }

public:
    bool text_boundary() const { return phase_ == Phase::text && offset_ == 0; }
    bool complete() const { return phase_ == Phase::done; }
    bool tool_closed() const { return closed_; }
    bool in_name() const { return phase_ == Phase::name; }

    bool advance(std::string_view bytes) {
        FirstNameGate candidate = *this;
        for (const unsigned char ch : bytes) {
            if (!candidate.accept_byte(ch)) return false;
        }
        *this = candidate;
        return true;
    }

    bool allows(std::string_view bytes) const {
        FirstNameGate candidate = *this;
        return candidate.advance(bytes);
    }
};

}  // namespace herd::wiki

#endif
