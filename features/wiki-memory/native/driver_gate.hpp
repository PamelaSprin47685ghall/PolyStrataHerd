#ifndef HERD_WIKI_DRIVER_GATE_HPP
#define HERD_WIKI_DRIVER_GATE_HPP

#include "first_name_gate.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace herd::wiki {

inline const std::vector<std::string>& vocabulary() {
    static const auto decoded = [] {
        const auto* path = std::getenv("HERD_WIKI_TOKEN_BYTES");
        if (!path) throw std::runtime_error("wiki name gate has no native vocabulary table");
        std::ifstream input(path);
        if (!input) throw std::runtime_error("wiki name gate cannot read its vocabulary table");
        const auto digit = [](char ch) -> unsigned {
            if ('0' <= ch && ch <= '9') return static_cast<unsigned>(ch - '0');
            if ('a' <= ch && ch <= 'f') return static_cast<unsigned>(ch - 'a' + 10);
            throw std::runtime_error("wiki name gate has an invalid vocabulary table");
        };
        std::vector<std::string> tokens;
        std::string hex;
        while (std::getline(input, hex)) {
            if (hex.size() % 2 || hex.size() > 8192 || tokens.size() >= 1u << 20)
                throw std::runtime_error("wiki name gate vocabulary exceeds format bounds");
            std::string bytes;
            bytes.reserve(hex.size() / 2);
            for (std::size_t i = 0; i < hex.size(); i += 2)
                bytes.push_back(static_cast<char>((digit(hex[i]) << 4) | digit(hex[i + 1])));
            tokens.push_back(std::move(bytes));
        }
        if (!input.eof() || tokens.empty()) throw std::runtime_error("wiki name gate vocabulary is incomplete");
        return tokens;
    }();
    return decoded;
}

class DriverGate {
    FirstNameGate gate_;
    const std::vector<std::string>* vocab_ = nullptr;
    std::vector<float> logits_;
    std::vector<int32_t> stops_;
    bool text_can_mask_ = false;
    std::size_t masked_steps_ = 0;
public:
    DriverGate(bool enabled, int n, const std::vector<int32_t>& stops = {}) {
        if (enabled) {
            vocab_ = &vocabulary();
            if (n <= 0 || vocab_->size() != static_cast<std::size_t>(n))
                throw std::runtime_error("wiki name gate vocabulary size does not match model");
            for (int32_t stop : stops) {
                if (stop < 0 || stop >= n)
                    throw std::runtime_error("wiki name gate has an invalid native stop id");
                stops_.push_back(stop);
            }
            for (const auto& token : *vocab_) {
                if (!gate_.allows(token)) {
                    text_can_mask_ = true;
                    break;
                }
            }
        }
    }

    const float* mask(const float* orig) {
        if (!vocab_ || gate_.tool_closed()) return orig;
        if (gate_.complete() || (gate_.text_boundary() && !text_can_mask_)) {
            if (stops_.empty()) return orig;
            logits_.assign(orig, orig + vocab_->size());
            for (const auto id : stops_) logits_[id] = -std::numeric_limits<float>::infinity();
            return logits_.data();
        }
        logits_.clear();
        std::size_t good = 0;
        for (std::size_t i = 0; i < vocab_->size(); ++i) {
            const auto& token = (*vocab_)[i];
            // Empty tokens are harmless in prose but must not stall a name.
            const bool stop = std::find(stops_.begin(), stops_.end(), static_cast<int32_t>(i)) != stops_.end();
            if (!stop && !(gate_.in_name() && token.empty()) && gate_.allows(token)) {
                if (!logits_.empty()) logits_.push_back(orig[i]);
                if (std::isfinite(orig[i])) ++good;
            } else {
                if (logits_.empty()) logits_.assign(orig, orig + i);
                logits_.push_back(-std::numeric_limits<float>::infinity());
            }
        }
        if (logits_.empty()) return orig;
        if (!good) throw std::runtime_error("wiki name gate has no legal finite candidate");
        ++masked_steps_;
        return logits_.data();
    }

    void observe(int token) {
        if (!vocab_ || gate_.tool_closed()) return;
        if (std::find(stops_.begin(), stops_.end(), token) != stops_.end())
            throw std::runtime_error("wiki name gate: sampled a premature EOS");
        const auto& bytes = vocab_->at(static_cast<std::size_t>(token));
        if ((gate_.in_name() && bytes.empty()) || !gate_.advance(bytes))
            throw std::runtime_error("wiki name gate: sampled a rejected token");
    }

    std::size_t masked_steps() const { return masked_steps_; }
};

}  // namespace herd::wiki
#endif
