#pragma once

#include <cstdint>

namespace strata::poly { class Engine; }

namespace herd::kv::p1 {
void attest_effective_profile(strata::poly::Engine& engine, int experts);
void attest_pinned_experts(strata::poly::Engine& engine, int experts);
void resident_check(strata::poly::Engine& engine, std::int64_t expected);
void resident_reset(strata::poly::Engine& engine, std::int64_t previous);
void resident_finish(strata::poly::Engine& engine) noexcept;
}
