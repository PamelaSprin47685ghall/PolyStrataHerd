#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly { class Engine; }

namespace herd::batch_copy {

bool generic_decode(const strata::poly::Engine& e);
bool co_read_on_device(const strata::poly::Engine& e);
bool lean_decode_eligible(const strata::poly::Engine& e);
bool lean_decode(const strata::poly::Engine& e);
bool multi_decode(const strata::poly::Engine& e);
int cohort_capacity(const strata::poly::Engine& e);
bool in_cohort(const strata::poly::Engine& e);
std::size_t verifier_bytes(const strata::poly::Engine& e);
std::size_t verifier_positions(const strata::poly::Engine& e);
void cohort_step(strata::poly::Engine& e, const int* seqs, const int32_t* tokens,
                 int n, const int32_t* guesses, const int* counts, bool picks);
void cohort_keep(strata::poly::Engine& e, const int* seqs, const int32_t* guesses,
                 const int* counts, int n, const int* kept);

} // namespace herd::batch_copy
