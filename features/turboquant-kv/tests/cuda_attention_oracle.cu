// Exercise the shared attention bodies with small deterministic CPU oracles.
#define main herd_full_overhaul_main
#include "turbo3_overhaul_test.cpp"
#undef main

int main() {
    std::puts("prefill saw"); std::fflush(stdout);
    check_prefill_saw(32, 0, false, 0);
    std::puts("split saw"); std::fflush(stdout);
    check_split_k_saw(64);
    std::puts("seq saw"); std::fflush(stdout);
    check_seqs_saw(2, {17, 33}, {2, 1});
    std::puts("prefill turbo"); std::fflush(stdout);
    check_prefill(32, 0, false, 0, false);
    check_split_k(23, false);
    check_seqs(2, {17, 33}, {1, 1});
    std::puts("CUDA attention oracle: PASS");
}
