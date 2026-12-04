#include "../src/history.hpp"
#include <array>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    constexpr std::size_t limit = 32768;
    for (int lookup : {3, 5}) {
        herd::batch_copy::History small(lookup, 64, limit);
        strata::spec::SuffixDrafter full(lookup, 64, limit);
        std::mt19937 rng(173);
        for (int epoch = 0; epoch < 3; ++epoch) {
            if (epoch) { small.reset(); full.reset(); }
            std::vector<int32_t> tokens;
            for (int i = 0; i < 12000; ++i) {
                // Long repetitions, overlapping matches and random tokens.
                tokens.push_back(epoch == 0 ? i % 19 : epoch == 1 ? int(rng() % 80) : (i / 9) % 7);
                small.append(&tokens.back(), 1);
                full.append(&tokens.back(), 1);
                if (i % 7 != 0) continue;
                const int32_t extra = i % 3 ? tokens[rng() % tokens.size()] : int(rng() % 80);
                std::array<int32_t, 7> a{}, b{};
                const int na = small.propose_after(&extra, 1, 7, a.data());
                const int nb = full.propose_after(&extra, 1, 7, b.data());
                if (na != nb || a != b || small.size() != full.size()) std::abort();
            }
        }
        // Initial bulk prompt and empty-history proposal take the same paths as serving.
        herd::batch_copy::History bulk(lookup, 64, limit);
        std::array<int32_t, 7> out{};
        int32_t anchor = 3;
        if (bulk.propose_after(&anchor, 1, 7, out.data()) != 0) std::abort();
        std::vector<int32_t> prompt(16000);
        for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = int(i % 23);
        full.reset(); bulk.append(prompt.data(), prompt.size()); full.append(prompt.data(), prompt.size());
        std::array<int32_t, 7> a{}, b{};
        int na = bulk.propose_after(&anchor, 1, 7, a.data());
        int nb = full.propose_after(&anchor, 1, 7, b.data());
        if (na != nb || a != b) std::abort();
    }
}
