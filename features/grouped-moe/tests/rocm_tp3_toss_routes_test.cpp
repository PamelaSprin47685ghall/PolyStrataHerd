// Pure host: check every compiled owner bit and construct only representative frames.
#include "rocm_tp3_toss_fixture.hpp"
#ifdef TEST_RECORDED
#include <rocm_tp3_toss_masks.inc>
#endif
#include <cstdio>

namespace {
using namespace tp3_toss::fixture;

void exercise(const unsigned char *mask, int seed) {
    static Frame f;
    for (int rank = 0; rank < cards; ++rank) {
        prepare_masked(f, rank, seed, mask);
        f.input.check();
        f.output.check();
        const auto &x = f.input.value;
        for (int row = 0; row < rows; ++row) {
            require(rank == 2 ? std::isnan(x.sg[row]) : std::isfinite(x.sg[row]), "shared gate ownership");
            bool used_ids[256]{};
            for (int i = 0; i < dim; ++i) {
                float v = x.fo[row * dim + i];
                require(rank == 2 ? std::isnan(v) : std::isfinite(v), "shared output ownership");
            }
            for (int k = 0; k < used; ++k) {
                const int idx = row * used + k;
                const bool own = (mask[row * cards + rank] >> k) & 1;
                require((x.ids[idx] >= 0) == own, "compacted or permuted expert");
                if (own) {
                    int id = x.ids[idx];
                    require(id < 256 && id % cards == (rank + 1) % cards && !used_ids[id], "invalid synthetic ID");
                    used_ids[id] = true;
                }
                const float weight = x.weights[idx];
                require(own ? std::isfinite(weight) && weight > 0 : weight == 0, "wrong slot weight");
                for (int i = 0; i < dim; ++i) {
                    const float v = x.d[idx * dim + i];
                    require(own ? std::isfinite(v) : std::isnan(v), "wrong masked projection");
                }
            }
        }
    }
}
void reject(const unsigned char *mask) {
    static Frame f;
    try {
        prepare_masked(f, 0, 0, mask);
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("invalid mask accepted");
}
} // namespace

int main() {
    reject(nullptr);
    // Test the last bit of the last row, including a conflict on two
    // other ranks. A rank-local check cannot catch either defect.
    unsigned char bad[12] = {255,0,0, 255,0,0, 255,0,0, 0,127,0};
    reject(bad);
    bad[10] = 255;
    bad[11] = 128;
    reject(bad);
    // Rotate an empty slot and sole ownership of a row.
    for (int rank = 0; rank < cards; ++rank) {
        unsigned char mask[12]{};
        for (int row = 0; row < rows; ++row)
            for (int k = 0; k < used; ++k) {
                const int owner = row < 2 ? rank : (rank + row + k) % cards;
                mask[row * cards + owner] |= 1u << k;
            }
        exercise(mask, rank);
    }
#ifdef TEST_RECORDED
    static_assert(TP3_TOSS_RECORDED == 1);
    using tp3_toss::recorded_masks;
    static_assert(sizeof(recorded_masks) == 334 * 38 * 12);
    bool seen[cards][9]{};
    for (int seed = 0; seed < 334 * 38; ++seed) {
        const auto *mask = recorded_masks + seed * 12;
        const int beat = seed / 38;
        bool sample = (beat == 0 || beat == 18 || beat == 19 || beat == 333) && (seed % 38 == 0 || seed % 38 == 37);
        for (int j = 0; j < 12; ++j) {
            require(std::getchar() == mask[j], "compiled mask differs from independent record");
            auto &known = seen[j % cards][std::popcount(mask[j])];
            if (!known) sample = known = true;
        }
        if (sample) exercise(mask, seed);
    }
    require(std::getchar() == EOF && !std::ferror(stdin), "extra or incomplete input");
#endif
}
