// The prefix contract is the only part of the real drafter that can be decided
// without a GPU: whether a provider's rows are a usable context for one block.
// Every refusal names the condition. A zero-row prefix must be refused so a
// sequence without captured history keeps decoding one token at a time.
#include <dflash2/prefix_context.hpp>

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace herd::dflash2;

namespace {
int failures = 0;
void check(const bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

std::vector<int64_t> run(const int64_t first, const int count) {
    std::vector<int64_t> out;
    for (int i = 0; i < count; ++i) out.push_back(first + i);
    return out;
}
}  // namespace

int main() {
    constexpr int taps = 8, hidden = 2048;
    const std::vector<float> features(size_t(4) * taps * hidden, 0.5f);
    std::string why;

    // A usable prefix ends at the predecessor with no gaps. Missing captured
    // rows must not start an expensive proposal without target context.
    {
        PrefixContext empty;
        check(!usable_prefix(empty, 1, taps, hidden, &why), "zero-row prefix falls back to ordinary decoding");
        check(!why.empty(), "missing captured history has a reason");
    }
    {
        const auto positions = run(97, 3);
        PrefixContext p{features.data(), positions.data(), 3, taps, hidden};
        check(usable_prefix(p, 100, taps, hidden, &why), "contiguous suffix ending at 99 is usable");
        check(why.empty(), "a usable prefix sets no reason");
    }
    // Rows that reach the block itself duplicate the anchor's position.
    {
        const auto positions = run(98, 3);  // 98,99,100
        PrefixContext p{features.data(), positions.data(), 3, taps, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "prefix ending at the block's own position is refused");
    }
    // One position missing is the case a sliding-window store produces when its
    // ring wraps and the caller forgets to copy the committed rows.
    {
        std::vector<int64_t> positions{96, 97, 99};
        PrefixContext p{features.data(), positions.data(), 3, taps, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "a gap in the prefix is refused");
    }
    // Out-of-order and negative positions are refused rather than sorted.
    {
        std::vector<int64_t> positions{97, 99, 98};
        PrefixContext p{features.data(), positions.data(), 3, taps, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "out-of-order positions are refused");
    }
    {
        std::vector<int64_t> positions{-1, 98, 99};
        PrefixContext p{features.data(), positions.data(), 3, taps, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "negative positions are refused");
    }
    // A malformed position may not overflow the predecessor check.
    {
        std::vector<int64_t> positions{std::numeric_limits<int64_t>::max(), 0};
        PrefixContext p{features.data(), positions.data(), 2, taps, hidden};
        check(!usable_prefix(p, 1, taps, hidden, &why), "overflowing predecessor is refused");
    }
    // Rows without storage, and a block with no predecessor, are refused.
    {
        PrefixContext p{nullptr, nullptr, 2, taps, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "rows without storage are refused");
    }
    {
        const auto positions = run(0, 1);
        PrefixContext p{features.data(), positions.data(), 1, taps, hidden};
        check(!usable_prefix(p, 0, taps, hidden, &why), "a block at position 0 has no predecessor");
    }
    // A provider that laid the rows out with another tap count would be read
    // with the model's stride, so the columns shift and the last rows run past
    // the buffer. Only the declared layout can catch that, so it is checked.
    {
        const auto positions = run(97, 3);
        PrefixContext p{features.data(), positions.data(), 3, taps + 1, hidden};
        check(!usable_prefix(p, 100, taps, hidden, &why), "a prefix with another tap count is refused");
        check(!why.empty(), "a refusal names its condition");
        PrefixContext q{features.data(), positions.data(), 3, taps, hidden / 2};
        check(!usable_prefix(q, 100, taps, hidden, &why), "a prefix with another width is refused");
    }
    // An accepted view clears an earlier refusal: a caller that reuses one
    // buffer for the reason must not report a stale condition.
    {
        PrefixContext bad{features.data(), nullptr, 3, taps, hidden};
        check(!usable_prefix(bad, 100, taps, hidden, &why), "missing storage is refused");
        const auto positions = run(97, 3);
        PrefixContext good{features.data(), positions.data(), 3, taps, hidden};
        check(usable_prefix(good, 100, taps, hidden, &why), "a contiguous prefix stays usable after a refusal");
        check(why.empty(), "the accepted view leaves no reason");
    }

    // A malformed model width cannot index any row.
    {
        PrefixContext empty;
        check(!usable_prefix(empty, 10, 0, hidden, &why), "zero taps is refused");
        check(!usable_prefix(empty, 10, taps, 0, &why), "zero hidden width is refused");
    }

    // One anchor plus one row per guess, and the selector's own 2..8 limit.
    check(block_rows_for_guesses(1) == 2, "one guess needs two rows");
    check(block_rows_for_guesses(7) == 8, "seven guesses need eight rows");
    for (const int bad : {0, 8, -1}) {
        bool threw = false;
        try {
            (void)block_rows_for_guesses(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "an out-of-range guess count throws");
    }

    if (failures != 0) {
        std::fprintf(stderr, "prefix_context_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("prefix_context_test: PASS\n");
    return 0;
}
