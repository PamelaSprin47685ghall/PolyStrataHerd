#include "../src/policy.hpp"

#include <cstdlib>

using namespace herd::batch_copy;

namespace {
void require(bool ok) { if (!ok) std::abort(); }
}

int main() {
    require(width(3, 8) == 3 && width(3, 2) == 1 && width(0, 8) == 0 && width(3, 1) == 0);
    Proposal a{{11, 12, 13}, 0, 3}, b{{21, 22, 23}, 0, 3}, c{{31}, 0, 1};
    require(a.check(11) && a.check(12) && a.pending() && a.front() == 13);
    require(b.check(21) && !b.check(99) && !b.pending());
    require(!c.check(99) && !c.pending());
    require(a.check(13) && !a.pending());

    // Different slots in one round can straddle the trained YaRN range.
    // The slot just short of the room edge can pair; another slot's boundary
    // must not suppress or widen it. The serving limit is independently hard.
    constexpr std::size_t trained = 262144, served = 524288;
    require(pair_fits(trained - 2, served));
    require(!pair_fits(trained - 1, served));
    require(pair_fits(trained, served) && !pair_fits(trained, trained));
    require(pair_fits(served - 2, served));
    require(!pair_fits(served - 1, served) && !pair_fits(served, served));
}
