#include <dflash2/sampling_rows.hpp>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace herd::dflash2;
int main() {
    auto rows = sampling_rows(3, {{4, 9, 100, 1, 2}, {2, 7, 8, 0, 1}});
    assert(rows[0].sequence == 2 && rows[0].epoch == 7 && rows[0].position == 8);
    assert(rows[1].sequence == 4 && rows[1].epoch == 9 && rows[1].position == 100);
    assert(rows[2].sequence == 4 && rows[2].position == 101);
    assert(sampling_rows(0, {}).empty());
    auto fails = [](int n, std::vector<SamplingSpan> s) {
        try { sampling_rows(n, s); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    assert(fails(3, {{1, 1, 0, 0, 2}, {2, 1, 0, 1, 2}}));
    assert(fails(3, {{1, 1, 0, 0, 2}}));
    assert(fails(2, {{1, 1, 0, 0, 1}, {1, 2, 9, 1, 1}}));
    assert(fails(1, {{1, 1, -1, 0, 1}}));
    assert(fails(2, {{1, 1, std::numeric_limits<int64_t>::max(), 0, 2}}));
    assert(fails(1, {{1, 1, 0, 1, 1}}));
}
