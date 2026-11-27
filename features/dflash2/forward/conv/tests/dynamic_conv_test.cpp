#include <dflash2/dynamic_conv.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}
template <class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}
}

int main() {
    try {
        // width 4, group size 2, kernel 2: per-row and per-group
        // dynamic weights differ. A second row must use the preceding row,
        // not its own input or a previous invocation's tail.
        const float x[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        const float base[] = {1, 2, 3, 4, 10, 20, 30, 40};
        const float dyn[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        float out[12] = {};
        herd::dflash2::grouped_dynamic_conv(x, dyn, base, out, 3, 4, 2, 2);
        const float expected[] = {1,4,12,20, 41,88,167,260, 181,280,419,564};
        for (int i = 0; i < 12; ++i) check(std::fabs(out[i] - expected[i]) < 1e-5f, "convolution result");
        float again[4] = {};
        herd::dflash2::grouped_dynamic_conv(x + 8, dyn + 8, base, again, 1, 4, 2, 2);
        check(again[0] == 81 && again[1] == 100 && again[2] == 132 && again[3] == 156,
              "independent block zero padding");
        rejects([&] { herd::dflash2::grouped_dynamic_conv(x, dyn, base, out, 1, 4, 3, 2); });
        rejects([&] { herd::dflash2::grouped_dynamic_conv(x, dyn, base, out, 1, 4, 0, 2); });
        rejects([&] { herd::dflash2::grouped_dynamic_conv(x, dyn, base, const_cast<float*>(x), 3, 4, 2, 2); });
        rejects([&] { herd::dflash2::grouped_dynamic_conv(x, dyn, base, out, std::numeric_limits<std::size_t>::max(), 4, 2, 2); });
        std::puts("DFlash2 dynamic convolution tests passed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
