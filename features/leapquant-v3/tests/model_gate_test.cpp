#include "runtime.hpp"
#include "qwen35.hpp"
#include "inkling2.hpp"
#include <herd/patch.hpp>
#include <leapquant/gdn_leap_gpu.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__attribute__((noinline)) static std::size_t recurrent(const strata::poly::Engine& e) {
    return e.recurrent_floats();
}
int main(int argc, char** argv) {
    const bool enabled = std::getenv("HERD_LEAP") != nullptr;
    const int registered = herd::seam_count_for("leapquant-v3");
    const int installed = herd::seams_installed_for("leapquant-v3");
    const auto* allocation = herd::find("leapquant-v3.qwen35_alloc_caches");
    if (installed != registered || (allocation && allocation->installed.load()) != enabled) {
        std::fprintf(stderr, "registered=%d installed=%d\n", registered, installed);
        return 1;
    }
    if (argc > 1 && !std::strcmp(argv[1], "inkling")) {
        strata::poly::Inkling2 e;
        return recurrent(e) != 0;
    }
    strata::poly::Qwen35 e;
    e.s_dim_ = 128;
    e.v_heads_ = 2;
    e.conv_dim_ = 256;
    e.n_gdn_ = 2;
    const std::size_t expected = 2 * (3 * 256 + 2 * (enabled ?
        herd::leapquant::kPackedHeadFloats : 128 * 128));
    const auto got = recurrent(e);
    if (got != expected) { std::fprintf(stderr, "recurrent=%zu expected=%zu\n", got, expected); return 1; }
    std::printf("PASS: Qwen35 recurrent state %zu, registered seams %d\n", got, registered);
    return 0;
}
