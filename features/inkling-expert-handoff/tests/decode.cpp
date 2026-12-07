#include "cpu_experts.hpp"
#include <strata/quant/types.hpp>
#define GGML_COMMON_DECL_CPP
#include <strata/quant/strata-quant-common.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace poly = strata::poly;
using strata::quant::Type;
namespace herd::inkling_expert {
decltype(&poly::cpu_experts) decode_for_test();
}

namespace {
struct Matrix {
    std::vector<uint8_t> bytes;
    Matrix(Type type, int k, int n, std::mt19937& rng) {
        const auto* t = strata::quant::type_info(type);
        bytes.resize(strata::quant::row_bytes(int(type), k) * n);
        for (auto& b : bytes) b = uint8_t(rng());
        for (size_t i = 0; i < bytes.size(); i += t->bytes) {
            size_t off = type == Type::IQ3_XXS ? offsetof(block_iq3_xxs, d) :
                         type == Type::Q2_K ? sizeof(block_q2_K) - 2 * sizeof(uint16_t) : 0;
            const uint16_t scale = uint16_t(0x1400 + (rng() & 1023));
            std::memcpy(bytes.data() + i + off, &scale, sizeof(scale));
            if (type == Type::Q2_K) std::memcpy(bytes.data() + i + off + 2, &scale, sizeof(scale));
        }
    }
};

bool parity(const char* label, int k, int h, Type gt, Type ut, Type dt, float limit, float beta,
            bool gelu, int rows, bool handoff) {
    std::mt19937 rng(542);
    Matrix g(gt, k, h, rng), u(ut, k, h, rng), d(dt, h, k, rng);
    Matrix g2(gt, k, h, rng), u2(ut, k, h, rng), d2(dt, h, k, rng);
    std::vector<poly::CpuExpert> experts;
    std::vector<uint8_t> late;
    for (int r = 0; r < rows; ++r) {
        if (r == 1 && rows == 3) continue;  // the GPU owns all picks of this token
        experts.push_back({g.bytes.data(), u.bytes.data(), d.bytes.data(), .25f, r, .9f, 1.1f});
        late.push_back(0);
        experts.push_back({g2.bytes.data(), u2.bytes.data(), d2.bytes.data(), .75f, r, 1.1f, 1.2f});
        late.push_back(1);
    }
    std::vector<float> x(size_t(rows) * k), want(x.size()), got(x.size());
    for (float& v : x) v = (int(rng() % 129) - 64) * 0x1p-7f;
    const int count = int(experts.size());
    const auto decode = herd::inkling_expert::decode_for_test();
    poly::Workers workers(4);
    poly::cpu_experts(workers, experts.data(), count, rows, int(gt), int(ut), int(dt), k, h,
                      x.data(), limit, gelu, want.data(), nullptr, nullptr, nullptr, beta, 2.f);

    std::atomic<int> launched{0};
    std::atomic<bool> ready{false};
    auto ready_gate = g2.bytes;
    if (handoff) std::fill(g2.bytes.begin(), g2.bytes.end(), uint8_t(0));
    const std::function<void()> launch = [&] {
        ++launched;
        std::copy(ready_gate.begin(), ready_gate.end(), g2.bytes.begin());
        ready.store(true, std::memory_order_release);
    };
    const std::function<void(int)> wait = [&](int j) {
        if (!late[j]) std::abort();
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    };
    decode(workers, experts.data(), count, rows, int(gt), int(ut), int(dt), k, h, x.data(), limit,
           gelu, got.data(), handoff ? &launch : nullptr, handoff ? late.data() : nullptr,
           handoff ? &wait : nullptr, beta, 2.f);
    double diff = 0, norm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = double(got[i]) - want[i];
        diff += err * err;
        norm += double(want[i]) * want[i];
    }
    const double rel = std::sqrt(diff / norm);
    const bool empty_row = rows != 3 || std::all_of(got.begin() + k, got.begin() + 2 * k, [](float v) { return v == 0.f; });
    const bool pass = rel <= 2e-6 && empty_row && launched == int(handoff);
    std::printf("%s rows=%d handoff=%d rel_l2=%.9g %s\n", label, rows, handoff, rel, pass ? "PASS" : "FAIL");
    return pass;
}
} // namespace

int main() {
    bool ok = true;
    ok &= parity("Qwen4 IQ3_XXS/IQ3_S", 2048, 512, Type::IQ3_XXS, Type::IQ3_XXS, Type::IQ3_S, 1.25f, 0.f, false, 1, false);
    ok &= parity("Qwen4 IQ2_S/IQ3_XXS", 2048, 512, Type::IQ2_S, Type::IQ2_S, Type::IQ3_XXS, 1.25f, 0.f, false, 3, true);
    ok &= parity("Sage IQ2_S/Q2_K", 2048, 512, Type::IQ2_S, Type::Q2_K, Type::Q2_K, 1.25f, 0.f, false, 3, true);
    ok &= parity("Inkling IQ2_S/Q2_0 SiTU", 2304, 1152, Type::IQ2_S, Type::IQ2_S, Type::Q2_0, 1.25f, 4.f, false, 1, false);
    ok &= parity("Inkling IQ2_S/IQ4_NL SiTU", 2304, 1152, Type::IQ2_S, Type::IQ2_S, Type::IQ4_NL, 1.25f, 4.f, false, 3, true);
    ok &= parity("unsupported activation native fallback", 2048, 512, Type::IQ2_S, Type::IQ2_S, Type::IQ3_S, 1.25f, 0.f, true, 3, true);
    return ok ? 0 : 1;
}
