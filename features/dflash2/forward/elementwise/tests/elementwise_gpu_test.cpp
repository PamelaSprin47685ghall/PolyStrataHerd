#include <dflash2/elementwise_gpu.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("FAIL: " + why);
}

float* upload(const std::vector<float>& host) {
    float* d = nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&d), host.size() * sizeof(float)), "malloc");
    check(hipMemcpy(d, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice), "upload");
    return d;
}

std::vector<float> download(const float* d, std::size_t n) {
    std::vector<float> host(n);
    check(hipMemcpy(host.data(), d, n * sizeof(float), hipMemcpyDeviceToHost), "download");
    return host;
}

void cpu_rms(std::vector<float>& x, int rows, int heads, int dim, const std::vector<float>& w,
             float eps) {
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            float* p = x.data() + (std::size_t(r) * heads + h) * dim;
            double sq = 0.0;
            for (int i = 0; i < dim; ++i) sq += double(p[i]) * p[i];
            const double var = sq / dim;
            const double scale = var + eps > 0.0 ? 1.0 / std::sqrt(var + eps) : 0.0;
            for (int i = 0; i < dim; ++i) p[i] = float(double(p[i]) * scale * w[i]);
        }
}

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

void test_rms() {
    const int rows = 3, heads = 2, dim = 128;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> x(std::size_t(rows) * heads * dim), w(dim);
    for (auto& v : x) v = nd(rng);
    for (auto& v : w) v = 0.5f + std::fabs(nd(rng));
    auto expected = x;
    cpu_rms(expected, rows, heads, dim, w, 1e-6f);
    float* dx = upload(x);
    float* dw = upload(w);
    herd::dflash2::gpu::rms_norm_heads(dx, rows, heads, dim, dw, 1e-6f, nullptr);
    check(hipDeviceSynchronize(), "sync");
    const auto got = download(dx, x.size());
    require(max_diff(got, expected) < 2e-5, "rms_norm_heads mismatch");
    // Zero row: variance 0, scale 0, output must be zero rather than NaN.
    std::vector<float> z(std::size_t(dim), 0.0f);
    float* dz = upload(z);
    herd::dflash2::gpu::rms_norm_heads(dz, 1, 1, dim, dw, 1e-6f, nullptr);
    check(hipDeviceSynchronize(), "sync");
    for (float v : download(dz, z.size())) require(v == 0.0f, "zero row must stay zero");
    check(hipFree(dx), "free"); check(hipFree(dw), "free"); check(hipFree(dz), "free");
}

void test_swiglu_and_add() {
    const std::size_t n = 1000;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> g(n), u(n), d(n), s(n);
    for (std::size_t i = 0; i < n; ++i) { g[i] = nd(rng); u[i] = nd(rng); d[i] = nd(rng); s[i] = nd(rng); }
    auto eg = g, ed = d;
    for (std::size_t i = 0; i < n; ++i) eg[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    for (std::size_t i = 0; i < n; ++i) ed[i] += s[i];
    float* dg = upload(g); float* du = upload(u); float* dd = upload(d); float* ds = upload(s);
    herd::dflash2::gpu::swiglu(dg, du, n, nullptr);
    herd::dflash2::gpu::add_inplace(dd, ds, n, nullptr);
    check(hipDeviceSynchronize(), "sync");
    require(max_diff(download(dg, n), eg) < 1e-5, "swiglu mismatch");
    require(max_diff(download(dd, n), ed) < 1e-6, "add mismatch");
    for (float* p : {dg, du, dd, ds}) check(hipFree(p), "free");
}

void test_refusals() {
    bool threw = false;
    try { herd::dflash2::gpu::rms_norm_heads(nullptr, 1, 1, 8, nullptr, 1e-6f, nullptr); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw, "rms_norm_heads must refuse null x");
    threw = false;
    try { herd::dflash2::gpu::swiglu(nullptr, nullptr, 4, nullptr); }
    catch (const std::invalid_argument&) { threw = true; }
    require(threw, "swiglu must refuse null operands");
}

}  // namespace

int main() {
    try {
        test_rms();
        test_swiglu_and_add();
        test_refusals();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("dflash2 elementwise gpu: ok\n");
    return 0;
}
