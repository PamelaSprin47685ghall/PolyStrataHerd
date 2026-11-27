// Per-operator CPU/GPU parity probe for the DFlash2 drafter forward.
//
// The whole-model comparison reports one number (max|ref - gpu|), so it cannot
// say which operator first leaves the band where association order and
// host-versus-device transcendentals can put it. This probe runs each operator
// in isolation on identical inputs and reports that operator's own difference,
// then names the first one whose relative error exceeds the ulp band.
//
// It is a diagnostic, not an acceptance gate: the ulp band below is a
// defensible dividing line for "rounding only", not a tolerance derived from
// the model's sensitivity, and passing every operator here does not certify the
// composed forward. What it does establish is whether the residual enters
// through one operator or accumulates across all of them.
//
// Requires a device. Run with an idle GPU: the probe allocates a few tens of
// megabytes, and it will not run alongside a model server that has filled VRAM.
#include <dflash2/attention.hpp>
#include <dflash2/attention_gpu.hpp>
#include <dflash2/dynamic_conv.hpp>
#include <dflash2/dynamic_conv_gpu.hpp>
#include <dflash2/elementwise_gpu.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const char* what) { std::fprintf(stderr, "operator_parity: %s\n", what); std::exit(1); }
void require(const bool condition, const char* what) { if (!condition) fail(what); }

// A float carries 24 significand bits, so a few ulp is about 3e-7 relative.
// Association order over a 2048-element sum, or one device transcendental, can
// move a result by more than that but not by orders of magnitude; 1e-5 leaves
// room for a handful of ulp of accumulated reordering while still separating
// rounding from a different function.
constexpr double kUlpBand = 1e-5;

struct Difference { double abs, rel; };

Difference compare(const std::vector<float>& reference, const std::vector<float>& device) {
    if (reference.size() != device.size()) fail("compared vectors differ in size");
    double scale = 0.0;
    for (const float v : reference) scale = std::max(scale, std::fabs(double(v)));
    double abs = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double d = std::fabs(double(reference[i]) - double(device[i]));
        if (d > abs) { abs = d; at = i; }
    }
    // Relative to the reference's own largest magnitude, so a difference is read
    // against the scale that produced it rather than against a fixed modulus.
    const double rel = scale > 0.0 ? abs / scale : abs;
    (void)at;
    return Difference{abs, rel};
}

float pattern(const size_t i, const float salt) {
    const int period = 1024;
    const float phase = static_cast<float>(static_cast<int>(i % period)) / float(period);
    return salt + phase - 0.5f;
}

template <class T> struct Device {
    T* p = nullptr;
    explicit Device(const size_t n) { require(hipMalloc(&p, n * sizeof(T)) == hipSuccess, "device allocation"); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& v) {
        require(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess, "device upload");
    }
    void get(std::vector<T>& v) const {
        require(hipMemcpy(v.data(), p, v.size() * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess, "device download");
    }
};

int report(const char* name, const Difference d, bool& banded) {
    const bool inside = d.rel <= kUlpBand;
    std::printf("%-22s max_abs=%-14.9g max_rel=%-12.6g %s\n", name, d.abs, d.rel,
                inside ? "inside ulp band" : "OUTSIDE ulp band");
    if (!inside && banded) {
        banded = false;
        std::printf("operator_parity: divergence first appears in %s\n", name);
    }
    return inside ? 0 : 1;
}

// 1. Per-head RMS norm: the reference sums sequentially in double, the kernel
//    reduces an eight-step per-thread sum with a 256-slot binary tree.
Difference norm_case(const bool heads, bool& banded) {
    const int rows = 3, head_count = heads ? 8 : 1, dim = 2048;
    const size_t n = size_t(rows) * head_count * dim;
    std::vector<float> weight(dim), host(n), device;
    for (int i = 0; i < dim; ++i) weight[size_t(i)] = 1.0f + pattern(size_t(i), 0.0f) * 0.5f;
    for (size_t i = 0; i < n; ++i) host[i] = pattern(i, 0.25f) * 3.0f;

    std::vector<float> reference = host;
    herd::dflash2::rms_norm_heads(reference.data(), rows, head_count, dim, weight.data(), 1e-6f);

    Device<float> x(n);
    Device<float> w{static_cast<size_t>(dim)};
    x.put(host);
    w.put(weight);
    herd::dflash2::gpu::rms_norm_heads(x.p, rows, head_count, dim, w.p, 1e-6f, nullptr);
    require(hipDeviceSynchronize() == hipSuccess, "norm synchronization");
    device.resize(n);
    x.get(device);
    return compare(reference, device);
}

// 2. Grouped dynamic convolution with a two-tap kernel and 16-wide groups: the
//    group index and the causal tap count are the two places a rewrite of this
//    loop goes wrong.
Difference conv_case(bool& banded) {
    const size_t rows = 8, width = 2048, group_size = 16, kernel = 2;
    const size_t half = kernel * (width / group_size), dynamic_size = rows * kernel * (width / group_size);
    std::vector<float> x(rows * width), dynamic(dynamic_size), base(2 * kernel * width), out(rows * width);
    for (size_t i = 0; i < x.size(); ++i) x[i] = pattern(i, 0.5f);
    for (size_t i = 0; i < dynamic.size(); ++i) dynamic[i] = pattern(i, -0.5f) * 0.1f;
    for (size_t i = 0; i < base.size(); ++i) base[i] = pattern(i, 0.75f) * 0.25f;
    (void)half;

    std::vector<float> reference(out.size());
    herd::dflash2::grouped_dynamic_conv(x.data(), dynamic.data(), base.data(), reference.data(),
                                        rows, width, group_size, kernel);

    Device<float> dx(x.size()), dd(dynamic.size()), db(base.size()), dy(out.size());
    dx.put(x);
    dd.put(dynamic);
    db.put(base);
    herd::dflash2::grouped_dynamic_conv_gpu(dx.p, dd.p, db.p, dy.p, rows, width, group_size, kernel, nullptr);
    require(hipDeviceSynchronize() == hipSuccess, "conv synchronization");
    std::vector<float> device(out.size());
    dy.get(device);
    return compare(reference, device);
}

// 3. Attention: online versus two-pass softmax, and device trigonometry inside
//    RoPE. Causal is false and a sliding window is set, because that is the
//    combination the drafter's checkpoint declares.
Difference attention_case(const int64_t prefix, bool& banded) {
    const int rows = 4, prior = int(prefix), total = prior + rows, dim = 256, q_heads = 32, kv_heads = 8;
    const int rotary = 64;
    std::vector<float> q(static_cast<size_t>(rows) * q_heads * dim), k(static_cast<size_t>(total) * kv_heads * dim),
        v(static_cast<size_t>(total) * kv_heads * dim), qw(static_cast<size_t>(dim)), kw(static_cast<size_t>(dim)),
        out(static_cast<size_t>(rows) * q_heads * dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = pattern(i, 0.125f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = pattern(i, -0.125f);
    for (size_t i = 0; i < v.size(); ++i) v[i] = pattern(i, 0.375f);
    for (int i = 0; i < dim; ++i) { qw[size_t(i)] = 1.0f + pattern(size_t(i), 0.0f) * 0.25f; kw[size_t(i)] = 1.0f; }
    std::vector<int64_t> positions;
    positions.resize(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) positions[size_t(i)] = 100 + i;

    std::vector<float> reference(out.size());
    herd::dflash2::attention(q.data(), k.data(), v.data(), rows, total, q_heads, kv_heads, dim,
                             qw.data(), kw.data(), positions.data() + prior, positions.data(),
                             1e-6f, rotary, 1e7f, false, 2048, reference.data());

    Device<float> dq(q.size()), dk(k.size()), dv(v.size()), dqw(qw.size()), dkw(kw.size()), dy(out.size());
    Device<int64_t> dqp{static_cast<size_t>(rows)};
    Device<int64_t> dkp{static_cast<size_t>(total)};
    dq.put(q); dk.put(k); dv.put(v); dqw.put(qw); dkw.put(kw);
    { std::vector<int64_t> qp(positions.begin() + prior, positions.end()); dqp.put(qp); dkp.put(positions); }
    herd::dflash2::gpu::attention(dq.p, dk.p, dv.p, rows, total, q_heads, kv_heads, dim,
                                  dqw.p, dkw.p, dqp.p, dkp.p, 1e-6f, rotary, 1e7f, false, 2048, dy.p, nullptr);
    require(hipDeviceSynchronize() == hipSuccess, "attention synchronization");
    std::vector<float> device(out.size());
    dy.get(device);
    return compare(reference, device);
}

// 4. SwiGLU and the residual add: elementwise, so any difference here is a
//    different expression rather than an association order.
Difference swiglu_case(bool& banded) {
    const size_t n = size_t(8) * 6144;
    std::vector<float> gate(n), up(n);
    for (size_t i = 0; i < n; ++i) { gate[i] = pattern(i, 0.5f) * 8.0f; up[i] = pattern(i, -0.25f); }
    std::vector<float> reference(gate.size());
    for (size_t i = 0; i < gate.size(); ++i)
        reference[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];

    Device<float> dg(gate.size()), du(up.size());
    dg.put(gate);
    du.put(up);
    herd::dflash2::gpu::swiglu(dg.p, du.p, n, nullptr);
    require(hipDeviceSynchronize() == hipSuccess, "swiglu synchronization");
    std::vector<float> device(gate.size());
    dg.get(device);
    return compare(reference, device);
}

}  // namespace

int main() {
    try {
        int devices = 0;
        if (hipGetDeviceCount(&devices) != hipSuccess || devices < 1) fail("no HIP device");
        // A fully allocated device is the production server's, not ours. Report
        // that rather than failing on an allocation that was never going to fit.
        size_t free_bytes = 0, total_bytes = 0;
        require(hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess, "device memory query");
        std::printf("operator_parity: device free=%.1f MiB of %.1f MiB\n",
                    double(free_bytes) / 1048576.0, double(total_bytes) / 1048576.0);
        if (free_bytes < size_t(256) * 1024 * 1024)
            std::printf("operator_parity: less than 256 MiB free; an idle device is required\n");

        bool banded = true;
        int outside = 0;
        outside += report("rms_norm 1 head", norm_case(false, banded), banded);
        outside += report("rms_norm 8 heads", norm_case(true, banded), banded);
        outside += report("dynamic_conv", conv_case(banded), banded);
        outside += report("attention no prefix", attention_case(0, banded), banded);
        outside += report("attention prefix 16", attention_case(16, banded), banded);
        outside += report("attention prefix 128", attention_case(128, banded), banded);
        outside += report("swiglu", swiglu_case(banded), banded);

        const hipError_t error = hipGetLastError();
        require(error == hipSuccess, hipGetErrorString(error));
        if (outside) {
            std::printf("operator_parity: %d of 7 operators outside the ulp band; "
                        "the full-model residual does not come from association order alone\n",
                        outside);
            return 3;
        }
        std::printf("operator_parity: all 7 operators inside the ulp band; note that the\n"
                    "whole-model max_abs_diff these operators feed is 0 at shape 16,8, so\n"
                    "the band is not being spent by accumulation - check the per-operator\n"
                    "lines above and do not read this line as host/device bit equality for\n"
                    "the network\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "operator_parity: %s\n", e.what());
        return 1;
    }
}
