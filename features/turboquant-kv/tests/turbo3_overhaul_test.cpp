// Red contract for the TurboQuant 3-bit overhaul.
//
// Covers the four consumer-visible promises of the redesign:
//   (a) attend_prefill_turbo3 matches a float64 CPU oracle for causal, windowed
//       and multi-key-tile prefill, and its deferred inverse rotation is exactly
//       the per-key decode (rotated-domain accumulation commutes with R^-1);
//   (b) attend_seqs_turbo3 serves several sequences in one launch family and
//       agrees with the same oracle sequence by sequence;
//   (c) store_rows writes the same bytes as the per-row encoder for every
//       sequence of a batched step;
//   (d) attend_split_k_decode agrees with the oracle at short, medium and long
//       key counts with the split Q8_0 K layout (codes and scales apart).
//
// Every expectation comes from turbo3_reference.hpp. No model file, no engine
// state, no wall-clock assertion: a failure is a wrong number, not a slow run.

#include "../include/attention_gpu.hpp"
#include "../include/turbo3_gpu.hpp"
#include "../include/turbo4_gpu.hpp"
#include "../include/saw4_gpu.hpp"
#include "turbo3_reference.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kDim = 256;
constexpr int kGroups = kDim / 128;
constexpr int kGuard = 32;
constexpr float kGuardValue = -12345.0f;
constexpr double kTolerance = 2e-4;
constexpr size_t kScoreFloats = size_t(12) << 20;
constexpr size_t kWorkRows = 2048;

void hip_check(hipError_t status, const char *what) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char *what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t count) {
        hip_check(hipMalloc(reinterpret_cast<void **>(&p), count * sizeof(T)), "hipMalloc");
    }
    ~Device() { if (p) hipFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

void upload(void *dst, const void *src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
}
void download(void *dst, const void *src, size_t bytes) {
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "download");
}
void fill(Device<float> &d, size_t count, float value) {
    std::vector<float> host(count, value);
    upload(d.p, host.data(), count * sizeof(float));
}

bool close_enough(double got, double want, double tolerance) {
    return std::isfinite(got) && std::fabs(got - want) <= tolerance * (1.0 + std::fabs(want));
}

// Pre-inverse-rotation values of one 50-byte block: centroid[q] * norm. This is
// the basis the weighted sum is accumulated in before the deferred rotation.
void decode_rotated(const uint8_t *src, double *dst) {
    const float norm =
        turbo3_reference::from_half(static_cast<uint16_t>(src[0] | (src[1] << 8)));
    for (int i = 0; i < 128; ++i) {
        const int q = ((src[2 + i / 4] >> ((i % 4) * 2)) & 3) |
                      (((src[34 + i / 8] >> (i % 8)) & 1) << 2);
        dst[i] = double(turbo3_reference::centroids[q]) * double(norm);
    }
}

// Inverse rotation in double precision, so the commutativity reference is the
// arithmetic claim and not a float rounding claim.
void wht_inverse_double(double *x) {
    for (int i = 0; i < 128; ++i) x[i] *= double(turbo3_reference::s2[i]);
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double u = x[j], v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
    for (int i = 0; i < 128; ++i)
        x[i] *= 0.08838834764831845 * double(turbo3_reference::s1[i]);
}

// One layer's caches, encoded exactly as the engine keeps them: K as two
// separate arrays, V as 50-byte blocks per kv head and 128-value group.
struct Layer {
    int capacity = 0;
    int heads = 0;
    int kv_heads = 0;
    std::vector<int8_t> k_codes;    // capacity * width
    std::vector<uint16_t> k_scales; // capacity * width/32
    std::vector<uint8_t> v_blocks;  // capacity * kv_heads * kGroups * 50
    std::vector<uint8_t> v_q8;      // capacity * (width + width/2), diagnostic layout
    std::vector<double> k_dec;      // capacity * width, Q8 decoded keys
    std::vector<double> v_dec;      // capacity * width, Turbo3 fully decoded
    std::vector<double> v_rot;      // capacity * width, rotated basis
    std::vector<double> v_q8_dec;   // capacity * width, Q8 decoded values
    int width() const { return kv_heads * kDim; }
};

void build_layer(Layer &L, int capacity, int heads, int kv_heads, unsigned seed) {
    L.capacity = capacity;
    L.heads = heads;
    L.kv_heads = kv_heads;
    const int width = L.width();
    std::mt19937 rng(0x5eedu + seed * 7919u);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    L.k_codes.assign(size_t(capacity) * width, 0);
    L.k_scales.assign(size_t(capacity) * (width / 32), 0);
    L.v_blocks.assign(size_t(capacity) * kv_heads * kGroups * turbo3_reference::bytes, 0);
    L.v_q8.assign(size_t(capacity) * (width + width / 16), 0);
    L.k_dec.assign(size_t(capacity) * width, 0.0);
    L.v_dec.assign(size_t(capacity) * width, 0.0);
    L.v_rot.assign(size_t(capacity) * width, 0.0);
    L.v_q8_dec.assign(size_t(capacity) * width, 0.0);

    std::vector<float> key(width), value(width), scratch(width);
    // encode_key writes codes and scales into one contiguous row of
    // width + width/2 bytes; the cache keeps them apart, so the row is packed
    // once and then split. That split is the layout the new API promises.
    std::vector<uint8_t> packed(size_t(width) + width / 2, 0);
    for (int r = 0; r < capacity; ++r) {
        for (float &x : key) x = normal(rng);
        for (float &x : value) x = normal(rng);

        std::memset(packed.data(), 0, packed.size());
        turbo3_reference::encode_key(key.data(), packed.data(), width);
        std::memcpy(L.k_codes.data() + size_t(r) * width, packed.data(), width);
        // One row of scales is width/32 FP16 values, so its bytes are width/16, not
        // width/2: the wider copy ran past the buffer and corrupted the heap.
        std::memcpy(L.k_scales.data() + size_t(r) * (width / 32), packed.data() + width,
                    size_t(width) / 32 * sizeof(uint16_t));
        turbo3_reference::decode_key(packed.data(), scratch.data(), width);
        for (int i = 0; i < width; ++i)
            L.k_dec[size_t(r) * width + i] = double(scratch[i]);

        uint8_t *q8row = L.v_q8.data() + size_t(r) * (width + width / 16);
        // A diagnostic Q8 row is width codes then width/32 scales, i.e. 544 bytes.
        // Clearing 768 ran 224 bytes past the row and corrupted the heap.
        std::memset(q8row, 0, size_t(width) + width / 16);
        turbo3_reference::encode_key(value.data(), q8row, width);
        turbo3_reference::decode_key(q8row, scratch.data(), width);
        for (int i = 0; i < width; ++i)
            L.v_q8_dec[size_t(r) * width + i] = double(scratch[i]);

        for (int h = 0; h < kv_heads; ++h) {
            for (int g = 0; g < kGroups; ++g) {
                const size_t src = size_t(h) * kDim + g * 128;
                const size_t dst =
                    ((size_t(r) * kv_heads + h) * kGroups + g) * turbo3_reference::bytes;
                turbo3_reference::encode(value.data() + src, L.v_blocks.data() + dst);
                // Both bases come from one double-precision decode: the deferred
                // rotation is the arithmetic claim, and comparing it against a decode
                // that rounds through float would only measure float rounding.
                double rotated[128], full[128];
                decode_rotated(L.v_blocks.data() + dst, rotated);
                std::memcpy(full, rotated, sizeof(full));
                wht_inverse_double(full);
                for (int i = 0; i < 128; ++i) {
                    L.v_dec[size_t(r) * width + src + i] = full[i];
                    L.v_rot[size_t(r) * width + src + i] = rotated[i];
                }
            }
        }
    }
}

// Softmax-weighted sum for one token over keys [first, visible_end). basis names
// the V coordinates the sum is taken in, so the same function produces both the
// per-key-decoded expectation and the rotated-domain one.
void oracle_token(const Layer &L, const float *q, int heads, int kv_heads,
                  int visible_end, int window, float scale,
                  const std::vector<double> &basis, std::vector<double> &out) {
    const int width = L.width();
    const int end = std::min(L.capacity, visible_end);
    const int first = window > 0 ? std::max(0, end - window) : 0;
    out.assign(size_t(heads) * kDim, 0.0);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kv_heads);
        const size_t qb = size_t(h) * kDim;
        std::vector<double> weights;
        double maximum = -INFINITY;
        for (int k = first; k < end; ++k) {
            const size_t kb = size_t(k) * width + size_t(kh) * kDim;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(q[qb + d]) * L.k_dec[kb + d];
            const double score = dot * double(scale);
            weights.push_back(score);
            maximum = std::max(maximum, score);
        }
        double denom = 0.0;
        for (double &x : weights) { x = std::exp(x - maximum); denom += x; }
        for (int k = first; k < end; ++k) {
            const size_t vb = size_t(k) * width + size_t(kh) * kDim;
            const double w = weights[size_t(k - first)] / denom;
            for (int d = 0; d < kDim; ++d) out[qb + d] += w * basis[vb + d];
        }
    }
}

// Applies the inverse rotation to every 128-value group of one token's output,
// which is what the deferred-rotation claim amounts to.
void inverse_rotate_in_place(std::vector<double> &values) {
    for (size_t base = 0; base + 128 <= values.size(); base += 128)
        wht_inverse_double(values.data() + base);
}

void compare_output(const char *label, const std::vector<double> &want,
                    const std::vector<float> &got, double tolerance) {
    for (size_t i = 0; i < want.size(); ++i) {
        if (!close_enough(double(got[i]), want[i], tolerance)) {
            std::fprintf(stderr, "%s: index %zu got %.9g want %.9g\n", label, i,
                         double(got[i]), want[i]);
            std::exit(1);
        }
    }
}

void check_guards(const char *label, const std::vector<float> &guarded, size_t payload) {
    for (int i = 0; i < kGuard; ++i) {
        if (guarded[size_t(i)] != kGuardValue) {
            std::fprintf(stderr, "%s: head guard %d = %.9g (want %.9g); payload head =", label, i,
                         double(guarded[size_t(i)]), double(kGuardValue));
            for (int j = 0; j < 4; ++j) std::fprintf(stderr, " %.6g", double(guarded[size_t(kGuard + j)]));
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
        if (guarded[payload + size_t(kGuard) + size_t(i)] != kGuardValue) {
            std::fprintf(stderr, "%s: tail guard %d = %.9g; payload tail =", label, i,
                         double(guarded[payload + size_t(kGuard) + size_t(i)]));
            for (int j = 0; j < 4; ++j) std::fprintf(stderr, " %.6g", double(guarded[payload - 4 + j]));
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
    }
}

// ---------------------------------------------------------------- (a) prefill
void check_prefill(int rows, int64_t pos, bool whole, int window, bool use_blas) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    Layer L;
    build_layer(L, capacity, heads, kv_heads,
                unsigned(rows * 31 + pos * 7 + window * 13 + (whole ? 1u : 0u) +
                         (use_blas ? 101u : 0u)));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;

    std::mt19937 rng(0x9a3u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq);
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    const size_t guarded = nq + 2 * size_t(kGuard);
    Device<float> dout(guarded);
    Device<float> dscore(kScoreFloats);
    Device<uint16_t> dwork(use_blas ? 2 * kWorkRows * size_t(L.width()) : 1);
    fill(dout, guarded, kGuardValue);
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    herd::turbo3::attend_prefill_turbo3(
        dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads, kv_heads, pos, rows, whole,
        scale, window, 0, use_blas, nullptr, dscore.p, kScoreFloats,
        use_blas ? static_cast<void *>(dwork.p) : nullptr,
        use_blas ? kWorkRows * size_t(L.width()) : 0, nullptr);
    hip_check(hipDeviceSynchronize(), "prefill sync");

    std::vector<float> got(guarded);
    download(got.data(), dout.p, guarded * sizeof(float));
    check_guards("prefill must not write outside its output", got, nq);

    std::vector<double> want, rotated, all;
    all.reserve(nq);
    for (int t = 0; t < rows; ++t) {
        const int visible = int(pos) + (whole ? rows : t + 1);
        const float *qt = q.data() + size_t(t) * heads * kDim;
        oracle_token(L, qt, heads, kv_heads, visible, window, scale, L.v_dec, want);
        // Rotated-domain accumulation, inverse-rotated once per output row: the
        // claim is that this equals the per-key decode exactly.
        oracle_token(L, qt, heads, kv_heads, visible, window, scale, L.v_rot, rotated);
        inverse_rotate_in_place(rotated);
        for (size_t i = 0; i < want.size(); ++i)
            require(close_enough(rotated[i], want[i], 1e-9),
                    "deferred inverse rotation must equal per-key decoding");
        all.insert(all.end(), want.begin(), want.end());
    }
    compare_output("attend_prefill_turbo3", all,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// ------------------------------------------------- (a') SAW-K4V4 v2 prefill/decode
// SAW-K4V4 v2 keeps both K and V in the 128-pt Rademacher WHT rotated domain (matching
// Turbo3/Turbo4) with 4-bit signed codes and two FP16 scales per physical head (G128: one
// per 128-dim half-head). The oracle below takes the original-frame rows the GPU codec
// produces through saw4::gather(..., inverse=true), whose correctness is pinned by
// herd-saw4-codec-test against a CPU FP64 oracle, so this compares the attention kernels
// (and their deferred single inverse WHT on V output) in isolation from the codec.
struct SawLayer {
    int capacity = 0;
    int heads = 0;
    int kv_heads = 0;
    std::vector<uint8_t> k_codes;   // [capacity][kv_heads][128]
    std::vector<uint8_t> v_codes;   // [capacity][kv_heads][128]
    std::vector<uint16_t> k_scales; // [capacity][kv_heads * 2] (G128 half-heads)
    std::vector<uint16_t> v_scales; // [capacity][kv_heads * 2] (G128 half-heads)
    std::vector<double> k_dec;      // [capacity][width], original (un-rotated) keys
    std::vector<double> v_dec;      // [capacity][width], original (un-rotated) values
    int width() const { return kv_heads * kDim; }
};

void build_saw_layer(SawLayer &L, int capacity, int heads, int kv_heads, unsigned seed) {
    L.capacity = capacity;
    L.heads = heads;
    L.kv_heads = kv_heads;
    const int width = L.width();
    const size_t code_row = size_t(kv_heads) * 128;  // 128 packed bytes a physical head
    const size_t scale_row = size_t(kv_heads) * 2;   // two FP16 scales a physical head (G128)
    L.k_codes.assign(size_t(capacity) * code_row, 0);
    L.v_codes.assign(size_t(capacity) * code_row, 0);
    L.k_scales.assign(size_t(capacity) * scale_row, 0);
    L.v_scales.assign(size_t(capacity) * scale_row, 0);
    L.k_dec.assign(size_t(capacity) * width, 0.0);
    L.v_dec.assign(size_t(capacity) * width, 0.0);

    std::mt19937 rng(0x5a4u + seed * 7919u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> key(width), value(width), dec(width);
    Device<float> dk(width), dv(width), ddec(width);
    Device<uint8_t> dkc(code_row), dvc(code_row);
    Device<uint16_t> dks(scale_row), dvs(scale_row);
    std::vector<uint8_t> hc(code_row);
    std::vector<uint16_t> hs(scale_row);
    for (int r = 0; r < capacity; ++r) {
        for (float &x : key) x = normal(rng);
        for (float &x : value) x = normal(rng);
        upload(dk.p, key.data(), width * sizeof(float));
        upload(dv.p, value.data(), width * sizeof(float));
        herd::saw4::store_key(dk.p, dkc.p, dks.p, width, 0, 1, nullptr, nullptr);
        herd::saw4::store_value(dv.p, dvc.p, dvs.p, width, 0, 1, nullptr, nullptr);
        // Both K and V are stored in the 128-pt Rademacher WHT rotated domain, so gather
        // applies the inverse 128-pt Rademacher WHT (inverse_wht=true) for both planes.
        herd::saw4::gather_key(dkc.p, dks.p, ddec.p, width, 0, 1, nullptr, true);
        download(dec.data(), ddec.p, width * sizeof(float));
        for (int i = 0; i < width; ++i) L.k_dec[size_t(r) * width + i] = double(dec[i]);
        herd::saw4::gather_value(dvc.p, dvs.p, ddec.p, width, 0, 1, nullptr, true);
        download(dec.data(), ddec.p, width * sizeof(float));
        for (int i = 0; i < width; ++i) L.v_dec[size_t(r) * width + i] = double(dec[i]);
        download(hc.data(), dkc.p, code_row);
        std::memcpy(L.k_codes.data() + size_t(r) * code_row, hc.data(), code_row);
        download(hs.data(), dks.p, scale_row * sizeof(uint16_t));
        std::memcpy(L.k_scales.data() + size_t(r) * scale_row, hs.data(), scale_row * sizeof(uint16_t));
        download(hc.data(), dvc.p, code_row);
        std::memcpy(L.v_codes.data() + size_t(r) * code_row, hc.data(), code_row);
        download(hs.data(), dvs.p, scale_row * sizeof(uint16_t));
        std::memcpy(L.v_scales.data() + size_t(r) * scale_row, hs.data(), scale_row * sizeof(uint16_t));
    }
}

void oracle_saw(const SawLayer &L, const float *q, int heads, int kv_heads, int visible_end,
                int window, float scale, std::vector<double> &out) {
    const int width = L.width();
    const int end = std::min(L.capacity, visible_end);
    const int first = window > 0 ? std::max(0, end - window) : 0;
    out.assign(size_t(heads) * kDim, 0.0);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kv_heads);
        const size_t qb = size_t(h) * kDim;
        std::vector<double> weights;
        double maximum = -INFINITY;
        for (int k = first; k < end; ++k) {
            const size_t kb = size_t(k) * width + size_t(kh) * kDim;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(q[qb + d]) * L.k_dec[kb + d];
            const double score = dot * double(scale);
            weights.push_back(score);
            maximum = std::max(maximum, score);
        }
        double denom = 0.0;
        for (double &x : weights) { x = std::exp(x - maximum); denom += x; }
        for (int k = first; k < end; ++k) {
            const size_t vb = size_t(k) * width + size_t(kh) * kDim;
            const double w = weights[size_t(k - first)] / denom;
            for (int d = 0; d < kDim; ++d) out[qb + d] += w * L.v_dec[vb + d];
        }
    }
}

void check_prefill_saw(int rows, int64_t pos, bool whole, int window) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    SawLayer L;
    build_saw_layer(L, capacity, heads, kv_heads,
                    unsigned(rows * 37 + pos * 11 + window * 3 + (whole ? 1u : 0u)));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5a1u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    const size_t guarded = nq + 2 * size_t(kGuard);
    Device<float> dq(nq), dout(guarded), dscore(kScoreFloats);
    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    fill(dout, guarded, kGuardValue);
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    herd::turbo3::attend_prefill_turbo3(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), dks.p, dvc.p, dout.p + kGuard, kDim,
        heads, kv_heads, pos, rows, whole, scale, window, 0, false, nullptr, dscore.p,
        kScoreFloats, nullptr, 0, nullptr, /*k_turbo4=*/false, dvs.p,
        herd::turbo3::KvCodec::kSaw4K4V, /*spans=*/nullptr, /*num_spans=*/0);
    hip_check(hipDeviceSynchronize(), "saw prefill sync");

    std::vector<float> got(guarded);
    download(got.data(), dout.p, guarded * sizeof(float));
    check_guards("saw attend_prefill_turbo3 must not write outside its output", got, nq);
    std::vector<double> want, all;
    all.reserve(nq);
    for (int t = 0; t < rows; ++t) {
        const int visible = int(pos) + (whole ? rows : t + 1);
        oracle_saw(L, q.data() + size_t(t) * heads * kDim, heads, kv_heads, visible, window,
                   scale, want);
        all.insert(all.end(), want.begin(), want.end());
    }
    compare_output("saw attend_prefill_turbo3", all,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

void check_split_k_saw(int keys) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    SawLayer L;
    build_saw_layer(L, keys, heads, kv_heads, unsigned(keys) + 900u);

    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    const size_t nq = size_t(heads) * kDim;
    std::mt19937 rng(0x5a9u + unsigned(keys));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);
    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard));
    const int stride = herd::turbo3::split_record_floats(keys);
    Device<float> dscore(size_t(heads) * size_t(stride));
    Device<long long> dat(1);
    const long long host_pos = keys - 1;
    upload(dat.p, &host_pos, sizeof(host_pos));
    upload(dq.p, q.data(), nq * sizeof(float));
    // SAW v2 decode scores against the 128-pt Rademacher WHT keys store_key wrote, so the
    // query must be rotated with the same analysis operator the real caller (seams.cpp) uses.
    // The oracle stays in the original frame with the decoded-back keys; (T^T q).(T^T k) == q.k.
    herd::saw4::rotate_query_h128(dq.p, heads * kDim, 1, nullptr);
    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);

    herd::turbo3::attend_split_k_decode(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), dks.p, dvc.p, dout.p + kGuard, kDim,
        heads, kv_heads, keys - 1, 1, false, scale, nullptr, false, dscore.p, 0, stride,
        dat.p, keys, /*k_turbo4=*/false, dvs.p, herd::turbo3::KvCodec::kSaw4K4V);
    hip_check(hipDeviceSynchronize(), "saw split-k sync");

    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("saw attend_split_k_decode must not write outside its output", got, nq);
    std::vector<double> want;
    oracle_saw(L, q.data(), heads, kv_heads, keys, 0, scale, want);
    compare_output("saw attend_split_k_decode", want,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// KeySpan parity: covering every key with explicit contiguous spans must equal the dense
// loop, and the spans are what BFLA feeds run_attn's prefill. Gated with the SAW cases
// because the span sub-chunking in attention_overhaul.hip lands with the same work.
void check_prefill_spans(int rows, int64_t pos) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    Layer L;
    build_layer(L, capacity, heads, kv_heads, unsigned(rows * 53 + pos * 17));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5b1u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard)), dscore(kScoreFloats);
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    upload(dq.p, q.data(), nq * sizeof(float));
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    herd::turbo3::attend_prefill_turbo3(dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads,
                                        kv_heads, pos, rows, /*whole=*/false, scale, 0, 0, false,
                                        nullptr, dscore.p, kScoreFloats, nullptr, 0, nullptr);
    hip_check(hipDeviceSynchronize(), "span dense sync");
    std::vector<float> dense(nq);
    download(dense.data(), dout.p + kGuard, nq * sizeof(float));

    const int n_keys = int(pos) + rows;
    std::vector<herd::turbo3::KeySpan> spans;
    const int half = n_keys / 2;
    if (half > 0) spans.push_back({0, half});
    if (n_keys - half > 0) spans.push_back({half, n_keys - half});

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    herd::turbo3::attend_prefill_turbo3(dq.p, dk.p, dks.p, dv.p, dout.p + kGuard, kDim, heads,
                                        kv_heads, pos, rows, /*whole=*/false, scale, 0, 0, false,
                                        nullptr, dscore.p, kScoreFloats, nullptr, 0, nullptr,
                                        /*k_turbo4=*/false, /*v_scales=*/nullptr,
                                        herd::turbo3::KvCodec::kTurbo3V, spans.data(),
                                        int(spans.size()));
    hip_check(hipDeviceSynchronize(), "span covered sync");
    std::vector<float> got(nq);
    download(got.data(), dout.p + kGuard, nq * sizeof(float));
    for (size_t i = 0; i < nq; ++i)
        if (!close_enough(double(got[i]), double(dense[i]), 1e-6)) {
            std::fprintf(stderr, "span parity: index %zu got %.9g dense %.9g\n", i,
                         double(got[i]), double(dense[i]));
            std::exit(1);
        }
}

void check_prefill_disjoint(int rows, int64_t pos, bool turbo4 = false) {
    constexpr int heads = 16, kv_heads = 2;
    const int capacity = int(pos) + rows + 8;
    SawLayer L;
    if (!turbo4) build_saw_layer(L, capacity, heads, kv_heads, unsigned(rows * 59 + pos * 19));
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t nq = size_t(rows) * heads * kDim;
    std::mt19937 rng(0x5b3u + unsigned(rows));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);

    Device<float> dq(nq), dout(nq + 2 * size_t(kGuard)), dscore(kScoreFloats);
    const int width = kv_heads * kDim;
    const size_t k_bytes = turbo4 ? size_t(capacity) * (width / 128) * 66 : L.k_codes.size();
    const size_t v_bytes = turbo4 ? size_t(capacity) * (width / 128) * 50 : L.v_codes.size();
    Device<uint8_t> dkc(k_bytes), dvc(v_bytes);
    Device<uint16_t> dks(std::max<size_t>(1, L.k_scales.size())), dvs(std::max<size_t>(1, L.v_scales.size()));
    upload(dq.p, q.data(), nq * sizeof(float));
    if (turbo4) {
        const size_t values = size_t(capacity) * width;
        std::vector<float> input(values), decoded(values);
        Device<float> src(values), recon(values);
        for (auto& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo4::store_key(src.p, dkc.p, width, 0, capacity, nullptr, nullptr);
        herd::turbo4::gather(dkc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.k_dec.assign(decoded.begin(), decoded.end());
        for (auto& x : input) x = normal(rng);
        upload(src.p, input.data(), values * sizeof(float));
        herd::turbo3::store(src.p, dvc.p, width, 0, capacity, nullptr, 0, nullptr);
        herd::turbo3::gather(dvc.p, recon.p, width, 0, capacity, nullptr);
        download(decoded.data(), recon.p, values * sizeof(float));
        L.v_dec.assign(decoded.begin(), decoded.end());
    } else {
        upload(dkc.p, L.k_codes.data(), k_bytes);
        upload(dvc.p, L.v_codes.data(), v_bytes);
        upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
        upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));
    }

    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);
    // Include a missing middle range and a second hole that crosses the
    // causal boundary of early query rows. Retained positions are not their
    // packed offsets, even for the short, unaligned last GEMM tile.
    const int n_keys = int(pos) + rows;
    const int third = n_keys / 3;
    const int later = n_keys - 13;
    std::vector<herd::turbo3::KeySpan> spans;
    if (turbo4) {
        // More than one launch descriptor, with an odd-length final tile.
        for (int k = 0; k < later; k += 2) spans.push_back({k, 1});
        spans.push_back({later, 13});
    } else {
        spans = {{0, third}, {third + 7, later - third - 11}, {later, 13}};
    }

    herd::turbo3::attend_prefill_turbo3(
        dq.p, reinterpret_cast<const int8_t *>(dkc.p), turbo4 ? nullptr : dks.p,
        dvc.p, dout.p + kGuard, kDim, heads, kv_heads, pos, rows, /*whole=*/false,
        scale, 0, 0, false, nullptr, dscore.p, kScoreFloats, nullptr, 0, nullptr,
        /*k_turbo4=*/false, turbo4 ? nullptr : dvs.p,
        turbo4 ? herd::turbo3::KvCodec::kTurbo4K3V : herd::turbo3::KvCodec::kSaw4K4V,
        spans.data(), int(spans.size()));
    hip_check(hipDeviceSynchronize(), "disjoint span sync");
    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("disjoint prefill spans", got, nq);

    // Pack the *decoded* rows for the independent CPU oracle, preserving
    // each query's original absolute causal cutoff.
    SawLayer packed;
    packed.kv_heads = kv_heads;
    for (const auto& span : spans) {
        const size_t a = size_t(span.k0) * width;
        const size_t b = size_t(span.k0 + span.m) * width;
        packed.k_dec.insert(packed.k_dec.end(), L.k_dec.begin() + a, L.k_dec.begin() + b);
        packed.v_dec.insert(packed.v_dec.end(), L.v_dec.begin() + a, L.v_dec.begin() + b);
        packed.capacity += span.m;
    }
    const size_t q_stride = size_t(heads) * kDim;
    std::vector<double> want;
    for (int t = 0; t < rows; ++t) {
        int visible = 0;
        for (const auto& span : spans)
            visible += std::clamp(int(pos) + t + 1 - span.k0, 0, span.m);
        oracle_saw(packed, q.data() + t * q_stride, heads, kv_heads, visible, 0, scale, want);
        for (size_t d = 0; d < q_stride; ++d)
            require(close_enough(got[kGuard + t * q_stride + d], want[d], kTolerance),
                    "disjoint prefill must use physical rows and honor causality");
    }
}

// ------------------------------------------------------------- (b) sequences
void check_seqs(int count, const std::vector<int> &keys, const std::vector<int> &tokens) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    require(int(keys.size()) == count && int(tokens.size()) == count, "seqs case shape");
    const int capacity = *std::max_element(keys.begin(), keys.end());

    Layer L;
    build_layer(L, capacity, heads, kv_heads, unsigned(700 + count));
    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());

    std::mt19937 rng(0xbeefu + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    herd::turbo3::Turbo3Seqs seqs;
    seqs.n = count;
    std::vector<Device<float> *> douts, dqs, dscores;
    std::vector<Device<long long> *> dats;
    std::vector<size_t> sizes(size_t(count), 0);
    for (int r = 0; r < count; ++r) {
        const size_t nq = size_t(tokens[size_t(r)]) * heads * kDim;
        sizes[size_t(r)] = nq;
        std::vector<float> hostq(nq);
        for (float &x : hostq) x = normal(rng);
        auto *dq = new Device<float>(nq);
        upload(dq->p, hostq.data(), nq * sizeof(float));
        dqs.push_back(dq);
        auto *dout = new Device<float>(nq + 2 * size_t(kGuard));
        fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
        douts.push_back(dout);
        auto *dat = new Device<long long>(1);
        const long long first = static_cast<long long>(keys[size_t(r)] - tokens[size_t(r)]);
        upload(dat->p, &first, sizeof first);
        dats.push_back(dat);
        seqs.row[r].q = dq->p;
        seqs.row[r].out = dout->p + kGuard;
        seqs.row[r].k_codes = dk.p;
        seqs.row[r].k_scales = dks.p;
        seqs.row[r].v_blocks = dv.p;
        seqs.row[r].at = dat->p;
        seqs.row[r].keys = keys[size_t(r)];
        seqs.row[r].tokens = tokens[size_t(r)];
        // A row's scratch, sized for the fast path: two score planes plus a split
        // record block, which is what the seam's row budget gives a kernel row.
        // Handing the stride over makes attend_seqs_turbo3 take its per-sequence fast
        // path, so this case pins that branch against the oracle too; the split path
        // keeps its coverage from the long-context runs (keys > 4096).
        const int keys_r = keys[size_t(r)];
        int fast_splits = (keys_r + 127) / 128;
        if (fast_splits < 1) fast_splits = 1;
        if (fast_splits > 8) fast_splits = 8;
        const size_t fast = size_t(2) * size_t(tokens[size_t(r)]) * size_t(heads) * size_t(keys_r) +
                            size_t(tokens[size_t(r)]) * size_t(heads) * size_t(fast_splits * 258);
        const size_t records = size_t(tokens[size_t(r)]) * size_t(heads) *
                               size_t(herd::turbo3::split_record_floats(keys_r));
        const size_t scratch = fast > records ? fast : records;
        auto *dscore = new Device<float>(scratch);
        dscores.push_back(dscore);
        seqs.row[r].score = dscore->p;
        seqs.row[r].wt = nullptr;
        seqs.row[r].score_stride = int(scratch / size_t(heads));
    }
    herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
    hip_check(hipDeviceSynchronize(), "seqs sync");

    for (int r = 0; r < count; ++r) {
        const size_t nq = sizes[size_t(r)];
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), douts[size_t(r)]->p, got.size() * sizeof(float));
        check_guards("attend_seqs_turbo3 must not write outside its output", got, nq);
        std::vector<float> hostq(nq);
        download(hostq.data(), dqs[size_t(r)]->p, nq * sizeof(float));
        std::vector<double> want;
        for (int t = 0; t < tokens[size_t(r)]; ++t) {
            const int visible = keys[size_t(r)] - tokens[size_t(r)] + t + 1;
            oracle_token(L, hostq.data() + size_t(t) * heads * kDim, heads, kv_heads, visible,
                         0, scale, L.v_dec, want);
            for (size_t i = 0; i < want.size(); ++i)
                if (!close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i],
                                  kTolerance)) {
                    std::fprintf(stderr,
                                 "attend_seqs_turbo3: seq %d token %d index %zu got %.9g want %.9g\n",
                                 r, t, i, double(got[kGuard + size_t(t) * heads * kDim + i]),
                                 want[i]);
                    std::exit(1);
                }
        }
    }
    for (auto *p : dqs) delete p;
    for (auto *p : douts) delete p;
    for (auto *p : dats) delete p;
}

// ------------------------------------------------------------------ (c) store
void check_store_rows(int count) {
    constexpr int kv_heads = 2;
    const int width = kv_heads * kDim;
    const int capacity = 64;
    const size_t row_bytes = size_t(kv_heads) * kGroups * turbo3_reference::bytes;
    const size_t cache_bytes = size_t(capacity) * row_bytes;

    std::mt19937 rng(0x1234u + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> input(size_t(count) * width);
    for (float &x : input) x = normal(rng);

    herd::turbo3::Turbo3RowCaches caches;
    std::vector<long long> at(size_t(2) * count, 0);
    std::vector<Device<uint8_t> *> dcaches;
    std::vector<uint8_t> zeros(cache_bytes, 0);
    for (int r = 0; r < count; ++r) {
        auto *d = new Device<uint8_t>(cache_bytes);
        upload(d->p, zeros.data(), cache_bytes);
        caches.blocks[r] = d->p;
        dcaches.push_back(d);
        at[size_t(2) * r] = 3 + r;  // distinct destinations per sequence
    }
    Device<float> din(input.size());
    Device<long long> dat(at.size());
    upload(din.p, input.data(), input.size() * sizeof(float));
    upload(dat.p, at.data(), at.size() * sizeof(long long));

    herd::turbo3::store_rows(din.p, caches, width, count, dat.p, nullptr);
    hip_check(hipDeviceSynchronize(), "store_rows sync");

    std::vector<uint8_t> got(cache_bytes, 0);
    for (int r = 0; r < count; ++r) {
        download(got.data(), dcaches[size_t(r)]->p, cache_bytes);
        const long long written = at[size_t(2) * r];
        for (long long k = 0; k < capacity; ++k) {
            for (int h = 0; h < kv_heads; ++h) {
                for (int g = 0; g < kGroups; ++g) {
                    const size_t off = size_t(k) * row_bytes +
                                       (size_t(h) * kGroups + g) * turbo3_reference::bytes;
                    uint8_t block[turbo3_reference::bytes];
                    if (k == written) {
                        turbo3_reference::encode(input.data() + size_t(r) * width +
                                                     size_t(h) * kDim + g * 128,
                                                 block);
                        require(std::memcmp(got.data() + off, block, turbo3_reference::bytes) == 0,
                                "store_rows must write the encoder's bytes at at[2*row]");
                    } else {
                        require(got[off] == 0, "store_rows must leave other rows untouched");
                    }
                }
            }
        }
    }
    for (auto *p : dcaches) delete p;
}

// ------------------------------------------------------------- (d) split K
void check_split_k(int keys, bool q8_values, bool recorded = false) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    Layer L;
    build_layer(L, keys, heads, kv_heads, unsigned(keys) + (q8_values ? 5000u : 0u));

    Device<int8_t> dk(L.k_codes.size());
    Device<uint16_t> dks(L.k_scales.size());
    Device<uint8_t> dv(L.v_blocks.size());
    Device<uint8_t> dvq8(L.v_q8.size());
    upload(dk.p, L.k_codes.data(), L.k_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dv.p, L.v_blocks.data(), L.v_blocks.size());
    upload(dvq8.p, L.v_q8.data(), L.v_q8.size());

    const size_t nq = size_t(heads) * kDim;
    std::mt19937 rng(0x77u + unsigned(keys));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> q(nq);
    for (float &x : q) x = normal(rng);
    Device<float> dq(nq);
    Device<float> dout(nq + 2 * size_t(kGuard));
    // The scratch is heads records of split_record_floats(keys) floats: one kRecord
    // block a split, and chunk 0 lets the plan pick the split count from the budget
    // instead of freezing it at a constant the caller guessed.
    const int stride = herd::turbo3::split_record_floats(keys);
    Device<float> dscore(size_t(heads) * size_t(stride));
    // A recorded step carries the first position on the device instead of the host, and
    // the fused path reads it through the same ov_visible() expression the split core
    // uses; handing both over keeps that branch under the oracle too.
    Device<long long> dat(1);
    const long long host_pos = keys - 1;
    upload(dat.p, &host_pos, sizeof(host_pos));
    upload(dq.p, q.data(), nq * sizeof(float));
    fill(dout, nq + 2 * size_t(kGuard), kGuardValue);

    herd::turbo3::attend_split_k_decode(
        dq.p, dk.p, dks.p, q8_values ? static_cast<const uint8_t *>(dvq8.p) : dv.p,
        dout.p + kGuard, kDim, heads, kv_heads, keys - 1, 1, false, scale, nullptr,
        q8_values, dscore.p, 0, stride, recorded ? dat.p : nullptr, keys);
    hip_check(hipDeviceSynchronize(), "split-k sync");

    std::vector<float> got(nq + 2 * size_t(kGuard));
    download(got.data(), dout.p, got.size() * sizeof(float));
    check_guards("attend_split_k_decode must not write outside its output", got, nq);

    std::vector<double> want;
    oracle_token(L, q.data(), heads, kv_heads, keys, 0, scale,
                 q8_values ? L.v_q8_dec : L.v_dec, want);
    compare_output("attend_split_k_decode", want,
                   std::vector<float>(got.begin() + kGuard, got.begin() + kGuard + nq),
                   kTolerance);
}

// SAW-K4V4 batched decode: several sequences in one attend_seqs_turbo3 launch, each row
// carrying its own FP16 V scale plane and the kSaw4K4V codec. The oracle is oracle_saw,
// which reads the rows the GPU codec produced, so this pins the batched attention path
// apart from the codec.
void check_seqs_saw(int count, const std::vector<int> &keys, const std::vector<int> &tokens) {
    constexpr int heads = 16, kv_heads = 2;
    const float scale = 1.0f / std::sqrt(float(kDim));
    require(int(keys.size()) == count && int(tokens.size()) == count, "saw seqs case shape");
    const int capacity = *std::max_element(keys.begin(), keys.end());

    SawLayer L;
    build_saw_layer(L, capacity, heads, kv_heads, unsigned(1700 + count));
    Device<uint8_t> dkc(L.k_codes.size()), dvc(L.v_codes.size());
    Device<uint16_t> dks(L.k_scales.size()), dvs(L.v_scales.size());
    upload(dkc.p, L.k_codes.data(), L.k_codes.size());
    upload(dvc.p, L.v_codes.data(), L.v_codes.size());
    upload(dks.p, L.k_scales.data(), L.k_scales.size() * sizeof(uint16_t));
    upload(dvs.p, L.v_scales.data(), L.v_scales.size() * sizeof(uint16_t));

    std::mt19937 rng(0x5eedu + unsigned(count));
    std::normal_distribution<float> normal(0.0f, 1.0f);

    herd::turbo3::Turbo3Seqs seqs;
    seqs.n = count;
    std::vector<Device<float> *> douts, dqs, dscores;
    std::vector<Device<long long> *> dats;
    std::vector<size_t> sizes(size_t(count), 0);
    std::vector<std::vector<float>> origq(static_cast<size_t>(count));  // original-frame q, kept for the oracle
    for (int r = 0; r < count; ++r) {
        const size_t nq = size_t(tokens[size_t(r)]) * heads * kDim;
        sizes[size_t(r)] = nq;
        std::vector<float> &hostq = origq[size_t(r)];
        hostq.resize(nq);
        for (float &x : hostq) x = normal(rng);
        auto *dq = new Device<float>(nq);
        upload(dq->p, hostq.data(), nq * sizeof(float));
        // SAW v2 decode needs the 128-pt Rademacher WHT rotated query (same as seams.cpp);
        // the oracle keeps the original-frame query and decoded keys, so (T^T q).(T^T k) == q.k.
        herd::saw4::rotate_query_h128(dq->p, heads * kDim, tokens[size_t(r)], nullptr);
        dqs.push_back(dq);
        auto *dout = new Device<float>(nq + 2 * size_t(kGuard));
        fill(*dout, nq + 2 * size_t(kGuard), kGuardValue);
        douts.push_back(dout);
        auto *dat = new Device<long long>(1);
        const long long first = static_cast<long long>(keys[size_t(r)] - tokens[size_t(r)]);
        upload(dat->p, &first, sizeof first);
        dats.push_back(dat);
        seqs.row[r].q = dq->p;
        seqs.row[r].out = dout->p + kGuard;
        seqs.row[r].k_codes = reinterpret_cast<const int8_t *>(dkc.p);
        seqs.row[r].k_scales = dks.p;
        seqs.row[r].v_blocks = dvc.p;
        seqs.row[r].v_scales = dvs.p;
        seqs.row[r].codec = herd::turbo3::KvCodec::kSaw4K4V;
        seqs.row[r].at = dat->p;
        seqs.row[r].keys = keys[size_t(r)];
        seqs.row[r].tokens = tokens[size_t(r)];
        const int keys_r = keys[size_t(r)];
        int fast_splits = (keys_r + 127) / 128;
        if (fast_splits < 1) fast_splits = 1;
        if (fast_splits > 8) fast_splits = 8;
        const size_t fast = size_t(2) * size_t(tokens[size_t(r)]) * size_t(heads) * size_t(keys_r) +
                            size_t(tokens[size_t(r)]) * size_t(heads) * size_t(fast_splits * 258);
        const size_t records = size_t(tokens[size_t(r)]) * size_t(heads) *
                               size_t(herd::turbo3::split_record_floats(keys_r));
        const size_t scratch = fast > records ? fast : records;
        auto *dscore = new Device<float>(scratch);
        dscores.push_back(dscore);
        seqs.row[r].score = dscore->p;
        seqs.row[r].wt = nullptr;
        seqs.row[r].score_stride = int(scratch / size_t(heads));
    }
    herd::turbo3::attend_seqs_turbo3(seqs, kDim, heads, kv_heads, scale, nullptr);
    hip_check(hipDeviceSynchronize(), "saw seqs sync");

    for (int r = 0; r < count; ++r) {
        const size_t nq = sizes[size_t(r)];
        std::vector<float> got(nq + 2 * size_t(kGuard));
        download(got.data(), douts[size_t(r)]->p, got.size() * sizeof(float));
        check_guards("saw attend_seqs_turbo3 must not write outside its output", got, nq);
        const std::vector<float> &hostq = origq[size_t(r)];
        std::vector<double> want;
        for (int t = 0; t < tokens[size_t(r)]; ++t) {
            const int visible = keys[size_t(r)] - tokens[size_t(r)] + t + 1;
            oracle_saw(L, hostq.data() + size_t(t) * heads * kDim, heads, kv_heads, visible, 0,
                       scale, want);
            for (size_t i = 0; i < want.size(); ++i)
                if (!close_enough(double(got[kGuard + size_t(t) * heads * kDim + i]), want[i],
                                  kTolerance)) {
                    std::fprintf(stderr,
                                 "saw attend_seqs_turbo3: seq %d token %d index %zu got %.9g want %.9g\n",
                                 r, t, i, double(got[kGuard + size_t(t) * heads * kDim + i]), want[i]);
                    std::exit(1);
                }
        }
    }
    for (auto *p : dqs) delete p;
    for (auto *p : douts) delete p;
    for (auto *p : dats) delete p;
    for (auto *p : dscores) delete p;
}

}  // namespace

int main() {
    // Cover dense and packed-span prefill, split decode, and batched decode.
    check_prefill_saw(32, 0, false, 0);
    check_prefill_saw(130, 257, false, 0);
    check_prefill_saw(513, 0, false, 0);
    check_prefill_saw(130, 0, false, 64);  // window
    check_prefill_saw(65, 0, true, 0);     // block: every row sees all
    check_split_k_saw(23);
    check_split_k_saw(513);
    check_split_k_saw(4200);
    check_split_k_saw(8193);
    check_prefill_spans(513, 0);
    check_prefill_spans(130, 257);
    check_prefill_disjoint(513, 0);
    check_prefill_disjoint(130, 257);
    check_prefill_disjoint(19, 301, true);
    check_seqs_saw(2, {17, 613}, {1, 1});
    check_seqs_saw(4, {17, 33, 129, 613}, {2, 1, 1, 2});

    // (a) causal prefill over several key tiles, at two positions, with and
    // without a window, on both GEMM backends.
    check_prefill(32, 0, false, 0, false);
    check_prefill(65, 0, false, 0, false);
    check_prefill(130, 257, false, 0, false);
    check_prefill(513, 0, false, 0, false);
    check_prefill(513, 0, false, 0, true);   // half backend must agree
    check_prefill(1025, 0, false, 0, false);
    check_prefill(130, 0, false, 64, false); // window
    check_prefill(65, 0, true, 0, false);    // block: every row sees all

    // (c) and (d) run first: a split/merge defect and a sequence-plumbing defect are
    // different bugs, and the single-sequence cases say which one a failure is.
    check_store_rows(1);
    check_store_rows(4);
    check_split_k(23, false);
    check_split_k(513, false);
    check_split_k(4200, false);
    // The fused long-context path starts at 4097 keys; 4097, 6000 and 8193 cross its
    // first window boundary, several windows, and the split split at kMaxSplits.
    check_split_k(4097, false);
    check_split_k(4097, false, true);
    check_split_k(6000, false);
    check_split_k(8193, false, true);
    check_split_k(513, true);

    // (b) two and four concurrent sequences of different lengths.
    check_seqs(2, {17, 613}, {1, 1});
    check_seqs(2, {613, 17}, {1, 1});
    check_seqs(4, {17, 33, 129, 613}, {2, 1, 1, 2});

    // (c) one batched V store for every sequence of a step.
    check_store_rows(1);
    check_store_rows(4);

    // (d) single-sequence decode at short, medium and long key counts, starting with
    // the two shapes a real 22-token prompt takes: 21 tokens of a call and an 86-key
    // span.  That is the shape whose record block once overran the scratch and faulted
    // the card, so it is now a contract rather than a smoke test.
    check_split_k(21, false);
    check_split_k(86, false);
    check_split_k(23, false);
    check_split_k(513, false);
    check_split_k(4200, false);
    // The fused long-context path starts at 4097 keys; 4097, 6000 and 8193 cross its
    // first window boundary, several windows, and the split split at kMaxSplits.
    check_split_k(4097, false);
    check_split_k(4097, false, true);
    check_split_k(6000, false);
    check_split_k(8193, false, true);
    check_split_k(513, true);

    std::printf("turbo3 overhaul contract: PASS\n");
    return 0;
}
