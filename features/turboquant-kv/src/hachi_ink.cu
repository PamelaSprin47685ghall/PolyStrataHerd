#include "hachi_ink_gpu.hpp"
#include "vmm_kv_plane.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>
#include <utility>

namespace herd::hachi_ink {
namespace {
constexpr int D = bfla_ink::head_width;
struct Packed {
    const float *means, *basis, *coeff, *exact, *values;
    const int* offsets;
    int rows, rank;
};
__global__ void decode(bfla_ink::Attention a, Packed bank) {
    const int d = threadIdx.x, row = blockIdx.y, h = blockIdx.x;
    const int kh = h / (a.heads / a.kv_heads), pos = a.first_position + row;
    const auto head = size_t(row) * a.heads + h;
    const auto out = head * D + d;
    const float q = a.q[out] * rsqrtf(float(D));
    __shared__ float partial[D], projected[D], mean_dot, m, sum, old, weight;
    partial[d] = q * bank.means[kh * D + d];
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (d < step) partial[d] += partial[d + step];
        __syncthreads();
    }
    if (!d) { mean_dot = partial[0]; m = a.sink[head]; sum = 1.f; }
    if (d < bank.rank) {
        float dot = 0;
        const float* axis = bank.basis + (size_t(kh) * bank.rank + d) * D;
        for (int i = 0; i < D; ++i) dot = fmaf(axis[i], a.q[head * D + i], dot);
        projected[d] = dot * rsqrtf(float(D));
    }
    __syncthreads();
    float val = 0;
    for (int k = 0; k <= pos; ++k) {
        const auto key = size_t(k) * a.kv_heads + kh;
        const bool sealed = k < bank.rows;
        const int exact = sealed ? bank.offsets[key] : -1;
        const bool scb = sealed && exact < 0;
        float dot = !sealed ? q * a.k[key * D + d] : exact >= 0 ? q * bank.exact[size_t(exact) * D + d] :
            (d < bank.rank ? projected[d] * bank.coeff[key * bank.rank + d] : 0.f);
        const int dist = pos - k;
        if (d < a.relative_dim && dist < a.relative_extent)
            dot = fmaf(a.r[head * a.relative_dim + d], a.relative_bias[size_t(dist) * a.relative_dim + d], dot);
        partial[d] = dot;
        __syncthreads();
        for (int step = 64; step; step /= 2) {
            if (d < step) partial[d] += partial[d + step];
            __syncthreads();
        }
        if (!d) {
            const float s = partial[0] + (scb ? mean_dot : 0.f), next = fmaxf(m, s);
            old = expf(m - next);
            weight = expf(s - next);
            sum = sum * old + weight;
            m = next;
        }
        __syncthreads();
        val = fmaf(weight, (sealed ? bank.values : a.v)[key * D + d], val * old);
        __syncthreads();
    }
    a.output[out] = (val / sum) / (1.f + expf(-a.gate[out]));
}

// Symmetric Jacobi eigensolver over the centered feature Gram, not over tokens.
// A fixed dimension keeps workspace independent of prefix length.
void basis_for(const float* keys, int n, int heads, int h, int rank, float* mean, float* basis) {
    std::vector<double> gram(D * D), axes(D * D), center(D);
    for (int j = 0; j < D; ++j) {
        for (int k = 0; k < n; ++k) center[j] += keys[(size_t(k) * heads + h) * D + j];
        mean[j] = center[j] /= n;
        axes[j * D + j] = 1;
    }
    for (int k = 0; k < n; ++k) {
        const float* x = keys + (size_t(k) * heads + h) * D;
        for (int i = 0; i < D; ++i) for (int j = i; j < D; ++j)
            gram[i * D + j] += (x[i] - center[i]) * (x[j] - center[j]);
    }
    double scale = 0;
    for (int i = 0; i < D; ++i) {
        scale = std::max(scale, gram[i * D + i]);
        for (int j = i + 1; j < D; ++j) gram[j * D + i] = gram[i * D + j];
    }
    for (int sweep = 0; sweep < 32; ++sweep) {
        bool changed = false;
        for (int i = 0; i < D; ++i) for (int j = i + 1; j < D; ++j) {
            const double b = gram[i * D + j];
            if (std::abs(b) <= scale * 1e-12) continue;
            changed = true;
            const double x = gram[i * D + i], y = gram[j * D + j];
            const double theta = 0.5 * std::atan2(2 * b, x - y), c = std::cos(theta), s = std::sin(theta);
            for (int z = 0; z < D; ++z) {
                if (z != i && z != j) {
                    const double u = gram[z * D + i], v = gram[z * D + j];
                    gram[z * D + i] = gram[i * D + z] = c * u + s * v;
                    gram[z * D + j] = gram[j * D + z] = -s * u + c * v;
                }
                const double u = axes[z * D + i], v = axes[z * D + j];
                axes[z * D + i] = c * u + s * v;
                axes[z * D + j] = -s * u + c * v;
            }
            gram[i * D + i] = c*c*x + 2*c*s*b + s*s*y;
            gram[j * D + j] = s*s*x - 2*c*s*b + c*c*y;
            gram[i * D + j] = gram[j * D + i] = 0;
        }
        if (!changed) break;
    }
    int order[D];
    std::iota(order, order + D, 0);
    std::stable_sort(order, order + D, [&](int i, int j) { return gram[i * D + i] > gram[j * D + j]; });
    for (int r = 0; r < rank; ++r) for (int d = 0; d < D; ++d) basis[r * D + d] = axes[d * D + order[r]];
}
bool same_slot(const Visit& a, const Visit& b) {
    return a.sequence == b.sequence && a.visit_slot == b.visit_slot;
}
Result geometry(const bfla_ink::Attention& a, bool swa) {
    return swa ? Result::swa_unsupported : bfla_ink::validate(a);
}
}
struct Bank::Impl {
    cudaStream_t stream;
    vmm::VmmKvPlane plane;
    Snapshot state{};
    Packed packed{};
    const float *native_k = nullptr, *native_v = nullptr;
    bool initialized = false, needs_rebuild = false;
    std::uint64_t graph = 0;

    Result outside_capture() const {
        if (!stream) return Result::invalid;
        cudaStreamCaptureStatus capturing;
        if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess) return Result::cuda_failure;
        return capturing == cudaStreamCaptureStatusNone ? Result::ok : Result::capture_active;
    }
    Result mutable_now() const {
        if (auto r = outside_capture(); r != Result::ok) return r;
        if (graph) return Result::graph_live;
        return cudaStreamSynchronize(stream) == cudaSuccess ? Result::ok : Result::cuda_failure;
    }
    void discard() {
        if (plane.valid()) {
            plane.punch_hole(0, plane.max_rows(), stream, true);
            plane.release();
        }
        packed = {};
        native_k = native_v = nullptr;
    }
    Result build(const Visit& v, const bfla_ink::Attention& a, bool swa, Policy p) {
        if (auto r = geometry(a, swa); r != Result::ok) return r;
        if (p.rank < 1 || p.rank >= D || p.exact_rows < 0 || p.recent_rows < 0 ||
            v.commit_epoch.committed > unsigned(a.capacity)) return Result::invalid;
        if (auto r = mutable_now(); r != Result::ok) return r;
        const int n = int(v.commit_epoch.committed), heads = a.kv_heads;
        if (!n) {
            discard();
            state = {v, p, heads}; initialized = true; needs_rebuild = false;
            return Result::ok;
        }
        const size_t count = size_t(n) * heads;
        if (count > INT_MAX) return Result::invalid;
        std::vector<float> keys(count * D), means(heads * D), axes(size_t(heads) * p.rank * D),
                           coeff(count * p.rank), exact;
        std::vector<int> offsets(count, -1), order(n);
        std::vector<double> residual(n);
        std::vector<kv::Range> images(a.image_count);
        if (cudaMemcpy(keys.data(), a.k, keys.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            (!images.empty() && cudaMemcpy(images.data(), a.image_spans, images.size() * sizeof(kv::Range),
                                          cudaMemcpyDeviceToHost) != cudaSuccess)) return Result::cuda_failure;
        for (int h = 0; h < heads; ++h) {
            float* mean = means.data() + h * D;
            float* basis = axes.data() + size_t(h) * p.rank * D;
            basis_for(keys.data(), n, heads, h, p.rank, mean, basis);
            for (int k = 0; k < n; ++k) {
                const size_t ix = size_t(k) * heads + h;
                const float* x = keys.data() + ix * D;
                double norm = 0;
                for (int d = 0; d < D; ++d) { const double z = x[d] - mean[d]; norm += z * z; }
                for (int r = 0; r < p.rank; ++r) {
                    double c = 0;
                    for (int d = 0; d < D; ++d) c += (x[d] - mean[d]) * basis[r * D + d];
                    coeff[ix * p.rank + r] = c;
                    norm -= c * c;
                }
                residual[k] = norm;
            }
            const auto preserve = [&](int k) {
                const size_t ix = size_t(k) * heads + h;
                if (offsets[ix] >= 0) return;
                offsets[ix] = int(exact.size() / D);
                exact.insert(exact.end(), keys.data() + ix * D, keys.data() + (ix + 1) * D);
            };
            for (int k = 0; k < n; ++k) {
                if (!k || k >= n - p.recent_rows || std::any_of(images.begin(), images.end(), [&](kv::Range span) {
                    return unsigned(k) >= span.first && unsigned(k) - span.first < span.count;
                })) preserve(k);
            }
            std::iota(order.begin(), order.end(), 0);
            const auto budget = std::min(p.exact_rows, n);
            if (budget) {
                std::partial_sort(order.begin(), order.begin() + budget, order.end(), [&](int i, int j) {
                    const bool eligible_i = offsets[size_t(i) * heads + h] < 0;
                    const bool eligible_j = offsets[size_t(j) * heads + h] < 0;
                    if (eligible_i != eligible_j) return eligible_i;
                    return residual[i] == residual[j] ? i < j : residual[i] > residual[j];
                });
                for (int j = 0; j < budget; ++j) preserve(order[j]);
            }
        }
        const size_t bytes = (means.size() + axes.size() + coeff.size() + exact.size() + count * D) * sizeof(float)
                           + count * sizeof(int);
        vmm::VmmKvPlane next;
        int device;
        if (cudaGetDevice(&device) != cudaSuccess) return Result::cuda_failure;
        size_t granularity;
        if (!vmm::query_vmm_support(device, &granularity)) return Result::vmm_failure;
        const size_t pages = (bytes - 1) / granularity + 1;
        if (!next.reserve(pages, granularity, device, stream) || !next.ensure_mapped(0, pages, stream))
            return Result::vmm_failure;
        auto* cursor = static_cast<std::byte*>(next.data());
        bool success = true;
        const auto upload = [&](const auto* data, size_t count, cudaMemcpyKind kind) {
            const auto* dest = reinterpret_cast<decltype(data)>(cursor);
            const auto size = count * sizeof(*data);
            if (success && size) success = cudaMemcpyAsync(cursor, data, size, kind, stream) == cudaSuccess;
            cursor += size;
            return dest;
        };
        const Packed built{upload(means.data(), means.size(), cudaMemcpyHostToDevice),
                           upload(axes.data(), axes.size(), cudaMemcpyHostToDevice),
                           upload(coeff.data(), coeff.size(), cudaMemcpyHostToDevice),
                           upload(exact.data(), exact.size(), cudaMemcpyHostToDevice),
                           upload(a.v, count * D, cudaMemcpyDeviceToDevice),
                           upload(offsets.data(), offsets.size(), cudaMemcpyHostToDevice), n, p.rank};
        if (cudaStreamSynchronize(stream) != cudaSuccess || !success) return Result::cuda_failure;
        discard();
        plane = std::move(next); packed = built;
        native_k = a.k; native_v = a.v;
        state = {v, p, heads}; initialized = true; needs_rebuild = false;
        return Result::ok;
    }
};
Bank::Bank(cudaStream_t s) : impl_(new Impl{s}) {}
Bank::~Bank() {
    if (impl_->plane.valid()) {
        if (impl_->mutable_now() != Result::ok) std::terminate();
        impl_->discard();
    }
}
Result Bank::on_commit(const Visit& v, const bfla_ink::Attention& a, bool swa, Policy p) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    if (impl_->initialized) {
        const auto& old = impl_->state.visit;
        if (!same_slot(old, v) || old.image != v.image ||
            v.commit_epoch.layout_generation != old.commit_epoch.layout_generation ||
            (v.commit_epoch.revision <= old.commit_epoch.revision &&
             !(impl_->needs_rebuild && v.commit_epoch == old.commit_epoch)) ||
            v.commit_epoch.committed < old.commit_epoch.committed) return Result::stale;
    }
    return impl_->build(v, a, false, p);
}
Result Bank::advance(const Visit& v) {
    const auto& old=impl_->state.visit;
    if (!impl_->plane.valid() || !same_slot(old,v) || old.image!=v.image ||
        old.commit_epoch.layout_generation!=v.commit_epoch.layout_generation ||
        v.commit_epoch.revision<=old.commit_epoch.revision ||
        v.commit_epoch.committed<old.commit_epoch.committed) return Result::stale;
    if (impl_->graph) return Result::graph_live;
    if (auto r=impl_->outside_capture();r!=Result::ok) return r;
    impl_->state.visit=v;
    return Result::ok;
}
Result Bank::on_rollback(const Visit& v, std::uint64_t keep) {
    const auto& old = impl_->state.visit;
    if (!impl_->initialized || !same_slot(old, v) || old.image != v.image || v.commit_epoch.committed != keep ||
        v.commit_epoch.layout_generation != old.commit_epoch.layout_generation ||
        v.commit_epoch.revision <= old.commit_epoch.revision) return Result::stale;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    // The basis and EB selection depend on every committed row, not just the
    // rows physically truncated. Invalidate all derived data after keep().
    impl_->discard(); impl_->state.visit = v; impl_->needs_rebuild = true;
    return Result::ok;
}
Result Bank::on_image_change(const Visit& v) {
    if (!impl_->initialized || !same_slot(impl_->state.visit, v) ||
        v.commit_epoch.revision <= impl_->state.visit.commit_epoch.revision) return Result::stale;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    impl_->discard(); impl_->state.visit = v; impl_->needs_rebuild = true;
    return Result::ok;
}
Result Bank::on_reset() {
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    impl_->discard(); impl_->initialized = false;
    return Result::ok;
}
Result Bank::save(const Visit& v, Snapshot& out) const {
    const auto& old = impl_->state.visit;
    if (!impl_->initialized || !same_slot(old, v) || old.image != v.image || !(old.commit_epoch == v.commit_epoch))
        return Result::stale;
    out = impl_->state;
    return Result::ok;
}
Result Bank::load(const Visit& v, const Snapshot& saved, const bfla_ink::Attention& a, bool swa) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    if (!same_slot(v, saved.visit) || v.image != saved.visit.image ||
        v.commit_epoch.revision < saved.visit.commit_epoch.revision ||
        v.commit_epoch.layout_generation != saved.visit.commit_epoch.layout_generation ||
        v.commit_epoch.committed != saved.visit.commit_epoch.committed || a.kv_heads != saved.kv_heads ||
        (impl_->initialized && (!same_slot(v, impl_->state.visit) ||
         v.commit_epoch.revision <= impl_->state.visit.commit_epoch.revision))) return Result::stale;
    return impl_->build(v, a, false, saved.policy);
}
Result Bank::copy_seq(const Visit& v, const Bank& source, const Visit& src,
                      const bfla_ink::Attention& a, bool swa) {
    Snapshot saved;
    if (auto r = source.save(src, saved); r != Result::ok) return r;
    if (this == &source || v.sequence == src.sequence) return Result::invalid;
    // Transfer only the rebuild recipe; destination owns its revision history.
    saved.visit.sequence = v.sequence;
    saved.visit.commit_epoch.revision = v.commit_epoch.revision;
    return load(v, saved, a, swa);
}
Result Bank::punch_native(const Visit& v, vmm::VmmKvPlane& k, vmm::VmmKvPlane& values,
                         std::size_t& bytes) {
    bytes = 0;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok || !impl_->plane.valid()) return Result::stale;
    const size_t width = size_t(snapshot.kv_heads) * D * sizeof(float);
    const size_t end = impl_->packed.rows;
    if (k.data() != impl_->native_k || values.data() != impl_->native_v ||
        &k == &values || k.device() != impl_->plane.device() || values.device() != k.device() ||
        k.row_bytes() != width || values.row_bytes() != width || k.max_rows() < end || values.max_rows() < end)
        return Result::invalid;
    if (auto r = impl_->mutable_now(); r != Result::ok) return r;
    bytes = k.punch_hole(0, end, impl_->stream, true);
    bytes += values.punch_hole(0, end, impl_->stream, true);
    return Result::ok;
}
Result Bank::acquire_graph(std::uint64_t epoch) {
    if (!epoch) return Result::invalid;
    if (auto r = impl_->outside_capture(); r != Result::ok) return r;
    if (impl_->graph) return Result::graph_live;
    impl_->graph = epoch;
    return Result::ok;
}
Result Bank::retire_graph(std::uint64_t epoch) {
    if (!epoch || impl_->graph != epoch) return Result::stale;
    if (auto r = impl_->outside_capture(); r != Result::ok) return r;
    if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) return Result::cuda_failure;
    impl_->graph = 0;
    return Result::ok;
}
Result Bank::attend(const Visit& v, const bfla_ink::Attention& a, bool swa, std::uint64_t epoch) {
    if (auto r = geometry(a, swa); r != Result::ok) return r;
    Snapshot snapshot;
    if (save(v, snapshot) != Result::ok) return Result::stale;
    cudaStreamCaptureStatus status;
    if (cudaStreamIsCapturing(impl_->stream, &status) != cudaSuccess) return Result::cuda_failure;
    if ((!epoch && status != cudaStreamCaptureStatusNone) || (epoch && epoch != impl_->graph)) return Result::graph_live;
    if (!impl_->plane.valid()) return Result::stale;
    if (a.kv_heads != snapshot.kv_heads || uint64_t(a.first_position) + a.rows > v.commit_epoch.committed) return Result::invalid;
    decode<<<dim3(a.heads, a.rows), D, 0, impl_->stream>>>(a, impl_->packed);
    return cudaGetLastError() == cudaSuccess ? Result::ok : Result::cuda_failure;
}
}
