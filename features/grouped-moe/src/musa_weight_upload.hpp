#pragma once

#if defined(__MUSA_BUILD__)
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace herd::grouped_moe {

// Only the thread calling Engine::load submits transfers. The pack workers
// finish before each copy. Never retain pinned storage until decode or teardown.
class MusaWeightUpload {
public:
    static bool enabled() noexcept {
        const char* v = std::getenv("HERD_MUSA_LOAD_PINNED");
        if (!v || !*v || (v[0] == '0' && !v[1])) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-x103] invalid HERD_MUSA_LOAD_PINNED='%s' (expected unset, '', 0, or 1)\n", v);
        std::abort();
    }

    explicit MusaWeightUpload(const void* owner, bool use_pinned = enabled()) noexcept
        : owner_(use_pinned ? owner : nullptr), previous_(std::exchange(active_, this)) {}
    MusaWeightUpload(const MusaWeightUpload&) = delete;
    MusaWeightUpload& operator=(const MusaWeightUpload&) = delete;

    ~MusaWeightUpload() {
        active_ = previous_;
        if (const auto err = release(); err != cudaSuccess) {
            std::fprintf(stderr, "[herd-x103] freeing pinned upload buffer: %s\n", cudaGetErrorString(err));
        }
    }

    static bool active_for(const void* owner) noexcept {
        return active_ && owner && active_->owner_ == owner;
    }

    // Bounded 4 MiB pinned H2D helper for lazy post-load uploads when enabled().
    static cudaError_t copy_pinned(void* dst, const void* src, size_t bytes,
                                   cudaStream_t stream = nullptr) noexcept {
        if (!enabled()) {
            return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        }
        if (!bytes) return cudaSuccess;
        if (!dst || !src) return cudaErrorInvalidValue;
        const size_t buf_bytes = std::min(capacity, bytes);
        void* buffer = nullptr;
        const auto alloc_err = cudaMallocHost(&buffer, buf_bytes);
        if (alloc_err != cudaSuccess || !buffer) {
            return alloc_err != cudaSuccess ? alloc_err : cudaErrorMemoryAllocation;
        }
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buf_bytes, bytes - offset);
            std::memcpy(buffer, static_cast<const unsigned char*>(src) + offset, n);
            auto err = cudaMemcpyAsync(static_cast<unsigned char*>(dst) + offset, buffer, n,
                                       cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                if (const auto drain = cudaDeviceSynchronize(); drain != cudaSuccess) {
                    std::fprintf(stderr, "[herd-x103] lazy pinned upload failed (%d), device drain failed (%d); "
                                         "retaining pinned buffer until process exit\n", int(err), int(drain));
                } else {
                    (void)cudaFreeHost(buffer);
                }
                return err;
            }
            offset += n;
        }
        return cudaFreeHost(buffer);
    }

    static cudaError_t copy(const void* owner, cudaStream_t stream, void* dst, const void* src, size_t bytes) {
        if (!active_for(owner)) {
            return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        }
        auto* upload = active_;
        if (upload->failure_ != cudaSuccess) return upload->failure_;
        if (!bytes) return cudaSuccess;
        if (!stream || !dst || !src) return cudaErrorInvalidValue;
        if (!upload->buffer_) {
            void* buffer = nullptr;
            const auto err = cudaMallocHost(&buffer, capacity);
            if (err != cudaSuccess || !buffer) {
                upload->failure_ = err != cudaSuccess ? err : cudaErrorMemoryAllocation;
                return upload->failure_;
            }
            upload->buffer_ = buffer;
        }
        // st_ is created inside load. Order these writes after the arena zero
        // on that stream and finish DMA before reusing this single buffer.
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(capacity, bytes - offset);
            std::memcpy(upload->buffer_, static_cast<const unsigned char*>(src) + offset, n);
            auto err = cudaMemcpyAsync(static_cast<unsigned char*>(dst) + offset, upload->buffer_, n,
                                       cudaMemcpyHostToDevice, stream);
            if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return upload->stop_transfer(err);
            offset += n;
            ++upload->chunks_;
        }
        upload->bytes_ += bytes;
        return cudaSuccess;
    }

    void finish(int device = 0) {
        if (failure_ != cudaSuccess) {
            throw std::runtime_error(std::string("pinned upload failed: ") + cudaGetErrorString(failure_));
        }
        if (!buffer_) return;
        if (const auto err = release(); err != cudaSuccess) {
            throw std::runtime_error(std::string("freeing pinned upload buffer: ") + cudaGetErrorString(err));
        }
        std::fprintf(stderr, "[herd-x103] pinned_upload bytes=%zu chunks=%zu dev=%d\n", bytes_, chunks_, device);
    }

private:
    cudaError_t stop_transfer(cudaError_t err) noexcept {
        failure_ = err;
        // Submission and synchronization may both report an earlier async failure.
        // Do not reclaim the DMA source unless the device confirms completion.
        if (const auto drain = cudaDeviceSynchronize(); drain != cudaSuccess) {
            buffer_ = nullptr;
            std::fprintf(stderr, "[herd-x103] upload failed (%d), device drain failed (%d); "
                                 "retaining pinned buffer until process exit\n", int(err), int(drain));
        }
        return err;
    }

    cudaError_t release() noexcept {
        return buffer_ ? cudaFreeHost(std::exchange(buffer_, nullptr)) : cudaSuccess;
    }

    static constexpr size_t capacity = size_t(4) << 20;
    static inline thread_local MusaWeightUpload* active_ = nullptr;
    const void* owner_;
    MusaWeightUpload* previous_;
    void* buffer_ = nullptr;
    cudaError_t failure_ = cudaSuccess;
    size_t bytes_ = 0;
    size_t chunks_ = 0;
};

} // namespace herd::grouped_moe
