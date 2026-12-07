#include "vmm_kv_plane.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "vmm_cuda_compat.hpp"
#else
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

namespace herd::vmm {
namespace {

static_assert(sizeof(hipMemGenericAllocationHandle_t) <= sizeof(std::uint64_t),
              "hipMemGenericAllocationHandle_t must fit in uint64_t");

constexpr std::size_t kPreferredMinChunkBytes = 65536;  // 64 KiB
[[maybe_unused]] constexpr std::size_t kSettleBytes = std::size_t(4) << 20;

template <typename H>
inline std::uint64_t encode_handle(H h) noexcept {
    if constexpr (std::is_pointer_v<H>) {
        return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(h));
    } else {
        return static_cast<std::uint64_t>(h);
    }
}

template <typename H = hipMemGenericAllocationHandle_t>
inline H decode_handle(std::uint64_t raw) noexcept {
    if constexpr (std::is_pointer_v<H>) {
        return reinterpret_cast<H>(static_cast<std::uintptr_t>(raw));
    } else {
        return static_cast<H>(raw);
    }
}

inline std::size_t align_up(std::size_t value, std::size_t align) noexcept {
    const std::size_t rem = value % align;
    return rem == 0 ? value : value + (align - rem);
}

inline std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0) ? 0 : (1 + (num - 1) / den);
}

inline bool mul_overflows(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<std::size_t>::max)() / a) return true;
    out = a * b;
    return false;
}

inline hipMemAllocationProp make_device_prop(int device) noexcept {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    return prop;
}

inline hipMemAccessDesc make_rw_access(int device) noexcept {
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = device;
    access.flags = hipMemAccessFlagsProtReadWrite;
    return access;
}

struct DeviceGuard {
    int prev_device = -1;
    bool switched = false;

    explicit DeviceGuard(int target) noexcept {
        if (hipGetDevice(&prev_device) == hipSuccess && prev_device != target) {
            if (hipSetDevice(target) == hipSuccess) {
                switched = true;
            }
        }
    }

    ~DeviceGuard() noexcept {
        if (switched && prev_device >= 0) {
            (void)hipSetDevice(prev_device);
        }
    }
};

// Chesterton fence from upstream Engine::vmm_settle() (engine.cpp:1188-1204):
// On Linux ROCm, hipMemMap queues async SDMA page-table updates that user-mode
// compute queues do not wait for. A 4 MiB hipMalloc+hipFree forces KFD to
// synchronize queued page-table updates and flush the GPU TLB before any kernel
// accesses the newly mapped pages.
void vmm_settle(int device) noexcept {
#if !defined(_WIN32) && !(defined(__CUDACC__) && !defined(__HIPCC__))
    static const bool settle_off = []() noexcept {
        const char* v = std::getenv("STRATA_VMM_SETTLE");
        return v != nullptr && v[0] == '0';
    }();
    if (settle_off) return;

    DeviceGuard guard(device);
    void* p = nullptr;
    if (hipMalloc(&p, kSettleBytes) == hipSuccess) {
        (void)hipFree(p);
    } else {
        (void)hipGetLastError();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
#else
    (void)device;
#endif
}

struct PlaneRegistry {
    std::mutex mutex;
    std::map<const void*, const VmmKvPlane*> planes;
};

PlaneRegistry& registry() {
    // Reservations are owned by engine instances and destroyed before process exit.
    static PlaneRegistry instance;
    return instance;
}

void move_registration(const void* address, const VmmKvPlane* to) noexcept {
    if (!address) return;
    auto& r = registry();
    const std::lock_guard lock(r.mutex);
    r.planes.find(address)->second = to;
}

inline void* chunk_ptr(void* base, std::size_t chunk_index, std::size_t chunk_bytes) noexcept {
    return static_cast<std::uint8_t*>(base) + chunk_index * chunk_bytes;
}

// After unmapping, there is no safe way to report the chunk as mapped or to
// reuse its VA while losing ownership of the handle. Fail closed on driver
// release errors, including errors on cleanup paths that cannot report failure.
void release_handle(hipMemGenericAllocationHandle_t handle) noexcept {
    const auto err = hipMemRelease(handle);
    if (err != hipSuccess) {
        std::fprintf(stderr, "VmmKvPlane: hipMemRelease: %s\n", hipGetErrorString(err));
        std::abort();
    }
}

void unmap_for_cleanup(void* ptr, std::size_t bytes) noexcept {
    const auto err = hipMemUnmap(ptr, bytes);
    if (err != hipSuccess) {
        std::fprintf(stderr, "VmmKvPlane: cleanup hipMemUnmap: %s\n", hipGetErrorString(err));
        std::abort();
    }
}

// ROCm can retain unmapped BOs until the reservation itself is released.
// Keep survivor handles and restore their mappings *at the same addresses*:
// published layer pointers and captured step graphs embed those addresses.
void release_punched_backing(void* va, std::size_t reserved, std::size_t chunk,
                             int device, std::vector<std::uint64_t>& handles, bool defer_settle = false,
                             std::size_t hole_begin = 0, std::size_t hole_end = 0) {
#if defined(__linux__) && !(defined(__CUDACC__) && !defined(__HIPCC__))
    const auto must = [](hipError_t err, const char* op) {
        if (err == hipSuccess) return;
        std::fprintf(stderr, "VmmKvPlane: %s during VA recycle: %s\n", op, hipGetErrorString(err));
        std::abort();
    };
    for (std::size_t c = 0; c < handles.size();) {
        if (!handles[c]) { ++c; continue; }
        const auto first = c++;
        while (c < handles.size() && handles[c]) ++c;
        unmap_for_cleanup(chunk_ptr(va, first, chunk), (c - first) * chunk);
    }
    for (auto c = hole_begin; c < hole_end; ++c) if (handles[c]) {
        release_handle(decode_handle(handles[c]));
        handles[c] = 0;
    }
    must(hipMemAddressFree(va, reserved), "hipMemAddressFree");
    void* restored = nullptr;
    must(hipMemAddressReserve(&restored, reserved, 0, va, 0), "hipMemAddressReserve");
    if (restored != va) {
        std::fprintf(stderr, "VmmKvPlane: VA moved; published KV and graph addresses are invalid\n");
        std::abort();
    }
    const auto access = make_rw_access(device);
    for (std::size_t c = 0; c < handles.size(); ++c) {
        if (!handles[c]) continue;
        void* at = chunk_ptr(va, c, chunk);
        must(hipMemMap(at, chunk, 0, decode_handle(handles[c]), 0), "hipMemMap survivor");
    }
    for (std::size_t c = 0; c < handles.size();) {
        if (!handles[c]) { ++c; continue; }
        const auto first = c++;
        while (c < handles.size() && handles[c]) ++c;
        must(hipMemSetAccess(chunk_ptr(va, first, chunk), (c - first) * chunk, &access, 1),
             "hipMemSetAccess survivors");
    }
    if (!defer_settle) vmm_settle(device);
#else
    (void)va;
    (void)reserved;
    (void)chunk;
    (void)device;
    (void)handles;
    (void)defer_settle;
    (void)hole_begin;
    (void)hole_end;
#endif
}

}  // namespace

bool query_vmm_support(int device, std::size_t* out_min_granularity) noexcept {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (cuInit(0) != CUDA_SUCCESS) return false;
#endif
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, device) != hipSuccess ||
        supported == 0) {
        (void)hipGetLastError();
        return false;
    }
    const hipMemAllocationProp prop = make_device_prop(device);
    std::size_t gran_rec = 0;
    if (hipMemGetAllocationGranularity(&gran_rec, &prop, hipMemAllocationGranularityRecommended) != hipSuccess ||
        gran_rec == 0) {
        (void)hipGetLastError();
        if (hipMemGetAllocationGranularity(&gran_rec, &prop, hipMemAllocationGranularityMinimum) != hipSuccess ||
            gran_rec == 0) {
            (void)hipGetLastError();
            return false;
        }
    }
    if (out_min_granularity != nullptr) {
        *out_min_granularity = gran_rec;
    }
    return true;
}

void settle_mappings(int device) noexcept { vmm_settle(device); }

bool VmmBlock::allocate(std::size_t bytes, int device) {
    std::size_t gran = 0;
    if (!query_vmm_support(device, &gran)) return false;
    gran = align_up((std::max)(std::size_t(2) << 20, gran), gran);
    const std::size_t rounded = align_up(bytes, gran);
    DeviceGuard guard(device);
    void* va = nullptr;
    if (hipMemAddressReserve(&va, rounded, gran, nullptr, 0) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    const auto prop = make_device_prop(device);
    const auto access = make_rw_access(device);
    hipMemGenericAllocationHandle_t handle{};
    auto err = hipMemCreate(&handle, rounded, &prop, 0);
    if (err == hipSuccess) {
        err = hipMemMap(va, rounded, 0, handle, 0);
        if (err == hipSuccess) {
            err = hipMemSetAccess(va, rounded, &access, 1);
            if (err == hipSuccess) {
                va_ = va;
                bytes_ = rounded;
                handle_ = encode_handle(handle);
                device_ = device;
                return true;
            }
            unmap_for_cleanup(va, rounded);
        }
        release_handle(handle);
    }
    if (hipMemAddressFree(va, rounded) != hipSuccess) std::abort();
    (void)hipGetLastError();
    return false;
}

VmmBlock::~VmmBlock() noexcept {
    if (!va_) return;
    DeviceGuard guard(device_);
    unmap_for_cleanup(va_, bytes_);
    release_handle(decode_handle(handle_));
    if (hipMemAddressFree(va_, bytes_) != hipSuccess) std::abort();
}

VmmKvPlane::~VmmKvPlane() noexcept {
    release();
}

VmmKvPlane::VmmKvPlane(VmmKvPlane&& other) noexcept
    : va_(std::exchange(other.va_, nullptr)),
      device_(std::exchange(other.device_, 0)),
      max_rows_(std::exchange(other.max_rows_, 0)),
      row_bytes_(std::exchange(other.row_bytes_, 0)),
      chunk_bytes_(std::exchange(other.chunk_bytes_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)),
      mapped_chunks_(std::exchange(other.mapped_chunks_, 0)),
      punched_chunks_(std::exchange(other.punched_chunks_, 0)),
      total_punched_bytes_(std::exchange(other.total_punched_bytes_, 0)),
      handles_(std::move(other.handles_)) { move_registration(va_, this); }

VmmKvPlane& VmmKvPlane::operator=(VmmKvPlane&& other) noexcept {
    if (this == &other) return *this;
    release();
    va_ = std::exchange(other.va_, nullptr);
    device_ = std::exchange(other.device_, 0);
    max_rows_ = std::exchange(other.max_rows_, 0);
    row_bytes_ = std::exchange(other.row_bytes_, 0);
    chunk_bytes_ = std::exchange(other.chunk_bytes_, 0);
    reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
    mapped_chunks_ = std::exchange(other.mapped_chunks_, 0);
    punched_chunks_ = std::exchange(other.punched_chunks_, 0);
    total_punched_bytes_ = std::exchange(other.total_punched_bytes_, 0);
    handles_ = std::move(other.handles_);
    move_registration(va_, this);
    return *this;
}

bool VmmKvPlane::reserve(std::size_t max_rows, std::size_t row_bytes, int device, void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
#else
    (void)stream;
#endif
    release();
    if (max_rows == 0 || row_bytes == 0 || device < 0) return false;

    std::size_t gran_min = 0;
    if (!query_vmm_support(device, &gran_min)) return false;

    const std::size_t chunk_bytes = align_up((std::max)(kPreferredMinChunkBytes, gran_min), gran_min);
    std::size_t raw_bytes = 0;
    if (mul_overflows(max_rows, row_bytes, raw_bytes)) return false;
    if (raw_bytes > (std::numeric_limits<std::size_t>::max)() - chunk_bytes) return false;
    const std::size_t reserved = align_up(raw_bytes, chunk_bytes);
    const std::size_t num_chunks = reserved / chunk_bytes;
    // Allocate host metadata before acquiring the VA reservation.
    handles_.assign(num_chunks, 0);

    DeviceGuard guard(device);
    void* va = nullptr;
    if (hipMemAddressReserve(&va, reserved, chunk_bytes, nullptr, 0) != hipSuccess || va == nullptr) {
        handles_.clear();
        (void)hipGetLastError();
        return false;
    }

    try {
        auto& r = registry();
        const std::lock_guard lock(r.mutex);
        r.planes.emplace(va, this);
        va_ = va;
        device_ = device;
        max_rows_ = max_rows;
        row_bytes_ = row_bytes;
        chunk_bytes_ = chunk_bytes;
        reserved_bytes_ = reserved;
    } catch (...) {
        if (hipMemAddressFree(va, reserved) != hipSuccess) std::abort();
        handles_.clear();
        throw;
    }
    return true;
}

bool VmmKvPlane::map_chunks(const std::vector<Mapping>& missing, void* stream) {
    if (missing.empty()) return true;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
#endif
    const int device = missing.front().plane->device_;
    DeviceGuard guard(device);
    const hipMemAllocationProp prop = make_device_prop(device);
    const hipMemAccessDesc access = make_rw_access(device);
    std::size_t made = 0;
    const auto rollback = [&]() noexcept {
        while (made) {
            const auto [plane, idx] = missing[--made];
            unmap_for_cleanup(chunk_ptr(plane->va_, idx, plane->chunk_bytes_), plane->chunk_bytes_);
            release_handle(decode_handle(plane->handles_[idx]));
            plane->handles_[idx] = 0;
            --plane->mapped_chunks_;
        }
        (void)hipGetLastError();
    };

    for (const auto [plane, idx] : missing) {
        const auto bytes = plane->chunk_bytes_;
        hipMemGenericAllocationHandle_t handle{};
        const auto created = hipMemCreate(&handle, bytes, &prop, 0);
        if (created != hipSuccess) {
            std::fprintf(stderr, "[herd-vmm] hipMemCreate failed: status=%d (%s) device=%d chunk=%zu bytes=%zu\n",
                         int(created), hipGetErrorString(created), device, idx, bytes);
            rollback();
            return false;
        }
        void* ptr = chunk_ptr(plane->va_, idx, bytes);
        const auto mapped = hipMemMap(ptr, bytes, 0, handle, 0);
        if (mapped != hipSuccess) {
            std::fprintf(stderr, "[herd-vmm] hipMemMap failed: status=%d (%s) device=%d chunk=%zu bytes=%zu\n",
                         int(mapped), hipGetErrorString(mapped), device, idx, bytes);
            release_handle(handle);
            rollback();
            return false;
        }
        plane->handles_[idx] = encode_handle(handle);
        ++plane->mapped_chunks_;
        ++made;
    }

    const auto contiguous = [&](std::size_t& i, auto&& op) {
        const auto [plane, idx] = missing[i++];
        std::size_t end = idx + 1;
        while (i < missing.size() && missing[i].plane == plane && missing[i].index == end) {
            ++i;
            ++end;
        }
        const auto bytes = plane->chunk_bytes_;
        return op(chunk_ptr(plane->va_, idx, bytes), (end - idx) * bytes);
    };
    for (std::size_t i = 0; i < missing.size();) {
        const auto status = contiguous(i, [&](void* base, std::size_t bytes) { return hipMemSetAccess(base, bytes, &access, 1); });
        if (status != hipSuccess) {
            std::fprintf(stderr, "[herd-vmm] hipMemSetAccess failed: status=%d (%s) device=%d\n",
                         int(status), hipGetErrorString(status), device);
            rollback();
            return false;
        }
    }
    // Settle all ROCm Linux VMM page tables before issuing any stream clear.
    vmm_settle(device);
    const auto hip_stream = reinterpret_cast<hipStream_t>(stream);
    for (std::size_t i = 0; i < missing.size();) {
        const auto status = contiguous(i, [&](void* base, std::size_t bytes) { return hipMemsetAsync(base, 0, bytes, hip_stream); });
        if (status != hipSuccess) {
            std::fprintf(stderr, "[herd-vmm] hipMemsetAsync failed: status=%d (%s) device=%d\n",
                         int(status), hipGetErrorString(status), device);
            if (hipStreamSynchronize(hip_stream) != hipSuccess) std::abort();
            rollback();
            return false;
        }
    }
    return true;
}

bool VmmKvPlane::ensure_mapped(std::size_t first_row, std::size_t end_row, void* stream) {
    VmmKvPlane* plane = this;
    return ensure_mapped(&plane, 1, first_row, end_row, stream);
}

bool VmmKvPlane::ensure_mapped(VmmKvPlane* const* planes, std::size_t count,
                               std::size_t first_row, std::size_t end_row, void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cudaStreamCaptureStatus capture;
    const auto capture_status = cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture);
    if (capture_status != cudaSuccess) {
        std::fprintf(stderr, "[herd-vmm] cudaStreamIsCapturing failed: status=%d (%s) rows=[%zu,%zu)\n",
                     int(capture_status), cudaGetErrorString(capture_status), first_row, end_row);
        return false;
    }
    if (capture != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "[herd-vmm] mapping denied during CUDA stream capture: capture=%d rows=[%zu,%zu)\n",
                     int(capture), first_row, end_row);
        return false;
    }
#endif
    if (end_row <= first_row || count == 0) return true;
    std::vector<Mapping> missing;
    for (std::size_t i = 0; i < count; ++i) {
        auto* plane = planes[i];
        if (!plane->va_ || end_row > plane->max_rows_ || plane->device_ != planes[0]->device_) {
            std::fprintf(stderr, "[herd-vmm] invalid mapping plane=%zu reserved=%d rows=[%zu,%zu) max_rows=%zu device=%d expected_device=%d\n",
                         i, int(plane->va_ != nullptr), first_row, end_row, plane->max_rows_, plane->device_, planes[0]->device_);
            return false;
        }
        const auto bytes = plane->chunk_bytes_;
        const auto first = first_row * plane->row_bytes_ / bytes;
        const auto end = ceil_div(end_row * plane->row_bytes_, bytes);
        for (auto c = first; c < end; ++c)
            if (plane->handles_[c] == 0) missing.push_back({plane, c});
    }
    return map_chunks(missing, stream);
}

bool VmmKvPlane::ensure_ranges(const Range* ranges, std::size_t count, void* stream) {
    if (!count) return true;
    std::vector<Mapping> missing;
    const int device = ranges[0].plane->device_;
    for (std::size_t i = 0; i < count; ++i) {
        const auto [plane, first, end] = ranges[i];
        if (end <= first) continue;
        if (!plane->va_ || end > plane->max_rows_ || plane->device_ != device) return false;
        const auto bytes = plane->chunk_bytes_;
        const auto last = ceil_div(end * plane->row_bytes_, bytes);
        for (auto c = first * plane->row_bytes_ / bytes; c < last; ++c)
            if (!plane->handles_[c]) missing.push_back({plane, c});
    }
    return map_chunks(missing, stream);
}

void VmmKvPlane::punch_indices(std::size_t first_row, std::size_t end_row,
                               std::size_t& first, std::size_t& end) const noexcept {
    first = end = 0;
    const std::size_t clamped_end = (std::min)(end_row, max_rows_);
    if (!va_ || clamped_end <= first_row) return;
    first = ceil_div(first_row * row_bytes_, chunk_bytes_);
    // At the reservation end any rounded-up padding shares no live row.
    end = clamped_end == max_rows_ ? handles_.size() : clamped_end * row_bytes_ / chunk_bytes_;
}

std::size_t VmmKvPlane::punchable_bytes(std::size_t first_row, std::size_t end_row) const noexcept {
    std::size_t first, end, live = 0;
    punch_indices(first_row, end_row, first, end);
    for (auto c = first; c < end; ++c) live += handles_[c] != 0;
    return live * chunk_bytes_;
}

std::size_t VmmKvPlane::missing_bytes(std::size_t first_row, std::size_t end_row) const noexcept {
    if (!va_ || end_row <= first_row || end_row > max_rows_) return 0;
    const auto first = first_row * row_bytes_ / chunk_bytes_;
    const auto end = ceil_div(end_row * row_bytes_, chunk_bytes_);
    std::size_t missing = 0;
    for (auto c = first; c < end; ++c) missing += handles_[c] == 0;
    return missing * chunk_bytes_;
}

std::size_t VmmKvPlane::punch_hole(std::size_t first_row, std::size_t end_row, void* stream,
                                   bool already_synced, bool defer_settle) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return 0;
#endif
    std::size_t c_begin, c_end;
    punch_indices(first_row, end_row, c_begin, c_end);
    if (c_begin >= c_end) return 0;

    bool any_live = false;
    for (std::size_t c = c_begin; c < c_end; ++c) {
        if (handles_[c] != 0) {
            any_live = true;
            break;
        }
    }
    if (!any_live) return 0;

    DeviceGuard guard(device_);
    if (!already_synced) {
        const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (hipStreamSynchronize(hip_stream) != hipSuccess) {
            (void)hipGetLastError();
            return 0;
        }
    }

#if defined(__linux__) && !(defined(__CUDACC__) && !defined(__HIPCC__))
    // Recycling already unmaps the survivors. Unmap whole contiguous runs
    // in one pass, then drop the dead handles before restoring survivors.
    std::size_t removed = 0;
    for (auto c = c_begin; c < c_end; ++c) removed += handles_[c] != 0;
    release_punched_backing(va_, reserved_bytes_, chunk_bytes_, device_, handles_, defer_settle, c_begin, c_end);
    const std::size_t freed_bytes = removed * chunk_bytes_;
    mapped_chunks_ -= removed;
    punched_chunks_ += removed;
    total_punched_bytes_ += freed_bytes;
#else
    std::size_t freed_bytes = 0;
    for (std::size_t c = c_begin; c < c_end;) {
        if (!handles_[c]) { ++c; continue; }
        const std::size_t first = c++;
        while (c < c_end && handles_[c]) ++c;
        const std::size_t bytes = (c - first) * chunk_bytes_;
#if !(defined(__CUDACC__) && !defined(__HIPCC__))
        unmap_for_cleanup(chunk_ptr(va_, first, chunk_bytes_), bytes);
#endif
        for (auto j = first; j < c; ++j) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
            // CUDA requires the exact address and size of each mapping.
            unmap_for_cleanup(chunk_ptr(va_, j, chunk_bytes_), chunk_bytes_);
#endif
            release_handle(decode_handle(handles_[j]));
            handles_[j] = 0;
        }
        mapped_chunks_ -= c - first;
        punched_chunks_ += c - first;
        total_punched_bytes_ += bytes;
        freed_bytes += bytes;
    }
    (void)defer_settle;
#endif
    return freed_bytes;
}

SealBudget seal_budget(const void* const* bases, std::size_t count,
                       std::size_t seal_end, std::size_t tail_rows) {
    auto& r = registry();
    const std::lock_guard lock(r.mutex);
    SealBudget result;
    for (std::size_t i = 0; i < count; ++i) {
        const auto it = r.planes.find(bases[i]);
        if (it == r.planes.end()) continue;
        const auto& plane = *it->second;
        result.uses_vmm = true;
        if (seal_end > plane.max_rows()) continue;
        result.released += plane.punchable_bytes(0, seal_end);
        result.tail += plane.missing_bytes(seal_end, seal_end + (std::min)(tail_rows, plane.max_rows() - seal_end));
    }
    return result;
}

bool VmmKvPlane::is_range_mapped(std::size_t first_row, std::size_t end_row) const noexcept {
    if (end_row <= first_row) return true;
    if (va_ == nullptr || end_row > max_rows_) return false;

    const std::size_t byte_begin = first_row * row_bytes_;
    const std::size_t byte_end = end_row * row_bytes_;
    const std::size_t c_begin = byte_begin / chunk_bytes_;
    const std::size_t c_end = ceil_div(byte_end, chunk_bytes_);
    for (std::size_t c = c_begin; c < c_end; ++c) {
        if (handles_[c] == 0) return false;
    }
    return true;
}

std::size_t VmmKvPlane::mapped_end_row_from(std::size_t start_row) const noexcept {
    if (va_ == nullptr || handles_.empty()) return 0;
    if (start_row >= max_rows_) return max_rows_;

    // Row arithmetic mirrors reserve(): max_rows_ * row_bytes_ was overflow-checked.
    const std::size_t c_begin = (start_row * row_bytes_) / chunk_bytes_;
    if (c_begin >= handles_.size()) return max_rows_;

    std::size_t c = c_begin;
    while (c < handles_.size() && handles_[c] != 0) ++c;
    if (c >= handles_.size()) return max_rows_;

    // Floor, not ceil: the row straddling a byte boundary is not wholly mapped.
    const std::size_t hole_row = (c * chunk_bytes_) / row_bytes_;
    if (hole_row <= start_row) return start_row;
    return (std::min)(hole_row, max_rows_);
}

bool VmmKvPlane::has_hole_before(std::size_t end_row) const noexcept {
    if (end_row == 0) return false;
    if (va_ == nullptr || handles_.empty()) return true;
    const std::size_t clamped_end = (std::min)(end_row, max_rows_);
    if (clamped_end == 0) return false;

    const std::size_t c_end = ceil_div(clamped_end * row_bytes_, chunk_bytes_);
    const std::size_t c_hi = (std::min)(c_end, handles_.size());
    for (std::size_t c = 0; c < c_hi; ++c) {
        if (handles_[c] == 0) return true;
    }
    return false;
}

bool VmmKvPlane::copy_mapped_from(const VmmKvPlane& src, std::size_t end_row, void* stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
#endif
    if (this == &src) return true;
    if (va_ == nullptr || src.va_ == nullptr) return false;
    if (row_bytes_ != src.row_bytes_ || chunk_bytes_ != src.chunk_bytes_ || device_ != src.device_) {
        return false;
    }
    if (handles_.size() != src.handles_.size()) return false;
    if (end_row > max_rows_ || end_row > src.max_rows_) return false;

    const std::size_t c_end = (end_row == 0) ? 0 : ceil_div(end_row * row_bytes_, chunk_bytes_);

    std::vector<Mapping> to_map;
    std::vector<std::size_t> to_unmap;
    std::vector<std::size_t> to_copy;

    for (std::size_t c = 0; c < c_end; ++c) {
        if (src.handles_[c] != 0) {
            if (handles_[c] == 0) to_map.push_back({this, c});
            to_copy.push_back(c);
        } else if (handles_[c] != 0) {
            to_unmap.push_back(c);
        }
    }
    // Also unmap any stale chunks beyond end_row in `this` to keep topology clean.
    for (std::size_t c = c_end; c < handles_.size(); ++c) {
        if (handles_[c] != 0) to_unmap.push_back(c);
    }

    // Zero-fill newly mapped chunks: a mid-copy failure then leaves defined zeros
    // rather than uninitialized VRAM that a later decode could read as live KV.
    if (!map_chunks(to_map, stream)) return false;

    DeviceGuard guard(device_);
    const hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);

    if (!to_unmap.empty()) {
        if (hipStreamSynchronize(hip_stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        for (std::size_t c : to_unmap) {
            if (handles_[c] == 0) continue;
            void* ptr = chunk_ptr(va_, c, chunk_bytes_);
            const hipMemGenericAllocationHandle_t h = decode_handle(handles_[c]);
            if (hipMemUnmap(ptr, chunk_bytes_) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            release_handle(h);
            handles_[c] = 0;
            --mapped_chunks_;
        }
        release_punched_backing(va_, reserved_bytes_, chunk_bytes_, device_, handles_);
    }

    for (std::size_t i = 0; i < to_copy.size();) {
        const std::size_t c = to_copy[i++];
        std::size_t end = c + 1;
        while (i < to_copy.size() && to_copy[i] == end) { ++i; ++end; }
        void* dst_p = chunk_ptr(va_, c, chunk_bytes_);
        const void* src_p = chunk_ptr(src.va_, c, chunk_bytes_);
        // Copy one contiguous live run, clipped before any rejected draft.
        const auto bytes = (std::min)(end * chunk_bytes_, end_row * row_bytes_) - c * chunk_bytes_;
        if (hipMemcpyAsync(dst_p, src_p, bytes, hipMemcpyDeviceToDevice, hip_stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    return true;
}

void VmmKvPlane::release() noexcept {
    if (va_ != nullptr) {
        auto& r = registry();
        {
            const std::lock_guard lock(r.mutex);
            r.planes.erase(va_);
        }
        DeviceGuard guard(device_);
#if defined(__linux__) && !(defined(__CUDACC__) && !defined(__HIPCC__))
        for (std::size_t c = 0; c < handles_.size();) {
            if (!handles_[c]) { ++c; continue; }
            const auto first = c++;
            while (c < handles_.size() && handles_[c]) ++c;
            unmap_for_cleanup(chunk_ptr(va_, first, chunk_bytes_), (c - first) * chunk_bytes_);
        }
#endif
        for (std::size_t c = 0; c < handles_.size(); ++c) {
            if (handles_[c] == 0) continue;
            const hipMemGenericAllocationHandle_t h = decode_handle(handles_[c]);
#if !defined(__linux__) || (defined(__CUDACC__) && !defined(__HIPCC__))
            unmap_for_cleanup(chunk_ptr(va_, c, chunk_bytes_), chunk_bytes_);
#endif
            release_handle(h);
            handles_[c] = 0;
        }
        const auto err = hipMemAddressFree(va_, reserved_bytes_);
        if (err != hipSuccess) {
            std::fprintf(stderr, "VmmKvPlane: hipMemAddressFree: %s\n", hipGetErrorString(err));
            std::abort();
        }
    }
    va_ = nullptr;
    device_ = 0;
    max_rows_ = 0;
    row_bytes_ = 0;
    chunk_bytes_ = 0;
    reserved_bytes_ = 0;
    mapped_chunks_ = 0;
    punched_chunks_ = 0;
    total_punched_bytes_ = 0;
    handles_.clear();
}

}  // namespace herd::vmm
