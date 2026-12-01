#include "long_g64_hip_tile.hpp"

#include "saw/fine_key_gpu.hpp"
#include <hip/hip_runtime.h>

namespace herd::kv::long_g64 {
namespace {
namespace sg = herd::saw::gpu;
using herd::saw::diagnostic::PolyQ8ValueHead;

__global__ void convert(const std::uint16_t* k, const sg::Status* status,
                        PolyQ8ValueHead value, float* out_k, float* out_v) {
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const unsigned ch = threadIdx.x;
    const auto i = row * Layout::channels + ch;
    const auto v = herd::saw::diagnostic::load_poly_q8_value(value, row, ch);
    // Leave faults as NaN. TiledRead independently rejects every nonfinite
    // element before merging this tile, so no partial row may get published.
    out_k[i] = status[row] == sg::Status::ok
        ? __half2float(__ushort_as_half(k[i])) : __builtin_nanf("");
    out_v[i] = v.valid ? v.value : __builtin_nanf("");
}

hipError_t allocation(const void* ptr, std::size_t bytes, int device) {
    hipPointerAttribute_t attr{};
    auto err = hipPointerGetAttributes(&attr, ptr);
    if (err != hipSuccess) return err;
    if (attr.type != hipMemoryTypeDevice || attr.isManaged || attr.device != device)
        return hipErrorInvalidValue;
    void* base = nullptr;
    std::size_t total = 0;
    err = hipMemGetAddressRange(&base, &total, const_cast<void*>(ptr));
    if (err != hipSuccess) return err;
    const auto a = reinterpret_cast<std::uintptr_t>(ptr);
    const auto start = reinterpret_cast<std::uintptr_t>(base);
    if (!base || a < start || a - start > total || bytes > total - (a - start) ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - a) return hipErrorInvalidValue;
    return hipSuccess;
}
} // namespace

HipTileLoader::HipTileLoader(Layout layout, const void* arena, std::size_t arena_bytes,
                             void* scratch, std::size_t scratch_bytes, std::size_t tile_rows,
                             hipStream_t stream) noexcept
    : layout_(layout), arena_(static_cast<const std::byte*>(arena)),
      scratch_(static_cast<std::byte*>(scratch)), stream_(stream) {
    if (hip_tile_scratch(tile_rows, plan_) != Status::ok || !arena_ || !scratch_ ||
        !stream_ || arena_bytes < layout_.arena_bytes() || scratch_bytes < plan_.bytes) return;
    const auto a = reinterpret_cast<std::uintptr_t>(arena_);
    const auto s = reinterpret_cast<std::uintptr_t>(scratch_);
    if (a % alignof(std::uint16_t) || s % alignof(float) ||
        (a <= s ? s - a < layout_.arena_bytes() : a - s < plan_.bytes)) return;
    last_ = hipGetDevice(&device_);
    if (last_ == hipSuccess) last_ = allocation(arena_, layout_.arena_bytes(), device_);
    if (last_ == hipSuccess) last_ = allocation(scratch_, plan_.bytes, device_);
    if (last_ == hipSuccess) ready_ = Status::ok;
}

Status HipTileLoader::operator()(const ReadTile& t, float* host_k, float* host_v) noexcept {
    if (ready_ != Status::ok) return ready_;
    if (!host_k || !host_v) return Status::invalid;
    const auto checked = canonical_tile(layout_, t, plan_);
    if (checked != Status::ok) return checked;
    int device = -1;
    last_ = hipGetDevice(&device);
    if (last_ != hipSuccess || device != device_) return Status::invalid;
    hipStreamCaptureStatus capture{};
    last_ = hipStreamIsCapturing(stream_, &capture);
    if (last_ != hipSuccess || capture != hipStreamCaptureStatusNone) return Status::unsupported;
    static_assert(sizeof(sg::Status) == sizeof(std::uint32_t));
    auto* half_k = reinterpret_cast<std::uint16_t*>(scratch_ + plan_.half_k);
    auto* k_status = reinterpret_cast<sg::Status*>(scratch_ + plan_.k_status);
    auto* decoded_k = reinterpret_cast<float*>(scratch_ + plan_.decoded_k);
    auto* decoded_v = reinterpret_cast<float*>(scratch_ + plan_.decoded_v);
    const auto count = static_cast<std::size_t>(t.rows.count);
    const auto bytes = count * Layout::channels * sizeof(float);
    const sg::ConstFineKeyRows key{
        reinterpret_cast<const std::uint8_t*>(arena_ + t.planes[0].offset),
        reinterpret_cast<const std::uint16_t*>(arena_ + t.planes[1].offset), count};
    const PolyQ8ValueHead value{
        reinterpret_cast<const std::int8_t*>(arena_ + t.planes[2].offset),
        reinterpret_cast<const std::uint16_t*>(arena_ + t.planes[3].offset),
        t.planes[2].stride, t.planes[3].stride / sizeof(std::uint16_t), count};
    last_ = sg::decode_fine_key_g64_native_f16(key, 0, count, half_k, Layout::channels,
                                             k_status, stream_);
    if (last_ == hipSuccess) {
        hipLaunchKernelGGL(convert, dim3(static_cast<unsigned>(count)), dim3(Layout::channels),
                           0, stream_, half_k, k_status, value, decoded_k, decoded_v);
        last_ = hipGetLastError();
    }
    // Drain even after a failed dispatch. Do not submit asynchronous writes
    // into borrowed host buffers: after successful completion, copy tile
    // payloads synchronously so the caller never owns pending D2H writes.
    const auto fence = hipStreamSynchronize(stream_);
    if (last_ == hipSuccess) last_ = fence;
    if (last_ == hipSuccess) last_ = hipMemcpy(host_k, decoded_k, bytes, hipMemcpyDeviceToHost);
    if (last_ == hipSuccess) last_ = hipMemcpy(host_v, decoded_v, bytes, hipMemcpyDeviceToHost);
    if (last_ != hipSuccess) {
        ready_ = Status::poisoned; // Caller must retain/retire storage correctly.
        return ready_;
    }
    return Status::ok;
}
} // namespace herd::kv::long_g64
