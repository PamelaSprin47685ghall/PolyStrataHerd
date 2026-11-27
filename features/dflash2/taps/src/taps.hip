#include <dflash2/taps.hpp>
#include "tap_validate.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {

__global__ void capture_kernel(const float* rows, float* storage, TapTag* tags,
                               int capacity, int layer, int64_t position,
                               const int64_t* positions, int position_stride,
                               int nrows, uint64_t epoch, const uint64_t* device_epoch,
                               uint32_t* status) {
    if (device_epoch && *device_epoch == 0) return;
    // Every block validates the entire position batch, not a slice of it. The
    // rule is a pure function of the launch arguments, so all blocks compute
    // the same bits, and a row writes only when the whole batch is legal. A
    // partitioned check would let a block write while a later block discovers a
    // slot collision. Replicating the check needs no graph-unsafe temporary
    // allocation and no host synchronization.
    __shared__ uint32_t invalid;
    if (threadIdx.x == 0) {
        const uint32_t err =
            detail::tap_batch_error(positions, position_stride, nrows, position, capacity);
        if (err) atomicOr(status, err);
        // Read back the accumulated word because status is shared across the
        // eight sequential layer launches of one window: a layer whose
        // predecessor already failed must not write. That read is safe here
        // precisely because `err` is launch-uniform, so this block cannot miss a
        // peer's verdict about *this* batch; it can only see this launch's own
        // bits or an earlier launch's settled ones.
        invalid = err | atomicOr(status, uint32_t(0));
    }
    __syncthreads();
    if (invalid) return;
    const int row = int(blockIdx.x);
    const int64_t p = positions ? positions[int64_t(row) * position_stride] : position + row;
    const uint64_t generation = device_epoch ? *device_epoch : epoch;
    const uint64_t slot = uint64_t(p) % uint64_t(capacity);
    const uint64_t element = (slot * kTapLayers + uint64_t(layer)) * kTapWidth;
    for (int i = int(threadIdx.x); i < kTapWidth; i += int(blockDim.x))
        storage[element + i] = rows[uint64_t(row) * kTapWidth + i];
    __syncthreads();
    if (threadIdx.x == 0) tags[slot * kTapLayers + layer] = TapTag{p, generation};
}

} // namespace

int tap_index(int ordinal) noexcept {
    constexpr int indices[kTapLayers] = {2, 7, 12, 17, 23, 28, 33, 38};
    for (int i = 0; i < kTapLayers; ++i)
        if (indices[i] == ordinal) return i;
    return -1;
}

void capture_tap(const float* rows, float* storage, TapTag* tags, int capacity,
                 int ordinal, int64_t position, const int64_t* positions,
                 int position_stride, int nrows, uint64_t epoch,
                 const uint64_t* device_epoch, uint32_t* status, void* stream) {
    const int layer = tap_index(ordinal);
    if (!rows || !storage || !tags || !status || capacity <= 0 || nrows <= 0 ||
        nrows > capacity || layer < 0 || (positions && position_stride <= 0) ||
        (!positions && (position < 0 || position > std::numeric_limits<int64_t>::max() - nrows)))
        throw std::invalid_argument("DFlash2 tap capture: invalid pointer, shape, layer or position");
    hipLaunchKernelGGL(capture_kernel, dim3(nrows), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), rows, storage, tags, capacity,
                       layer, position, positions, position_stride, nrows, epoch, device_epoch, status);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess)
        throw std::runtime_error(std::string("DFlash2 tap capture: ") + hipGetErrorString(error));
}

} // namespace herd::dflash2
