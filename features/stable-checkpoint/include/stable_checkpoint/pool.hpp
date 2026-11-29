// stable-checkpoint/pool.hpp — reusable host memory for conversation-state blobs.
//
// A Spill heap block is one allocation of the model's state size (63 MiB for
// Qwen3.6), created and destroyed once per request that touches a checkpoint.
// Above glibc's mmap threshold such a block is an anonymous mapping, and this
// process's address space is watched by the AMD GPU driver's mmap invalidation
// notifier: one munmap of 63 MiB can block the calling thread inside
// __vm_munmap for about two seconds.  Keeping freed blocks and handing the same
// bytes to the next request removes both the munmap and the stall.
//
// Scope: only sizes in [kMinBytes, kMaxBytes] are pooled.  Everything else goes
// through the ordinary allocator, unchanged, and is released with delete[].
// When the module is not selected the adapter forwards every call: the binary
// then allocates exactly as the upstream engine does.
#pragma once

#include <cstddef>

namespace herd::stable_checkpoint {

inline constexpr std::size_t kMinBytes = std::size_t(8) << 20;
inline constexpr std::size_t kMaxBytes = std::size_t(256) << 20;

/// Set by register_seams(): true only when this module was selected for the
/// running process.  Until then every adapter call is the plain allocator.
void set_active(bool on);
bool active();

/// Bytes of reusable memory, or a plain allocation when the size is out of range,
/// the module is not selected, or the mapping failed.  Returns nullptr only when
/// the system has no memory, which is what the nothrow new[] it replaces does.
void* take(std::size_t bytes);

/// Return a block from take().  A pointer this pool did not hand out is freed
/// with delete[], so ordinary allocations stay valid.
void give(void* block);

/// Diagnostics: bytes this pool holds for reuse, and blocks it handed out.
std::size_t parked_bytes();
std::size_t live_blocks();

}  // namespace herd::stable_checkpoint

// The symbols tools/herd-redirect-spill-alloc.sh renames spill.cpp's references to.
// C linkage keeps the names stable across compilers and avoids an ABI guess.
extern "C" {
void* herd_sc_new_array_nothrow(std::size_t bytes, const void* tag) noexcept;
void herd_sc_delete_array(void* block) noexcept;
void herd_sc_delete_array_sized(void* block, std::size_t bytes) noexcept;
}
