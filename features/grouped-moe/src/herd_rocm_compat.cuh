#pragma once

#include <cstdint>

#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#define HERD_IMMA_BACKEND 1
#endif

// Anti-LICM register pin helper:
//   - On MUSA mp_21 (__MUSA_ARCH__): emits exact original "+R" inline asm (0-byte change).
//   - On HIP / non-MUSA: expands to ((void)0) so AMDGCN clang never sees MTGPU "+R" constraints.
#if defined(__MUSA_ARCH__)
#define HERD_KEEP_REG_1(a) asm volatile("" : "+R"(a) :: "memory")
#define HERD_KEEP_REG_2(a, b) asm volatile("" : "+R"(a), "+R"(b) :: "memory")
#define HERD_KEEP_REG_3(a, b, c) asm volatile("" : "+R"(a), "+R"(b), "+R"(c) :: "memory")
#define HERD_KEEP_REG_4(a, b, c, d) asm volatile("" : "+R"(a), "+R"(b), "+R"(c), "+R"(d) :: "memory")
#define HERD_KEEP_REG_5(a, b, c, d, e) asm volatile("" : "+R"(a), "+R"(b), "+R"(c), "+R"(d), "+R"(e) :: "memory")
#define HERD_KEEP_REG_6(a, b, c, d, e, f) asm volatile("" : "+R"(a), "+R"(b), "+R"(c), "+R"(d), "+R"(e), "+R"(f) :: "memory")
#else
#define HERD_KEEP_REG_1(a) ((void)0)
#define HERD_KEEP_REG_2(a, b) ((void)0)
#define HERD_KEEP_REG_3(a, b, c) ((void)0)
#define HERD_KEEP_REG_4(a, b, c, d) ((void)0)
#define HERD_KEEP_REG_5(a, b, c, d, e) ((void)0)
#define HERD_KEEP_REG_6(a, b, c, d, e, f) ((void)0)
#endif

// Cross-CTA global memory visibility barrier (SLC flush on mp_21, global __threadfence on HIP/CUDA).
#if defined(__MUSA_ARCH__)
#define HERD_DEVICE_FENCE_SLC() __musa_barrier_slc()
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#define HERD_DEVICE_FENCE_SLC() __threadfence()
#else
#define HERD_DEVICE_FENCE_SLC() ((void)0)
#endif

// Explicit global address-space pointer annotation for indirect pointer-table loads on AMDGCN:
// avoids flat_load_dwordx4 + forced lgkmcnt/vmcnt serialization when loading from void* const* slot tables.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#define HERD_GLOBAL_PTR(T) T __attribute__((address_space(1)))*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(ptr)))
#else
#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#endif

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>

// Upstream hip_compat/intrinsics.hpp maps __dp4a unconditionally to signed sdot4 and gates
// __shfl_*_sync on require_full_wave_mask(mask == 0xffffffffu) -> __builtin_trap().
// Rebind both cleanly here:
//   1. Type-safe C++ overloads dispatch unsigned uint32_t dot products to native v_dot4_u32_u8
//      (__builtin_amdgcn_udot4) and signed int32_t dot products to v_dot4_i32_i8 (__builtin_amdgcn_sdot4).
//   2. Wave32 shuffle/ballot map directly to native HIP __shfl_* / __ballot (0 traps on 0xffffu),
//      with constant-mask Wave32 XOR shuffles lowered directly to single-instruction ds_swizzle_b32.
namespace herd::rocm_compat {

__device__ __forceinline__ uint32_t dp4a(uint32_t a, uint32_t b, uint32_t c) noexcept {
    return __builtin_amdgcn_udot4(a, b, c, false);
}

__device__ __forceinline__ int32_t dp4a(int32_t a, int32_t b, int32_t c) noexcept {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
__device__ __forceinline__ uint32_t ds_swizzle_xor_u32(uint32_t u, int lane_mask) noexcept {
    if (lane_mask == 1)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (1  << 10) | 0x1f));
    if (lane_mask == 2)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (2  << 10) | 0x1f));
    if (lane_mask == 4)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (4  << 10) | 0x1f));
    if (lane_mask == 8)  return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (8  << 10) | 0x1f));
    if (lane_mask == 16) return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(u), (16 << 10) | 0x1f));
    return static_cast<uint32_t>(__shfl_xor(static_cast<int>(u), lane_mask, 32));
}
#endif

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(unsigned /*mask*/, T val, int lane_mask, int width = 32) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    if constexpr (sizeof(T) == 4) {
        if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && width == 32 &&
            (lane_mask == 1 || lane_mask == 2 || lane_mask == 4 || lane_mask == 8 || lane_mask == 16)) {
            uint32_t u = 0u;
            __builtin_memcpy(&u, &val, sizeof(u));
            const uint32_t r = ds_swizzle_xor_u32(u, lane_mask);
            T out;
            __builtin_memcpy(&out, &r, sizeof(out));
            return out;
        }
    }
#endif
    return __shfl_xor(val, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(unsigned /*mask*/, T val, unsigned delta, int width = 32) noexcept {
    return __shfl_down(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(unsigned /*mask*/, T val, unsigned delta, int width = 32) noexcept {
    return __shfl_up(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(unsigned /*mask*/, T val, int src_lane, int width = 32) noexcept {
    return __shfl(val, src_lane, width);
}

__device__ __forceinline__ unsigned int ballot_sync(unsigned /*mask*/, int pred) noexcept {
    return static_cast<unsigned int>(__ballot(pred));
}

__device__ __forceinline__ int all_sync(unsigned /*mask*/, int pred) noexcept {
    return __all(pred);
}

__device__ __forceinline__ int any_sync(unsigned /*mask*/, int pred) noexcept {
    return __any(pred);
}

}  // namespace herd::rocm_compat

#ifdef __dp4a
#undef __dp4a
#endif
#define __dp4a(a, b, c) (::herd::rocm_compat::dp4a((a), (b), (c)))

#ifdef __shfl_xor_sync
#undef __shfl_xor_sync
#endif
#define __shfl_xor_sync(...) (::herd::rocm_compat::shfl_xor_sync(__VA_ARGS__))

#ifdef __shfl_down_sync
#undef __shfl_down_sync
#endif
#define __shfl_down_sync(...) (::herd::rocm_compat::shfl_down_sync(__VA_ARGS__))

#ifdef __shfl_up_sync
#undef __shfl_up_sync
#endif
#define __shfl_up_sync(...) (::herd::rocm_compat::shfl_up_sync(__VA_ARGS__))

#ifdef __shfl_sync
#undef __shfl_sync
#endif
#define __shfl_sync(...) (::herd::rocm_compat::shfl_sync(__VA_ARGS__))

#ifdef __ballot_sync
#undef __ballot_sync
#endif
#define __ballot_sync(mask, pred) (::herd::rocm_compat::ballot_sync((mask), (pred)))

#ifdef __all_sync
#undef __all_sync
#endif
#define __all_sync(mask, pred) (::herd::rocm_compat::all_sync((mask), (pred)))

#ifdef __any_sync
#undef __any_sync
#endif
#define __any_sync(mask, pred) (::herd::rocm_compat::any_sync((mask), (pred)))

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
