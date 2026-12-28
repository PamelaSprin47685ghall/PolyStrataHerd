#include <herd/env.hpp>
#include <herd/patch.hpp>
#include <strata/kernels/iq_kernels.hpp>

#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

// Defined and called out of line in the pinned CUDA TU. There is deliberately
// no process-wide STRATA_EXP_MODE override: other layouts use upstream policy.
namespace strata::kernels { int exp_mode(); }

namespace {
using strata::kernels::NativeExpertLayout;
using strata::kernels::exp_mode;
using strata::kernels::native_expert_grouped;

constexpr char module[] = "qwen4-sm75-routed";
decltype(&native_expert_grouped) grouped_original;
decltype(&exp_mode) mode_original;
thread_local bool fuse;
std::atomic<unsigned long long> fused_calls{0};
bool trace;

void report() {
    std::fprintf(stderr, "[herd] %s routed mode-8 hits=%llu\n", module,
                 fused_calls.load(std::memory_order_relaxed));
}

void preflight() {
    for (const auto* target : {herd::raw(&native_expert_grouped), herd::raw(&exp_mode)}) {
        const auto* code = static_cast<const unsigned char*>(target);
        for (int i = 0; i != 16; ++i) {
            if (code[i] != 0x90) {
                std::fprintf(stderr, "[herd] %s: missing 16-byte CUDA host hook pad @ %p\n", module, target);
                std::abort();
            }
        }
    }
}

void on_loaded() {
    trace = herd::seam_trace_enabled();
    if (trace && std::atexit(report) != 0) {
        std::fprintf(stderr, "[herd] %s: cannot register hit report\n", module);
        std::abort();
    }
}

bool is_turing() {
    // The CUDA context can switch for each stage. Cache capability by ordinal,
    // not by process or thread, and never query the other visible devices.
    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<unsigned char> capability[64]{};
    auto known = capability[dev].load(std::memory_order_relaxed);
    if (!known) {
        int major, minor;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        known = major == 7 && minor == 5 ? 2 : 1;
        capability[dev].store(known, std::memory_order_relaxed);
    }
    return known == 2;
}

int routed_mode() {
    const int mode = mode_original();
    if (!fuse || mode != 0) return mode;
    if (trace) fused_calls.fetch_add(1, std::memory_order_relaxed);
    return 8;
}

void grouped(const NativeExpertLayout& layout, const unsigned long long* ptrs, const int32_t* starts,
             const int32_t* count, const int32_t* dest, const int32_t* tokens, int64_t cap_groups,
             int64_t cap_entries, const void* input, void* scratch, float* out, void* stream,
             int64_t grid_groups) {
    // Mode 8 stages per-expert activations in shared memory and fuses GU,
    // SwiGLU, and Q8_1. It does not implement the PCIe group stride; leave all
    // strided calls, unsupported layouts, and explicit upstream overrides alone.
    static const bool explicit_mode = std::getenv("STRATA_EXP_MODE") != nullptr ||
                                      std::getenv("STRATA_SM75_EXP") != nullptr;
    const bool pack_types = (layout.gu_type == 18 && layout.d_type == 21) ||
                            (layout.gu_type == 22 && layout.d_type == 18);
    const bool previous = fuse;
    fuse = !explicit_mode && pack_types && layout.n_embd == 2048 && layout.n_ff == 512 &&
           !layout.gu_nib && layout.had_block == 0 && layout.tail_off == 0 &&
           (grid_groups <= 0 || grid_groups >= cap_groups) && is_turing();
    grouped_original(layout, ptrs, starts, count, dest, tokens, cap_groups, cap_entries,
                     input, scratch, out, stream, grid_groups);
    fuse = previous;
}
} // namespace

HERD_MODULE_SEAM(qwen4_grouped, "qwen4-sm75-routed", "qwen4-sm75-routed.grouped",
                 &native_expert_grouped, &grouped, &grouped_original, nullptr)
HERD_MODULE_SEAM(qwen4_mode, "qwen4-sm75-routed", "qwen4-sm75-routed.mode",
                 &exp_mode, &routed_mode, &mode_original, nullptr)
HERD_MODULE(qwen4_sm75_routed, "qwen4-sm75-routed", "Fused routed expert decode for SM75 Qwen4 Q4-lite",
            nullptr, false, preflight, nullptr, on_loaded)
