// Restricted host-side policy for the pinned Sage short diagnostic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace herd::kv::p1 {

inline constexpr std::string_view effective_schema = "herd-p1-effective-v1";
inline constexpr std::string_view effective_marker = "P1_EFFECTIVE";
inline constexpr int sage_rows = 128, sage_vocabulary = 248320, sage_experts = 10240;

inline bool reportable_pinned_env(std::string_view name) noexcept {
    return name == "STRATA_GPU_EXPERTS" || name == "HERD_MODULES" ||
           name == "HERD_KV_P1_OWNER" || name == "HERD_KV_P1_ROTATE_V" ||
           name == "HERD_KV_P1_Q8_V" || name == "HERD_KV_P1_FINE_K" ||
           name == "HERD_KV_P1_Q8_K" || name == "HERD_KV_P1_Q8_TENSOR" ||
           name == "HERD_KV_P1_NATIVE_FINE" || name == "HERD_KV_P1_DENSE_K_TENSOR";
}

// An expert pin selects strict post-load attestation. Unpinned single-case
// diagnostics retain the old environment behavior, but cannot emit this marker.
inline int parse_expert_pin(const char* const* env) {
    constexpr std::string_view wanted = "STRATA_GPU_EXPERTS";
    int pin = 0;
    bool unrecognized = false;
    for (; *env; ++env) {
        const std::string_view entry(*env);
        const auto split = entry.find('=');
        const auto key = entry.substr(0,split);
        if (key == wanted) {
            const auto value = split == std::string_view::npos ? std::string_view{} : entry.substr(split+1);
            if (pin || value.empty() || value.size()>5 || value.front()=='0')
                throw std::runtime_error("kv-p1: require one canonical STRATA_GPU_EXPERTS=1..10240");
            for (const char digit : value) {
                if (digit<'0' || digit>'9')
                    throw std::runtime_error("kv-p1: require one canonical STRATA_GPU_EXPERTS=1..10240");
                pin = 10*pin + (digit-'0');
            }
            if (pin>sage_experts)
                throw std::runtime_error("kv-p1: require one canonical STRATA_GPU_EXPERTS=1..10240");
        } else if ((key.substr(0,7)=="STRATA_" || key.substr(0,5)=="HERD_") &&
                   !reportable_pinned_env(key)) {
            unrecognized = true;
        }
    }
    if (pin && unrecognized)
        throw std::runtime_error("kv-p1: pinned profile refuses undeclared STRATA_ or HERD_ overrides");
    return pin;
}

enum class OwnerRoute { native_q8, saw_s4, saw_s4_rotated_v, saw_s4_q8_v,
                        g64_q8_v, g64_native_reader, q8_owner, q8_tensor, dense_k_tensor };

inline constexpr std::string_view owner_profile(OwnerRoute route) noexcept {
    switch (route) {
        case OwnerRoute::native_q8: return "none";
        case OwnerRoute::saw_s4: return "saw-s4";
        case OwnerRoute::saw_s4_rotated_v: return "saw-s4-rotated-v";
        case OwnerRoute::saw_s4_q8_v: return "saw-s4-q8-v";
        case OwnerRoute::g64_q8_v: return "g64-q8-v";
        case OwnerRoute::g64_native_reader: return "g64-native-reader";
        case OwnerRoute::q8_owner: return "q8-owner";
        case OwnerRoute::q8_tensor: return "q8-tensor";
        case OwnerRoute::dense_k_tensor: return "dense-k-tensor";
    }
    return {};
}

struct EffectiveProfile {
    bool hip, active_stream;
    int device;
    std::int64_t pos;
    int max_context, max_rows, prompt_batch, batch, sequences;
    bool graphs, draft, draft_active, alternate_dispatch;
    int window;
    bool q8, kv_grow;
    int kv_resident, kv_ring, vocab, gpu_experts, total_experts, expert_cap;
    bool experts_frozen;
    int expert_swaps;
    OwnerRoute route;
};

inline std::string_view effective_mismatch(const EffectiveProfile& actual, int pin) noexcept {
    if (!actual.hip || !actual.active_stream || actual.device<0) return "backend/device/stream";
    if (actual.pos!=0 || actual.max_context!=sage_rows || actual.max_rows!=sage_rows ||
        actual.prompt_batch!=sage_rows || actual.vocab!=sage_vocabulary) return "context/position/vocab";
    if (actual.batch!=0 || actual.sequences!=1 || actual.graphs || actual.draft ||
        actual.draft_active || actual.window!=1 || actual.alternate_dispatch) return "dispatch";
    if (!actual.q8 || !actual.kv_grow || actual.kv_resident || actual.kv_ring) return "KV layout";
    if (pin<1 || pin>sage_experts || actual.gpu_experts!=pin || actual.total_experts!=sage_experts ||
        actual.expert_cap!=pin || !actual.experts_frozen || actual.expert_swaps) return "expert placement";
    if (owner_profile(actual.route).empty()) return "owner profile";
    return {};
}

} // namespace herd::kv::p1
