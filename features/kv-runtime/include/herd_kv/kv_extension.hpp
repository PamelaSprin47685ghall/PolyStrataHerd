#pragma once

#include <herd_kv/contract.hpp>
#include <atomic>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace herd::vmm { class VmmKvPlane; }

namespace herd::kv {

// The owner serializes callbacks for each sequence. Pointers are borrowed for
// the duration of a call; extensions must not retain transient request data.
inline constexpr std::uint32_t extension_abi_v1 = 1;
enum class Model : std::uint32_t { qwen35 = 1, inkling2 = 2, qwen4 = 3 };
enum class AttentionPhase : std::uint32_t { prefill = 1, decode = 2 };
struct Visit {
    Model model;
    SeqKey sequence;
    std::uint32_t physical_layer;
    std::uint32_t pass;
    std::uint32_t visit_slot;
    std::uint32_t layout_version;
    Epoch epoch;
    std::uint64_t graph_epoch;
    void* engine;
    void* stream;
    void* vmm_plane;
};
struct Attention {
    Visit visit;
    AttentionPhase phase;
    Range query;
    Range keys;
    const void* input;
    void* output;
};
struct Archive {
    Visit visit;
    ArchiveIdentity identity;
    Range rows;
    void* bytes;
    std::size_t size;
};
// A provider returns unsupported before mutating anything when it cannot honor
// the requested layout or attention semantics. The owner calls rollback on
// rejected speculative rows before publishing a new graph/cache epoch.
struct ExtensionV1 {
    std::uint32_t abi_version;
    std::uint32_t size;
    void* context;
    Status (*begin)(void*, const Visit&, Range);
    Status (*commit)(void*, const Visit&, Range);
    Status (*rollback)(void*, const Visit&, Range);
    Status (*save)(void*, Archive&);
    Status (*load)(void*, const Archive&);
    Status (*graph_epoch)(void*, const Visit&);
    Status (*attention)(void*, const Attention&);
};

// V2 pointers are borrowed for a call; device pointers live on visit.stream.
// A provider must reject unsupported geometry before changing state. Owner
// serializes a sequence, fences discarded writes before rollback, and retires
// graph executions before changing their epoch or releasing VMM mappings.
inline constexpr std::uint32_t extension_abi_v2 = 2;
enum class KvLayout : std::uint32_t { native = 0, turbo3v = 1, turbo4k3v = 2, saw4k4v = 3, turbo4v = 4, q4kv = 5 };
struct ImageSpan { Range rows; const float* embeddings; std::uint32_t width; };
struct TensorShape { std::size_t rows, heads, width, row_stride, head_stride; };
struct KvRepresentation {
    const void* keys;
    const void* values;
    const std::uint16_t* key_scales;
    const std::uint16_t* value_scales;
    std::size_t key_stride, value_stride;
};
struct VisitV2 {
    Model model;
    KvLayout layout;
    SeqKey sequence;
    std::uint32_t physical_layer, pass, visit_slot;
    Epoch commit_epoch;
    std::uint64_t graph_epoch;
    Digest model_identity, image_identity;
    Range image_rows;
    void* engine;
    void* stream;
    herd::vmm::VmmKvPlane* vmm_plane;
    bool is_swa = false;
    std::uint32_t window = 0, ring = 0;
    const ImageSpan* image_spans = nullptr;
    std::size_t num_image_spans = 0;
};
struct AttentionV2 {
    VisitV2 visit;
    Range query_rows, key_rows;
    const float* query;
    const float* relative;
    const float* relative_bias;
    const float* sink;
    const float* sigmoid_gate;
    const void* key_cache;
    const void* value_cache;
    float* output;
    std::uint32_t heads, kv_heads, head_dim, relative_dim, relative_extent;
    float log_scale;
    TensorShape sink_shape{}, gate_shape{};
    KvRepresentation compressed{}, decoded_fp32{};
    const long long* device_positions = nullptr;
};
struct ArchiveV2 {
    VisitV2 visit;
    ArchiveIdentity identity;
    Range rows;
    void* bytes;
    std::size_t size;
};
struct ExtensionV2 {
    std::uint32_t abi_version, size;
    void* context;
    Status (*preflight)(void*, const VisitV2&);
    Status (*on_alloc)(void*, const VisitV2&, std::uint64_t capacity);
    Status (*on_reset)(void*, const VisitV2&);
    Status (*on_commit)(void*, const VisitV2&, Range);
    Status (*on_rollback)(void*, const VisitV2&, Range);
    Status (*on_save)(void*, ArchiveV2&);
    Status (*on_load)(void*, const ArchiveV2&);
    Status (*on_graph_epoch)(void*, const VisitV2&);
    Status (*prefill_attend)(void*, const AttentionV2&);
    Status (*decode_attend)(void*, const AttentionV2&);
    // Only after destroying graph executions referencing the epoch and synchronizing the stream.
    Status (*on_graph_epoch_retire)(void*, const VisitV2&, std::uint64_t retired_epoch) = nullptr;
};

// Registration is closed before engine opening. The caller owns provider
// objects until all engines and their graph executions have retired.
class ExtensionRegistry {
public:
    static constexpr std::size_t capacity = 8;
    Status add(const char* name, const ExtensionV1& extension) noexcept {
        Guard guard(lock_);
        if (sealed_) return Status::busy;
        if (!name || !*name || extension.abi_version != extension_abi_v1 ||
            extension.size != sizeof(ExtensionV1)) return Status::invalid;
        for (std::size_t i = 0; i < count_; ++i)
            if (std::strcmp(names_[i], name) == 0) return Status::invalid;
        if (count_ == capacity) return Status::limit;
        names_[count_] = name;
        entries_[count_++] = extension;
        return Status::ok;
    }
    void seal() noexcept { Guard guard(lock_); sealed_ = true; }
    std::size_t count() const noexcept { return count_; } // only after seal
    const ExtensionV1& operator[](std::size_t i) const noexcept { return entries_[i]; }
private:
    struct Guard {
        std::atomic_flag& flag;
        explicit Guard(std::atomic_flag& f) noexcept : flag(f) {
            while (flag.test_and_set(std::memory_order_acquire)) {}
        }
        ~Guard() { flag.clear(std::memory_order_release); }
    };
    std::atomic_flag lock_ = ATOMIC_FLAG_INIT;
    bool sealed_ = false;
    std::size_t count_ = 0;
    const char* names_[capacity]{};
    ExtensionV1 entries_[capacity]{};
};

// V2 names are the opt-in environment keys. Registration closes in module
// preflight, before callbacks are looked up or any seam is installed.
class ExtensionRegistryV2 {
public:
    Status add(const char* name, const ExtensionV2& provider) noexcept {
        std::lock_guard guard(lock_);
        if (sealed_) return Status::busy;
        if (!name || !*name || provider.abi_version != extension_abi_v2 ||
            provider.size != sizeof(ExtensionV2) || find(name)) return Status::invalid;
        if (count_ == ExtensionRegistry::capacity) return Status::limit;
        names_[count_] = name;
        entries_[count_++] = provider;
        return Status::ok;
    }
    void seal() noexcept { std::lock_guard guard(lock_); sealed_ = true; }
    // Lock-free after seal. Names and callback contexts must outlive the owner.
    const ExtensionV2* find(const char* name) const noexcept {
        for (std::size_t i = 0; i < count_; ++i)
            if (std::strcmp(names_[i], name) == 0) return &entries_[i];
        return nullptr;
    }
private:
    struct Spin {
        std::atomic_flag flag = ATOMIC_FLAG_INIT;
        void lock() noexcept { while (flag.test_and_set(std::memory_order_acquire)) {} }
        void unlock() noexcept { flag.clear(std::memory_order_release); }
    } lock_;
    bool sealed_ = false;
    std::size_t count_ = 0;
    const char* names_[ExtensionRegistry::capacity]{};
    ExtensionV2 entries_[ExtensionRegistry::capacity]{};
};

inline ExtensionRegistryV2& extensions_v2() noexcept {
    static ExtensionRegistryV2 registry;
    return registry;
}

} // namespace herd::kv
