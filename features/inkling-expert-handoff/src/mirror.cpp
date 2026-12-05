#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace herd::inkling_expert {
void register_decode();
void register_projection();
}

namespace {
using namespace strata::poly;
constexpr auto owner = "inkling-expert-handoff";
void (*original_build)(Engine*);
void (*original_give)(Engine*, int, int);
size_t (*available_ram)(bool*);
int full_mirrors, retained_uploads;

void report_hits() {
    for (const char* name : {"inkling-expert-handoff.mirror", "inkling-expert-handoff.retain", "inkling-expert-handoff.decode",
                             "inkling-expert-handoff.scalar-projection", "inkling-expert-handoff.controller-down",
                             "inkling-expert-handoff.bell-poll"})
        std::fprintf(stderr, "[herd] %s hits=%d\n", name, herd::hits(name));
}

void on_loaded() {
    if (std::getenv("HERD_SEAM_TRACE")) std::atexit(report_hits);
}

// A nonempty mirror_of_ with no per-class spare lists denotes immutable
// ownership. Stock build_mirror creates one spare list per trade class, and
// neither growth, resize, nor the follower clears the list of classes.
void give(Engine* e, int il, int expert) {
    if (e->mirror_spare_.empty() && !e->mirror_of_.empty()) {
        std::atomic_ref(retained_uploads).fetch_add(1, std::memory_order_relaxed);
        return;
    }
    original_give(e, il, expert);
}

struct Chunk {
    size_t bytes = 0;
    uint8_t* base = nullptr;
    std::vector<std::pair<size_t, size_t>> experts; // table index, offset
};

void build(Engine* e) {
    original_build(e);
    if (!dynamic_cast<Inkling2*>(e) || e->mirror_of_.empty() || !e->n_swap_ || e->expert_cap_ >= 0 ||
        e->opt_.lock_experts) return;

    const size_t ne = e->n_expert_;
    std::vector<Chunk> chunks;
    size_t bytes = 0;
    for (size_t il = 0; il < e->layers_.size(); ++il) {
        const Layer& l = e->layers_[il];
        if (l.trade < 0) continue;
        const size_t stride = (l.slot_bytes + 63) & ~size_t(63);
        for (size_t id = 0; id < ne; ++id) {
            if (e->mirror_of_[il * ne + id]) continue;
            if (chunks.empty() || chunks.back().bytes + stride > (size_t(128) << 20)) chunks.emplace_back();
            auto& c = chunks.back();
            c.experts.emplace_back(il * ne + id, c.bytes);
            c.bytes += stride;
            bytes += stride;
        }
    }
    if (chunks.empty()) return;
    if (available_ram(nullptr) < bytes + (size_t(4) << 30)) {
        std::fprintf(stderr, "[herd] %s: insufficient RAM for immutable mirror; using rolling mirror\n", owner);
        return;
    }
    e->mirror_blocks_.reserve(e->mirror_blocks_.size() + chunks.size());
    std::atomic<bool> failed{false};
    e->workers_->run(int(chunks.size()), [&](int i) {
        auto& c = chunks[size_t(i)];
        if (cudaMallocHost(reinterpret_cast<void**>(&c.base), c.bytes) != cudaSuccess) {
            cudaGetLastError();
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        for (const auto& [key, off] : c.experts) {
            const Layer& l = e->layers_[key / ne];
            const size_t id = key % ne;
            auto* p = c.base + off;
            std::memcpy(p, l.exp_gate + id * l.gu_stride, l.gu_bytes);
            std::memcpy(p + l.gu_bytes, l.exp_up + id * l.u_stride, l.u_bytes);
            std::memcpy(p + l.gu2(), l.exp_down + id * l.d_bytes, l.d_bytes);
        }
    });
    if (failed.load(std::memory_order_relaxed)) {
        for (const auto& c : chunks) if (c.base) cudaFreeHost(c.base);
        std::fprintf(stderr, "[herd] %s: pinned allocation refused; using rolling mirror\n", owner);
        return;
    }
    // Publish only after every buffer has been filled. All engine consumers
    // (CPU dots, GPU gather, refill, shrink and swaps) now share these immutable
    // bytes, even while the expert also has a VRAM copy. Engine owns teardown.
    for (const auto& c : chunks) {
        e->mirror_blocks_.push_back({c.base, c.bytes, false});
        for (const auto& [key, off] : c.experts) e->mirror_of_[key] = c.base + off;
    }
    e->mirror_spare_.clear();
    std::atomic_ref(full_mirrors).fetch_add(1, std::memory_order_relaxed);
}

void* resolve(const char* symbol) {
    if (void* p = herd::resolve(symbol)) return p;
    std::fprintf(stderr, "[herd] %s: unresolved %s\n", owner, symbol);
    std::abort();
}

int register_seams() {
    available_ram = reinterpret_cast<decltype(available_ram)>(resolve("_ZN6strata4poly12_GLOBAL__N_1L13ram_availableEPb"));
    (void)herd::add_for(owner, "inkling-expert-handoff.mirror", resolve("_ZN6strata4poly6Engine12build_mirrorEv"),
                        herd::raw(&build), reinterpret_cast<void**>(&original_build), &full_mirrors);
    (void)herd::add_for(owner, "inkling-expert-handoff.retain", resolve("_ZN6strata4poly6Engine11mirror_giveEii"),
                        herd::raw(&give), reinterpret_cast<void**>(&original_give), &retained_uploads);
    herd::inkling_expert::register_decode();
    herd::inkling_expert::register_projection();
    return 1;
}
}
HERD_MODULE(inkling_expert_handoff, "inkling-expert-handoff", "Inkling CUDA immutable expert ownership and host decode",
            nullptr, false, nullptr, register_seams, on_loaded)
