#include <stable_checkpoint/pool.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>

#if defined(_WIN32)
#error "stable-checkpoint pools anonymous mappings; it needs POSIX mmap"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace herd::stable_checkpoint {
namespace {

constexpr std::size_t kHeader = 64;                     // keeps every block 64-byte aligned
constexpr std::uint64_t kMagic = 0x4845524453435031ull;  // "HERDSCP1": a block in use
constexpr std::uint64_t kFreeMagic = 0x4845524453465231ull;  // "HERDSCFR": parked
constexpr std::size_t kArenaBytes = std::size_t(1) << 30;
constexpr std::size_t kUnit = std::size_t(1) << 20;      // 1 MiB granularity
constexpr std::size_t kNone = static_cast<std::size_t>(-1);

// One header per block, 64 bytes so the payload keeps 64-byte alignment.  Free
// extents re-use the same header and thread themselves into a list kept in the
// arena, so the pool needs no dynamic metadata of its own.
struct Header {
    std::uint64_t magic;
    std::size_t bytes;    // bytes the caller asked for
    std::size_t extent;   // whole block, header included, a multiple of kUnit
    std::size_t next;     // next free extent, as an offset in the arena
};

struct State {
    std::mutex m;
    unsigned char* base = nullptr;
    std::size_t used = 0;
    std::size_t free_head = kNone;
    std::size_t live = 0;
    bool warned = false;
};

// A function-local static of a type without a throwing constructor: initialised
// once by the compiler, never allocated, never destroyed during shutdown races.
State& state() {
    static State s;
    return s;
}

std::atomic<bool>& active_flag() {
    static std::atomic<bool> on{false};
    return on;
}

std::size_t round_up(std::size_t n) { return (n + kUnit - 1) & ~(kUnit - 1); }

Header* header_at(State& s, std::size_t off) {
    return reinterpret_cast<Header*>(s.base + off);
}

std::size_t offset_of(State& s, const Header* h) {
    return static_cast<std::size_t>(reinterpret_cast<const unsigned char*>(h) - s.base);
}

void* plain_alloc(std::size_t bytes) { return new (std::nothrow) std::uint8_t[bytes]; }

void warn_full() {
    const char msg[] =
        "[herd] stable-checkpoint: the 1 GiB pool is exhausted; this checkpoint falls back to the "
        "ordinary allocator, where its release costs the usual mmap stall\n";
    (void) !write(2, msg, sizeof msg - 1);
}

void unlink_free(State& s, std::size_t off) {
    std::size_t* link = &s.free_head;
    while (*link != kNone) {
        if (*link == off) {
            *link = header_at(s, off)->next;
            return;
        }
        link = &header_at(s, *link)->next;
    }
}

void insert_free(State& s, std::size_t off) {
    Header* h = header_at(s, off);
    h->magic = kFreeMagic;
    std::size_t* link = &s.free_head;
    while (*link != kNone && *link < off) link = &header_at(s, *link)->next;
    h->next = *link;
    *link = off;
    // Merge with the extent that follows this one, if it is free and adjacent.
    const std::size_t end = off + h->extent;
    if (end < s.used) {
        Header* n = header_at(s, end);
        if (n->magic == kFreeMagic) {
            h->extent += n->extent;
            h->next = n->next;
        }
    }
    // Merge with the extent that precedes this one, if it is free and adjacent.
    std::size_t prev = kNone;
    for (std::size_t o = s.free_head; o != kNone && o < off; o = header_at(s, o)->next) prev = o;
    if (prev != kNone) {
        Header* p = header_at(s, prev);
        if (prev + p->extent == off) {
            p->extent += h->extent;
            p->next = h->next;
        }
    }
}

}  // namespace

void set_active(bool on) { active_flag().store(on, std::memory_order_release); }
bool active() { return active_flag().load(std::memory_order_acquire); }

void* take(std::size_t bytes) {
    if (!active() || bytes < kMinBytes || bytes > kMaxBytes) return plain_alloc(bytes);
    try {
        State& s = state();
        std::lock_guard<std::mutex> lock(s.m);
        const std::size_t need = round_up(kHeader + bytes);

        // Best fit: the smallest parked extent that can hold the request.  A
        // remainder of at least one unit becomes its own free extent, which is how
        // a block freed at one size serves a later request of another size.
        std::size_t best = kNone;
        std::size_t best_extent = 0;
        for (std::size_t o = s.free_head; o != kNone; o = header_at(s, o)->next) {
            const std::size_t extent = header_at(s, o)->extent;
            if (extent >= need && (best == kNone || extent < best_extent)) {
                best = o;
                best_extent = extent;
            }
        }

        std::size_t off = 0;
        std::size_t extent = need;
        if (best != kNone) {
            off = best;
            unlink_free(s, best);
            if (best_extent - need >= kUnit) {
                Header* tail = header_at(s, best + need);
                tail->bytes = 0;
                tail->extent = best_extent - need;
                insert_free(s, best + need);
            } else {
                extent = best_extent;
            }
        } else {
            if (!s.base) {
                void* p = mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (p == MAP_FAILED) return plain_alloc(bytes);
                s.base = static_cast<unsigned char*>(p);
            }
            if (s.used + need > kArenaBytes) {
                if (!s.warned) {
                    s.warned = true;
                    warn_full();
                }
                return plain_alloc(bytes);
            }
            off = s.used;
            s.used += need;
        }

        Header* h = header_at(s, off);
        h->magic = kMagic;
        h->bytes = bytes;
        h->extent = extent;
        h->next = kNone;
        ++s.live;
        return static_cast<void*>(s.base + off + kHeader);
    } catch (...) {
        // A lock failure must not turn into terminate: the nothrow new[] this
        // replaces reports failure by returning nullptr.
        return plain_alloc(bytes);
    }
}

void give(void* block) {
    if (!block) return;
    try {
        State& s = state();
        std::lock_guard<std::mutex> lock(s.m);
        if (!s.base) {
            delete[] static_cast<std::uint8_t*>(block);
            return;
        }
        const auto v = reinterpret_cast<std::uintptr_t>(block);
        const auto b = reinterpret_cast<std::uintptr_t>(s.base);
        if (v < b + kHeader || v >= b + s.used) {
            delete[] static_cast<std::uint8_t*>(block);
            return;
        }
        Header* h = reinterpret_cast<Header*>(static_cast<unsigned char*>(block) - kHeader);
        if (h->magic == kFreeMagic) return;  // a second give of the same block
        if (h->magic != kMagic) {
            delete[] static_cast<std::uint8_t*>(block);
            return;
        }
        --s.live;
        insert_free(s, offset_of(s, h));
    } catch (...) {
    }
}

std::size_t parked_bytes() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.m);
    std::size_t total = 0;
    for (std::size_t o = s.free_head; o != kNone; o = header_at(s, o)->next) {
        const std::size_t extent = header_at(s, o)->extent;
        total += extent > kHeader ? extent - kHeader : 0;
    }
    return total;
}

std::size_t live_blocks() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.m);
    return s.live;
}

}  // namespace herd::stable_checkpoint

extern "C" {

void* herd_sc_new_array_nothrow(std::size_t bytes, const void* /* tag */) noexcept {
    return herd::stable_checkpoint::take(bytes);
}

void herd_sc_delete_array(void* block) noexcept { herd::stable_checkpoint::give(block); }

void herd_sc_delete_array_sized(void* block, std::size_t /* bytes */) noexcept {
    herd::stable_checkpoint::give(block);
}

}
