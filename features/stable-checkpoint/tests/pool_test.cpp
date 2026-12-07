#include <stable_checkpoint/pool.hpp>

#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

using herd::stable_checkpoint::give;
using herd::stable_checkpoint::live_blocks;
using herd::stable_checkpoint::parked_bytes;
using herd::stable_checkpoint::set_active;
using herd::stable_checkpoint::take;

constexpr std::size_t kState = std::size_t(65) * 1024 * 1024 + 12345;  // one checkpoint

void inactive_path_is_the_allocator() {
    set_active(false);
    void* p = take(kState);
    check(p != nullptr, "inactive take returns memory");
    std::memset(p, 0xA5, 4096);
    give(p);
    check(live_blocks() == 0, "inactive give leaves nothing in the pool");
    check(parked_bytes() == 0, "inactive give parks nothing");
}

void reuse_returns_the_same_bytes() {
    set_active(true);
    void* first = take(kState);
    check(first != nullptr, "take returns memory");
    std::memset(first, 0x5A, kState);
    give(first);
    check(parked_bytes() >= kState, "a freed block is parked");
    check(live_blocks() == 0, "a freed block is no longer live");
    void* again = take(kState);
    check(again == first, "the same size gets the same bytes back");
    const auto* b = static_cast<const unsigned char*>(again);
    check(b[0] == 0x5A && b[kState - 1] == 0x5A, "the reused bytes are untouched");
    give(again);
}

void a_freed_block_serves_a_smaller_request() {
    set_active(true);
    const std::size_t big = std::size_t(40) << 20;
    const std::size_t small = std::size_t(12) << 20;
    void* a = take(big);
    check(a != nullptr, "a large block is served");
    give(a);
    // The parked 40 MiB extent is the best fit for 12 MiB: the remainder stays
    // parked as its own extent instead of being unmapped.
    void* b = take(small);
    check(b == a, "a smaller request reuses the freed extent");
    give(b);
    void* c = take(std::size_t(20) << 20);
    check(c != nullptr, "the split remainder still serves a request");
    give(c);
}

void adjacent_checkpoints_serve_a_larger_state() {
    set_active(true);
    constexpr std::size_t half = std::size_t(80) << 20;
    void* a = take(half);
    void* b = take(half);
    void* c = take(half);
    give(a);
    give(c);
    give(b);
    // This state needs both neighbors of the last returned checkpoint.
    void* wide = take(3 * half);
    check(wide == a, "adjacent checkpoint extents coalesce across the returned middle block");
    give(wide);
}

void out_of_range_is_not_pooled() {
    set_active(true);
    const std::size_t before = parked_bytes();
    void* tiny = take(64);
    check(tiny != nullptr, "a small request still returns memory");
    give(tiny);
    check(parked_bytes() == before, "an out-of-range block is not parked");
}

void double_give_is_ignored() {
    set_active(true);
    void* p = take(kState);
    check(p != nullptr, "take returns memory");
    give(p);
    const std::size_t parked = parked_bytes();
    give(p);  // a second release of the same block must not be freed twice
    check(parked_bytes() == parked, "a second give leaves the pool unchanged");
    void* q = take(kState);
    check(q == p, "the block is still reusable after a double give");
    give(q);
}

void null_is_a_no_op() { give(nullptr); }

void concurrent_take_and_give() {
    set_active(true);
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([] {
            for (int k = 0; k < 32; ++k) {
                void* p = take(kState);
                if (!p) continue;
                std::memset(p, (unsigned char) k, 4096);
                give(p);
            }
        });
    }
    for (auto& t : threads) t.join();
    check(live_blocks() == 0, "all concurrent blocks were returned");
}

}  // namespace

int main() {
    inactive_path_is_the_allocator();
    adjacent_checkpoints_serve_a_larger_state();
    reuse_returns_the_same_bytes();
    a_freed_block_serves_a_smaller_request();
    out_of_range_is_not_pooled();
    double_give_is_ignored();
    null_is_a_no_op();
    concurrent_take_and_give();
    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("stable-checkpoint pool: all cases pass\n");
    return 0;
}
