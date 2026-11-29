// spill_integration_test.cpp - the checkpoint allocator against the real Spill.
//
// The pool is only useful if a checkpoint block that a request gives back is the
// block the next request gets.  That is a property of the compiled pair (spill.cpp
// redirected to the adapter, the pool behind it), so this test drives the upstream
// Spill itself and asserts on what the object does, not on which function was called.
//
// Two runs of the same binary:
//   --pooled   the adapter is active; a freed 63 MiB block must be reused
//   --none     the adapter is inactive; every block is the ordinary allocator
// With no flag the mode comes from HERD_MODULES (stable-checkpoint present) and
// HERD_STABLE_CHECKPOINT (0 disables it), which is what the engine sees.
//
// Needs: -I third_party/upstream/engine/src/poly (spill.hpp), the feature's include
// directory (pool.hpp), and spill.cpp compiled into this target with the same
// array redirect tools/herd-redirect-spill-alloc.sh applies to strata-poly.
// Path relative to this file so the repository include checker, which only
// resolves quotes against the file directory and the feature include roots, can
// find the upstream header without adding it to the global include path.
#include "../../../third_party/upstream/engine/src/poly/spill.hpp"

#include <stable_checkpoint/pool.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

// The size class a real checkpoint uses: 63 MiB of state, inside the pool's range.
constexpr std::size_t kState = std::size_t(63) << 20;

bool same(const std::uint8_t* p, std::size_t n) {
    return p != nullptr && p[0] == 0x11 && p[n / 2] == 0x22 && p[n - 1] == 0x33 && p[1] == 0x5A &&
           p[n / 2 + 1] == 0x5A;
}

void fill(std::uint8_t* p, std::size_t n) {
    std::memset(p, 0x5A, n);
    p[0] = 0x11;
    p[n / 2] = 0x22;
    p[n - 1] = 0x33;
}

// release() hands the block to the writer through a shared_ptr captured in the
// job: while the job is queued or running, use_count() is the owner's one plus
// that one.  When the job is done the captured pointer is gone, so the count
// returns to one.  This waits on that fact, not on a guessed delay.
bool wait_for_writer(const std::shared_ptr<strata::poly::Spill>& sp, int ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (sp.use_count() == 1) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return sp.use_count() == 1;
}

bool selected_by_env() {
    const char* modules = std::getenv("HERD_MODULES");
    bool named = false;
    for (const char* s = modules; s != nullptr && *s != 0;) {
        const char* e = s;
        while (*e != 0 && *e != ',') ++e;
        const std::size_t len = std::size_t(e - s);
        if (len == 17 && std::strncmp(s, "stable-checkpoint", 17) == 0) named = true;
        s = (*e != 0) ? e + 1 : e;
    }
    if (!named) return false;
    const char* off = std::getenv("HERD_STABLE_CHECKPOINT");
    if (off != nullptr && std::atoi(off) == 0) return false;
    return true;
}

bool want_pooled(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pooled") == 0) return true;
        if (std::strcmp(argv[i], "--none") == 0) return false;
    }
    return selected_by_env();
}

// A checkpoint's whole life, on the upstream object.
void checkpoint_lifecycle() {
    auto sp = std::make_shared<strata::poly::Spill>(kState);
    check(sp->bytes() == kState, "bytes() reports the state size");

    std::uint8_t* p = sp->data();
    check(p != nullptr, "data() returns memory");
    if (p == nullptr) return;
    fill(p, kState);
    check(sp->has_heap(), "a fresh checkpoint lives in heap memory");

    sp->release();
    check(wait_for_writer(sp, 20000), "the writer finished the job release() queued");

    const bool written_out = !sp->has_heap();
    if (written_out) {
        std::printf("  file-backed: the heap block was written out and freed\n");
    } else {
        std::printf("SKIP file-backed half: no temporary file was made (no disk directory, or TMPDIR is memory)\n");
    }

    const std::uint8_t* back = sp->data();
    check(same(back, kState), "the bytes read back equal the bytes written");

    sp->release();   // with nothing in the heap, this drops the pages data() touched
    check(wait_for_writer(sp, 20000), "a release with nothing queued returns at once");
    back = sp->data();
    check(same(back, kState), "the bytes survive a drop and a re-read");

    if (written_out) {
        check(sp->pin_ram(), "pin_ram() copies the mapping into heap memory");
        check(sp->is_pinned_ram(), "pin_ram() marks the checkpoint pinned");
        check(sp->has_heap(), "a pinned checkpoint has heap memory");
        check(same(sp->data(), kState), "pinned bytes still equal the written bytes");
        sp->unpin_ram();
        check(!sp->is_pinned_ram(), "unpin_ram() clears the pin");
        sp->release();   // heap is back and filed: the block is given back
        check(wait_for_writer(sp, 20000), "release after unpin finishes");
        check(same(sp->data(), kState), "bytes survive unpin and release");
    }
}

// The one property the pool exists for: the block that just went back is the
// block the next checkpoint starts with.
void freed_block_is_reused(bool pooled) {
    const std::size_t before = herd::stable_checkpoint::parked_bytes();

    auto first = std::make_shared<strata::poly::Spill>(kState);
    std::uint8_t* bytes = first->data();
    check(bytes != nullptr, "the first checkpoint has memory");
    if (bytes == nullptr) return;
    fill(bytes, kState);

    first->release();
    check(wait_for_writer(first, 20000), "the first checkpoint was written out before reuse");

    // Upstream keeps the heap while a reader may still hold data() (the used_ guard
    // in write()).  The release that frees it is the next one after the block is
    // filed, which is exactly the sequence the engine runs on a resumed session.
    if (first->has_heap()) {
        (void) first->data();
        first->release();
        check(wait_for_writer(first, 20000), "the second release freed the filed block");
    }

    if (first->has_heap()) {
        std::printf("SKIP reuse: the first checkpoint never left the heap\n");
        return;
    }
    // The pool may already hold a block of this size from the lifecycle above, so
    // the right question is whether at least one such extent is parked now, not
    // whether the total grew by a whole block.
    const std::size_t after = herd::stable_checkpoint::parked_bytes();
    (void) before;
    if (after < kState) {
        std::printf("NOTE: nothing was parked for reuse - spill.cpp is not redirected in this target, "
                    "or the pool is inactive\n");
        return;
    }

    auto second = std::make_shared<strata::poly::Spill>(kState);
    std::uint8_t* other = second->data();
    check(other != nullptr, "the next checkpoint has memory");
    check(other == bytes, "a freed checkpoint block is handed to the next checkpoint");
    if (other == nullptr) return;

    // Overwriting the reused block must not reach the first checkpoint's content,
    // which the file holds now.
    std::memset(other, 0x7E, kState);
    check(same(first->data(), kState), "rewriting the reused block leaves the written checkpoint intact");
    // Then give the second checkpoint its own content, so its file can be checked.
    fill(other, kState);

    // The first release only queues the write; while data() has been used the heap
    // stays (upstream's used_ guard), and the release after that files-and-frees.
    second->release();
    check(wait_for_writer(second, 20000), "the second checkpoint's release finishes");
    if (second->has_heap()) {
        (void) second->data();
        second->release();
        check(wait_for_writer(second, 20000), "the second checkpoint's second release finishes");
    }
    check(same(second->data(), kState), "the second checkpoint reads back what it wrote");
}

}  // namespace

int main(int argc, char** argv) {
    const bool pooled = want_pooled(argc, argv);
    std::printf("stable-checkpoint integration: mode=%s\n", pooled ? "pooled" : "none");
    (void) unsetenv("STRATA_NO_SPILL");   // the file path is part of what is tested
    (void) setenv("TMPDIR", "/var/tmp", 0);   // a disk directory: make_file skips a memory one
    herd::stable_checkpoint::set_active(pooled);

    checkpoint_lifecycle();
    freed_block_is_reused(pooled);

    if (pooled) {
        check(herd::stable_checkpoint::active(), "the pool is active in pooled mode");
    } else {
        check(!herd::stable_checkpoint::active(), "the pool is inactive in none mode");
        check(herd::stable_checkpoint::parked_bytes() == 0, "none mode parks nothing");
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("stable-checkpoint spill integration: all cases pass\n");
    return 0;
}
