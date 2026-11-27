// The lookup seam: hands DFlash2's rows to the verify window generation already
// runs, without copying the round's control flow out of main.cpp.
//
// main.cpp, in one round (pinned d62dfacb, engine/src/poly/main.cpp:565-590):
//   const int offered = look && room ? repeats.propose(most - 1, w + 1) : 0;
//   const int match   = repeats.last_match();
//   ... w[0] = t; w[1..] already hold the proposal ...
//   engine.window(w, use.t);   // the target checks the whole window at once
//   engine.keep(right + 1);    // and rolls back to what it accepted
//
// `repeats` is a strata::spec::SuffixDrafter. Its propose(int, int32_t*) is
// out-of-line, non-virtual and not inlined into that caller: `nm` on the pinned
// strata-poly lists it as a global text symbol (0x13b45e0). Replacing exactly
// that entry means the engine keeps owning the window width, the verification,
// the rollback and the policy, and this feature only supplies the guesses.
//
// Three facts decide what the replacement must do besides copying:
//   * `look` is `lookup > 0 && most > 1`, so the seam needs --lookup on the
//     command line; without it the round never asks for a proposal and does not
//     call the function at all.
//   * DraftPolicy::choose refuses a lookup window whose expected tokens per ms
//     do not beat the one-row round. That expectation is built from
//     lookup_rate(match), and `match` comes from last_match_ - a private field
//     of this same object. Leaving it zero would make every DFlash2 round
//     unreachable by the policy (E = 1 + q + ... with q = prior(0)), so the
//     seam states the span the proposal is anchored on (see lookup_mapping.hpp).
//   * the entry must be patchable, which is a build property of the upstream
//     translation unit (features/dflash2/CMakeLists.txt applies it).
#include <dflash2/lookup_mapping.hpp>
#include <dflash2/lookup_seam.hpp>

#include <dflash2/draft_session.hpp>

#include <dobby.h>
#include <herd/patch.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The one private field the seam writes. The macro makes this translation unit
// see it; nothing here assumes an offset or a layout, and the declaration it
// reaches is the engine's own. Restored at once so no later header here can be
// affected.
#define private public
#include <strata/spec/suffix_drafter.hpp>
#undef private

namespace herd::dflash2 {
namespace {

// A non-virtual member on the Itanium ABI is a free function with the object as
// its first argument, so this is the call shape the trampoline returns.
using ProposeFn = int (*)(strata::spec::SuffixDrafter*, int, int32_t*);

ProposeFn g_original = nullptr;
std::atomic<DraftSource*> g_source{nullptr};
std::atomic<int> g_max_rows{0};
std::atomic<unsigned long> g_calls{0};
std::atomic<unsigned long> g_drafted{0};
std::atomic<unsigned long> g_fell_back{0};
std::atomic<int> g_warmup{0};

// Per-thread cold-start gate. A request is served by one thread here, so the
// counter belongs to the thread rather than to the process: two requests on
// two threads must not share one warmup budget.
struct WarmupState {
    int asked = 0;
    std::size_t last_size = 0;
    bool seeded = false;
};
thread_local WarmupState g_warm;

// Read once: the gate is consulted on every round, so a per-call getenv would
// put a string scan on the decode path.
bool profile_on() noexcept {
    static const bool on = [] {
        const char* p = std::getenv("HERD_DFLASH2_PROFILE");
        return p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0;
    }();
    return on;
}

// kDefaultWarmupRounds when unset; a value that is not all digits falls back to
// the default rather than being clamped, because a typo is not a rounding error.
int warmup_from_env() noexcept {
    const char* p = std::getenv("HERD_DFLASH2_WARMUP_ROUNDS");
    if (p == nullptr || p[0] == '\0') return kDefaultWarmupRounds;
    int value = 0;
    for (const char* q = p; *q != '\0'; ++q) {
        if (*q < '0' || *q > '9') return kDefaultWarmupRounds;
        if (value > kMaxWarmupRounds) return kMaxWarmupRounds;
        value = value * 10 + (*q - '0');
    }
    return value < kMaxWarmupRounds ? value : kMaxWarmupRounds;
}

// The entry the round calls, as the static linker resolved it: this translation
// unit links into the same image as the engine, so no dlsym and no mangled name
// is involved, and a missing symbol fails at link time instead of installing
// nothing. herd::raw() is not used here: this target compiles with GCC, where a
// member pointer is 16 bytes (code address + this-adjustment) while that helper
// assumes one pointer. The adjustment is zero for every non-virtual member, and
// a non-zero one would mean this is not the entry the round calls, so it is
// checked rather than assumed: null is returned and the install fails closed.
void* propose_entry() noexcept {
    const auto member = &strata::spec::SuffixDrafter::propose;
    union {
        decltype(member) fn;
        struct {
            void* address;
            std::ptrdiff_t adjust;
        } parts;
    } decoded{member};
    return decoded.parts.adjust == 0 ? decoded.parts.address : nullptr;
}

int propose_replacement(strata::spec::SuffixDrafter* self, int max_k, int32_t* out) {
    g_calls.fetch_add(1, std::memory_order_relaxed);
    DraftSource* source = g_source.load(std::memory_order_acquire);
    // An install that is still writing its trampoline, or a call that arrives
    // with nothing to propose, falls through to the engine's own function. The
    // round then has no guesses, which is a legal round: the policy already
    // handles a zero-length proposal by choosing t = 1.
    //
    // `last_match_` is part of propose()'s job, not an extra: the caller reads
    // it on the very next line (`const int match = repeats.last_match();`) and
    // there is no other place a round clears it, so a path that returns without
    // setting it hands the policy the previous round's match. That value only
    // steers the window (it never reaches a token), but a seam that leaves it
    // behind prices a round it did not guess in a bucket it did not earn, so
    // every path here states the match it actually produced.
    if (g_original == nullptr) {
        if (self != nullptr) self->last_match_ = 0;
        return 0;
    }
    if (source == nullptr) {
        g_fell_back.fetch_add(1, std::memory_order_relaxed);
        return g_original(self, max_k, out);
    }
    if (self == nullptr || max_k <= 0) return g_original(self, max_k, out);

    const int cap = std::min(max_k, g_max_rows.load(std::memory_order_relaxed));
    const std::vector<int32_t>& history = self->history();
    // A new request shows as a history that did not grow since the last round:
    // one round adds at least its anchor. The gate then closes again, because
    // the target's caches are cold once more.
    if (!g_warm.seeded || history.size() <= g_warm.last_size) g_warm.asked = 0;
    g_warm.seeded = true;
    g_warm.last_size = history.size();
    // Cold start: no proposal, and the stated match is zero so the policy prices
    // this as the one-row round it is. Returning zero is deliberate - falling
    // back to the upstream suffix drafter would still spend a round guessing on a
    // cold cache, which is what this gate exists to avoid. Verification is never
    // weakened: a suppressed round has no guess to verify.
    const int warmup = g_warmup.load(std::memory_order_relaxed);
    if (warmup > 0 && g_warm.asked < warmup) {
        ++g_warm.asked;
        self->last_match_ = 0;
        ++g_fell_back;
        if (profile_on())
            std::fprintf(stderr, "[dflash2] lookup warmup round %d/%d: no proposal\n", g_warm.asked, warmup);
        return 0;
    }
    ++g_warm.asked;
    if (cap > 0 && !history.empty()) {
        // The round is about to verify `anchor` plus what follows it, so the
        // anchor is the last committed token and the window starts there.
        const std::vector<int32_t> rows =
            source->propose(history.back(), static_cast<int64_t>(history.size()) - 1, cap);
        const int placed = place_rows(rows, max_k, out);
        if (placed > 0) {
            self->last_match_ = match_for_rows(placed);
            g_drafted.fetch_add(1, std::memory_order_relaxed);
            return placed;
        }
    }
    g_fell_back.fetch_add(1, std::memory_order_relaxed);
    return g_original(self, max_k, out);
}

} // namespace

bool install_lookup_seam(DraftSource& source, int max_rows, std::string* why) {
    const auto fail = [why](const char* text) {
        if (why != nullptr) *why = text;
        return false;
    };
    if (g_original != nullptr) return true;   // idempotent: re-patching would
                                             // point the trampoline at us
    if (max_rows < 1 || max_rows > kLookupMaxRows) return fail("max_rows must be 1..7");
    void* const target = propose_entry();
    if (target == nullptr) return fail("propose is not a plain non-virtual member");

    g_source.store(&source, std::memory_order_release);
    g_max_rows.store(max_rows, std::memory_order_relaxed);
    g_warmup.store(warmup_from_env(), std::memory_order_relaxed);
    void* original = nullptr;
    if (DobbyHook(target, herd::raw(&propose_replacement), &original) != 0 || original == nullptr) {
        g_source.store(nullptr, std::memory_order_release);
        g_max_rows.store(0, std::memory_order_relaxed);
        // The gate is disarmed with the source: a half-installed seam must not
        // leave a warmup budget behind that a later install would inherit.
        g_warmup.store(0, std::memory_order_relaxed);
        g_warm.asked = 0;
        g_warm.seeded = false;
        return fail("DobbyHook failed: the entry is not patchable in this image");
    }
    // Published last: a round that runs between the patch and this store takes
    // the null-original path above and simply has no guesses.
    g_original = reinterpret_cast<ProposeFn>(original);
    return true;
}

void uninstall_lookup_seam() {
    if (g_original == nullptr) return;
    g_source.store(nullptr, std::memory_order_release);
    g_max_rows.store(0, std::memory_order_relaxed);
    g_warmup.store(0, std::memory_order_relaxed);
    g_warm.asked = 0;
    g_warm.seeded = false;
    if (void* const target = propose_entry()) DobbyDestroy(target);
    g_original = nullptr;
}

bool lookup_seam_live() noexcept { return g_original != nullptr; }

LookupSeamStats lookup_seam_stats() noexcept {
    LookupSeamStats stats;
    stats.calls = g_calls.load(std::memory_order_relaxed);
    stats.drafted = g_drafted.load(std::memory_order_relaxed);
    stats.fell_back = g_fell_back.load(std::memory_order_relaxed);
    return stats;
}

} // namespace herd::dflash2
