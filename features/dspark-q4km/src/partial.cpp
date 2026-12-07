#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "runtime.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace strata::poly;
constexpr auto owner = "dspark-q4km";
constexpr int missing_prefix = -1;
constexpr int max_rows = 8;
struct Route {
    size_t base;
    int rows;
    int32_t ids[max_rows * kMaxUsed];
};
struct Journal {
    Engine* engine = nullptr;
    std::vector<Route> routes;
    std::vector<float> recent;
    std::vector<int64_t> uses;
};
thread_local Journal journal;

bool trace() {
    static const bool enabled = [] {
        const char* value = std::getenv("HERD_DSPARK_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
bool (*moe_original)(Engine*, Layer&, int, int, const std::function<void()>*);
bool (*drafts_original)(const Engine*);
int32_t (*draft_original)(Engine*, int32_t, int, float*);
void (*window_original)(Engine*, const int32_t*, int);
void (*keep_original)(Engine*, int);
void (*commit_original)(Inkling2*, int);
void (*reset_original)(Engine*);
void (*load_state_original)(Engine*, const uint8_t*, int64_t);

template <class E> auto* dspark(E* e) {
    auto* ink = dynamic_cast<std::conditional_t<std::is_const_v<E>, const Inkling2, Inkling2>*>(e);
    return ink && ink->ds_file_ && !ink->ds2_ ? ink : nullptr;
}

bool safe_window(const Inkling2& e, int rows) {
    // No wrapping in a ring that covers the entire context. Otherwise the
    // oldest live row after keeping even just the anchor must survive.
    return rows >= 2 && rows <= max_rows && e.snap_places_ >= rows - 1 &&
           (e.ring_ >= e.opt_.max_context || e.ring_ - e.keep_ >= rows - 1);
}

bool eligible(const Inkling2& e) {
    return e.block_guess_ && !e.split_ && e.freeze_experts_ && e.bound_ == 0 && !e.halves_ &&
           !e.opt_.dump && !e.card_far_ && !e.ecard_ && !e.pool_ && e.n_used_ <= kMaxUsed &&
           e.opt_.defer_rank < 0 &&
           e.opt_.cache_bias <= 0.f && e.opt_.skip_weight <= 0.f && e.opt_.tail_skip <= 0 && e.opt_.route_top == 0;
}

bool drafts(const Engine* e) {
    const auto* ink = dspark(e);
    if (!ink) return drafts_original(e);
    if (e->block_n_ == missing_prefix || !safe_window(*ink, e->opt_.window)) return false;
    return e->all_cached() ? drafts_original(e) : eligible(*ink);
}

int32_t draft(Engine* e, int32_t token, int i, float* probability) {
    if (!dspark(e)) return draft_original(e, token, i, probability);
    if (!drafts(e) || e->win_ || (i > 0 && (e->ahead_pos_ != e->pos_ || i >= e->block_n_ ||
                                           token != e->h_block_[i - 1].token))) {
        if (e->block_n_ != missing_prefix) e->block_n_ = 0;
        *probability = 0.f;
        return 0;
    }
    const int32_t guess = draft_original(e, token, i, probability);
    if (i == 0) e->ahead_pos_ = e->pos_;
    return guess;
}

void clear_journal(Engine* e) {
    if (journal.engine == e) {
        journal.engine = nullptr;
        journal.routes.clear();
    }
}

void discard_routes(Engine* e) {
    if (journal.engine == e) {
        e->use_.swap(journal.uses);
        e->recent_.swap(journal.recent);
        clear_journal(e);
    }
}

bool moe(Engine* e, Layer& l, int il, int n, const std::function<void()>* first) {
    const bool add = moe_original(e, l, il, n, first);
    if (journal.engine != e) return add;
    assert(n >= 2 && n <= max_rows);
    // The MoE just synchronized the routing event. The window uses the same
    // card picks as scalar decode when available, otherwise the host router.
    Route& r = journal.routes.emplace_back();
    r.base = size_t(il) * e->n_expert_;
    r.rows = n;
    if (e->step_ids_) {
        std::copy_n(e->step_ids_, n * e->n_used_, r.ids);
    } else {
        float weights[kMaxUsed];
        for (int i = 0; i < n; ++i)
            e->route(il, e->h_rl_ + size_t(i) * e->n_expert_, e->tok_[i], r.ids + i * e->n_used_,
                     weights, e->route_tmp_.data());
    }
    return add;
}

void window(Engine* e, const int32_t* tokens, int n) {
    const auto* ink = dspark(e);
    if (!ink || n == 1) return window_original(e, tokens, n);
    // Lookup proposals use the same target verifier even when DSpark is
    // disarmed. Protect both sources' target and drafter state, but leave
    // native dynamic residency and its accounting alone on the fallback path.
    if (e->win_ || !safe_window(*ink, n))
        throw std::logic_error("dspark-q4km: unsafe or unsettled verification window");
    if (e->block_n_ != missing_prefix) e->block_n_ = 0;
    if (!e->all_cached() && eligible(*ink)) {
        journal.routes.reserve(ink->slots_.size());
        journal.uses.assign(e->use_.begin(), e->use_.end());
        journal.recent.assign(e->recent_.begin(), e->recent_.end());
        journal.engine = e;
    }
    try {
        window_original(e, tokens, n);
    } catch (...) {
        discard_routes(e);
        throw;
    }
}

void commit(Inkling2* e, int n) {
    // The pinned tail graph for n>1 is a window graph. Keep it free of
    // permanent drafter writes; scratch taps remain available after window().
    if (!(e->windowed_ && n > 1)) commit_original(e, n);
}

void keep(Engine* e, int n) {
    if (auto* ink = dspark(e); ink && e->win_ > 1 && n >= 1 && n <= e->win_) {
        // All non-final window rows have shortconv snapshots (safe_window),
        // so keep does not replay and the scratch taps still start at pos_.
        if (e->block_n_ != missing_prefix) commit_original(ink, n);
        if (journal.engine == e) {
            if (trace())
                std::fprintf(stderr, "[herd-dspark] resident=%d/%d offered=%d accepted=%d rewound=%d\n",
                             e->cached_experts(), e->total_experts(), e->win_ - 1, n - 1, e->win_ - n);
            if (n < e->win_) {
                e->use_.swap(journal.uses);
                e->recent_.swap(journal.recent);
                for (const Route& r : journal.routes) {
                    assert(r.rows == e->win_);
                    for (int i = 0; i < n * e->n_used_; ++i) {
                        const size_t j = r.base + r.ids[i];
                        ++e->use_[j];
                        if (e->n_swap_ > 0) e->recent_[j] += 1.f;
                    }
                }
            }
            clear_journal(e);
        }
    }
    keep_original(e, n);
}

void reset(Engine* e) {
    reset_original(e);
    discard_routes(e);
    if (dspark(e)) {
        e->block_n_ = 0;
        e->win_ = 0;
    }
}

void load_state(Engine* e, const uint8_t* src, int64_t pos) {
    load_state_original(e, src, pos);
    discard_routes(e);
    if (dspark(e)) {
        // Native conversation checkpoints contain only the target's caches.
        // Position alone cannot prove that the drafter has the same history.
        e->block_n_ = pos == 0 ? 0 : missing_prefix;
        e->win_ = 0;
    }
}

template <class Fn>
void add(const char* label, const char* symbol, Fn replacement, Fn& original) {
    void* target = herd::resolve(symbol);
    if (!target) {
        std::fprintf(stderr, "[herd] %s: missing %s\n", owner, symbol);
        std::abort();
    }
    (void)herd::add_for(owner, label, target, herd::raw(replacement), reinterpret_cast<void**>(&original), nullptr);
}
}

int herd_dspark_register_partial() {
    const char* mode = std::getenv("HERD_DSPARK_PARTIAL");
    if (!mode || std::strcmp(mode, "0") == 0) return 1;
    if (std::strcmp(mode, "1") != 0) {
        std::fprintf(stderr, "[herd] dspark-q4km: HERD_DSPARK_PARTIAL requires 0 or 1\n");
        return -1;
    }
    add("dspark-q4km.partial.drafts", "_ZNK6strata4poly6Engine6draftsEv", drafts, drafts_original);
    add("dspark-q4km.partial.draft", "_ZN6strata4poly6Engine5draftEiiPf", draft, draft_original);
    add("dspark-q4km.partial.moe", "_ZN6strata4poly6Engine3moeERNS0_5LayerEiiPKSt8functionIFvvEE", moe, moe_original);
    add("dspark-q4km.partial.window", "_ZN6strata4poly6Engine6windowEPKii", window, window_original);
    add("dspark-q4km.partial.keep", "_ZN6strata4poly6Engine4keepEi", keep, keep_original);
    add("dspark-q4km.partial.commit", "_ZN6strata4poly8Inkling29ds_commitEi", commit, commit_original);
    add("dspark-q4km.partial.reset", "_ZN6strata4poly6Engine5resetEv", reset, reset_original);
    add("dspark-q4km.partial.load_state", "_ZN6strata4poly6Engine10load_stateEPKhl", load_state, load_state_original);
    return 1;
}
