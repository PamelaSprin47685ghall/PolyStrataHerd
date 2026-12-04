// Experimental single-sequence DFlash2 adapter. Requires no-graph Qwen35.
#include <dflash2/engine_capture.hpp>
#include <dflash2/target_gate.hpp>
#include <dflash2/ports_assembly.hpp>
#include <dflash2/source_plan.hpp>
#include <dflash2/ring_drain.hpp>
#include <dflash2/drained_adopt.hpp>
#include <dflash2/lookup_mapping.hpp>
#include <dflash2/draft_session.hpp>
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <qwen35.hpp>
#include <hip/hip_runtime.h>
#define private public
#include <strata/spec/suffix_drafter.hpp>
#undef private
#include <strata/spec/draft_policy.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

using namespace strata::poly;
using namespace herd::dflash2;
namespace {
using Load = void(*)(Engine*, const Options&);
using Eval = void(*)(Engine*, const int32_t*, int, bool);
using Window = void(*)(Engine*, const int32_t*, int);
using Keep = void(*)(Engine*, int);
using Read = bool(*)(Engine*,const int32_t*,int,const Engine::Mark*,int,const std::function<bool(int,int)>*,const Engine::CoRead*,int);
using Reset = void(*)(strata::spec::SuffixDrafter*);
using Propose = int(*)(strata::spec::SuffixDrafter*,int,int32_t*);
Load orig_load = nullptr;
Eval orig_eval = nullptr;
Window orig_window = nullptr;
Keep orig_keep = nullptr;
Read orig_read = nullptr;
Reset orig_reset = nullptr;
Propose orig_propose = nullptr;
// Rows are the whole cost of a round's draft: the block forward and the target
// logits that follow it are linear in them, while the window the policy picks is
// usually narrower than every offered slot. HERD_DFLASH2_ROWS caps the rows a
// round computes; unset or 0 (the default) drafts every slot the round offers.
int seam_rows(int max_k) {
    static const int configured = [] {
        const char* p = std::getenv("HERD_DFLASH2_ROWS");
        if (p == nullptr || p[0] == '\0') return 0;
        const int value = std::atoi(p);
        return value < 0 ? 0 : value;
    }();
    return configured > 0 && configured < max_k ? configured : max_k;
}
// Draft every Nth round; 0/1 (the default) means every round.
int draft_every_n() {
    static const int configured = [] {
        const char* p = std::getenv("HERD_DFLASH2_EVERY");
        if (p == nullptr || p[0] == '\0') return 1;
        const int value = std::atoi(p);
        return value < 1 ? 1 : (value > 16 ? 16 : value);
    }();
    return configured;
}
using Choose = strata::spec::DraftPolicy::Pick (*)(const strata::spec::DraftPolicy*,int,int,int,int);
Choose orig_choose = nullptr;
// DFlash2's draft cost is invisible to DraftPolicy: Guesses::end records the whole round,
// draft included, as the verify time, so cost_ms(t) grows with t and the policy keeps the
// window at its smallest. Lifting the chosen window to the proposal's own width is pure
// scheduling - every extra row is still verified against the target and rolled back on a
// miss - so the output distribution does not change. 0 (the default) leaves policy alone.
int forced_window() {
    static const int configured = [] {
        const char* p = std::getenv("HERD_DFLASH2_FORCE_T");
        if (p == nullptr || p[0] == '\0') return 0;
        const int value = std::atoi(p);
        // Four is the window this scheduler hands a model with recurrent layers.
        // A wider one is NOT refused by engine.window(): the extra rows are
        // verified and rolled back with the recurrent state half restored, which
        // changed the first tokens of a 128-token run (FORCE_T=5, 2026-11-28,
        // TOKENS_DIFF). Pin the ceiling here instead of trusting the caller to
        // pass a matching --window.
        constexpr int kSafeWindow = 4;
        return value < 0 ? 0 : (value > kSafeWindow ? kSafeWindow : value);
    }();
    return configured;
}
strata::spec::DraftPolicy::Pick choose_forced(const strata::spec::DraftPolicy* self, int t_mtp,
                                              int lookup_k, int match, int pad_cap) {
    auto pick = orig_choose(self, t_mtp, lookup_k, match, pad_cap);
    const int want = forced_window();
    if (want > 0 && lookup_k > 0) {
        const int cap = std::min(lookup_k + 1, want);
        if (cap > pick.t) { pick.lookup = true; pick.t = cap; pick.pad = 0; }
    }
    return pick;
}
constexpr int capacity = 2048;
struct Runtime {
    using Clock = std::chrono::steady_clock;
    double arm_ms = 0, disarm_ms = 0, draft_ms = 0, commit_ms = 0;
    unsigned long rounds = 0;
    Engine* engine = nullptr;
    float* storage = nullptr;
    TapTag* tags = nullptr;
    uint32_t* status = nullptr;
    std::shared_ptr<PortsAssembly> assembly;
    std::unique_ptr<DraftSource> source;
    uint64_t epoch = 0;
    int64_t first = 0;
    int count = 0;
    bool pending = false;
    bool broken = false;
    // Diagnostics and the cold-start gate. `asked` counts every round that asked
    // for a proposal, suppressed ones included, so the gate closes after the
    // configured number of rounds rather than after that many successful drafts.
    unsigned long asked = 0, warmup = 0, drafted = 0, fell = 0, prefill_skips = 0, arm_skips = 0, unsynced = 0;
    bool proposing = false;
    int proposed = 0;
    int64_t proposal_pos = -1;
    std::vector<int32_t> proposal;
    std::vector<float> rows;
    std::vector<TapTag> host_tags;
    ~Runtime() { std::fprintf(stderr, "[dflash2] time arm=%.3fms disarm=%.3fms draft=%.3fms commit=%.3fms rounds=%lu asked=%lu drafted=%lu fell=%lu prefill_skip=%lu arm_skip=%lu unsynced=%lu warmup=%lu\n", arm_ms, disarm_ms, draft_ms, commit_ms, rounds, asked, drafted, fell, prefill_skips, arm_skips, unsynced, warmup); source.reset(); assembly.reset(); if (storage) hipFree(storage); if (tags) hipFree(tags); if (status) hipFree(status); }
};
thread_local std::unique_ptr<Runtime> runtime;
thread_local bool inside_read = false;
thread_local bool saw_read_eval = false;
thread_local bool nested = false;
bool enabled() { const char* p = std::getenv("HERD_DFLASH2_CHECKPOINT"); return p && *p; }
void load(Engine* e, const Options& options) {
    if (enabled()) {
        if (const char* reason = target_refusal(dynamic_cast<Qwen35*>(e) != nullptr,
                                                !options.draft_model.empty(), false, false))
            throw std::runtime_error(std::string("dflash2: mutually exclusive with ") + reason);
    }
    orig_load(e, options);
}
// Diagnostics are opt-in and read once: the round asks this flag on every
// proposal, so a per-call getenv would put a string scan on the decode path.
bool profile_enabled() {
    static const bool on = [] {
        const char* p = std::getenv("HERD_DFLASH2_PROFILE");
        return p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0;
    }();
    return on;
}
// Prefill taps are off by default. One eval covering more than one row is the
// prompt (or a read replayed row-major), and arming the tap window there pays a
// whole prompt's writes for rows only the first decode round could consume. The
// store refuses a gap anyway: commit() truncates it when the next adopted row
// does not follow the newest one, so a prefix that begins at the first
// single-token eval is shorter, never wrong. Fail closed: prefill captures
// nothing. HERD_DFLASH2_PREFILL_TAPS=1 restores the old behaviour for an A/B.
bool prefill_taps_enabled() {
    static const bool on = [] {
        const char* p = std::getenv("HERD_DFLASH2_PREFILL_TAPS");
        return p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0;
    }();
    return on;
}
// Cold-start suppression, in rounds that asked for a proposal. 0 disables it; a
// value that is not all digits falls back to the default rather than being
// clamped, because a typo is not a rounding error.
int warmup_rounds() {
    static const int configured = [] {
        const char* p = std::getenv("HERD_DFLASH2_WARMUP_ROUNDS");
        if (p == nullptr || p[0] == '\0') return kDefaultWarmupRounds;
        int value = 0;
        for (const char* q = p; *q != '\0'; ++q) {
            if (*q < '0' || *q > '9') return kDefaultWarmupRounds;
            if (value > kMaxWarmupRounds) return kMaxWarmupRounds;
            value = value * 10 + (*q - '0');
        }
        return value < kMaxWarmupRounds ? value : kMaxWarmupRounds;
    }();
    return configured;
}
void disable(Runtime& s, const char* why) { if (!s.broken) std::fprintf(stderr,"[dflash2] disabled: %s\n",why); s.broken = true; s.pending = false; s.proposal.clear(); }
Runtime* bind(Engine* e) {
    if (!enabled()) return nullptr;
    // Native draft-model owns the same speculative round and may be DSpark;
    // do not allocate capture state or take its suffix hook in that case.
    if (const char* reason = target_refusal(dynamic_cast<Qwen35*>(e) != nullptr,
                                             !e->opt_.draft_model.empty(), e->draft_, e->block_guess_)) {
        if (runtime && runtime->engine == e) disable(*runtime, reason);
        throw std::runtime_error(std::string("dflash2: mutually exclusive with ") + reason);
    }
    if (runtime && runtime->engine != e) { disable(*runtime,"multiple engines unsupported"); return nullptr; }
    if (runtime) return runtime.get();
    auto s = std::make_unique<Runtime>();
    s->engine = e;
    s->warmup = static_cast<unsigned long>(warmup_rounds());
    if (e->opt_.batch != 0 || e->opt_.graphs || e->split_) { std::fprintf(stderr,"[dflash2] disabled: requires --batch 0 --no-graphs and one device\n"); return nullptr; }
    if (hipMalloc(&s->storage, size_t(capacity) * kTapRowFloats * sizeof(float)) != hipSuccess ||
        hipMalloc(&s->tags, size_t(capacity) * kTapLayers * sizeof(TapTag)) != hipSuccess ||
        hipMalloc(&s->status, sizeof(uint32_t)) != hipSuccess) { std::fprintf(stderr,"[dflash2] disabled: capture allocation failed\n"); return nullptr; }
    try {
        s->assembly = make_ports_assembly(*e);
        SourcePlan plan; plan.checkpoint = std::getenv("HERD_DFLASH2_CHECKPOINT");
        s->source = build_owned_source(plan, s->assembly);
    } catch (const std::exception& ex) { std::fprintf(stderr,"[dflash2] disabled: %s\n", ex.what()); return nullptr; }
    runtime = std::move(s);
    return runtime.get();
}
bool capture_begin(Runtime& s, int n, bool windowed) {
    if (s.broken || s.pending || n < 1 || n > capacity) return false;
    s.first = s.engine->pos(); s.count = n;
    std::string why;
    const auto start = Runtime::Clock::now();
    bool retryable = false;
    const bool ok = arm_rows(*s.engine,{n,windowed,++s.epoch},s.storage,s.tags,capacity,s.status,&why,&retryable);
    s.arm_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
    // A refusal that the next round can lift costs this round's rows, not the
    // module. Disabling on it made a 46-slot expert shortfall look like a
    // permanently unsupported target, and every later number measured a module
    // that was not armed at all.
    if (!ok && retryable) {
        ++s.arm_skips;
        if (profile_enabled()) std::fprintf(stderr,"[dflash2] arm skipped: %s\n",why.c_str());
        return false;
    }
    if (!ok) { disable(s,why.c_str()); return false; }
    return true;
}
bool capture_end(Runtime& s) {
    std::string why;
    const auto start = Runtime::Clock::now();
    const bool ok = disarm_rows(s.status,&why);
    s.disarm_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
    if (!ok) { disable(s,why.c_str()); return false; }
    return true;
}
void commit(Runtime& s, int n) {
    if (s.broken || n < 1 || n > s.count) { disable(s,"invalid committed row count"); return; }
    const auto start = Runtime::Clock::now();
    struct CommitTimer {
        Runtime& state;
        Runtime::Clock::time_point start;
        ~CommitTimer() { state.commit_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count(); }
    } timer{s, start};
    try {
        s.rows.resize(size_t(n)*kTapRowFloats); s.host_tags.resize(size_t(n)*kTapLayers);
        const auto plan = plan_drain(s.first,s.first+n,capacity);
        std::string why;
        if (!drain_ring({s.storage,s.tags,capacity,s.epoch},plan,kAllTapLayers,s.rows.data(),s.host_tags.data(),s.engine->st_,&why)) { disable(s,why.c_str()); return; }
        auto& store = s.assembly->rows();
        if (!store.empty() && store.newest()+1 != s.first) store.truncate_from(0);
        if (!adopt_drained(store,s.rows.data(),s.host_tags.data(),n,s.epoch,1,&why,true)) disable(s,why.c_str());
    } catch (const std::exception& ex) { disable(s,ex.what()); }
}
void eval(Engine* e,const int32_t* t,int n,bool logits) {
    if (nested) { orig_eval(e,t,n,logits); return; }
    if (inside_read) saw_read_eval = true;
    Runtime* s = bind(e);
    const bool prefill = n > 1 && !prefill_taps_enabled();
    if (s && prefill) {
        ++s->prefill_skips;
        if (profile_enabled())
            std::fprintf(stderr, "[dflash2] prefill rows=%d: taps skipped; the store starts at the first single-token eval\n", n);
    }
    bool armed = s && !prefill && capture_begin(*s,n,false);
    nested = true;
    try { orig_eval(e,t,n,logits); } catch (...) { nested = false; if (armed) { std::string why; disarm_rows(s->status,&why); disable(*s,"target eval failed"); } throw; }
    nested = false;
    if (armed && capture_end(*s)) commit(*s,n);
}
void window(Engine* e,const int32_t* t,int n) {
    Runtime* s = bind(e);
    bool armed = s && capture_begin(*s,n,true);
    bool chosen = s && s->proposal_pos == e->pos() && n > 1 && size_t(n-1) <= s->proposal.size() && std::equal(t+1,t+n,s->proposal.begin());
    if (s) { s->proposing = chosen; s->proposed = chosen ? n-1 : 0; }
    nested = true;
    try { orig_window(e,t,n); } catch (...) { nested = false; if (armed) { std::string why; disarm_rows(s->status,&why); disable(*s,"target window failed"); } throw; }
    nested = false;
    if (armed && capture_end(*s)) s->pending = true;
}
void keep(Engine* e,int n) {
    Runtime* s = runtime && runtime->engine == e ? runtime.get() : nullptr;
    orig_keep(e,n);
    if (!s) return;
    if (s->proposing && profile_enabled()) std::fprintf(stderr,"[dflash2] round asked=%lu drafted=%lu pos=%lld proposed=%d accepted=%d\n",s->asked,s->rounds,(long long)s->proposal_pos,s->proposed,std::max(0,n-1));
    s->proposing = false; s->proposal.clear(); s->proposal_pos = -1;
    if (s->pending) { s->pending = false; commit(*s,n); }
}
bool read(Engine* e,const int32_t* t,int n,const Engine::Mark* m,int nm,const std::function<bool(int,int)>* f,const Engine::CoRead* c,int nc) {
    bool old = inside_read, old_saw = saw_read_eval; inside_read = true; saw_read_eval = false;
    bool ok;
    try { ok = orig_read(e,t,n,m,nm,f,c,nc); } catch (...) { inside_read=old; saw_read_eval=old_saw; throw; }
    bool captured = saw_read_eval; inside_read=old; saw_read_eval=old_saw;
    if (runtime && runtime->engine == e && n > 0 && !captured) disable(*runtime,"long prefill uses unsupported layer-major read");
    return ok;
}
void reset(strata::spec::SuffixDrafter* self) {
    // A reset begins a new request: the target's caches are cold again, so the
    // cold-start gate closes once more. The proposal is dropped with it.
    if (runtime) { runtime->proposal.clear(); runtime->proposal_pos=-1; runtime->asked = 0; }
    orig_reset(self);
}
int propose(strata::spec::SuffixDrafter* self,int max_k,int32_t* out) {
    Runtime* s = runtime.get();
    if (!s || s->broken || !self || !out || max_k <= 0) return orig_propose(self,max_k,out);
    const auto& h = self->history();
    const int64_t pos = s->engine->pos();
    if (h.empty() || int64_t(h.size()) != pos+1) {
        // The suffix drafter's own history is the only place a round's committed
        // tokens are replayed from; a mismatch means this round cannot be
        // anchored, and every such round falls back to the upstream drafter. That
        // is the difference between a round DFlash2 guessed and a round it never
        // saw, so it is counted rather than left to be inferred from silence.
        ++s->unsynced;
        if (profile_enabled())
            std::fprintf(stderr, "[dflash2] unsynced history=%zu pos=%lld: upstream drafter\n", h.size(), (long long)pos);
        return orig_propose(self,max_k,out);
    }
    // Cold start: no proposal, and the stated match is zero so the policy prices
    // this as the one-row round it is. Returning zero is deliberate: falling back
    // to the upstream suffix drafter would still spend a round guessing on a cold
    // cache, which is what this gate exists to avoid.
    if (s->asked++ < s->warmup) {
        self->last_match_ = 0;
        ++s->fell;
        if (profile_enabled()) std::fprintf(stderr, "[dflash2] warmup round %lu/%lu: no proposal\n", s->asked, s->warmup);
        return 0;
    }
    try {
        const char* draft = std::getenv("HERD_DFLASH2_DRAFT");
        if (draft && std::strcmp(draft, "0") == 0) { ++s->fell; return orig_propose(self,max_k,out); }
        // Speculating every round prices a 15 ms draft against the ~1 extra token a
        // round of q=0.55 buys, while a plain decode round costs 10.4 ms for one
        // token. Drafting every Nth round amortises the draft over N rounds and
        // leaves the others as ordinary one-row decoding - the tokens are the same
        // either way, because an unguessed round is simply a round with t=1. Unset
        // or 1 (the default) drafts every round.
        const int every = draft_every_n();
        if (every > 1 && (s->asked % static_cast<unsigned long>(every)) != 0) {
            self->last_match_ = 0;
            ++s->fell;
            return 0;
        }
        const auto start = Runtime::Clock::now();
        auto p = s->source->propose(h.back(),pos,seam_rows(std::min(max_k,7)));
        s->draft_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
        ++s->rounds;
        int placed = place_rows(p,max_k,out);
        ++s->drafted;
        if (!placed) { ++s->fell; return orig_propose(self,max_k,out); }
        if (profile_enabled())
            std::fprintf(stderr, "[dflash2] draft round=%lu pos=%lld cap=%d placed=%d match=%d\n",
                         s->rounds, (long long)pos, std::min(max_k, 7), placed, match_for_rows(placed));
        self->last_match_ = match_for_rows(placed);
        s->proposal = std::move(p); s->proposal_pos = pos;
        return placed;
    } catch (const std::exception& ex) { ++s->fell; disable(*s,ex.what()); return orig_propose(self,max_k,out); }
}
int register_seams() {
    if (!enabled()) return 0;
    struct Entry { const char* name; const char* symbol; void* replacement; void** original; };
    Entry entries[] = {
      {"dflash2.load","_ZN6strata4poly6Engine4loadERKNS0_7OptionsE",herd::raw(&load),reinterpret_cast<void**>(&orig_load)},
      {"dflash2.eval","_ZN6strata4poly6Engine4evalEPKiib",herd::raw(&eval),reinterpret_cast<void**>(&orig_eval)},
      {"dflash2.read","_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi",herd::raw(&read),reinterpret_cast<void**>(&orig_read)},
      {"dflash2.window","_ZN6strata4poly6Engine6windowEPKii",herd::raw(&window),reinterpret_cast<void**>(&orig_window)},
      {"dflash2.keep","_ZN6strata4poly6Engine4keepEi",herd::raw(&keep),reinterpret_cast<void**>(&orig_keep)},
      {"dflash2.tail","_ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii",tail_replacement(),original_slot()},
      {"dflash2.propose","_ZN6strata4spec13SuffixDrafter7proposeEiPi",herd::raw(&propose),reinterpret_cast<void**>(&orig_propose)},
      {"dflash2.reset","_ZN6strata4spec13SuffixDrafter5resetEv",herd::raw(&reset),reinterpret_cast<void**>(&orig_reset)},
      {"dflash2.choose","_ZNK6strata4spec11DraftPolicy6chooseEiiii",herd::raw(&choose_forced),reinterpret_cast<void**>(&orig_choose)}
    };
    for (const auto& x : entries) { void* target=herd::resolve(x.symbol); if (!target) { std::fprintf(stderr,"[dflash2] missing %s\n",x.symbol); std::abort(); } (void)herd::add_for("dflash2",x.name,target,x.replacement,x.original,nullptr); }
    return int(sizeof(entries)/sizeof(entries[0]));
}
}
HERD_MODULE(dflash2,"dflash2","Experimental DFlash2",nullptr,true,nullptr,register_seams,nullptr)
