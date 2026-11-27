// The rules of the run-time binding, tested without a device and without a
// checkpoint: what a round does before the engine exists, after the factory
// failed, and after the engine is replaced.
#include <dflash2/engine_binding.hpp>
#include <dflash2/live_source.hpp>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

using herd::dflash2::DraftSource;
using herd::dflash2::EngineBinding;
using herd::dflash2::LiveSource;

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

struct Rows final : DraftSource {
    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override {
        (void)position;
        std::vector<int32_t> out;
        for (int i = 0; i < max_rows; ++i) out.push_back(anchor + 1 + i);
        return out;
    }
    int calls = 0;
};

struct AlwaysNull final : DraftSource {
    std::vector<int32_t> propose(int32_t, int64_t, int) override { return {}; }
};

// Answers once, then fails as a live device can: the source loaded, so the
// failure arrives in the middle of a generation rather than at startup.
struct ThrowsAfterFirst final : DraftSource {
    explicit ThrowsAfterFirst(std::shared_ptr<int> calls) : calls_(std::move(calls)) {}
    std::vector<int32_t> propose(int32_t anchor, int64_t, int max_rows) override {
        // The failure is per instance, so a second binding starts healthy again
        // while the shared counter still shows how often a source ran.
        ++*calls_;
        if (++mine_ > 1) throw std::runtime_error("device lost during draft forward");
        std::vector<int32_t> out;
        for (int i = 0; i < max_rows; ++i) out.push_back(anchor + 1 + i);
        return out;
    }
    std::shared_ptr<int> calls_;
    int mine_ = 0;
};

}  // namespace

int main() {
    // A cleared binding is a published fact, not a lost update.
    EngineBinding binding;
    check(binding.current() == nullptr, "a fresh binding is empty");
    auto fake = reinterpret_cast<strata::poly::Engine*>(static_cast<std::uintptr_t>(0x1000));
    binding.publish(fake);
    check(binding.current() == fake, "publish is visible to the reader");
    binding.publish(nullptr);
    check(binding.current() == nullptr, "clearing is visible to the reader");

    // Before the engine exists every round is a legal one-token round: no rows,
    // and the counter says why.
    int built = 0;
    LiveSource unbound([&built](strata::poly::Engine&) -> std::unique_ptr<DraftSource> {
        ++built;
        return std::make_unique<Rows>();
    });
    check(unbound.propose(7, 0, 4).empty(), "an unbound source proposes nothing");
    check(unbound.stats().calls == 1 && unbound.stats().unbound == 1, "an unbound round is counted");
    check(built == 0, "an unbound round builds nothing");

    // Binding builds once, and the rows pass through unchanged.
    unbound.attach(fake);
    const std::vector<int32_t> rows = unbound.propose(7, 3, 4);
    check(rows.size() == 4 && rows[0] == 8, "rows come from the built source");
    (void)unbound.propose(9, 4, 2);
    check(built == 1, "the factory runs once per binding, not once per round");
    check(unbound.stats().drafted == 2, "answered rounds are counted");

    // A broken checkpoint fails once. Retrying per round would pay a failed
    // load on every token and look like a poor acceptance rate.
    int throws = 0;
    LiveSource broken([&throws](strata::poly::Engine&) -> std::unique_ptr<DraftSource> {
        ++throws;
        throw std::runtime_error("checkpoint is not the Qwen3.6 DFlash2 geometry");
    });
    broken.attach(fake);
    check(broken.propose(7, 0, 4).empty(), "a failed factory proposes nothing");
    check(broken.propose(7, 1, 4).empty(), "a failed factory keeps proposing nothing");
    check(throws == 1, "a failed factory is not retried");
    check(broken.stats().failure.find("geometry") != std::string::npos, "the failure is reported");
    check(broken.stats().refused == 2, "refused rounds are counted");

    // A factory that returns nothing is a refusal, not a silent idle: the
    // counter alone cannot tell an operator which of the two happened.
    LiveSource missing([](strata::poly::Engine&) -> std::unique_ptr<DraftSource> { return nullptr; });
    missing.attach(fake);
    check(missing.propose(7, 0, 4).empty(), "a null source proposes nothing");
    check(!missing.stats().failure.empty(), "a null source reports a failure");
    check(missing.stats().refused == 1, "a null source refuses once");

    // Rebinding clears the previous attempt's message: the line an operator
    // reads must describe the engine this source is bound to now.
    missing.attach(fake);
    check(missing.stats().failure.empty(), "rebinding clears the reported failure");
    check(missing.propose(7, 0, 4).empty(), "the new binding refuses on its own");

    // A source that builds but has nothing to say is not a failure.
    int empty_built = 0;
    LiveSource empty([&empty_built](strata::poly::Engine&) -> std::unique_ptr<DraftSource> {
        ++empty_built;
        return std::make_unique<AlwaysNull>();
    });
    empty.attach(fake);
    check(empty.propose(1, 0, 4).empty(), "an empty proposal is returned as nothing");
    check(empty.stats().failure.empty() && empty.stats().refused == 0, "an empty row is not a refusal");
    check(empty.stats().drafted == 0, "an empty row is not a draft");

    // A source that answers once and then throws mid-generation: the round is a
    // legal no-guess round, the fault is reported, and the dead source never runs
    // again - a per-token throw would look like a bad accept rate.
    auto thrown_calls = std::make_shared<int>(0);
    LiveSource throwing([&thrown_calls](strata::poly::Engine&) -> std::unique_ptr<DraftSource> {
        return std::make_unique<ThrowsAfterFirst>(thrown_calls);
    });
    throwing.attach(fake);
    check(throwing.propose(7, 0, 4).size() == 4, "a healthy round still answers before the fault");
    check(throwing.propose(8, 4, 4).empty(), "a throwing round proposes nothing");
    check(throwing.stats().failure.find("device lost") != std::string::npos,
          "the runtime fault is reported");
    check(*thrown_calls == 2, "the throwing round did run the source");
    check(throwing.propose(9, 8, 4).empty(), "a dead source keeps proposing nothing");
    check(*thrown_calls == 2, "a dead source is not run again");
    check(throwing.stats().refused == 2, "the fault and the rounds after it are refusals");
    throwing.attach(fake);
    check(throwing.stats().failure.empty(), "rebinding clears the runtime fault");
    check(!throwing.propose(10, 12, 4).empty(), "a new binding builds a fresh source");
    check(*thrown_calls == 3, "the fresh binding builds its own source");

    // A replaced engine drops the source: a drafter built against a destroyed
    // engine must never run again.
    LiveSource replaced([&built](strata::poly::Engine&) -> std::unique_ptr<DraftSource> {
        ++built;
        return std::make_unique<Rows>();
    });
    replaced.attach(fake);
    (void)replaced.propose(1, 0, 4);
    replaced.attach(nullptr);
    check(replaced.propose(1, 0, 4).empty(), "a cleared binding proposes nothing");
    check(replaced.stats().unbound == 1, "the cleared round is counted as unbound");

    if (failures == 0) std::printf("herd.dflash2_live_source: PASS\n");
    return failures == 0 ? 0 : 1;
}
