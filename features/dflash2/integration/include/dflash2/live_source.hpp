#pragma once

#include <dflash2/draft_session.hpp>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::poly { class Engine; }

namespace herd {
namespace dflash2 {

using SourceFactory = std::function<std::unique_ptr<DraftSource>(strata::poly::Engine&)>;

// The source the installed seam actually calls: it binds the draft model to the
// target engine on the first round that asks, not at process startup.
//
// Three facts decide this shape:
//   * the engine does not exist when a feature is installed, so a source that
//     captured a reference at install time would capture nothing;
//   * building the source maps the checkpoint and allocates device buffers, so
//     doing it at install time would spend a service's startup and its memory on
//     a drafter that `--lookup 0` never reaches;
//   * a failure must happen once and be reported. A factory that throws is not
//     retried on the next round, because a broken checkpoint would otherwise pay
//     a failed load per round and look like a slow accept rate.
//
// Calls are made from the round that owns the engine, and the seam serializes
// them, so this class holds no lock.
class LiveSource final : public DraftSource {
public:
    struct Stats {
        unsigned long calls = 0;     // rounds that asked this source
        unsigned long drafted = 0;   // rounds answered with at least one row
        unsigned long unbound = 0;   // rounds with no engine yet: no guess
        unsigned long refused = 0;   // rounds after the factory failed: no guess
        std::string failure;         // the factory's message, once
    };

    explicit LiveSource(SourceFactory factory);

    // Called by whoever publishes the engine. Null clears the binding and drops
    // the source: a drafter built against a destroyed engine must never run
    // again, even if a second engine of the same shape appears later.
    void attach(strata::poly::Engine* engine) noexcept;

    bool attached() const noexcept { return engine_ != nullptr; }

    std::vector<int32_t> propose(int32_t anchor, int64_t position, int max_rows) override;

    const Stats& stats() const noexcept { return stats_; }

private:
    DraftSource* resolve();

    SourceFactory factory_;
    std::unique_ptr<DraftSource> source_;
    strata::poly::Engine* engine_ = nullptr;
    bool attempted_ = false;
    Stats stats_;
};

}  // namespace dflash2
}  // namespace herd
