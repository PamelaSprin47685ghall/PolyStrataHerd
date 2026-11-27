#include <dflash2/live_source.hpp>

#include <exception>
#include <utility>

namespace herd {
namespace dflash2 {

LiveSource::LiveSource(SourceFactory factory) : factory_(std::move(factory)) {}

void LiveSource::attach(strata::poly::Engine* engine) noexcept {
    engine_ = engine;
    source_.reset();
    attempted_ = false;
    // A new binding is a new attempt. Keeping the previous failure would report
    // an engine that this source has not yet tried against, and the operator
    // reads that line as the state of the current service.
    stats_.failure.clear();
}

DraftSource* LiveSource::resolve() {
    if (engine_ == nullptr) return nullptr;
    if (source_) return source_.get();
    if (attempted_) {
        // The factory already failed for this binding. The round is refused
        // without touching the checkpoint again, and still counted: an operator
        // watching `refused` must see it grow with the same rate as `calls`, or
        // a dead drafter would look like an idle one.
        ++stats_.refused;
        return nullptr;
    }
    attempted_ = true;
    if (!factory_) {
        stats_.failure = "no draft source factory was installed";
        ++stats_.refused;
        return nullptr;
    }
    try {
        source_ = factory_(*engine_);
    } catch (const std::exception& error) {
        // The message is copied: what() dies with the exception, and the line
        // that reports this failure is printed long after it.
        stats_.failure = error.what();
        source_.reset();
    } catch (...) {
        stats_.failure = "draft source construction failed";
        source_.reset();
    }
    if (!source_) {
        // A factory that returns nothing is a failure like any other, and it
        // must say so: a refused counter that grows with no message is the one
        // shape an operator cannot act on.
        if (stats_.failure.empty()) stats_.failure = "the draft source factory returned no source";
        ++stats_.refused;
    }
    return source_.get();
}

std::vector<int32_t> LiveSource::propose(int32_t anchor, int64_t position, int max_rows) {
    ++stats_.calls;
    if (engine_ == nullptr) {
        ++stats_.unbound;
        return {};
    }
    // One refusal per round, counted in resolve(): a round that found a failed
    // factory and a round that failed it are the same observation to an
    // operator ("bound, and the checkpoint would not load"), so counting here
    // as well would make the first failing round weigh twice.
    DraftSource* source = resolve();
    if (source == nullptr) return {};
    try {
        std::vector<int32_t> rows = source->propose(anchor, position, max_rows);
        if (!rows.empty()) ++stats_.drafted;
        return rows;
    } catch (const std::exception& error) {
        // A source that loaded and then failed mid-run (a lost device, a refused
        // allocation) must not take the generation with it: this round becomes a
        // legal no-guess round, and the seam runs the upstream suffix drafter.
        // The source is dropped with its binding so the next round cannot throw
        // again per token, and the message is copied because what() dies with the
        // exception.
        stats_.failure = error.what();
        source_.reset();
        ++stats_.refused;
        return {};
    } catch (...) {
        stats_.failure = "the draft source threw a non-standard exception";
        source_.reset();
        ++stats_.refused;
        return {};
    }
}

}  // namespace dflash2
}  // namespace herd
