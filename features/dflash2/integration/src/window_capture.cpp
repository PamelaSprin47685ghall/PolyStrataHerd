#include <dflash2/window_capture.hpp>

#include <dflash2/drained_adopt.hpp>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <limits>

namespace herd::dflash2 {

WindowCapture::WindowCapture(PassiveCapture& ring, const RingView& view,
                             CommittedRows& store, DrainFn drain, void* stream,
                             uint64_t store_epoch, GraphWindowControl graph)
    : ring_(ring),
      store_(store),
      drain_(drain),
      graph_(graph),
      stream_(stream),
      storage_(view.storage),
      tags_(view.tags),
      capacity_(view.capacity),
      store_epoch_(store_epoch) {
    // Both numbers describe the same memory, so a disagreement is a caller bug
    // that would otherwise show up as a drain reading a slot the ring never
    // wrote. Checked here rather than at commit time: a round that has already
    // armed is too late to say the layout was wrong.
    //
    // The tap count is part of the layout: `PassiveCapture` accepts fewer taps
    // than the model's layers, so a ring of three would arm "all layers" and
    // leave five tags stale - refused by the drain on every round, with a reason
    // that names the ring's generation instead of the caller's mistake.
    if (drain == nullptr || view.storage == nullptr || view.tags == nullptr ||
        !ring.uses_storage(view.storage, view.tags) ||
        view.capacity != ring.capacity() || ring.taps() != kTapLayers) {
        throw std::invalid_argument(
            "DFlash2 window capture: the drain and the ring must describe one layout");
    }
    // A zero store generation would be recorded by the first adopt and then
    // refused by the second, because `adopt` compares against what it stored.
    if ((graph_.begin == nullptr) != (graph_.finish == nullptr))
        throw std::invalid_argument("DFlash2 window capture: graph control needs both callbacks");
    if (store_epoch_ == 0)
        throw std::invalid_argument(
            "DFlash2 window capture: a store generation of 0 is not a generation");
    host_rows_.resize(std::size_t(capacity_) * kTapLayers * kTapWidth);
    host_tags_.resize(std::size_t(capacity_) * kTapLayers);
}

bool WindowCapture::arm(int64_t first, int rows, uint64_t epoch, std::string* why) {
    const auto refuse = [this, why](const std::string& text) {
        ++stats_.arm_refusals;
        stats_.last_refusal = text;
        if (why != nullptr) *why = text;
        return false;
    };
    if (armed_)
        return refuse("round " + std::to_string(first_) + ".." + std::to_string(end()) +
                      " is still uncommitted; committing it is what makes its rows history");
    if (rows < 1 || rows > ring_.capacity())
        return refuse("a window of " + std::to_string(rows) + " rows does not fit a ring of " +
                      std::to_string(ring_.capacity()));
    if (first < 0 || first > std::numeric_limits<int64_t>::max() - rows)
        return refuse("the window start or end is outside the position range");
    if (epoch == 0)
        return refuse("an arm needs a fresh generation; 0 means disarmed");
    if (epoch <= last_arm_epoch_)
        return refuse("arm generation " + std::to_string(epoch) + " is not after " +
                      std::to_string(last_arm_epoch_) +
                      ", which this capture already armed under; a repeated generation revives a "
                      "stale tag in the same slot");

    // Every tap, not a subset: a window whose other taps are stale has no way to
    // tell a missing layer from a layer of zeroes after the copy.
    const CaptureArm arm{first, first + rows, kAllTapLayers, epoch};
    if (!ring_.arm(arm)) return refuse("the ring refused the arm at position " + std::to_string(first));
    // Never reuse an epoch once a device operation may have seen it, even when
    // begin fails after enqueuing only part of its work.
    last_arm_epoch_ = epoch;
    if (graph_.begin != nullptr) {
        std::string graph_why;
        if (!graph_.begin(graph_.context, epoch, stream_, &graph_why)) {
            ring_.disarm();
            return refuse("graph capture could not begin: " + graph_why);
        }
    }

    first_ = first;
    rows_ = rows;
    epoch_ = epoch;
    last_arm_epoch_ = epoch;
    armed_ = true;
    ++stats_.arms;
    return true;
}

bool WindowCapture::commit(int kept, std::string* why) {
    const auto refuse = [this, why](const std::string& text) {
        ++stats_.commit_refusals;
        stats_.last_refusal = text;
        ring_.disarm();
        armed_ = false;
        if (why != nullptr) *why = text;
        return false;
    };
    if (!armed_) return refuse("no round is armed; there is nothing this call could commit");

    const int64_t first = first_;
    const uint64_t epoch = epoch_;
    armed_ = false;
    ring_.disarm();

    if (graph_.finish != nullptr) {
        std::string graph_why;
        if (!graph_.finish(graph_.context, stream_, &graph_why))
            return refuse("graph capture failed: " + graph_why);
    }
    if (kept < 0) return refuse("a round cannot keep " + std::to_string(kept) + " rows of " +
                                std::to_string(rows_));
    if (kept > rows_)
        return refuse("the round kept " + std::to_string(kept) + " rows but its window held " +
                      std::to_string(rows_) + "; that describes another round");
    if (kept == 0) {
        ++stats_.commits;
        return true;
    }

    const DrainPlan plan = plan_drain(first, first + kept, capacity_);
    if (plan.count == 0)
        return refuse("the drain refused a window of " + std::to_string(kept) + " rows at " +
                      std::to_string(first));

    // The view carries this round's generation, not the one the ring was built
    // with: a drain checks every tag against it, and a stale number here would
    // refuse every row of a window that was captured correctly.
    const RingView ring_view{storage_, tags_, capacity_, epoch};

    // `drain_ring` rebuilds the plan against the ring it reads, so a plan made
    // for another capacity is refused there rather than read wrongly here.
    std::string drain_why;
    if (!drain_(ring_view, plan, kAllTapLayers, host_rows_.data(), host_tags_.data(), stream_,
                &drain_why))
        return refuse("the drain refused the window: " + drain_why);

    std::string adopt_why;
    if (!adopt_drained(store_, host_rows_.data(), host_tags_.data(), plan.rows, epoch, store_epoch_,
                       &adopt_why, true))
        return refuse("the store refused the window: " + adopt_why);

    ++stats_.commits;
    stats_.rows_adopted += static_cast<unsigned long>(plan.rows);
    return true;
}

void WindowCapture::disarm() noexcept {
    if (!armed_) return;
    ring_.disarm();
    armed_ = false;
    // A failed disable leaves replay capable of corrupting memory or rows.
    if (graph_.finish && !graph_.finish(graph_.context, stream_, nullptr)) std::abort();
}

bool WindowCapture::set_store_epoch(uint64_t store_epoch, std::string* why) {
    const auto refuse = [why](const std::string& text) {
        if (why != nullptr) *why = text;
        return false;
    };
    if (store_epoch == 0)
        return refuse("a store generation of 0 is not a generation");
    if (!store_.empty())
        return refuse("the store still holds " + std::to_string(store_.rows()) +
                      " rows of generation " + std::to_string(store_.epoch()) +
                      "; empty it first, because a new generation starts from no history");
    if (armed_)
        return refuse("a round is still armed; its rows belong to the generation it was armed under");
    store_epoch_ = store_epoch;
    return true;
}

void CapturedTargetWindow::window(const int32_t* tokens, int count) {
    if (poisoned_ || rows_ != 0 || !tokens || count < 1 || count > target_.max_window())
        throw std::logic_error("DFlash2 captured target: invalid or unsettled window");
    const int64_t first = target_.position();
    if (first < 0 || first > std::numeric_limits<int64_t>::max() - count)
        throw std::invalid_argument("DFlash2 captured target: invalid window position");
    if (epoch_ == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("DFlash2 captured target: capture epoch exhausted");
    std::string why;
    if (!capture_.arm(first, count, ++epoch_, &why))
        throw std::runtime_error("DFlash2 captured target: cannot arm: " + why);
    poisoned_ = true;
    first_ = first;
    rows_ = count;
    try {
        target_.window(tokens, count);
        if (target_.position() != first_)
            throw std::logic_error("DFlash2 captured target: window advanced position");
    } catch (...) {
        capture_.disarm();
        throw;
    }
}

void CapturedTargetWindow::require_active() const {
    if (!poisoned_ || rows_ == 0 || !capture_.armed())
        throw std::logic_error("DFlash2 captured target: no active window");
}

int32_t CapturedTargetWindow::pick(int row) {
    require_active();
    if (row < 0 || row >= rows_)
        throw std::logic_error("DFlash2 captured target: no such active row");
    try {
        return target_.pick(row);
    } catch (...) {
        capture_.disarm();
        throw;
    }
}

bool CapturedTargetWindow::accepted(int32_t token) {
    require_active();
    try {
        return target_.accepted(token);
    } catch (...) {
        capture_.disarm();
        throw;
    }
}

bool CapturedTargetWindow::is_end(int32_t token) const {
    try {
        return target_.is_end(token);
    } catch (...) {
        poisoned_ = true;
        capture_.disarm();
        throw;
    }
}

void CapturedTargetWindow::keep(int count) {
    require_active();
    if (count < 1 || count > rows_)
        throw std::logic_error("DFlash2 captured target: invalid keep");
    try {
        target_.keep(count);
        if (target_.position() != first_ + count)
            throw std::logic_error("DFlash2 captured target: keep advanced wrong number of rows");
        std::string why;
        if (!capture_.commit(count, &why))
            throw std::runtime_error("DFlash2 captured target: cannot commit: " + why);
        rows_ = 0;
        poisoned_ = false;
    } catch (...) {
        capture_.disarm();
        throw;
    }
}

}  // namespace herd::dflash2
