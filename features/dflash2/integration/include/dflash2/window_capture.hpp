#pragma once

#include <dflash2/committed_rows.hpp>
#include <dflash2/passive_capture.hpp>
#include <dflash2/ring_drain.hpp>
#include <dflash2/taps.hpp>
#include <dflash2/window_driver.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace herd::dflash2 {

// The drain the ring owner supplies. Production passes `drain_ring` itself, so
// the copy stays on the engine's stream; a host test passes a function that
// fills the same buffers, because the contract this class depends on is the
// buffer shape, not the DMA.
using DrainFn = bool (*)(const RingView&, const DrainPlan&, uint32_t, float*, TapTag*,
                         void*, std::string*);

// Optional graph control. begin orders a fresh device epoch and cleared status
// before capture; finish disables capture, waits, and refuses device status errors.
// Both use the same stream as the capture and drain. The owner serializes all
// graph launches with arm/commit, and keeps these callbacks and their context
// alive until the capture is destroyed. A finish error on explicit disarm or
// destruction terminates the process because replay may still write.
struct GraphWindowControl {
    void* context = nullptr;
    bool (*begin)(void*, uint64_t, void*, std::string*) = nullptr;
    bool (*finish)(void*, void*, std::string*) = nullptr;
};

// One verification round's capture, start to finish.
//
// A round has three moments, and no two of them may be reordered:
//   * `arm(first, rows)` runs before the engine verifies, so the tail copies the
//     rows that window will touch. Positions are absolute; the ring slot is the
//     position modulo capacity, so the arm states where, not which slot.
//   * the engine verifies and keeps. This class does not touch that: `keep` is
//     the engine's decision, and only the caller saw how far it went.
//   * `commit(kept)` runs in the next round's host time, when the stream is
//     idle and the kept rows are history. It drains the armed window, adopts the
//     rows, and drops any row the target rejected.
//
// Why commit lands in the next round rather than right after `keep`: the seam
// that drafts is `SuffixDrafter::propose`, which the round calls before
// `engine.window(...)`. At that moment the previous round has already returned
// from `keep`, so the engine is between rounds and its stream may be
// synchronized without stalling a sequence. Committing there costs one drain per
// round and never runs a copy against a live window.
//
// Why `kept` is a parameter, not a count read from the ring: the ring holds what
// the window computed, including the candidates the target rejected. Adopting a
// rejected row would make the drafter attend to a token the target never
// produced, which reads downstream as low acceptance and never as an error.
class WindowCapture {
public:
    // `ring` must stay alive and must not be re-armed by anyone else: this class
    // is its only writer. `stream` is the engine's stream, used by the drain.
    //
    // `view` is the same ring's device buffers. It is passed rather than read
    // from `ring` because `PassiveCapture` hands out no pointers: the owner that
    // laid out the ring is the only one that can name its storage, and keeping
    // that fact with the caller stops a second, disagreeing buffer from being
    // invented here.
    //
    // `store_epoch` is the generation the store records for these rows. It stays
    // the same for as long as the store keeps rows, which is why it is not the
    // arm's epoch: `CommittedRows::adopt` refuses a copy from another generation,
    // so a per-arm number would refuse every round after the first. Change it
    // through `set_store_epoch` only together with emptying the store.
    //
    // Throws std::invalid_argument when the drain is null, when either buffer is
    // null or differs from the ring's buffers, when the view's capacity differs
    // from the ring's, when the ring holds fewer than `kTapLayers` taps, or when
    // `store_epoch` is 0. Each of those is
    // a caller's mistake that would otherwise surface as a drain reading a slot
    // the ring never wrote, or as a store that refuses every round.
    // An optional graph control sets the device epoch and clears status before
    // capture, then checks status before any rows are adopted. The caller must
    // serialize graph launches on `stream`; the graph tap does not enforce window
    // bounds while armed. Disabling capture does not release graph-owned buffers.
    WindowCapture(PassiveCapture& ring, const RingView& view, CommittedRows& store,
                  DrainFn drain, void* stream, uint64_t store_epoch,
                  GraphWindowControl graph = {});
    ~WindowCapture() { disarm(); }
    WindowCapture(const WindowCapture&) = delete;
    WindowCapture& operator=(const WindowCapture&) = delete;

    // Arms the window [first, first + rows). Refused - and the previous arm kept
    // - when a round is still uncommitted, when rows is outside 1..capacity, when
    // first is negative, when `epoch` is 0 or repeats one this object has already
    // armed under, or when the ring refuses the arm. A refusal is a refused arm,
    // never a silently narrowed window: a narrower window would commit a prefix
    // with a hole at exactly the rows the caller expected.
    //
    // `epoch` is the arm's generation and must be fresh on every arm: a repeated
    // value can revive a tag an earlier arm left in the same slot, which reads as
    // this round's row. This object requires each arm's generation to be greater
    // than the last one it armed under, so a repeated or backwards value is
    // refused; an owner that hands out a counter that only grows satisfies it.
    bool arm(int64_t first, int rows, uint64_t epoch, std::string* why);

    // Drains the armed window and adopts its first `kept` rows.
    //
    // `kept` is what `keep(n)` accepted, counting from the window's first
    // position. `kept == 0` disarms and adopts nothing. `kept` above the armed
    // row count is refused: the window never contained those positions, so the
    // caller is describing another round.
    //
    // Draining needs every tap armed; the ring refuses a partial arm at `arm`,
    // so a partial window cannot reach here. A drain refusal or a store refusal
    // leaves the store unchanged and the window uncommitted, which the caller
    // must treat as "this round adds no history" rather than retrying the same
    // rows: the ring may already be re-armed by then.
    //
    // Never throws for a ring, drain or store refusal: those return false with
    // `*why` filled, and the ring stays disarmed so a failed round cannot capture
    // into a window nobody will read. A `std::bad_alloc` while formatting a
    // refusal is the one exception it does not swallow; it leaves the arm dropped,
    // so the next round starts clean.
    bool commit(int kept, std::string* why);

    // Drops the arm without draining, for a round the caller abandoned. Graph
    // control is finished too; a failure aborts rather than leaving replay armed.
    void disarm() noexcept;

    // Changes the generation the store records. Only legal while the store holds
    // no rows: the caller empties it first (`truncate_from(0)`) when a ring is
    // handed to another sequence, because rows of the previous sequence under
    // these positions are not history for this one. A non-empty store is refused
    // rather than silently taking the new number, since `adopt` would then refuse
    // every later round against rows that no longer exist.
    bool set_store_epoch(uint64_t store_epoch, std::string* why);

    bool armed() const noexcept { return armed_; }
    int64_t first() const noexcept { return first_; }
    int rows() const noexcept { return rows_; }
    int64_t end() const noexcept { return first_ + rows_; }

    struct Stats {
        unsigned long arms = 0;
        unsigned long arm_refusals = 0;
        unsigned long commits = 0;
        unsigned long commit_refusals = 0;
        unsigned long rows_adopted = 0;
        std::string last_refusal;
    };
    const Stats& stats() const noexcept { return stats_; }

private:
    PassiveCapture& ring_;
    CommittedRows& store_;
    const DrainFn drain_;
    const GraphWindowControl graph_;
    void* const stream_;
    const float* storage_;
    const TapTag* tags_;
    const int capacity_;
    // Grown on the first arm that needs them and reused afterwards: a round that
    // allocated 4 MiB per proposal would put the allocator on the draft path.
    std::vector<float> host_rows_;
    std::vector<TapTag> host_tags_;
    bool armed_ = false;
    int64_t first_ = 0;
    int rows_ = 0;
    uint64_t epoch_ = 0;
    uint64_t last_arm_epoch_ = 0;
    uint64_t store_epoch_ = 0;
    Stats stats_;
};

// Couples capture to the same target that WindowDriver verifies. The caller
// binds the engine's tail capture to the ring before use and supplies an epoch
// counter shared by all wrappers for this WindowCapture. This does not install
// a hook or capture the prompt. Both the target and capture outlive the wrapper.
//
// Any exception after arming poisons the wrapper: the engine may be unsettled or
// its position may have advanced without history being adopted. Reset the engine
// and capture before constructing another wrapper. Calls must be serialized.
class CapturedTargetWindow final : public TargetWindow {
public:
    CapturedTargetWindow(TargetWindow& target, WindowCapture& capture, uint64_t& epoch)
        : target_(target), capture_(capture), epoch_(epoch) {}
    int64_t position() const override { return target_.position(); }
    int64_t max_context() const override { return target_.max_context(); }
    int max_window() const override { return target_.max_window(); }
    void window(const int32_t* tokens, int count) override;
    int32_t pick(int row) override;
    void keep(int count) override;
    bool accepted(int32_t token) override;
    bool is_end(int32_t token) const override;
    bool poisoned() const noexcept { return poisoned_; }
private:
    void require_active() const;
    TargetWindow& target_;
    WindowCapture& capture_;
    uint64_t& epoch_;
    int64_t first_ = 0;
    int rows_ = 0;
    mutable bool poisoned_ = false;
};

}  // namespace herd::dflash2
