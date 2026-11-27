#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <dflash2/prefix_context.hpp>
#include <dflash2/taps.hpp>

namespace herd::dflash2 {

// Copies `bytes` from a device address to host memory and returns only when the
// bytes are readable. The capture launches and these copies must be ordered on
// one stream, so the copy is the caller's: this provider owns no stream, no
// device work of its own, and no synchronization policy.
using TapCopy = std::function<void(const void* device_src, void* host_dst, std::size_t bytes)>;

// The ring the capture writes, as the provider finds it: every pointer is a
// device address, and `taps`/`hidden` state the layout the capture actually
// wrote, because a mis-strided row reads the wrong columns and nothing
// downstream can see the mistake.
//
// `device_epoch` is null when the owner sets the epoch from the host. It is
// non-null for a ring whose generation lives in device memory, as a graph-safe
// capture needs. It is read twice per proposal: before the tags, and again after
// the rows. Those are two copies, not one atomic snapshot, and they do not need
// to be. A bump that lands between them makes the tags and the epoch disagree,
// so the walk stops and the proposal is empty; a bump before the first read or
// after the last one cannot touch bytes already copied to host memory. Either
// way the prefix is this generation's history or nothing at all.
//
// That argument needs one promise from the owner: a generation is never reused.
// A reused value would let an overwritten slot's old tags match the current
// epoch, and no reader could tell them from the new ones.
struct TapRingSource {
    const float* storage = nullptr;  // [capacity, taps, hidden]
    const TapTag* tags = nullptr;    // [capacity, taps]
    const uint64_t* device_epoch = nullptr;
    int capacity = 0;
    int taps = 0;
    int hidden = 0;
};

// The provider GgufDraftSource asks for a prefix: it turns the capture ring into
// the contiguous rows ending at the anchor.
//
// Two things make this a class and not a lambda. The host mirrors are allocated
// once, because a proposal happens every step and a step must not allocate. And
// the epoch is an atomic the owner arms, because a refused or stale epoch is the
// one failure mode that silently drafts from another sequence's features.
//
// A provider with no history returns an empty PrefixContext, which the drafter
// treats as the ordinary one-token path. It never invents a row. A copy that
// throws is caught, counted, and answered with an empty prefix: the step goes
// unguessed rather than generation stopping.
//
// **One caller, and the prefix it gets is borrowed.** The returned rows point at
// this provider's own mirrors, so they stay valid only until the next call to
// operator(), which rewrites them in place. The drafter reads every row inside
// the call that asked for them - which is what propose() does - and no other
// thread calls operator() while a prefix is in use. That is the whole of the
// concurrency contract, and the borrowed pointer is why.
//
// The flag refuses a proposal that is already inside another, as a re-entrant
// copy would be; that caller gets an empty prefix instead of a mirror assembled
// from two sequences. It is not a lock and it does not make concurrent calls
// correct: a call made after the first returned is allowed, and overwrites the
// rows the first caller still holds. The epoch and the counters are atomic so an
// observer may arm a generation or read statistics while the drafter proposes,
// and for no other reason.
class TapPrefixProvider {
public:
    struct Stats {
        std::atomic<unsigned long> calls{0};          // probes made
        std::atomic<unsigned long> empty{0};          // probes answered with no row
        std::atomic<unsigned long> rows_copied{0};    // rows handed out, summed
        std::atomic<unsigned long> copy_failures{0};  // copies that threw, counted
    };

    // Throws std::invalid_argument on a null ring, an empty copy, a capacity
    // outside 1..1048576, taps outside 1..8, hidden other than the tap width, or
    // max_rows outside 1..capacity.
    TapPrefixProvider(TapRingSource ring, TapCopy copy, int max_rows);

    // Arms the capture generation. Zero disarms: a provider with no epoch
    // returns empty, which is what a ring that has not been written under the
    // current sequence must do.
    //
    // A generation is never reused. Reuse breaks the one safety argument this
    // class makes about a bump that lands mid-proposal, and the failure is
    // invisible: a reader sees old rows that carry the current value.
    void set_epoch(uint64_t epoch) noexcept;
    uint64_t epoch() const noexcept;

    // The PrefixProvider the drafter calls. `position` is the anchor's own
    // absolute position, so the rows end at position-1.
    //
    // The returned prefix borrows this provider's mirrors and is valid only
    // until the next call to this function. One thread calls it, and consumes
    // the rows before calling again.
    PrefixContext operator()(int64_t position);

    const Stats& stats() const noexcept { return stats_; }
    int max_rows() const noexcept { return max_rows_; }

private:
    PrefixContext empty() noexcept;
    uint64_t live_epoch();

    const TapRingSource ring_;
    const TapCopy copy_;
    const int max_rows_;
    std::atomic<uint64_t> epoch_{0};
    // Set for the length of one proposal, so a re-entrant caller is refused
    // rather than interleaved into the same mirror. It is released when this
    // call returns, so it cannot protect a prefix already handed out: that
    // lifetime belongs to the caller's contract, stated above.
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
    // Host mirrors, sized once: the tags of every slot, and the rows of one
    // proposal. Written only by the proposal that holds busy_, and read by the
    // drafter after that call returns - the borrow the class comment describes.
    std::vector<TapTag> tags_;
    std::vector<float> rows_;
    std::vector<int64_t> positions_;
    Stats stats_;
};

}  // namespace herd::dflash2
