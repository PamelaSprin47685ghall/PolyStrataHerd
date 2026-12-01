#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace herd::kv {

enum class Status {
    ok, invalid, overflow, unsupported, stale, busy, limit, unvalidated, poisoned
};

struct SeqKey {
    std::uint64_t engine_generation, sequence_generation;
    std::uint32_t slot;
    friend constexpr bool operator==(SeqKey a, SeqKey b) noexcept {
        return a.engine_generation == b.engine_generation &&
               a.sequence_generation == b.sequence_generation && a.slot == b.slot;
    }
};

struct Epoch {
    std::uint64_t layout_generation, revision, committed;
    friend constexpr bool operator==(Epoch a, Epoch b) noexcept {
        return a.layout_generation == b.layout_generation && a.revision == b.revision &&
               a.committed == b.committed;
    }
};

template<class T>
constexpr bool checked_add(T a, T b, T& out) noexcept {
    static_assert(std::numeric_limits<T>::is_integer && !std::numeric_limits<T>::is_signed);
    if (b > std::numeric_limits<T>::max() - a) return false;
    out = a + b;
    return true;
}

template<class T>
constexpr bool checked_mul(T a, T b, T& out) noexcept {
    static_assert(std::numeric_limits<T>::is_integer && !std::numeric_limits<T>::is_signed);
    if (a != 0 && b > std::numeric_limits<T>::max() / a) return false;
    out = a * b;
    return true;
}

struct Range { std::uint64_t first, count; };

enum class Format : std::uint8_t { native_q8, saw_s4_fp16, saw_s4_fp32, active_fp16 };
enum class Domain : std::uint8_t { post_rope_k, rotated_k, value, rotated_v };

// Explicit strides cover a single logical plane, not an entire GPU allocation.
struct ReadPlane {
    const std::byte* data;
    std::size_t size, row_stride, head_stride, vector_size, heads;
    Format format;
    Domain domain;
    Range range;
    SeqKey seq;
    Epoch epoch;
};

inline Status validate_plane(const ReadPlane& p, SeqKey seq, Epoch epoch,
                             Format format, Domain domain) noexcept {
    if (!(p.seq == seq) || !(p.epoch == epoch)) return Status::stale;
    if (p.format != format || p.domain != domain) return Status::unsupported;
    std::uint64_t end = 0;
    if (!checked_add(p.range.first, p.range.count, end)) return Status::overflow;
    if (end > epoch.committed) return Status::limit;
    if (p.heads == 0 || p.vector_size == 0 || p.head_stride < p.vector_size) {
        return Status::invalid;
    }
    std::size_t head_extent = 0, bytes = 0;
    if (!checked_mul(p.heads - 1, p.head_stride, head_extent) ||
        !checked_add(head_extent, p.vector_size, head_extent)) return Status::overflow;
    if (p.row_stride < head_extent) return Status::invalid;
    if (p.range.count == 0) return Status::ok;
    if (p.range.count - 1 > std::numeric_limits<std::size_t>::max() ||
        !checked_mul(static_cast<std::size_t>(p.range.count - 1), p.row_stride, bytes) ||
        !checked_add(bytes, head_extent, bytes)) return Status::overflow;
    return p.data != nullptr && bytes <= p.size ? Status::ok : Status::invalid;
}

namespace long_g64 { class TiledRead; }

struct Lease { SeqKey seq; Epoch base; Range reserved; std::uint64_t id; };

// A single-owner bookkeeping port. It neither publishes storage nor inspects
// events. The engine adapter must serialize it, swap validated storage under the
// same lock, and call validate only after device completion was observed.
// Never overwrite committed rows with pending writes.
class SequenceLedger final {
public:
    explicit SequenceLedger(SeqKey seq, std::uint64_t layout, std::uint64_t capacity)
        : seq_(seq), epoch_{layout, 0, 0}, capacity_(capacity) {}
    SequenceLedger(const SequenceLedger&) = delete;
    SequenceLedger& operator=(const SequenceLedger&) = delete;

    SeqKey seq() const noexcept { return seq_; }
    Epoch epoch() const noexcept { return epoch_; }
    bool poisoned() const noexcept { return poisoned_; }
    Status read(const ReadPlane& plane, Format format, Domain domain) const noexcept {
        if (poisoned_) return Status::poisoned;
        return validate_plane(plane, seq_, epoch_, format, domain);
    }

    Status reserve(Epoch base, std::uint64_t count, Lease& result) noexcept {
        if (poisoned_) return Status::poisoned;
        if (!(base == epoch_)) return Status::stale;
        if (pending_) return Status::busy;
        if (seq_.engine_generation == 0 || seq_.sequence_generation == 0 ||
            epoch_.layout_generation == 0 || count == 0) return Status::invalid;
        std::uint64_t end = 0, id = 0;
        if (!checked_add(epoch_.committed, count, end) ||
            !checked_add(last_id_, std::uint64_t{1}, id) ||
            epoch_.revision == std::numeric_limits<std::uint64_t>::max()) return Status::overflow;
        if (end > capacity_) return Status::limit;
        last_id_ = id;
        pending_ = Lease{seq_, epoch_, {epoch_.committed, count}, id};
        validated_ = 0;
        result = *pending_;
        return Status::ok;
    }

    // Prefix produced and checked on the agreed stream; no implied HIP sync.
    Status validate(const Lease& lease, std::uint64_t produced) noexcept {
        if (poisoned_) return Status::poisoned;
        if (!matches(lease)) return Status::stale;
        if (produced == 0 || produced > pending_->reserved.count || produced < validated_) {
            return Status::invalid;
        }
        validated_ = produced;
        return Status::ok;
    }

    Status commit(const Lease& lease, std::uint64_t keep) noexcept {
        if (poisoned_) return Status::poisoned;
        if (!matches(lease)) return Status::stale;
        if (keep == 0 || keep > pending_->reserved.count) return Status::invalid;
        if (keep > validated_) return Status::unvalidated;
        epoch_.committed += keep; // checked at reserve
        ++epoch_.revision;
        pending_.reset();
        return Status::ok;
    }

    // The adapter is responsible for fencing discarded writes before claiming
    // this was benign. Unknown/failed mutation conservatively poisons the slot;
    // recovery uses a new sequence generation and a verified checkpoint.
    Status discard(const Lease& lease, bool may_have_corrupted_storage) noexcept {
        if (poisoned_) return Status::poisoned;
        if (!matches(lease)) return Status::stale;
        pending_.reset();
        if (may_have_corrupted_storage) {
            poisoned_ = true;
            ++epoch_.revision;
        }
        return Status::ok;
    }

private:
    friend class long_g64::TiledRead;
    Status prepared_limit(const Lease& lease, std::uint64_t& limit) const noexcept {
        if (poisoned_) return Status::poisoned;
        if (!matches(lease)) return Status::stale;
        if (!validated_) return Status::unvalidated;
        // Reserve checked the entire end and validate only admits its prefix.
        limit = epoch_.committed + validated_;
        return Status::ok;
    }

    bool matches(const Lease& lease) const noexcept {
        return pending_ && lease.seq == seq_ && lease.base == epoch_ &&
            lease.id == pending_->id && lease.reserved.first == pending_->reserved.first &&
            lease.reserved.count == pending_->reserved.count;
    }
    SeqKey seq_;
    Epoch epoch_;
    std::uint64_t capacity_, last_id_ = 0, validated_ = 0;
    std::optional<Lease> pending_;
    bool poisoned_ = false;
};

// Archive compatibility filter, not a wire serializer or integrity check.
// The adapter must authenticate/validate a complete archive before publishing.
using Digest = std::array<std::uint8_t, 32>;
struct ArchiveIdentity {
    std::uint32_t schema;
    std::uint64_t prefix_tokens;
    Digest upstream, model, tokenizer, geometry, layout, rope, routing, policy, prefix;
};

inline bool compatible(const ArchiveIdentity& found, const ArchiveIdentity& expected) noexcept {
    const auto nonzero = [](const Digest& d) {
        for (const auto b : d) if (b != 0) return true;
        return false;
    };
    if (found.schema == 0 || found.schema != expected.schema ||
        found.prefix_tokens != expected.prefix_tokens) return false;
    // Even a disabled provider or empty prefix needs a canonical digest;
    // zero-filled metadata must never grant cache compatibility.
    constexpr Digest ArchiveIdentity::* fields[] = {
        &ArchiveIdentity::upstream, &ArchiveIdentity::model, &ArchiveIdentity::tokenizer,
        &ArchiveIdentity::geometry, &ArchiveIdentity::layout, &ArchiveIdentity::rope,
        &ArchiveIdentity::routing, &ArchiveIdentity::policy, &ArchiveIdentity::prefix
    };
    for (const auto field : fields) {
        if (!nonzero(expected.*field) || found.*field != expected.*field) return false;
    }
    return true;
}

} // namespace herd::kv
