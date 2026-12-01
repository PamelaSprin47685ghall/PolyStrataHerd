#pragma once

#include "herd_kv/long_g64_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace herd::kv::p1 { class NativeSawCapture; }

namespace herd::kv::long_g64 {

using TiledVector = std::array<float, Layout::channels>;

struct ReadTile {
    int layer;
    std::size_t kv_head;
    Range rows;
    // Strided views into the same planned arena; not contiguous blob lengths.
    std::array<Layout::Slice, 4> planes;
};

class TiledRead final {
    friend class p1::NativeSawCapture; // ordered layer-local self-read, not global commit
    using Wide = std::array<double, Layout::channels>;
    struct Summary {
        double maximum = -std::numeric_limits<double>::infinity();
        double mass = 0;
        Wide weighted{};
    };
    struct Fixed {
        Summary tile, merged;
        TiledVector result;
    };

    static bool overlaps(std::uintptr_t a, std::uintptr_t b,
                         std::size_t an, std::size_t bn) noexcept {
        // Subtraction form avoids computing overflowing end pointers.
        return a <= b ? b - a < an : a - b < bn;
    }
    static void add(double score, const float* value, Summary& s) noexcept {
        const double maximum = std::max(score, s.maximum);
        const double old_weight = std::exp(s.maximum - maximum);
        const double new_weight = std::exp(score - maximum);
        s.mass = s.mass * old_weight + new_weight;
        for (std::size_t c = 0; c < Layout::channels; ++c)
            s.weighted[c] = s.weighted[c] * old_weight + value[c] * new_weight;
        s.maximum = maximum;
    }
    static void merge(const Summary& tile, Summary& total) noexcept {
        const double maximum = std::max(tile.maximum, total.maximum);
        const double a = std::exp(total.maximum - maximum);
        const double b = std::exp(tile.maximum - maximum);
        total.mass = total.mass * a + tile.mass * b;
        for (std::size_t c = 0; c < Layout::channels; ++c)
            total.weighted[c] = total.weighted[c] * a + tile.weighted[c] * b;
        total.maximum = maximum;
    }

public:
    static constexpr std::size_t query_heads = 16;
    static constexpr std::size_t max_tile_rows = 1024;

    static Status make(std::size_t tile_rows, std::size_t budget,
                       std::optional<TiledRead>& out) noexcept {
        if (!tile_rows || tile_rows > max_tile_rows) return Status::limit;
        std::size_t floats, decoded, total;
        if (!checked_mul(tile_rows, 2 * Layout::channels, floats) ||
            !checked_mul(floats, sizeof(float), decoded) ||
            !checked_add(decoded, sizeof(Fixed), total)) return Status::overflow;
        if (total > budget) return Status::limit;
        out = TiledRead(tile_rows, floats, total);
        return Status::ok;
    }

    std::size_t workspace_floats() const noexcept { return floats_; }
    std::size_t tile_rows() const noexcept { return tile_rows_; }
    // Algorithm-managed vector/summary payload; excludes caller vectors,
    // call stack metadata, loader/decoder workspace and allocator overhead.
    std::size_t scratch_payload_bytes() const noexcept { return bytes_; }

    // Capability for a fixed validated prefix of a single live owner lease.
    // Not a public cache view or a device fence. Do not outlive/recreate the
    // owning ledger with the same generation. The owner serializes all use.
    class PreparedView final {
        friend class TiledRead;
        PreparedView(const SequenceLedger& owner, Lease lease, std::uint64_t end) noexcept
            : owner_(&owner), lease_(lease), end_(end) {}
        const SequenceLedger* owner_;
        Lease lease_;
        std::uint64_t end_;
    };

    static Status prepare_view(const SequenceLedger& ledger, const Lease& lease,
                               std::optional<PreparedView>& out) noexcept {
        std::uint64_t end = 0;
        const auto status = ledger.prepared_limit(lease, end);
        if (status != Status::ok) return status;
        out = PreparedView(ledger, lease, end);
        return Status::ok;
    }

    // Visits only canonical authorized geometry; never decodes, reduces or
    // publishes. Partial visitation before a stale/error status is possible.
    // The visitor must not retain authority beyond this externally serialized
    // call, and queued device work needs a separate lifetime/fence proof.
    template<class Visitor>
    Status visit(const Layout& layout, const SequenceLedger& ledger, SeqKey seq, Epoch e,
                 int layer, std::size_t query_head, std::uint64_t query_position,
                 Visitor&& visitor) const {
        const auto current = [&] {
            if (ledger.poisoned()) return Status::poisoned;
            if (!(ledger.seq() == seq) || !(ledger.epoch() == e)) return Status::stale;
            return Status::ok;
        };
        return visit_prefix(layout, e.committed, layer, query_head, query_position, visitor, current);
    }

    template<class Visitor>
    Status visit_prepared(const Layout& layout, const SequenceLedger& ledger, const PreparedView& view,
                          int layer, std::size_t query_head, std::uint64_t query_position,
                          Visitor&& visitor) const {
        const auto current = [&] { return prepared_current(ledger, view); };
        const auto status = current();
        if (status != Status::ok) return status;
        if (query_position < view.lease_.reserved.first) return Status::limit;
        return visit_prefix(layout, view.end_, layer, query_head, query_position, visitor, current);
    }

    // CPU reference for ONE post-RoPE query and its physical GQA head.
    // Loader synchronously fills exactly count*256 finite native-domain
    // K and V floats, reports non-ok on error, and must not retain pointers.
    // Loader owns actual decoding and arena validation. The ledger is
    // externally serialized. This read consumes committed rows ONLY; an
    // engine in-flight self-read uses attend_prepared with its owner lease.
    // No fallback or output publication on a loader/range/numeric failure.
    template<class Loader>
    Status attend(const Layout& layout, const SequenceLedger& ledger, SeqKey seq, Epoch e,
                  int layer, std::size_t query_head, std::uint64_t query_position,
                  const TiledVector& q, float* workspace, std::size_t workspace_count,
                  TiledVector& out, Loader&& load) const {
        const auto current = [&] {
            if (ledger.poisoned()) return Status::poisoned;
            if (!(ledger.seq() == seq) || !(ledger.epoch() == e)) return Status::stale;
            return Status::ok;
        };
        return attend_prefix(layout, e.committed, layer, query_head, query_position,
                             q, workspace, workspace_count, out,
                             std::forward<Loader>(load), current);
    }

    // Only newly prepared query rows may use this entry. The visible tile
    // prefix still ends at the exact query (including self), never at end_.
    template<class Loader>
    Status attend_prepared(const Layout& layout, const SequenceLedger& ledger,
                           const PreparedView& view, int layer, std::size_t query_head,
                           std::uint64_t query_position, const TiledVector& q,
                           float* workspace, std::size_t workspace_count,
                           TiledVector& out, Loader&& load) const {
        const auto current = [&] { return prepared_current(ledger, view); };
        const auto status = current();
        if (status != Status::ok) return status;
        if (query_position < view.lease_.reserved.first) return Status::limit;
        return attend_prefix(layout, view.end_, layer, query_head, query_position,
                             q, workspace, workspace_count, out,
                             std::forward<Loader>(load), current);
    }

private:
    static Status prepared_current(const SequenceLedger& ledger,const PreparedView& view) noexcept {
        if (view.owner_ != &ledger) return Status::stale;
        std::uint64_t end = 0;
        const auto status = ledger.prepared_limit(view.lease_, end);
        if (status != Status::ok) return status;
        return end >= view.end_ ? Status::ok : Status::stale;
    }

    template<class Visitor, class Check>
    Status visit_prefix(const Layout& layout, std::uint64_t visible_end,
                        int layer, std::size_t query_head, std::uint64_t query_position,
                        Visitor&& visit_tile, Check&& current) const {
        auto status = current();
        if (status != Status::ok) return status;
        if (layer < 3 || layer >= 40 || layer % 4 != 3 || query_head >= query_heads)
            return Status::invalid;
        if (visible_end > layout.rows() || query_position >= visible_end) return Status::limit;
        const auto end = query_position + 1; // bounded by validated layout capacity
        const auto head = query_head / (query_heads / Layout::kv_heads);
        constexpr Layout::Plane planes[] = {Layout::Plane::key_codes, Layout::Plane::key_scales,
                                             Layout::Plane::value_codes, Layout::Plane::value_scales};
        for (std::uint64_t first = 0; first < end;) {
            const auto count = std::min<std::uint64_t>(tile_rows_, end - first);
            ReadTile range{layer, head, {first, count}, {}};
            for (std::size_t i = 0; i < range.planes.size(); ++i) {
                status = layout.slice(layer, head, planes[i], range.rows, range.planes[i]);
                if (status != Status::ok) return status;
            }
            status = visit_tile(range);
            if (status != Status::ok) return status;
            status = current();
            if (status != Status::ok) return status;
            first += count;
        }
        return Status::ok;
    }

    template<class Loader, class Check>
    Status attend_prefix(const Layout& layout, std::uint64_t visible_end,
                         int layer, std::size_t query_head, std::uint64_t query_position,
                         const TiledVector& q, float* workspace, std::size_t workspace_count,
                         TiledVector& out, Loader&& load, Check&& current) const {
        auto status = current();
        if (status != Status::ok) return status;
        if (layer < 3 || layer >= 40 || layer % 4 != 3 || query_head >= query_heads ||
            !workspace || workspace_count < floats_ || &q == &out)
            return Status::invalid;
        const auto ptr = reinterpret_cast<std::uintptr_t>(workspace);
        const auto ws_bytes = floats_ * sizeof(float);
        if (ptr % alignof(float) || ws_bytes > std::numeric_limits<std::uintptr_t>::max() - ptr ||
            overlaps(ptr, reinterpret_cast<std::uintptr_t>(q.data()), ws_bytes, sizeof(q)) ||
            overlaps(ptr, reinterpret_cast<std::uintptr_t>(out.data()), ws_bytes, sizeof(out)))
            return Status::invalid;
        if (visible_end > layout.rows() || query_position >= visible_end) return Status::limit;
        if (std::any_of(q.begin(), q.end(), [](float f) { return !std::isfinite(f); }))
            return Status::invalid;

        float* const k = workspace;
        float* const v = workspace + floats_ / 2;
        Fixed fixed{};
        const auto decode_and_merge = [&](const ReadTile& range) {
            const auto count = range.rows.count;
            const auto n = static_cast<std::size_t>(count) * Layout::channels;
            // Make a success claim with an incompletely filled buffer invalid.
            // Filling exactly n also avoids reading stale trailing rows.
            std::fill_n(k, n, std::numeric_limits<float>::quiet_NaN());
            std::fill_n(v, n, std::numeric_limits<float>::quiet_NaN());
            const auto loaded = load(range, k, v);
            if (loaded != Status::ok) return loaded;
            const auto live = current();
            if (live != Status::ok) return live;
            fixed.tile = Summary{};
            for (std::size_t j = 0; j < count; ++j) {
                double score = 0;
                const auto row = j * Layout::channels;
                for (std::size_t c = 0; c < Layout::channels; ++c) {
                    if (!std::isfinite(k[row + c]) || !std::isfinite(v[row + c])) return Status::invalid;
                    score += static_cast<double>(q[c]) * k[row + c];
                }
                if (!std::isfinite(score)) return Status::invalid;
                add(score / 16.0, v + row, fixed.tile);
            }
            merge(fixed.tile, fixed.merged);
            return Status::ok;
        };
        status = visit_prefix(layout, visible_end, layer, query_head, query_position, decode_and_merge, current);
        if (status != Status::ok) return status;
        if (!(fixed.merged.mass > 0.0) || !std::isfinite(fixed.merged.mass)) return Status::invalid;
        for (std::size_t c = 0; c < Layout::channels; ++c) {
            const double normalized = fixed.merged.weighted[c] / fixed.merged.mass;
            if (!std::isfinite(normalized)) return Status::invalid;
            // A convex combination of finite FP32 values is bounded by
            // FLT_MAX; clip only spurious final roundoff beyond that bound.
            constexpr double fmax = std::numeric_limits<float>::max();
            fixed.result[c] = static_cast<float>(std::clamp(normalized, -fmax, fmax));
        }
        status = current();
        if (status != Status::ok) return status;
        out = fixed.result;
        return Status::ok;
    }

    TiledRead(std::size_t tile_rows, std::size_t floats, std::size_t bytes) noexcept
        : tile_rows_(tile_rows), floats_(floats), bytes_(bytes) {}
    std::size_t tile_rows_, floats_, bytes_;
};

} // namespace herd::kv::long_g64
