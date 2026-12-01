#pragma once

#include "herd_kv/contract.hpp"

namespace herd::kv::long_g64 {

// Static single-sequence arena matching the private G64 K and pinned Q8 V
// plane layouts. This is address arithmetic, not allocation or visibility.
// Engine layer IDs are not dense: 3, 7, ..., 39 are the only owners.
class Layout final {
public:
    static constexpr std::size_t layers = 10, kv_heads = 2, channels = 256;
    static constexpr std::size_t min_rows = 8192, max_rows = 524288;
    static constexpr std::size_t g64_codes = 128, g64_scales = 8;
    static constexpr std::size_t q8_codes = 256, q8_scales = 16;
    static constexpr std::size_t layer_row_bytes =
        kv_heads * (g64_codes + g64_scales + q8_codes + q8_scales);

    enum class Plane { key_codes, key_scales, value_codes, value_scales };
    // Byte slice described in a single arena. count nonzero. For a token
    // span by head, the gap between adjacent payloads is stride - row_bytes.
    struct Slice {
        std::size_t offset, stride, row_bytes, count, extent;
    };

    static Status make(std::uint64_t rows, std::size_t budget,
                       std::optional<Layout>& result) noexcept {
        if (rows < min_rows || rows > max_rows) return Status::limit;
        if (rows > std::numeric_limits<std::size_t>::max()) return Status::overflow;
        const auto n = static_cast<std::size_t>(rows);
        std::size_t layer = 0, total = 0;
        if (!checked_mul(n, layer_row_bytes, layer) ||
            !checked_mul(layer, layers, total)) return Status::overflow;
        if (total > budget) return Status::limit;
        result = Layout(n, layer, total);
        return Status::ok;
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t arena_bytes() const noexcept { return total_; }

    Status slice(int upstream_layer, std::size_t head, Plane plane,
                 Range range, Slice& out) const noexcept {
        if (upstream_layer < 3 || upstream_layer >= 40 ||
            upstream_layer % 4 != 3 || head >= kv_heads ||
            range.count == 0) return Status::invalid;
        std::uint64_t end = 0;
        if (!checked_add(range.first, range.count, end)) return Status::overflow;
        if (end > rows_) return Status::limit;
        const auto layer = static_cast<std::size_t>(upstream_layer / 4);
        std::size_t base = 0, stride = 0, width = 0;
        // Constructor established rows_*layer_row_bytes*layers fits, so
        // these subproducts and sums within one layer cannot wrap.
        const auto khead = rows_ * (g64_codes + g64_scales);
        const auto voff = khead * kv_heads;
        switch (plane) {
        case Plane::key_codes:
            base = head * khead;
            stride = width = g64_codes;
            break;
        case Plane::key_scales:
            base = head * khead + rows_ * g64_codes;
            stride = width = g64_scales;
            break;
        case Plane::value_codes:
            base = voff + head * q8_codes;
            width = q8_codes;
            stride = kv_heads * width;
            break;
        case Plane::value_scales:
            base = voff + rows_ * kv_heads * q8_codes + head * q8_scales;
            width = q8_scales;
            stride = kv_heads * width;
            break;
        default:
            return Status::unsupported;
        }
        const auto count = static_cast<std::size_t>(range.count);
        const auto offset = layer * layer_bytes_ + base +
                            static_cast<std::size_t>(range.first) * stride;
        const auto extent = (count - 1) * stride + width;
        if (offset > total_ || extent > total_ - offset) return Status::overflow;
        out = {offset, stride, width, count, extent};
        return Status::ok;
    }

private:
    Layout(std::size_t rows, std::size_t layer, std::size_t total) noexcept
        : rows_(rows), layer_bytes_(layer), total_(total) {}
    std::size_t rows_, layer_bytes_, total_;
};

} // namespace herd::kv::long_g64
