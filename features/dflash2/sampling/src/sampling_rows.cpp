#include <dflash2/sampling_rows.hpp>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace herd::dflash2 {
std::vector<SamplingRow> sampling_rows(int row_count, const std::vector<SamplingSpan>& spans) {
    if (row_count < 0) throw std::invalid_argument("dflash2 sampling: negative row count");
    std::vector<SamplingRow> result(static_cast<size_t>(row_count));
    std::vector<bool> used(static_cast<size_t>(row_count), false);
    std::unordered_set<int> sequences;
    for (const auto& span : spans) {
        if (span.sequence < 0 || span.first_position < 0 || span.first_row < 0 || span.count <= 0 ||
            span.first_row > row_count || span.count > row_count - span.first_row ||
            span.first_position > std::numeric_limits<int64_t>::max() - (span.count - 1) ||
            !sequences.insert(span.sequence).second)
            throw std::invalid_argument("dflash2 sampling: invalid sequence span");
        for (int i = 0; i < span.count; ++i) {
            const auto index = static_cast<size_t>(span.first_row + i);
            if (used[index]) throw std::invalid_argument("dflash2 sampling: overlapping spans");
            used[index] = true;
            result[index] = SamplingRow{span.sequence, span.epoch, span.first_position + i};
        }
    }
    for (bool present : used)
        if (!present) throw std::invalid_argument("dflash2 sampling: uncovered row");
    return result;
}
}
