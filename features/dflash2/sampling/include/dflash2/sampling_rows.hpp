#pragma once
#include <cstdint>
#include <vector>

namespace herd::dflash2 {
// A row is valid only for the indicated live sequence incarnation.  These
// records are host-side plans; their owner must copy them to graph-stable
// device storage, ordered on the graph stream, before each replay.
struct SamplingRow {
    int sequence;
    uint64_t epoch;
    int64_t position;
};
struct SamplingSpan {
    int sequence;
    uint64_t epoch;
    int64_t first_position;
    int first_row;
    int count;
};

// Build a total, nonoverlapping mapping of batch rows. Each sequence may have
// exactly one contiguous span. Replays need a new plan if any row changes.
// Throws invalid_argument on an invalid plan; does not mutate its input.
std::vector<SamplingRow> sampling_rows(int row_count, const std::vector<SamplingSpan>& spans);
}
