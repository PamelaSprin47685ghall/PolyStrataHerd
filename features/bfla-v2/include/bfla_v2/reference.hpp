#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace herd::bfla_v2 {
using Position = std::uint32_t;
using Epoch = std::uint64_t;

struct Config {
    std::uint32_t block_size = 128;
    double ratio = 1.0;
    std::size_t min_blocks = 1;
    std::size_t max_blocks = 256;
    std::size_t sink_blocks = 1;
    std::size_t recent_blocks = 2;
    std::size_t protected_tail_rows = 64;
};

struct Block {
    Position logical_id;
    Position min_position;
    Position max_position;
    std::uint32_t valid_count;
    Epoch epoch;
};

enum class CallMode { prefill, decode, verification };
enum class DenseReason { none, not_prefill, protected_tail, unknown_prompt_end, full_support };

struct Request {
    Position first_query;
    Position last_query;
    // Inclusive absolute final input position of the whole prompt, not this tile.
    std::optional<Position> prompt_last;
    Epoch epoch;
    CallMode mode;
};

struct Support {
    Position first_query;
    Position last_query;
    Epoch epoch;
    std::uint32_t block_size;
    std::size_t visible_blocks;
    std::size_t mandatory_blocks;
    DenseReason dense;
    std::vector<Position> logical_ids;
};

// Blocks are sorted unique logical ids; scores are aligned to the input blocks.
// Rejects stale visible metadata, malformed geometry or wholly masked queries.
Support plan_support(const Config&, const Request&, const std::vector<Block>&,
                     const std::vector<double>& scores);

// Deterministic signed mean projection, not the paper's compact index.
std::vector<double> compact_reference(const std::vector<double>& rows,
                                      std::size_t input_dim, std::size_t feature_dim);

struct KeyValue {
    Position position;
    std::vector<double> key;
    std::vector<double> value;
};

struct Result {
    std::vector<double> value;
    double retained_mass;
};

// Same-representation dense denominator, sparse numerator with absolute-position
// token masking. Rows must be sorted unique. No ownership/mutation of history.
Result attention_reference(Position query_position, const std::vector<double>& query,
                           const std::vector<KeyValue>& rows, const Support&,
                           std::uint32_t block_size, double scale, Epoch epoch);
}  // namespace herd::bfla_v2
