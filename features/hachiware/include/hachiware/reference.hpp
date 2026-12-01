#ifndef HERD_HACHIWARE_REFERENCE_HPP
#define HERD_HACHIWARE_REFERENCE_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace herd::hachiware {

// Auditable small CPU reference; never used as the large-model factorizer.
struct Matrix {
    std::size_t rows;
    std::size_t cols;
    std::vector<double> elements; // row-major
};
struct Factor {
    Matrix a; // token rows, orthonormal columns
    Matrix b; // singular values folded into right singular vectors
};
struct FactorPair {
    Factor keys;   // normalized pre-RoPE K
    Factor values; // original-domain V
    std::size_t channels_per_head;
};
Factor factorize(const Matrix& input, std::size_t rank);
FactorPair factorize_kv(const Matrix& keys, const Matrix& values,
                       std::size_t channels_per_head, std::size_t rank_k, std::size_t rank_v);
std::vector<double> reconstruct_head(const Factor& factor, std::size_t row,
                                     std::size_t physical_head_index, std::size_t channels_per_head);

struct HeadId {
    std::uint32_t layer;
    std::uint32_t kv_head;
};
bool operator==(HeadId a, HeadId b) noexcept;
struct QueryScore {
    std::uint32_t layer;
    std::uint32_t q_head;
    std::uint32_t kv_head; // explicit model GQA mapping
    double score;
    std::uint64_t samples;
};
struct HeadScore {
    HeadId id;
    double mean;
    double maximum;
    double variance; // population variance across mapped query heads
};
// Validates the caller-specified geometry for every layer and orders by
// descending mean, ascending layer, then ascending physical KV head ID.
std::vector<HeadScore> aggregate_scores(const std::vector<QueryScore>& scores,
                                        std::size_t query_heads, std::size_t kv_heads);
std::vector<HeadId> choose_anchors(const std::vector<HeadScore>& scb,
                                   std::size_t min_count, std::size_t max_count,
                                   double max_relative_gap);

using TokenId = std::uint32_t;
struct Affinity {
    TokenId id;
    double score;
};
// Scores must cover the caller's visible history only. Mandatory IDs must be
// present, and precede optional IDs. Ties use increasing logical position.
std::vector<TokenId> anchor_order(const std::vector<Affinity>& affinity,
                                  const std::vector<TokenId>& mandatory,
                                  std::uint64_t visible_exclusive);
// Filter shared order through an EB head's permanent retained positions.
// Fill exactly min(budget, visible retained count), or fail; no substitutes.
std::vector<TokenId> gather_retained(const std::vector<TokenId>& shared_order,
                                     const std::vector<TokenId>& retained,
                                     const std::vector<TokenId>& mandatory,
                                     std::size_t budget, std::uint64_t visible_exclusive);

struct HeadRows {
    HeadId head;
    std::size_t channels;
    std::vector<TokenId> positions; // strictly increasing logical positions
    std::vector<double> keys;   // post-RoPE, ready for attention
    std::vector<double> values; // original domain
};
// Calculator supplied by the caller must apply the model's actual positional
// transform in-place; this oracle does not invent a Sage/YaRN geometry.
using RopeTransform = std::function<void(TokenId, std::vector<double>&)>;
HeadRows reconstruct_active(const FactorPair& factors, HeadId head, std::size_t factor_head,
                            const std::vector<TokenId>& factor_positions,
                            const std::vector<TokenId>& selected, std::uint64_t visible_exclusive,
                            const RopeTransform& apply_rope);
HeadRows gather_eb_rows(const HeadRows& retained, const std::vector<TokenId>& shared_order,
                       const std::vector<TokenId>& mandatory,
                       std::size_t budget, std::uint64_t visible_exclusive);

struct ActiveBank {
    std::uint64_t generation;
    std::uint64_t epoch; // advances only on committed tokens
    std::uint64_t visible_exclusive;
    std::vector<HeadRows> heads;
};
// CPU model of lagged publication. Readers own a snapshot for the entire step.
// A writer can publish only while the exact bank it read is still current.
// No fast-forward, generation crossing, or publication of a speculative bank.
struct CommittedBoundary {
    std::uint64_t generation;
    std::uint64_t epoch;
    std::uint64_t visible_exclusive;
};

class ActiveBanks {
public:
    explicit ActiveBanks(ActiveBank initial);
    std::shared_ptr<const ActiveBank> acquire() const;
    bool publish(const std::shared_ptr<const ActiveBank>& captured, ActiveBank next,
                 CommittedBoundary commit);
private:
    mutable std::mutex mutex_;
    std::shared_ptr<const ActiveBank> current_;
};
} // namespace herd::hachiware
#endif
