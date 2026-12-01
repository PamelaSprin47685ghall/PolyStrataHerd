#pragma once

#include "bfla_v2/index_reference.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace herd::bfla_v2::stage1 {
enum class Phase { prompt, forced };

class Shadow final {
    struct PrefixIdentity {
        const void* engine;
        const void* block;
        int layer;
        std::int64_t first;
        int count;
    };
public:
    // An opaque, scope-bound proof of a captured prompt store. Holding a
    // token does not prolong its validity or keep an engine allocation live.
    class PrefixLease {
    public:
        PrefixLease(const PrefixLease&) = default;
        PrefixLease& operator=(const PrefixLease&) = default;
    private:
        friend class Shadow;
        explicit PrefixLease(const std::shared_ptr<const PrefixIdentity>& live) : live_(live) {}
        std::weak_ptr<const PrefixIdentity> live_;
    };
    struct HistoricalPrefix {
        std::vector<index_reference::BlockFeature> blocks;
        int exclusive;
    };

    static constexpr int layers = 10, block_rows = 128, max_eval_rows = 128,
                         cap = 8192, key_width = 512, feature_width = 32;

    struct Receipt {
        Phase phase;
        int pos, count;
        std::array<std::size_t, layers> full_blocks;
    };

    Shadow(const void* engine, int prompt, int forced) : engine_(engine), prompt_(prompt), forced_(forced) {
        if (!engine || prompt < 1 || prompt > cap || forced < 1 || forced > cap - prompt)
            throw std::invalid_argument("BFLA Stage1 invalid explicit replay");
        for (auto& bank : blocks_) bank.reserve(static_cast<std::size_t>(prompt / block_rows));
    }
    Shadow(const Shadow&) = delete;
    Shadow& operator=(const Shadow&) = delete;

    template<class Eval, class Position>
    Receipt eval(const void* engine, Phase phase, int pos, int n, Eval&& native_eval, Position&& actual_pos) {
        checked(engine == engine_ && !active_ && pos == accepted_ && n > 0 && n <= max_eval_rows &&
                (phase == Phase::prompt ? pos < prompt_ && n <= prompt_ - pos :
                 phase == Phase::forced && pos >= prompt_ && pos < prompt_ + forced_ && n == 1));
        active_ = true;
        phase_ = phase;
        count_ = n;
        next_layer_ = 0;
        try {
            native_eval();
            checked(block_ == nullptr && !prefix_ && next_layer_ == layers && actual_pos() == pos + n);
            accepted_ = pos + n;
            active_ = false;
            Receipt out{phase, pos, n, {}};
            for (int i = 0; i < layers; ++i) out.full_blocks[i] = blocks_[i].size();
            return out;
        } catch (...) {
            prefix_.reset();
            poisoned_ = true;
            active_ = false;
            block_ = nullptr;
            throw;
        }
    }

    template<class Attend>
    void attend(const void* engine, const void* block, int layer, std::int64_t pos, int n, Attend&& native_attend) {
        checked(valid_call(engine, pos, n) && block && block_ == nullptr && next_layer_ < layers &&
                layer == 3 + next_layer_ * 4);
        block_ = block;
        stored_ = false;
        try {
            native_attend();
            checked(stored_ && !prefix_);
        } catch (...) {
            poisoned_ = true;
            throw;
        }
        block_ = nullptr;
        ++next_layer_;
    }

    // The old observer API never offers a staged prefix or allocates a
    // lease. Both entry points invoke the native producer exactly once.
    template<class Store, class Capture>
    void store(const void* engine, const void* block, std::int64_t pos, int n,
               Store&& native_store, Capture&& capture_post_rope_keys) {
        store_impl<false>(engine, block, pos, n, native_store, capture_post_rope_keys,
                          [](const PrefixLease&) {});
    }

    // Explicit private CPU/HIP adapter boundary. Invoke the consumer only
    // after native store and prompt capture have both succeeded. All normal
    // reads remain committed-only until the outer eval is accepted.
    template<class Store, class Capture, class Consume>
    void store_with_prefix(const void* engine, const void* block, std::int64_t pos, int n,
                           Store&& native_store, Capture&& capture_post_rope_keys, Consume&& consume) {
        store_impl<true>(engine, block, pos, n, native_store, capture_post_rope_keys, consume);
    }

    // A bounded deep copy avoids lending a reference to unaccepted index
    // storage. Its contents are private working data, not accepted state.
    // Callers must discard them if the enclosing eval fails.
    HistoricalPrefix copy_historical_prefix(const PrefixLease& lease, const void* engine,
        const void* block, int layer, std::int64_t pos, int n, std::int64_t query) const {
        const auto identity=lease.live_.lock();
        if (!identity || identity != prefix_ || poisoned_ || phase_ != Phase::prompt ||
            !valid_call(engine,pos,n) || engine != identity->engine || block != block_ ||
            block != identity->block || layer != identity->layer || layer != 3 + next_layer_*4 ||
            pos != identity->first || n != identity->count || query < pos || query - pos >= n)
            throw std::logic_error("BFLA Stage1 inactive or mismatched historical-prefix lease");
        const auto count=static_cast<std::size_t>(query / block_rows);
        const auto& b=blocks_[next_layer_];
        if (count>b.size()) throw std::logic_error("BFLA Stage1 missing complete historical prefix");
        return {{b.begin(),b.begin()+count},static_cast<int>(count*block_rows)};
    }

    auto blocks(int layer) const -> std::vector<index_reference::BlockFeature> {
        if (poisoned_ || active_ || layer < 3 || layer > 39 || layer % 4 != 3)
            throw std::logic_error("BFLA Stage1 index unavailable");
        return blocks_[layer / 4];
    }
    bool poisoned() const noexcept { return poisoned_; }

private:
    template<bool Offer, class Store, class Capture, class Consume>
    void store_impl(const void* engine, const void* block, std::int64_t pos, int n,
                    Store&& native_store, Capture&& capture_post_rope_keys, Consume&& consume) {
        checked(valid_call(engine, pos, n) && block && block_ == block && !stored_ && !prefix_);
        stored_ = true;
        try {
            native_store();
            if (phase_ == Phase::prompt) {
                index(pos, n, capture_post_rope_keys);
                if constexpr (Offer) {
                    prefix_ = std::make_shared<const PrefixIdentity>(PrefixIdentity{
                        engine, block, 3+next_layer_*4, pos, n});
                    consume(PrefixLease(prefix_));
                    prefix_.reset();
                }
            }
        } catch (...) {
            prefix_.reset();
            poisoned_ = true;
            throw;
        }
    }

    template<class Capture>
    void index(std::int64_t pos, int n, Capture& capture_post_rope_keys) {
        scratch_.resize(static_cast<std::size_t>(n) * key_width);
        capture_post_rope_keys(scratch_.data(), scratch_.size());
        auto& open = open_[next_layer_];
        auto& blocks = blocks_[next_layer_];
        checked(blocks.size() * block_rows + open.size() / feature_width == static_cast<std::size_t>(pos));
        for (int t = 0; t < n; ++t) {
            std::vector<double> row(scratch_.begin() + t * key_width, scratch_.begin() + (t+1) * key_width);
            const auto f = index_reference::feature(row, 2, 256, feature_width, 1e-6);
            open.insert(open.end(), f.begin(), f.end());
            if (open.size() == block_rows * feature_width) {
                blocks.push_back(index_reference::pool(open, feature_width));
                open.clear();
            }
        }
    }

    bool valid_call(const void* engine, std::int64_t pos, int n) const {
        return active_ && engine == engine_ && pos == accepted_ && n == count_;
    }
    void checked(bool condition) {
        if (poisoned_ || !condition) {
            poisoned_ = true;
            throw std::logic_error("BFLA Stage1 unexpected native call or lifecycle");
        }
    }
    const void* engine_;
    int prompt_, forced_, accepted_ = 0, count_ = 0, next_layer_ = 0;
    const void* block_ = nullptr;
    std::shared_ptr<const PrefixIdentity> prefix_;
    bool active_ = false, poisoned_ = false, stored_ = false;
    Phase phase_ = Phase::prompt;
    std::vector<float> scratch_;
    std::array<std::vector<double>, layers> open_;
    std::array<std::vector<index_reference::BlockFeature>, layers> blocks_;
};

}  // namespace herd::bfla_v2::stage1
