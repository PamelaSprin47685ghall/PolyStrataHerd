#pragma once

// 30-layer GDN cold-archive ownership over the single-layer HostOwner.
// All-or-nothing lifecycle: every layer must move together, and a single
// failing layer poisons the set so a half-evicted state is never reused.
// Host-only: no GPU, no upstream edits, no strata-poly linkage.
#include "cold_archive_owner.hpp"
#include "layer_set_archive.hpp"
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace herd::leapquant::sage::probe::layer_set_owner {

namespace r = cold_retention;
namespace ca = cold_archive;
namespace la = layer_set_archive;

using Owner = ca::HostOwner;
using Reader = Owner::Reader;

enum class Phase { active, cold, poisoned };

class LayerSetOwner final {
public:
    LayerSetOwner(std::span<const la::LayerSubject> subjects,
                  std::vector<la::Bytes>&& dense_layers,
                  std::span<const r::Pin> past_pins, la::Digest sha) {
        la::require_full_layer_set(subjects);
        ca::need(dense_layers.size() == la::kGdnLayers &&
                     past_pins.size() == la::kGdnLayers,
                 "layer-set owner needs all dense layers and past pins");
        ca::need(sha != nullptr, "layer-set owner needs a digest");
        for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
            subjects_[i] = subjects[i];
            keys_[i] = la::to_single(subjects[i]).key;
            owners_[i] = std::make_unique<Owner>(la::to_single(subjects[i]),
                                                 std::move(dense_layers[i]),
                                                 past_pins[i], sha);
        }
    }
    LayerSetOwner(const LayerSetOwner&) = delete;
    LayerSetOwner& operator=(const LayerSetOwner&) = delete;

    // Borrow one reader from every layer. A failure rolls back already
    // borrowed layers and poisons the set (never a partial live set).
    r::Status borrow_all(std::vector<Reader>& out) noexcept {
        if (poisoned_) return r::Status::poisoned;
        out.clear();
        out.resize(la::kGdnLayers);
        for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
            const auto st = owners_[i]->borrow(keys_[i], out[i]);
            if (st != r::Status::ok) {
                for (std::size_t j = 0; j < i; ++j)
                    (void)owners_[j]->retire(out[j]);
                out.clear();
                poisoned_ = true;
                return st;
            }
        }
        return r::Status::ok;
    }

    r::Status retire_all(std::vector<Reader>& readers) noexcept {
        if (poisoned_) return r::Status::poisoned;
        if (readers.size() != la::kGdnLayers) {
            poisoned_ = true;
            return r::Status::invalid;
        }
        for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
            const auto st = owners_[i]->retire(readers[i]);
            if (st != r::Status::ok) {
                poisoned_ = true;
                return st;
            }
        }
        return r::Status::ok;
    }

    // Seal every layer against its verified frame. One bad layer poisons all.
    r::Status seal_all(std::span<const la::Bytes> frames,
                       std::span<const r::Pin> archive_pins,
                       std::uint64_t recording) {
        if (poisoned_) return r::Status::poisoned;
        if (frames.size() != la::kGdnLayers || archive_pins.size() != la::kGdnLayers) {
            poisoned_ = true;
            return r::Status::invalid;
        }
        for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
            r::Status st = r::Status::invalid;
            try {
                st = owners_[i]->seal_verified(frames[i], archive_pins[i], recording, true);
            } catch (const std::exception&) {
                poisoned_ = true;
                return r::Status::invalid;
            }
            if (st != r::Status::ok) {
                poisoned_ = true;
                return st;
            }
        }
        return r::Status::ok;
    }

    // Evict every dense pair. Success requires dense_bytes_owned()==0.
    r::Status evict_all() noexcept {
        if (poisoned_) return r::Status::poisoned;
        for (auto& o : owners_) {
            const auto st = o->evict();
            if (st != r::Status::ok) {
                poisoned_ = true;
                return st;
            }
        }
        if (dense_bytes_owned() != 0) {
            poisoned_ = true;
            return r::Status::invalid;
        }
        return r::Status::ok;
    }

    // Restore every layer from its cold archive into a fresh generation.
    r::Status restore_all(std::span<const la::LayerId> candidates,
                          std::uint64_t recording) {
        if (poisoned_) return r::Status::poisoned;
        if (candidates.size() != la::kGdnLayers) {
            poisoned_ = true;
            return r::Status::invalid;
        }
        for (std::size_t i = 0; i < la::kGdnLayers; ++i) {
            la::LayerSubject s = subjects_[i];
            s.id = candidates[i];
            r::Status st = r::Status::invalid;
            try {
                const auto candidate_key = la::to_single(s).key;
                st = owners_[i]->restore(candidate_key, recording);
            } catch (const std::exception&) {
                poisoned_ = true;
                return r::Status::invalid;
            }
            if (st != r::Status::ok) {
                poisoned_ = true;
                return st;
            }
        }
        return r::Status::ok;
    }

    std::size_t dense_bytes_owned() const noexcept {
        std::size_t total = 0;
        for (const auto& o : owners_)
            if (o) total += o->dense_bytes_owned();
        return total;
    }
    std::size_t archive_bytes_owned() const noexcept {
        std::size_t total = 0;
        for (const auto& o : owners_)
            if (o) total += o->archive_bytes_owned();
        return total;
    }

    Phase phase() const noexcept {
        if (poisoned_) return Phase::poisoned;
        if (dense_bytes_owned() == 0 &&
            archive_bytes_owned() == la::kLayerSetArchiveBytes)
            return Phase::cold;
        return Phase::active;
    }
    bool poisoned() const noexcept { return poisoned_; }

    const la::LayerSubject& subject(std::size_t i) const noexcept { return subjects_[i]; }

private:
    std::array<la::LayerSubject, la::kGdnLayers> subjects_{};
    std::array<r::Key, la::kGdnLayers> keys_{};
    std::array<std::unique_ptr<Owner>, la::kGdnLayers> owners_{};
    bool poisoned_ = false;
};

} // namespace herd::leapquant::sage::probe::layer_set_owner
