#pragma once

#include "hachiware/reference.hpp"
#include "hachiware/publication_ticket.hpp"
#include "herd_kv/contract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <stdexcept>
#include <vector>

namespace herd::hachiware::sage {

constexpr std::size_t layers = 40, attention_layers = 10, query_heads = 16,
    kv_heads = 2, channels = 256;
constexpr std::size_t kv_width = kv_heads * channels, query_width = query_heads * channels;
constexpr std::size_t floats_per_token = attention_layers * 3 * kv_width + query_width;

struct Profile {
    std::size_t layer_count, attention_count, queries, physical_heads, head_width;
    bool text_only, single_sequence, graph, recorded, speculative, ring;
};

struct HostRows {
    const float* data;
    std::size_t count;
};

struct LayerCapture {
    std::uint32_t layer;
    std::uint64_t first, rows; // Absolute positions; not an offset within scratch.
    HostRows normalized_pre_rope_k, original_v, native_post_rope_k, post_rope_anchor_q;
    // Caller must finish copy and retain original scratch ordering on the actual
    // compute stream. This host port cannot validate a HIP event or pointer domain.
    bool stream_copy_complete;
};

struct KvRow {
    std::array<float, kv_width> normalized_pre_rope_k, original_v, native_post_rope_k;
};

// One serialized private sequence, deliberately bounded. Storage here is
// separate from the engine's KV; it is not a provider or a device allocator.
class CaptureBridge final {
public:
    CaptureBridge(Profile p, kv::SeqKey seq, std::uint64_t layout, std::size_t capacity,
                  std::size_t budget_bytes, std::uint32_t anchor_layer, bool require_ticket = false)
        : ledger_(seq, layout, capacity), anchor_layer_(anchor_layer), require_ticket_(require_ticket),
          publication_(seq) {
        if (p.layer_count != layers || p.attention_count != attention_layers ||
            p.queries != query_heads || p.physical_heads != kv_heads || p.head_width != channels ||
            !p.text_only || !p.single_sequence || p.graph || p.recorded || p.speculative || p.ring ||
            !seq.engine_generation || !seq.sequence_generation || seq.slot != 0 || !layout ||
            !capacity || capacity > std::numeric_limits<TokenId>::max() || !is_attention(anchor_layer))
            throw std::invalid_argument("unsupported private Sage capture profile");
        std::size_t elements, bytes;
        if (!kv::checked_mul(capacity, floats_per_token, elements) ||
            !kv::checked_mul(elements, sizeof(float), bytes) || bytes > budget_bytes)
            throw std::length_error("Sage capture exceeds host payload budget");
        // This payload budget excludes the vector object and allocator bookkeeping.
        spool_.resize(elements);
    }

    kv::Epoch epoch() const noexcept { return ledger_.epoch(); }
    kv::Status reserve(kv::Epoch epoch, std::uint64_t rows, kv::Lease& lease) noexcept {
        const auto status = ledger_.reserve(epoch, rows, lease);
        if (status == kv::Status::ok) {
            if (publication_ticket_) (void)revoke_publication(*publication_ticket_);
            pending_ = lease;
            captured_.fill(false);
        }
        return status;
    }

    kv::Status capture(const kv::Lease& lease, const LayerCapture& c) noexcept {
        if (ledger_.poisoned()) return kv::Status::poisoned;
        if (!matches(lease)) return kv::Status::stale;
        if (!is_attention(c.layer) || c.rows != lease.reserved.count ||
            c.first != lease.reserved.first) return kv::Status::invalid;
        if (!c.stream_copy_complete) return kv::Status::unvalidated;
        const auto index = c.layer / 4;
        if (captured_[index]) return kv::Status::busy;
        const auto count = static_cast<std::size_t>(c.rows);
        const bool anchor = c.layer == anchor_layer_;
        if (!finite(c.normalized_pre_rope_k, count * kv_width) ||
            !finite(c.original_v, count * kv_width) ||
            !finite(c.native_post_rope_k, count * kv_width) ||
            (anchor ? !finite(c.post_rope_anchor_q, count * query_width) :
                      (c.post_rope_anchor_q.data != nullptr || c.post_rope_anchor_q.count)))
            return kv::Status::invalid;
        for (std::size_t row = 0; row < count; ++row) {
            auto* dst = slab(static_cast<std::size_t>(c.first) + row) + index * 3 * kv_width;
            std::copy_n(c.normalized_pre_rope_k.data + row * kv_width, kv_width, dst);
            std::copy_n(c.original_v.data + row * kv_width, kv_width, dst + kv_width);
            std::copy_n(c.native_post_rope_k.data + row * kv_width, kv_width, dst + 2 * kv_width);
            if (anchor)
                std::copy_n(c.post_rope_anchor_q.data + row * query_width, query_width,
                            slab(static_cast<std::size_t>(c.first) + row) + attention_layers * 3 * kv_width);
        }
        captured_[index] = true;
        return kv::Status::ok;
    }

    // Called only after engine success + confirmed accepted frontier; a trial
    // suffix is never exposed. The admitted initial engine profile has no speculation.
    kv::Status commit(const kv::Lease& lease, std::uint64_t keep,
                      std::uint64_t engine_position) noexcept {
        if (ledger_.poisoned()) return kv::Status::poisoned;
        if (!matches(lease)) return kv::Status::stale;
        if (!keep || keep > lease.reserved.count || engine_position != lease.reserved.first + keep)
            return kv::Status::invalid;
        if (std::find(captured_.begin(), captured_.end(), false) != captured_.end())
            return kv::Status::unvalidated;
        const auto ready = ledger_.validate(lease, keep);
        if (ready != kv::Status::ok) return ready;
        const auto accepted = ledger_.commit(lease, keep);
        if (accepted == kv::Status::ok) {
            if (!publication_ticket_ || publication_ticket_->lease_id != lease.id ||
                publication_.authorize(*publication_ticket_, ledger_.seq(), epoch()) != kv::Status::ok) {
                publication_.revoke_lease(lease);
                publication_ticket_.reset();
            }
            pending_.reset();
        }
        return accepted;
    }

    kv::Status discard(const kv::Lease& lease, bool unknown_engine_mutation) noexcept {
        const auto status = ledger_.discard(lease, unknown_engine_mutation);
        if (status == kv::Status::ok) {
            publication_.revoke_lease(lease);
            publication_ticket_.reset();
            pending_.reset();
        }
        return status;
    }

    kv::Status read(std::uint32_t layer, std::uint64_t pos, KvRow& out) const noexcept {
        if (ledger_.poisoned()) return kv::Status::poisoned;
        if (!is_attention(layer) || pos >= epoch().committed) return kv::Status::invalid;
        const auto* src = slab(static_cast<std::size_t>(pos)) + (layer / 4) * 3 * kv_width;
        std::copy_n(src, kv_width, out.normalized_pre_rope_k.begin());
        std::copy_n(src + kv_width, kv_width, out.original_v.begin());
        std::copy_n(src + 2 * kv_width, kv_width, out.native_post_rope_k.begin());
        return kv::Status::ok;
    }

    kv::Status last_anchor_query(std::uint64_t& pos, std::array<float, query_width>& out) const noexcept {
        if (ledger_.poisoned()) return kv::Status::poisoned;
        if (!epoch().committed) return kv::Status::invalid;
        pos = epoch().committed - 1;
        std::copy_n(slab(static_cast<std::size_t>(pos)) + attention_layers * 3 * kv_width,
                    query_width, out.begin());
        return kv::Status::ok;
    }

    // Qualified anchor read for diagnostics that must join Q and KV by layer.
    kv::Status last_anchor_query(std::uint32_t layer, std::uint64_t& pos,
                                 std::array<float, query_width>& out) const noexcept {
        if (layer != anchor_layer_) return kv::Status::invalid;
        return last_anchor_query(pos,out);
    }

    // Historical anchor within the one still-live, event-backed accepted lease.
    kv::Status accepted_anchor_query(const PublicationTicket& ticket, std::uint32_t layer,
                                     std::uint64_t pos, std::array<float, query_width>& out) const noexcept {
        if (!publication_ready(ticket) || layer!=anchor_layer_ ||
            pos<ticket.base.committed || pos>=ticket.frontier.committed) return kv::Status::invalid;
        std::copy_n(slab(static_cast<std::size_t>(pos)) + attention_layers * 3 * kv_width,
                    query_width, out.begin());
        return kv::Status::ok;
    }

    kv::Status reserve_publication(const kv::Lease& lease, std::uint64_t keep,
                                   PublicationTicket& out) noexcept {
        if (!require_ticket_) return kv::Status::unsupported;
        if (ledger_.poisoned()) return kv::Status::poisoned;
        if (!matches(lease)) return kv::Status::stale;
        const auto status = publication_.reserve(lease, epoch(), keep, out);
        if (status == kv::Status::ok) publication_ticket_ = out;
        return status;
    }

    kv::Status record_publication(const PublicationTicket& t, OrderedEvent event) noexcept {
        return publication_.record(t, event);
    }

    kv::Status observe_publication(const PublicationTicket& t, OrderedEvent event,
                                   EventObservation observation) noexcept {
        const auto status = publication_.observe(t, event, observation);
        if (status == kv::Status::poisoned) publication_ticket_.reset();
        return status;
    }

    kv::Status revoke_publication(const PublicationTicket& t) noexcept {
        const auto status = publication_.revoke(t);
        if (status == kv::Status::ok) publication_ticket_.reset();
        return status;
    }

    // Observe exact captured-frontier authorization, not a reservation
    // or a proof that a proposed ActiveBank has the right row payloads.
    bool publication_ready(const PublicationTicket& ticket) const noexcept {
        return require_ticket_ && !ledger_.poisoned() && !pending_ &&
               publication_.ready(ticket, epoch());
    }

    bool initialize_bank(ActiveBank bank) {
        return !require_ticket_ && initialize_bank_impl(std::move(bank));
    }

    bool initialize_bank(const PublicationTicket& ticket, ActiveBank bank) {
        if (!publication_ready(ticket) ||
            !initialize_bank_impl(std::move(bank))) return false;
        (void)revoke_publication(ticket);
        return true;
    }

    std::shared_ptr<const ActiveBank> acquire_bank() const {
        return banks_ && !ledger_.poisoned() ? banks_->acquire() : nullptr;
    }

    bool publish(const std::shared_ptr<const ActiveBank>& old, ActiveBank next) {
        return !require_ticket_ && publish_impl(old, std::move(next));
    }

    bool publish(const PublicationTicket& ticket, const std::shared_ptr<const ActiveBank>& old,
                 ActiveBank next) {
        if (!publication_ready(ticket) ||
            !publish_impl(old, std::move(next))) return false;
        (void)revoke_publication(ticket);
        return true;
    }

private:
    // One private fixed next-query diagnostic; no general pending-row API.
    friend class Q57NextRead;
    bool initialize_bank_impl(ActiveBank bank) {
        const auto e = epoch();
        if (banks_ || ledger_.poisoned() || pending_ || !e.committed ||
            bank.generation != ledger_.seq().sequence_generation ||
            bank.epoch != e.revision || bank.visible_exclusive != e.committed ||
            !valid_geometry(bank)) return false;
        banks_ = std::make_unique<ActiveBanks>(std::move(bank));
        return true;
    }

    bool publish_impl(const std::shared_ptr<const ActiveBank>& old, ActiveBank next) {
        // Active bank construction remains the caller's responsibility.
        if (!banks_ || ledger_.poisoned() || pending_ || !valid_geometry(next)) return false;
        const auto e = epoch();
        return banks_->publish(old, std::move(next),
                               {ledger_.seq().sequence_generation, e.revision, e.committed});
    }

    static bool valid_geometry(const ActiveBank& bank) noexcept {
        if (bank.heads.size() != attention_layers * kv_heads) return false;
        for (std::size_t i = 0; i < bank.heads.size(); ++i) {
            const auto& h = bank.heads[i];
            if (h.head.layer != (i / kv_heads) * 4 + 3 ||
                h.head.kv_head != i % kv_heads || h.channels != channels) return false;
        }
        return true;
    }
    static constexpr bool is_attention(std::uint32_t l) noexcept { return l < layers && l % 4 == 3; }
    static bool finite(HostRows data, std::size_t n) noexcept {
        return data.data && data.count == n &&
               std::all_of(data.data, data.data + n, [](float x) { return std::isfinite(x); });
    }
    bool matches(const kv::Lease& l) const noexcept {
        return pending_ && l.seq == pending_->seq && l.base == pending_->base && l.id == pending_->id &&
               l.reserved.first == pending_->reserved.first && l.reserved.count == pending_->reserved.count;
    }
    const float* slab(std::size_t pos) const noexcept { return spool_.data() + pos * floats_per_token; }
    float* slab(std::size_t pos) noexcept { return spool_.data() + pos * floats_per_token; }

    kv::SequenceLedger ledger_;
    const std::uint32_t anchor_layer_;
    const bool require_ticket_;
    PublicationGate publication_;
    std::optional<PublicationTicket> publication_ticket_;
    std::optional<kv::Lease> pending_;
    std::array<bool, attention_layers> captured_{};
    std::vector<float> spool_;
    std::unique_ptr<ActiveBanks> banks_;
};

} // namespace herd::hachiware::sage
