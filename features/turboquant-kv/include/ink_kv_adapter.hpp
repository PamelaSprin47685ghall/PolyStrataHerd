#pragma once
#include <herd_kv/contract.hpp>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>

namespace herd::ink_kv {
// Immutable cache identity: image is the digest of the complete SVE1 content,
// not just its grid dimensions. Generation values change on address reuse.
struct Identity {
    herd::kv::SeqKey sequence;
    herd::kv::Digest model, image;
    std::uint64_t layout;
};
struct SlotKey {
    std::uint64_t engine, sequence;
    std::uint32_t slot, visit;
    friend bool operator<(const SlotKey& a, const SlotKey& b) noexcept {
        return std::tie(a.engine, a.sequence, a.slot, a.visit) < std::tie(b.engine, b.sequence, b.slot, b.visit);
    }
};
// Owner calls this while holding its per-engine lock. Every loop visit receives
// a distinct ledger; no tentative rows are made committed by reserve/validate.
class VisitLedgers {
public:
    herd::kv::Status create(const Identity& id, std::uint32_t visit, std::uint64_t capacity) {
        using namespace herd::kv;
        if (!id.sequence.engine_generation || !id.sequence.sequence_generation || !id.layout || !capacity)
            return Status::invalid;
        auto nonzero = [](const Digest& d) { for (auto v : d) if (v) return true; return false; };
        if (!nonzero(id.model) || !nonzero(id.image)) return Status::invalid;
        SlotKey key{id.sequence.engine_generation, id.sequence.sequence_generation, id.sequence.slot, visit};
        if (entries_.find(key) != entries_.end()) return Status::busy;
        entries_.emplace(key, Entry{id, std::make_unique<SequenceLedger>(id.sequence, id.layout, capacity)});
        return Status::ok;
    }
    herd::kv::SequenceLedger* get(const Identity& id, std::uint32_t visit) noexcept {
        SlotKey key{id.sequence.engine_generation, id.sequence.sequence_generation, id.sequence.slot, visit};
        auto i = entries_.find(key);
        if (i == entries_.end() || i->second.id.model != id.model || i->second.id.image != id.image ||
            i->second.id.layout != id.layout) return nullptr;
        return i->second.ledger.get();
    }
    void erase(const Identity& id, std::uint32_t visit) noexcept {
        SlotKey key{id.sequence.engine_generation, id.sequence.sequence_generation, id.sequence.slot, visit};
        auto i = entries_.find(key);
        if (i != entries_.end() && i->second.id.model == id.model && i->second.id.image == id.image &&
            i->second.id.layout == id.layout) entries_.erase(i);
    }
private:
    struct Entry { Identity id; std::unique_ptr<herd::kv::SequenceLedger> ledger; };
    std::map<SlotKey, Entry> entries_;
};
}
