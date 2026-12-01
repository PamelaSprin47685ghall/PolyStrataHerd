#pragma once

#include "q57_factor_packet.hpp"
#include "herd_kv/contract.hpp"
#include <array>
#include <limits>

namespace herd::hachiware::sage::q57_resident {
using q57_contract::width;
using q57_contract::rows;
struct Factors {
    double key_coefficient[rows],value_coefficient[rows],key_basis[width],value_basis[width];
    TokenId positions[rows];
    std::uint32_t rotary_dimensions;
    float theta_scale;
};
struct Query {float post_rope_q[width],self_k[width],self_v[width];};
static_assert(sizeof(Factors)==4264 && sizeof(Query)==3072);
static_assert(sizeof(Factors)+sizeof(Query)==sizeof(q57_contract::RankOnePacket));

struct Scope {
    kv::SeqKey sequence;
    kv::Epoch epoch;
    std::uint64_t incarnation; // independent identity of the owning resident device adapter
    int device;
    std::uint32_t layer,head;
    bool operator==(const Scope&) const noexcept=default;
};
struct Token {
    Scope scope{};
    std::uint64_t serial=0;
    std::uintptr_t stream=0,event=0;
    unsigned slot=0;
    bool operator==(const Token&) const noexcept=default;
};

// Serialized resource state, not a HIP event or an authority to commit.
// The native/fixture owner supplies the independently accepted scope;
// adapter callbacks below may assert retired only after its exact event.
class InputSlots final {
public:
    explicit InputSlots(Scope base) noexcept : current_scope_(base) {}
    std::optional<Token> stage(unsigned slot,Scope next,Scope accepted,
            std::uintptr_t stream,std::uintptr_t event) noexcept {
        if (!qualified_parent(current_scope_) || !qualified_parent(next) || !(next==accepted) ||
            !same_owner(next,current_scope_) || slot>=slots_.size() || int(slot)==current_ ||
            serial_==max || current_scope_.epoch.revision==max || current_scope_.epoch.committed==max ||
            next.epoch.revision!=current_scope_.epoch.revision+1 ||
            !advances(next) ||
            next.epoch.committed<rows || !stream || !event || !unused(event))
            return std::nullopt;
        auto& s=slots_[slot];
        if (s.writer.serial || s.reader.serial) return std::nullopt;
        s.writer=Token{next,++serial_,stream,event,slot};
        return s.writer;
    }
    bool finish(const Token& t,Scope accepted,bool retired,bool success) noexcept {
        if (!retired || t.slot>=slots_.size()) return false;
        auto& s=slots_[t.slot];
        if (!s.writer.serial || !(s.writer==t)) return false;
        s.writer={}; // Failed but retired can release backing, not publish.
        if (!success || !(t.scope==accepted) || !same_owner(t.scope,current_scope_) ||
            t.scope.epoch.revision!=current_scope_.epoch.revision+1 || !advances(t.scope)) return false;
        current_=int(t.slot);
        current_scope_=t.scope;
        return true;
    }
    std::optional<Token> lend(Scope want,TokenId query,std::uintptr_t stream,std::uintptr_t event) noexcept {
        if (current_<0 || !(want==current_scope_) || query!=want.epoch.committed ||
            !stream || !event || !unused(event) || serial_==max) return std::nullopt;
        auto& s=slots_[unsigned(current_)];
        if(s.reader.serial || s.writer.serial) return std::nullopt;
        s.reader=Token{want,++serial_,stream,event,unsigned(current_)};
        s.reader_retired=false;
        return s.reader;
    }
    bool retire_event(const Token& t,bool exact_event_completed) noexcept {
        if (!exact_event_completed || t.slot>=slots_.size()) return false;
        auto& s=slots_[t.slot];
        if (!s.reader.serial || !(t==s.reader) || s.reader_retired) return false;
        s.reader_retired=true;
        return true;
    }
    bool release(const Token& t) noexcept {
        if (t.slot>=slots_.size()) return false;
        auto& s=slots_[t.slot];
        if(!s.reader.serial || !(s.reader==t) || !s.reader_retired) return false;
        s.reader={}; s.reader_retired=false;
        return true;
    }
private:
    static constexpr auto max=std::numeric_limits<std::uint64_t>::max();
    struct Slot {Token writer{},reader{};bool reader_retired=false;};
    std::array<Slot,2> slots_{};
    Scope current_scope_;
    int current_=-1;
    std::uint64_t serial_=0;
    bool advances(const Scope& next) const noexcept {
        return next.epoch.committed==current_scope_.epoch.committed+1 ||
            (current_<0 && current_scope_.epoch.revision==0 &&
             current_scope_.epoch.committed==0 && next.epoch.committed==57);
    }
    static bool qualified_parent(const Scope& s) noexcept {
        return s.sequence.engine_generation && s.sequence.sequence_generation &&
            !s.sequence.slot && s.epoch.layout_generation && s.incarnation &&
            s.device>=0 && s.layer==39 && s.head==1;
    }
    static bool same_owner(const Scope& a,const Scope& b) noexcept {
        return a.sequence==b.sequence && a.epoch.layout_generation==b.epoch.layout_generation &&
            a.incarnation==b.incarnation && a.device==b.device && a.layer==b.layer && a.head==b.head;
    }
    bool unused(std::uintptr_t e) const noexcept {
        for (const auto& s:slots_)
            if ((s.writer.serial && s.writer.event==e) || (s.reader.serial && s.reader.event==e)) return false;
        return true;
    }
};

} // namespace herd::hachiware::sage::q57_resident
