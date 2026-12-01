#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>

namespace herd::kv::p1 {
// Private CPU model for one serialized owner and two detached buffers on one
// device/context. A receipt's provenance is an external prerequisite, not
// inferred from the numeric fields. No allocator or HIP calls.
class DetachedLifetime final {
public:
    using Word=std::uint64_t;
    struct Span { Word begin=0, bytes=0; };
    struct Token {
        const DetachedLifetime* owner=nullptr;
        Word owner_incarnation=0, layout=0, serial=0, stream=0, fence=0;
        unsigned slot=0;
        bool read=false;
        bool operator==(const Token& x) const noexcept {
            return owner==x.owner && owner_incarnation==x.owner_incarnation &&
                layout==x.layout && serial==x.serial &&
                stream==x.stream && fence==x.fence && slot==x.slot && read==x.read;
        }
    };
    enum class Completion { unknown, failed_retired, success_retired };
    explicit DetachedLifetime(Word layout) noexcept : incarnation_(new_incarnation()), layout_(layout) {}
    DetachedLifetime(const DetachedLifetime&)=delete;
    DetachedLifetime& operator=(const DetachedLifetime&)=delete;

    bool stage(unsigned i, Span span, Word layout, Word stream, Word fence, Token& out) noexcept {
        if (i>=slots_.size() || !incarnation_ || !layout_ || layout!=layout_ || int(i)==current_ ||
            !valid(span) || !stream || !fence_idle(fence) || serial_==max) return false;
        auto& s=slots_[i];
        const auto& other=slots_[1-i];
        if (s.write.serial || s.reader.serial ||
            (valid(other.span) && span.begin<end(other.span) && other.span.begin<end(span)))
            return false;
        s.span=span;
        s.write=issue(i,stream,fence,false);
        out=s.write;
        return true;
    }

    bool finish(const Token& t, Completion completion, Word owner_layout) noexcept {
        if (t.slot>=slots_.size() || completion==Completion::unknown) return false;
        auto& s=slots_[t.slot];
        if (!s.write.serial || !(t==s.write)) return false;
        s.write={}; // retirement proven, even when publication is rejected
        if (completion!=Completion::success_retired || owner_layout!=layout_ ||
            t.layout!=layout_ || t.serial<=published_) return false;
        current_=int(t.slot);
        published_=t.serial;
        return true;
    }

    bool lend(Word stream, Word fence, Token& out, Span& view) noexcept {
        if (current_<0 || !stream || !fence_idle(fence) || serial_==max) return false;
        auto& s=slots_[unsigned(current_)];
        if (s.reader.serial) return false; // exactly one consumer per slot
        s.reader=issue(unsigned(current_),stream,fence,true);
        out=s.reader;
        view=s.span;
        return true;
    }
    bool retire(const Token& t, Completion completion) noexcept {
        if (t.slot>=slots_.size() || completion==Completion::unknown) return false;
        auto& s=slots_[t.slot];
        if (!s.reader.serial || !(t==s.reader)) return false;
        s.reader={};
        return true;
    }
    bool rebind(Word next) noexcept {
        if (next<=layout_) return false;
        for (const auto& s: slots_) if (s.reader.serial || s.write.serial) return false;
        slots_={};
        layout_=next;
        current_=-1;
        return true;
    }
private:
    static constexpr Word max=std::numeric_limits<Word>::max();
    // Exact for the process-local host witness: even placement-new at the
    // identical address cannot make a stale token match. Exhaustion closes
    // admission; zero is never used for an active owner.
    static Word new_incarnation() noexcept {
        static std::atomic<Word> next{0};
        auto seen=next.load(std::memory_order_relaxed);
        while (seen!=max) {
            if (next.compare_exchange_weak(seen,seen+1,std::memory_order_relaxed)) return seen+1;
        }
        return 0;
    }
    static bool valid(Span s) noexcept { return s.begin && s.bytes && s.bytes<=max-s.begin; }
    static Word end(Span s) noexcept { return s.begin+s.bytes; }
    // Within this one device/context, a fence denotes the actual event
    // object, not a per-stream alias. Do not admit a second recording while
    // any writer or reader still owns its previous recording.
    bool fence_idle(Word fence) const noexcept {
        if (!fence) return false;
        for (const auto& s: slots_)
            if ((s.write.serial && s.write.fence==fence) ||
                (s.reader.serial && s.reader.fence==fence)) return false;
        return true;
    }
    Token issue(unsigned i,Word stream,Word fence,bool read) noexcept {
        return {this,incarnation_,layout_,++serial_,stream,fence,i,read};
    }
    struct Slot { Span span; Token write,reader; };
    std::array<Slot,2> slots_{};
    const Word incarnation_;
    Word layout_=0,serial_=0,published_=0;
    int current_=-1;
};
} // namespace herd::kv::p1
