#pragma once
#include "herd_kv/long_g64_tiled_read.hpp"

namespace herd::kv::p1 {
// Uninstalled single-sequence shadow bridge. Native state is authoritative;
// this class never holds writable native pointers.
struct NativeCaptureOwner {
    const void* engine = nullptr;
    const void* stream = nullptr;
    int device = -1;
    friend bool operator==(NativeCaptureOwner a, NativeCaptureOwner b) noexcept {
        return a.engine==b.engine && a.stream==b.stream && a.device==b.device;
    }
};

struct NativeF32Capture {
    NativeCaptureOwner owner;
    SeqKey seq;
    int layer;
    Range rows;
    const float* post_rope_key;
    const float* projected_value;
    std::size_t token_stride_floats, key_floats, value_floats;
};

struct NativeShadowEncodeReceipt {
    Status status;
    // True only when no submitted operations on source/arena/staging
    // can remain outstanding. Unknown retirement poisons this shadow.
    bool retired;
};

struct NativeAcceptedEndpoint {
    NativeCaptureOwner owner;
    SeqKey seq;
    std::uint64_t accepted;
    // Trusted caller reports native accepted position AND completed fence.
    bool completed;
};

class NativeSawCapture final {
public:
    static constexpr std::size_t limit=128, heads=2, channels=256;
    static constexpr std::size_t width=heads*channels;
    static constexpr std::size_t staged_resident_limit=512;
    static constexpr std::size_t formal_single_resident_limit=128+512;
    struct Staged512 {};
    struct FormalSingle640 {}; // private admission, not production capacity
    NativeSawCapture(NativeCaptureOwner owner, SeqKey seq, std::uint64_t layout_generation)
        : owner_(owner), ledger_(seq,layout_generation,limit) {}
    NativeSawCapture(NativeCaptureOwner owner,SeqKey seq,std::uint64_t layout_generation,Staged512)
        : owner_(owner),ledger_(seq,layout_generation,staged_resident_limit) {}
    NativeSawCapture(NativeCaptureOwner owner,SeqKey seq,std::uint64_t layout_generation,FormalSingle640)
        : owner_(owner),ledger_(seq,layout_generation,formal_single_resident_limit) {}
    const SequenceLedger& ledger() const noexcept { return ledger_; }

    // Not a ledger PreparedView: this admits only the current layer's
    // just-encoded self-read, without validating any later layer or granting
    // global publication. It expires at the next producer/lease transition.
    class LayerSelfRead final {
        friend class NativeSawCapture;
        LayerSelfRead(const NativeSawCapture& capture,const long_g64::Layout& layout,
                      Lease lease,int layer) noexcept
            : capture_(&capture),layout_(&layout),lease_(lease),layer_(layer) {}
        const NativeSawCapture* capture_;
        const long_g64::Layout* layout_;
        Lease lease_;
        int layer_;
    };

    Status prepare_layer_self_read(NativeCaptureOwner owner,SeqKey seq,Epoch before,
            const long_g64::Layout& layout,int layer,std::optional<LayerSelfRead>& out) const noexcept {
        out.reset();
        if (ledger_.poisoned()) return Status::poisoned;
        if (!(owner==owner_) || !(seq==ledger_.seq()) || !(before==ledger_.epoch()) || !lease_)
            return Status::stale;
        if (layer<3 || layer>=40 || layer%4!=3) return Status::invalid;
        const auto stage=static_cast<std::size_t>((layer-3)/4+1);
        if (stage>layers_) return Status::unvalidated;
        if (stage!=layers_) return Status::stale;
        std::uint64_t end=0;
        if (!checked_add(lease_->reserved.first,lease_->reserved.count,end)) return Status::overflow;
        if (end>layout.rows()) return Status::limit;
        out=LayerSelfRead(*this,layout,*lease_,layer);
        return Status::ok;
    }

    // Native adapter owns packed backing and proof that both physical heads
    // reached the retired ordered encode. No descriptor or snapshot implies
    // GPU completion, permits queued work to outlive its borrow or commits
    // any row. The visitor can observe the exact plan, not extend it.
    template<class Visitor>
    Status visit_layer_self_read(NativeCaptureOwner owner,const long_g64::Layout& layout,
            const long_g64::TiledRead& reader,const LayerSelfRead& view,int layer,
            std::size_t query_head,std::uint64_t query_position,Visitor&& visitor) const {
        const auto current=[&] { return validate_layer_self_read(owner,layout,view,layer); };
        const auto status=current();
        if (status!=Status::ok) return status;
        if (query_position<view.lease_.reserved.first) return Status::limit;
        const auto end=view.lease_.reserved.first+view.lease_.reserved.count;
        return reader.visit_prefix(layout,end,layer,query_head,query_position,
                                   std::forward<Visitor>(visitor),current);
    }

    Status validate_layer_self_read(NativeCaptureOwner owner,const long_g64::Layout& layout,
            const LayerSelfRead& view,int layer) const noexcept {
        if (ledger_.poisoned()) return Status::poisoned;
        if (!(owner==owner_) || view.capture_!=this || view.layout_!=&layout ||
            view.layer_!=layer || !lease_ || lease_->id!=view.lease_.id ||
            !(lease_->seq==view.lease_.seq) || !(ledger_.epoch()==view.lease_.base) ||
            !layers_ || layer!=3+4*static_cast<int>(layers_-1))
            return Status::stale;
        return Status::ok;
    }

    Status prepare_exact_layer_self_read(NativeCaptureOwner owner,SeqKey seq,Epoch before,
            const long_g64::Layout& layout,int layer,Range pending,
            std::optional<LayerSelfRead>& out,std::uint64_t& lease_id) const noexcept {
        out.reset(); lease_id=0;
        if (!lease_ || lease_->reserved.first!=pending.first ||
            lease_->reserved.count!=pending.count) return Status::stale;
        const auto s=prepare_layer_self_read(owner,seq,before,layout,layer,out);
        if (s==Status::ok) lease_id=lease_->id;
        return s;
    }

    Status begin(std::uint64_t pos, std::uint64_t count) noexcept {
        if (!owner_.engine || !owner_.stream || owner_.device<0) return Status::invalid;
        if (lease_) return Status::busy;
        if (pos!=ledger_.epoch().committed) return Status::stale;
        if (count>limit) return Status::limit; // staging append, not resident horizon
        Lease draft{};
        const auto ret=ledger_.reserve(ledger_.epoch(),count,draft);
        if (ret==Status::ok) { lease_=draft; layers_=0; }
        return ret;
    }

    template<class Encoder> Status capture(const NativeF32Capture& views, Encoder&& encode) noexcept {
        // The callback is no-throw so its retirement report cannot be
        // bypassed after submitting device work.
        static_assert(noexcept(encode(views)), "encoder must report retirement without throwing");
        if (!lease_) return Status::stale;
        if (!(views.owner==owner_) || !(views.seq==ledger_.seq()) ||
            views.rows.first!=lease_->reserved.first || views.rows.count!=lease_->reserved.count) {
            return reject(Status::stale,true);
        }
        if (layers_>=long_g64::Layout::layers || views.layer!=3+4*static_cast<int>(layers_) ||
            !valid_views(views)) return reject(Status::invalid,true);
        const auto report=encode(views);
        if (!report.retired) return reject(Status::poisoned,false);
        if (report.status!=Status::ok) return reject(report.status,true);
        ++layers_;
        if (layers_==long_g64::Layout::layers) {
            const auto ret=ledger_.validate(*lease_,lease_->reserved.count);
            if (ret!=Status::ok) return reject(ret,true);
        }
        return Status::ok;
    }

    Status prepare(std::optional<long_g64::TiledRead::PreparedView>& out) const noexcept {
        if (!lease_) return Status::stale;
        return long_g64::TiledRead::prepare_view(ledger_,*lease_,out);
    }

    // Diagnostics which permit only a singleton must not infer the exact
    // reservation from the successfully visited, potentially clipped prefix.
    Status prepare_exact(NativeCaptureOwner owner,SeqKey seq,Epoch before,Range pending,
                         std::optional<long_g64::TiledRead::PreparedView>& out,
                         std::uint64_t& lease_id) const noexcept {
        out.reset();
        lease_id=0;
        if (!(owner==owner_) || !(seq==ledger_.seq()) || !(before==ledger_.epoch()) ||
            !lease_ || lease_->reserved.first!=pending.first ||
            lease_->reserved.count!=pending.count)
            return Status::stale;
        const auto result=prepare(out);
        if (result==Status::ok) lease_id=lease_->id;
        return result;
    }

    Status publish(const NativeAcceptedEndpoint& result) noexcept {
        if (!lease_) return Status::stale;
        // A completed event from the wrong owner is not completion
        // evidence for this stream/sequence. Fail conservatively.
        if (!(owner_==result.owner) || !(ledger_.seq()==result.seq) || !result.completed)
            return reject(Status::poisoned,false);
        if (result.accepted!=lease_->reserved.first+lease_->reserved.count)
            return reject(Status::stale,true);
        if (layers_!=long_g64::Layout::layers) return reject(Status::unvalidated,true);
        const auto ret=ledger_.commit(*lease_,lease_->reserved.count);
        if (ret!=Status::ok) return reject(ret,true);
        lease_.reset();
        layers_=0;
        return Status::ok;
    }

    Status cancel(bool retired) noexcept {
        if (!lease_) return Status::stale;
        return reject(retired ? Status::ok : Status::poisoned,retired);
    }

private:
    Status reject(Status status,bool retired) noexcept {
        const auto drop=ledger_.discard(*lease_,!retired);
        lease_.reset();
        layers_=0;
        return drop==Status::ok ? status : drop;
    }

    static bool valid_views(const NativeF32Capture& v) noexcept {
        if (!v.post_rope_key || !v.projected_value || v.token_stride_floats!=width ||
            v.key_floats!=v.rows.count*width || v.value_floats!=v.key_floats) return false;
        const auto key=reinterpret_cast<std::uintptr_t>(v.post_rope_key);
        const auto value=reinterpret_cast<std::uintptr_t>(v.projected_value);
        const auto bytes=v.key_floats*sizeof(float);
        const auto max=std::numeric_limits<std::uintptr_t>::max();
        return !(key%alignof(float)) && !(value%alignof(float)) &&
            bytes<=max-key && bytes<=max-value && (key<=value ? value-key : key-value)>=bytes;
    }
    NativeCaptureOwner owner_;
    SequenceLedger ledger_;
    std::optional<Lease> lease_;
    std::size_t layers_=0;
};
} // namespace herd::kv::p1
