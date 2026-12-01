#pragma once

#include "native_saw_observer_glue.hpp"
#include "native_saw_q51_detached_merge.hpp"
#include "native_saw_q51_source_coverage.hpp"
#include <memory>

namespace herd::kv::p1 {

// Opt-in observer for a separate private executable. Construct with the
// same isolated backing and hooks as the known short observer. Owns no
// HIP allocation; the driver must retain all backing until proven drained.
class NativeSawQ51Bridge final {
public:
    static constexpr int layer=39;
    static constexpr std::uint64_t query=51;
    static constexpr std::size_t q_head=15, kv_head=1;
    static constexpr std::size_t tile_rows=8, tiles=(query+tile_rows)/tile_rows;
    using Qwen=NativeSawObserver::Qwen;
    using Block=NativeSawObserver::Block;
    using Attn=NativeSawObserver::Attn;
    using Store=NativeSawObserver::Store;

    struct GeometryReceipt {
        SeqKey seq;
        Epoch epoch;
        long_g64::TiledVector q;
        std::array<long_g64::ReadTile,tiles> descriptors;
    };
    struct PackedReceipt {
        std::array<std::byte,52*128> k_codes;
        std::array<std::byte,52*8> k_scales;
        std::array<std::byte,52*256> v_codes;
        std::array<std::byte,52*16> v_scales;
    };

    NativeSawQ51Bridge(Qwen&, SeqKey, std::uint64_t generation, int experts,
                       Attn, Store, SawObserverStorage, bool observe_lineage=false);
    NativeSawQ51Bridge(const NativeSawQ51Bridge&)=delete;
    NativeSawQ51Bridge& operator=(const NativeSawQ51Bridge&)=delete;
    SawObserverReceipt eval(SawReplayPhase,const std::int32_t*,int,bool);
    void attend(Qwen*,Block&,int,std::int64_t,int);
    void store(Qwen*,Block&,std::int64_t,int);
    // Snapshot data, never a device pointer, async borrow, or authority to
    // publish. It cannot be present before the exact final native commit.
    const std::optional<GeometryReceipt>& receipt() const noexcept {return receipt_;}
    std::optional<Q51SourceCoverage::Ready> source_receipt() const noexcept;
    const std::optional<PackedReceipt>& packed_receipt() const noexcept {return packed_;}
    const std::optional<Q51DetachedOutputs>& detached_receipt() const noexcept {return detached_;}

private:
    static NativeCaptureOwner identify(Qwen&);
    void verify();
    void capture_q(const NativeF32Capture&);
    void capture_source(const NativeF32Capture&);
    void capture_packed();
    void bind_geometry();
    Qwen& q_;
    const int experts_;
    const SeqKey seq_;
    const Attn native_attend_;
    const Store native_store_;
    const SawObserverStorage storage_;
    const NativeCaptureOwner owner_;
    NativeSawCapture ledger_;
    SawReplayScope schedule_;
    std::optional<GeometryReceipt> receipt_;
    struct SourceObservation {
        Q51SourceCoverage committed;
        std::array<float,19*Q51SourceCoverage::channels> k{},v{};
        std::optional<Range> pending;
        SourceObservation(NativeCaptureOwner owner,SeqKey seq,std::uint64_t generation)
            : committed(owner,seq,generation) {}
    };
    std::unique_ptr<SourceObservation> source_;
    std::optional<PackedReceipt> packed_;
    std::optional<Q51DetachedOutputs> detached_;
    long_g64::TiledVector sampled_{};
    Block* current_block_=nullptr;
    std::int64_t first_=-1;
    int n_=0, current_layer_=-1;
    bool active_=false, stored_=false, sampled_live_=false, failed_=false;
};
}
