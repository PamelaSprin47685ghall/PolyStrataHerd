#include "hachi_ink_gpu.hpp"
#include "ink_oracle.cuh"
#include "vmm_kv_plane.hpp"
#include <cuda_fp16.h>
using namespace herd::hachi_ink;
int main() {
    Fixture f; Bank bank(f.stream), copy(f.stream);
    const Policy p{1,2,2};
    // Axis e0 is the dominant covariance column. Two equal-x outliers in
    // dimension 1 cancel the cross covariance and are unambiguously top EB.
    for (int i=0;i<Fixture::n;++i) {
        f.bk[i*Fixture::D]=0.437f*(i%17);
        f.bk[i*Fixture::D+1]=i==19 ? 4.f : i==36 ? -4.f : 0.f;
    }
    f.k.put(f.bk);
    const auto oracle = [&](int sealed) {
        double mean=0.;
        for (int i=0;i<sealed;++i) mean+=f.bk[i*Fixture::D];
        mean/=sealed;
        double mass=std::exp(0.7), value=0.;
        for (int i=0;i<=f.a.first_position;++i) {
            const bool exact=i==0 || i==19 || i==36 || i==70 || i==96 || i>=sealed-p.recent_rows;
            const double x=f.bk[i*Fixture::D], y=f.bk[i*Fixture::D+1];
            const double k=exact ? x : mean+__half2float(__float2half(float(x-mean)));
            const double w=std::exp((1.75*k-0.5*y)/std::sqrt(128.)+1.25*f.br[f.a.first_position-i]);
            mass+=w; value+=w*f.bv[i*Fixture::D];
        }
        return value/mass/(1.+std::exp(0.4));
    };
    CHECK(bank.attend(f.visit,f.a,false)==Result::stale);
    CHECK(bank.on_commit(f.visit,f.a,true,p)==Result::swa_unsupported);
    f.a.head_dim=64; CHECK(bank.on_commit(f.visit,f.a,false,p)==Result::bad_head_dim); f.a.head_dim=128;
    CHECK(bank.on_commit(f.visit,f.a,false,p)==Result::ok);
    // Graph banks can borrow both live planes; compare against the independently
    // owned bank while both the exact and projected paths are populated.
    {
        Bank borrowed(f.stream,true,true);
        CHECK(borrowed.on_commit(f.visit,f.a,false,p)==Result::ok);
        CHECK(borrowed.attend(f.visit,f.a,false)==Result::ok); f.sync();
        CHECK(std::abs(f.out.first()-oracle(129))<2e-6);
        auto wrong=f.a; wrong.k=f.v.p;
        CHECK(borrowed.attend(f.visit,wrong,false)==Result::invalid);
        CHECK(borrowed.acquire_graph(7)==Result::ok);
        CHECK(cudaStreamBeginCapture(f.stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
        CHECK(borrowed.attend(f.visit,f.a,false,7)==Result::ok);
        cudaGraph_t graph{}; cudaGraphExec_t exec{};
        CHECK(cudaStreamEndCapture(f.stream,&graph)==cudaSuccess);
        CHECK(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess);
        CHECK(cudaGraphLaunch(exec,f.stream)==cudaSuccess); f.sync();
        CHECK(std::abs(f.out.first()-oracle(129))<2e-6);
        CHECK(cudaGraphExecDestroy(exec)==cudaSuccess && cudaGraphDestroy(graph)==cudaSuccess);
        CHECK(borrowed.retire_graph(7)==Result::ok);
    }
    // Residual-limited sealing retains outlier keys even with no fixed EB
    // budget, while compacting low-residual coefficients independently.
    {
        Bank adaptive(f.stream);
        CHECK(adaptive.on_commit(f.visit,f.a,false,{1,0,0,1e-6f})==Result::ok);
        CHECK(adaptive.attend(f.visit,f.a,false)==Result::ok); f.sync();
        CHECK(std::abs(f.out.first()-f.oracle(false).first)<2e-5);
    }
    // A published bank must not read native sealed rows, even after eviction.
    CHECK(cudaMemsetAsync(f.k.p,0,129*Fixture::D*sizeof(float),f.stream)==cudaSuccess);
    CHECK(cudaMemsetAsync(f.v.p,0,129*Fixture::D*sizeof(float),f.stream)==cudaSuccess);
    CHECK(bank.attend(f.visit,f.a,false)==Result::ok); f.sync();
    const auto expected=oracle(129);
    CHECK(std::abs(f.out.first()-expected)<2e-6);
    auto crossing=f.a; crossing.rows=2;
    CHECK(cudaMemsetAsync(f.out.p,0,Fixture::D*sizeof(float),f.stream)==cudaSuccess);
    CHECK(bank.attend(f.visit,crossing,false)==Result::invalid);
    f.sync(); CHECK(f.out.first()==0);
    Snapshot snapshot; CHECK(bank.save(f.visit,snapshot)==Result::ok);
    auto foreign=f.visit; ++foreign.sequence.sequence_generation;
    CHECK(copy.load(foreign,snapshot,f.a,false)==Result::stale);
    auto older=f.visit; --older.commit_epoch.revision;
    CHECK(copy.load(older,snapshot,f.a,false)==Result::stale);
    CHECK(copy.copy_seq(foreign,bank,older,f.a,false)==Result::stale);
    herd::vmm::VmmKvPlane plane, unmapped;
    size_t chunk; CHECK(herd::vmm::query_vmm_support(0,&chunk));
    CHECK(plane.reserve(1,chunk,0,f.stream)); CHECK(plane.ensure_mapped(0,1,f.stream));
    CHECK(unmapped.reserve(1,chunk,0,f.stream)); f.sync();
    CHECK(bank.acquire_graph(1)==Result::ok);
    CHECK(cudaStreamBeginCapture(f.stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
    auto next=f.visit; ++next.commit_epoch.revision;
    CHECK(bank.on_commit(next,f.a,false,p)==Result::capture_active);
    CHECK(bank.advance(next)==Result::graph_live);
    herd::vmm::VmmKvPlane denied;
    CHECK(!denied.reserve(1,chunk,0,f.stream));
    CHECK(!unmapped.ensure_mapped(0,1,f.stream));
    CHECK(plane.punch_hole(0,1,f.stream,true)==0 && plane.is_range_mapped(0,1));
    CHECK(bank.attend(f.visit,f.a,false,1)==Result::ok);
    cudaGraph_t graph{}; cudaGraphExec_t exec{};
    CHECK(cudaStreamEndCapture(f.stream,&graph)==cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess);
    CHECK(cudaMemsetAsync(f.out.p,0,Fixture::D*sizeof(float),f.stream)==cudaSuccess);
    CHECK(cudaGraphLaunch(exec,f.stream)==cudaSuccess);
    CHECK(bank.on_reset()==Result::graph_live);
    CHECK(cudaGraphExecDestroy(exec)==cudaSuccess); CHECK(cudaGraphDestroy(graph)==cudaSuccess);
    CHECK(bank.retire_graph(1)==Result::ok);
    CHECK(std::abs(f.out.first()-expected)<2e-6);
    // Advance into a live tail while sealed source rows remain destroyed.
    next.commit_epoch.committed=130;
    CHECK(bank.advance(next)==Result::ok);
    CHECK(bank.advance(f.visit)==Result::stale);
    f.a.first_position=129;
    CHECK(bank.attend(next,f.a,false)==Result::ok); f.sync();
    CHECK(std::abs(f.out.first()-oracle(129))<2e-6);
    f.a.first_position=128;
    ++next.commit_epoch.revision;
    next.commit_epoch.committed=127;
    CHECK(bank.on_rollback(next,127)==Result::ok);
    CHECK(bank.attend(f.visit,f.a,false)==Result::stale);
    CHECK(bank.attend(next,f.a,false)==Result::stale);
    f.k.put(f.bk); f.v.put(f.bv); // Owner restores the native prefix first.
    f.a.first_position=126;
    CHECK(bank.on_commit(next,f.a,false,p)==Result::ok);
    CHECK(bank.attend(next,f.a,false)==Result::ok); f.sync();
    CHECK(std::abs(f.out.first()-oracle(127))<2e-6);
    f.a.first_position=128;
    ++next.commit_epoch.revision; next.commit_epoch.committed=f.visit.commit_epoch.committed;
    CHECK(bank.load(next,snapshot,f.a,false)==Result::ok);
    auto dest=next; ++dest.sequence.sequence_generation;
    dest.commit_epoch.revision=1; // Destination revision history is independent.
    CHECK(copy.copy_seq(dest,bank,next,f.a,false)==Result::ok);
    auto changed=next; ++changed.image[0]; ++changed.commit_epoch.revision;
    CHECK(bank.on_image_change(changed)==Result::ok);
    CHECK(bank.load(changed,snapshot,f.a,false)==Result::stale);
    CHECK(bank.attend(next,f.a,false)==Result::stale);
    for (auto& x : f.bv) x *= 2;
    f.v.put(f.bv);
    CHECK(bank.on_commit(changed,f.a,false,p)==Result::ok);
    CHECK(bank.attend(changed,f.a,false)==Result::ok); f.sync();
    CHECK(std::abs(f.out.first()-2*expected)<4e-6);
    for (auto& x : f.bv) x *= 0.5f;
    f.v.put(f.bv); // The copy has its own sealed rows but borrows the live tail.
    CHECK(copy.attend(dest,f.a,false)==Result::ok); f.sync();
    CHECK(std::abs(f.out.first()-expected)<2e-6);
    CHECK(copy.on_reset()==Result::ok); CHECK(copy.attend(dest,f.a,false)==Result::stale);

    herd::vmm::VmmKvPlane native_k, native_v;
    constexpr size_t width = Fixture::D*sizeof(float);
    CHECK(native_k.reserve(Fixture::n,width,0,f.stream));
    CHECK(native_v.reserve(Fixture::n,width,0,f.stream));
    CHECK(native_k.ensure_mapped(0,Fixture::n,f.stream));
    CHECK(native_v.ensure_mapped(0,Fixture::n,f.stream));
    CHECK(cudaMemcpyAsync(native_k.data(),f.bk.data(),Fixture::n*width,cudaMemcpyHostToDevice,f.stream)==cudaSuccess);
    CHECK(cudaMemcpyAsync(native_v.data(),f.bv.data(),Fixture::n*width,cudaMemcpyHostToDevice,f.stream)==cudaSuccess);
    f.a.k=static_cast<const float*>(native_k.data()); f.a.v=static_cast<const float*>(native_v.data());
    ++changed.commit_epoch.revision; changed.commit_epoch.committed=Fixture::n;
    CHECK(bank.on_commit(changed,f.a,false,p)==Result::ok);
    CHECK(bank.acquire_graph(2)==Result::ok);
    size_t bytes;
    CHECK(bank.punch_native(changed,native_k,native_v,bytes)==Result::graph_live && bytes==0);
    CHECK(bank.retire_graph(2)==Result::ok);
    CHECK(bank.punch_native(changed,native_k,native_v,bytes)==Result::ok && bytes==2*chunk);
    CHECK(!native_k.is_range_mapped(0,1) && !native_v.is_range_mapped(0,1));
    CHECK(bank.attend(changed,f.a,false)==Result::ok); f.sync();
    CHECK(std::abs(f.out.first()-oracle(Fixture::n))<2e-6);
    CHECK(bank.on_reset()==Result::ok);
}
