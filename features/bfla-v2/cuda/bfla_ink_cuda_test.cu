#include "ink_oracle.cuh"
using namespace herd::bfla_ink;
int main() {
    Fixture f; Index index; Device<float> logits(2*Fixture::n), mass(2), q(256), r(2), sink(2), gate(256), out_rows(256);
    Scratch scratch{logits.p,mass.p}; Policy policy{1,0.2f,0.2f};
    CHECK(index.on_commit(f.visit)==Result::ok);
    CHECK(index.attend(f.visit,f.a,policy,scratch,f.stream)==Result::ok);
    f.sync(); const auto [out, retained]=f.oracle(true);
    CHECK(std::abs(f.out.first()-out)<2e-6); CHECK(std::abs(mass.first()-retained)<2e-6);
    const auto verify = [&](const Visit& visit, bool changed = false) {
        CHECK(index.attend(visit,f.a,policy,scratch,f.stream)==Result::ok);
        f.sync();
        std::vector<float> out(f.a.rows*128), retained(f.a.rows);
        CHECK(cudaMemcpy(out.data(),f.a.output,out.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
        CHECK(cudaMemcpy(retained.data(),mass.p,retained.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
        for (int row=0; row<f.a.rows; ++row) {
            const auto [value,fraction]=f.oracle(true,row,changed);
            CHECK(std::abs(out[row*128]-value)<2e-6);
            CHECK(std::abs(retained[row]-fraction)<2e-6);
        }
    };
    f.a.first_position=0;
    verify(f.visit);
    f.a.first_position=128;
    std::vector<float> query(256); query[0]=query[128]=1.75f; query[1]=query[129]=-0.5f;
    q.put(query); r.put({1.25f,1.25f}); sink.put({0.7f,0.7f}); gate.put(std::vector<float>(256,-0.4f));
    f.a.q=q.p; f.a.r=r.p; f.a.sink=sink.p; f.a.gate=gate.p; f.a.output=out_rows.p; f.a.rows=2;
    CHECK(cudaMemsetAsync(out_rows.p,0,256*sizeof(float),f.stream)==cudaSuccess);
    CHECK(index.attend(f.visit,f.a,policy,scratch,f.stream)==Result::invalid);
    f.sync(); CHECK(out_rows.first()==0);
    auto full=f.visit; ++full.commit_epoch.revision; ++full.commit_epoch.committed;
    CHECK(index.on_commit(full)==Result::ok);
    verify(full);
    f.a.rows=1;
    auto other=f.visit; ++other.visit_slot; Snapshot saved;
    CHECK(index.save(other,saved)==Result::stale);
    CHECK(index.on_commit(other)==Result::ok);
    auto kept=full; ++kept.commit_epoch.revision; kept.commit_epoch.committed=127;
    CHECK(index.on_rollback(kept,127)==Result::ok);
    CHECK(index.save(f.visit,saved)==Result::stale); CHECK(index.save(other,saved)==Result::ok);
    auto image=kept; ++image.image[0]; ++image.commit_epoch.revision;
    f.a.first_position=126;
    policy.block_log_margin=policy.subblock_log_margin=INFINITY;
    CHECK(index.attend(kept,f.a,policy,scratch,f.stream)==Result::ok); f.sync();
    CHECK(std::abs(out_rows.first()-f.oracle(false).first)<2e-6);
    CHECK(index.save(kept,saved)==Result::ok);
    auto foreign=kept; ++foreign.sequence.sequence_generation;
    CHECK(index.load(foreign,saved)==Result::stale);
    image.commit_epoch.committed=129;
    CHECK(index.on_image_change(image)==Result::ok);
    CHECK(index.load(image,saved)==Result::stale);
    f.a.first_position=128;
    f.images.put({{71,1},{96,1},{129,1}});
    policy={1,0.2f,0.2f};
    verify(image,true);
    index.on_reset(image.sequence); CHECK(index.save(image,saved)==Result::stale);
    CHECK(index.load(kept,saved)==Result::ok);
    f.a.head_dim=64; CHECK(index.attend(kept,f.a,policy,scratch,f.stream)==Result::bad_head_dim);
}
