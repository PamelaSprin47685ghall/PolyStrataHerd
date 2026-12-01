#include "native_saw_capture.hpp"
#include <iostream>
#include <vector>
namespace p=herd::kv::p1;
namespace g=herd::kv::long_g64;
namespace k=herd::kv;
using k::Status;
#define CHECK(v) do { if (!(v)) {std::cerr << __LINE__ << ": " #v "\n";return 1;} } while (false)

int main() {
    int engine=0,stream=0,other_engine=0;
    const p::NativeCaptureOwner owner{&engine,&stream,0};
    const k::SeqKey seq{1,3,0};
    std::array<float,2*p::NativeSawCapture::width> keys{},values{};
    p::NativeSawCapture run(owner,seq,1);
    unsigned writes=0;
    const auto encode=[&](const p::NativeF32Capture&) noexcept {
        ++writes;
        return p::NativeShadowEncodeReceipt{Status::ok,true};
    };
    const auto frame=[&](int layer) {
        return p::NativeF32Capture{owner,seq,layer,{0,2},keys.data(),values.data(),
                                   p::NativeSawCapture::width,keys.size(),values.size()};
    };
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(run.begin(0,129)==Status::limit);
    CHECK(run.begin(0,2)==Status::ok);
    CHECK(run.begin(0,2)==Status::busy);
    auto bad=frame(3);
    bad.owner.engine=&other_engine;
    CHECK(run.capture(bad,encode)==Status::stale && writes==0);
    CHECK(run.prepare(view)==Status::stale);
    CHECK(run.begin(0,2)==Status::ok);
    bad=frame(3);
    ++bad.token_stride_floats;
    CHECK(run.capture(bad,encode)==Status::invalid && writes==0);
    CHECK(run.begin(0,2)==Status::ok);
    bad=frame(3);
    bad.projected_value=bad.post_rope_key;
    CHECK(run.capture(bad,encode)==Status::invalid && writes==0);
    CHECK(run.begin(0,2)==Status::ok);
    CHECK(run.capture(frame(7),encode)==Status::invalid && writes==0);
    CHECK(run.begin(0,2)==Status::ok);
    CHECK(run.capture(frame(3),encode)==Status::ok && writes==1);
    CHECK(run.prepare(view)==Status::unvalidated);
    CHECK(run.publish({owner,seq,2,true})==Status::unvalidated && run.ledger().epoch().committed==0);

    CHECK(run.begin(0,2)==Status::ok);
    for (int layer=3;layer<39;layer+=4) CHECK(run.capture(frame(layer),encode)==Status::ok);
    CHECK(run.prepare(view)==Status::unvalidated);
    CHECK(run.capture(frame(39),encode)==Status::ok);
    CHECK(run.prepare(view)==Status::ok && view && run.ledger().epoch().committed==0);
    CHECK(run.publish({owner,seq,1,true})==Status::stale && run.ledger().epoch().committed==0);
    CHECK(run.begin(0,2)==Status::ok);
    for (int layer=3;layer<40;layer+=4) CHECK(run.capture(frame(layer),encode)==Status::ok);

    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> read;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(1,SIZE_MAX,read)==Status::ok);
    std::vector<float> ws(read->workspace_floats());
    g::TiledVector q{},output{};
    unsigned loads=0;
    const auto load=[&](const g::ReadTile& tile,float* key,float* val) {
        ++loads;
        if (tile.rows.count!=1 || tile.rows.first>=2 || tile.kv_head!=1) return Status::invalid;
        std::fill_n(key,g::Layout::channels,0.f);
        std::fill_n(val,g::Layout::channels,tile.rows.first ? 5.f : 1.f);
        return Status::ok;
    };
    CHECK(read->attend_prepared(*layout,run.ledger(),*view,39,8,1,q,ws.data(),ws.size(),output,load)==Status::stale);
    CHECK(run.prepare(view)==Status::ok);
    CHECK(read->attend(*layout,run.ledger(),seq,run.ledger().epoch(),39,8,1,q,ws.data(),ws.size(),output,load)==Status::limit);
    CHECK(loads==0);
    CHECK(read->attend_prepared(*layout,run.ledger(),*view,39,8,1,q,ws.data(),ws.size(),output,load)==Status::ok);
    CHECK(output[0]==3.f && loads==2);
    CHECK(run.publish({owner,seq,2,true})==Status::ok && run.ledger().epoch().committed==2);
    CHECK(read->attend_prepared(*layout,run.ledger(),*view,39,8,1,q,ws.data(),ws.size(),output,load)==Status::stale);

    p::NativeSawCapture poisoned(owner,seq,1);
    CHECK(poisoned.begin(0,2)==Status::ok);
    CHECK(poisoned.capture(frame(3),[](const auto&) noexcept {
        return p::NativeShadowEncodeReceipt{Status::invalid,false};
    })==Status::poisoned);
    CHECK(poisoned.ledger().poisoned() && poisoned.ledger().epoch().committed==0);
    CHECK(poisoned.begin(0,2)==Status::poisoned);
    p::NativeSawCapture no_native_fence(owner,seq,1);
    CHECK(no_native_fence.begin(0,2)==Status::ok);
    for (int layer=3;layer<40;layer+=4)
        CHECK(no_native_fence.capture(frame(layer),encode)==Status::ok);
    CHECK(no_native_fence.publish({owner,seq,2,false})==Status::poisoned);
    CHECK(no_native_fence.ledger().poisoned() && no_native_fence.ledger().epoch().committed==0);
    p::NativeSawCapture other_fence(owner,seq,1);
    CHECK(other_fence.begin(0,2)==Status::ok);
    const p::NativeCaptureOwner different{&other_engine,&stream,0};
    CHECK(other_fence.publish({different,seq,2,true})==Status::poisoned);
    CHECK(other_fence.ledger().poisoned() && other_fence.ledger().epoch().committed==0);
    std::cout << "SAW_NATIVE_CAPTURE_CPU PASS\n";
}
