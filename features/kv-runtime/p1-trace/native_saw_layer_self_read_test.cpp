#include "native_saw_capture.hpp"

#include <cstdlib>
#include <iostream>

using namespace herd::kv;
using namespace herd::kv::p1;
namespace g=herd::kv::long_g64;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n'; std::abort(); } } while (false)

int main() {
    int engine{},stream{},foreign_stream{};
    NativeCaptureOwner owner{&engine,&stream,0}, foreign{&engine,&foreign_stream,0};
    constexpr SeqKey seq{1,3,0};
    NativeSawCapture capture(owner,seq,5);
    std::array<float,2*NativeSawCapture::width> keys{},values{};
    const auto write=[&](int layer,std::uint64_t first) {
        return capture.capture({owner,seq,layer,{first,2},keys.data(),values.data(),
            NativeSawCapture::width,keys.size(),values.size()},[](const auto&) noexcept {
                return NativeShadowEncodeReceipt{Status::ok,true};
            });
    };
    CHECK(capture.begin(0,2)==Status::ok);
    for (int layer=3;layer<=39;layer+=4) CHECK(write(layer,0)==Status::ok);
    CHECK(capture.publish({owner,seq,2,true})==Status::ok);
    const auto before=capture.ledger().epoch();
    std::optional<g::Layout> layout,wrong_layout;
    std::optional<g::TiledRead> reader;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    CHECK(g::Layout::make(8192,SIZE_MAX,wrong_layout)==Status::ok);
    CHECK(g::TiledRead::make(2,SIZE_MAX,reader)==Status::ok);
    const auto start=[&](NativeCaptureOwner actual,int layer,
                         std::optional<NativeSawCapture::LayerSelfRead>& out) {
        return capture.prepare_layer_self_read(actual,seq,before,*layout,layer,out);
    };
    std::optional<NativeSawCapture::LayerSelfRead> early,late,renewed;
    std::optional<g::TiledRead::PreparedView> global;
    CHECK(capture.begin(2,2)==Status::ok);
    CHECK(start(owner,3,early)==Status::unvalidated && !early);
    CHECK(write(3,2)==Status::ok);
    CHECK(start(owner,3,early)==Status::ok && early);
    CHECK(start(owner,7,late)==Status::unvalidated && !late);
    CHECK(start(foreign,3,late)==Status::stale && !late);
    CHECK(capture.prepare(global)==Status::unvalidated && !global);

    std::size_t visits=0;
    const auto reject_visit=[&](const auto&) { ++visits; return Status::invalid; };
    CHECK(capture.visit_layer_self_read(owner,*wrong_layout,*reader,*early,3,0,2,reject_visit)==Status::stale);
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*early,7,0,2,reject_visit)==Status::stale);
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*early,3,0,1,reject_visit)==Status::limit);
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*early,3,0,4,reject_visit)==Status::limit);
    CHECK(visits==0);
    for (unsigned qhead:{0u,8u}) {
        visits=0;
        CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*early,3,qhead,2,[&](const auto& tile) {
            CHECK(tile.layer==3 && tile.kv_head==qhead/8 && tile.rows.first==2*visits);
            CHECK(tile.rows.count==(visits?1u:2u));
            ++visits;
            return Status::ok;
        })==Status::ok && visits==2);
    }
    CHECK(capture.ledger().epoch()==before);
    CHECK(capture.publish({owner,seq,4,true})==Status::unvalidated);
    CHECK(capture.begin(2,2)==Status::ok);
    CHECK(write(3,2)==Status::ok);
    CHECK(start(owner,3,renewed)==Status::ok);
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*early,3,0,2,reject_visit)==Status::stale);
    CHECK(write(7,2)==Status::ok);
    CHECK(start(owner,7,late)==Status::ok);
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*renewed,3,0,2,reject_visit)==Status::stale);
    for (int layer=11;layer<=39;layer+=4) CHECK(write(layer,2)==Status::ok);
    CHECK(capture.prepare(global)==Status::ok && global);
    CHECK(capture.publish({owner,seq,4,true})==Status::ok);
    CHECK(capture.ledger().epoch()==(Epoch{5,before.revision+1,4}));
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*late,7,0,2,reject_visit)==Status::stale);

    // A transition during the first of two tiles cannot let the second
    // become visible, even if the current epoch's committed row is unchanged.
    CHECK(capture.begin(4,2)==Status::ok);
    CHECK(write(3,4)==Status::ok);
    CHECK(capture.prepare_layer_self_read(owner,seq,capture.ledger().epoch(),*layout,3,late)==Status::ok);
    visits=0;
    CHECK(capture.visit_layer_self_read(owner,*layout,*reader,*late,3,8,5,[&](const auto&) {
        ++visits;
        return capture.cancel(true);
    })==Status::stale && visits==1);
    std::cout<<"SAW_LAYER_SELF_READ_COMBINATION_PASS\n";
}
