#include "native_saw_bounded_batch.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

using namespace herd::kv;
using namespace herd::kv::p1;
namespace g=herd::kv::long_g64;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n'; std::abort(); } } while (false)

int main() {
    int engine{},stream{};
    NativeCaptureOwner owner{&engine,&stream,0};
    SeqKey seq{1,7,0};
    NativeSawCapture capture(owner,seq,3);
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> reader;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(8,SIZE_MAX,reader)==Status::ok);
    constexpr auto rows=100u;
    constexpr auto cells=rows*NativeSawCapture::width;
    constexpr std::size_t gap=4096;
    auto arena=std::make_unique_for_overwrite<std::byte[]>(layout->arena_bytes()+gap);
    const auto base=reinterpret_cast<std::uintptr_t>(arena.get());
    std::vector<float> key(cells),value(cells);
    CHECK(capture.begin(0,rows)==Status::ok);
    CHECK(capture.capture({owner,seq,3,{0,rows},key.data(),value.data(),
        NativeSawCapture::width,cells,cells},[](const auto&) noexcept {
          return NativeShadowEncodeReceipt{Status::ok,true};})==Status::ok);
    std::optional<NativeSawCapture::LayerSelfRead> guard;
    CHECK(capture.prepare_layer_self_read(owner,seq,capture.ledger().epoch(),*layout,3,guard)==Status::ok);
    const auto map=[&](const auto& t,auto& m) {
        const auto offset=t.kv_head==1 && t.rows.first>=72 ? gap : 0;
        for (unsigned i=0;i<4;++i)
            m[i]={base+t.planes[i].offset+offset,base,layout->arena_bytes()+gap};
        return Status::ok;
    };
    const auto verify=[&](std::size_t q,std::initializer_list<std::size_t> sizes) {
        std::size_t seen=0,next=0;
        CHECK(visit_native_saw_batches(capture,owner,*layout,*reader,*guard,3,q,rows-1,map,
            [&](const auto& b) {
                CHECK(seen<sizes.size() && b.physical_head==q/8 && b.layer==3);
                CHECK(b.start==next && b.rows==sizes.begin()[seen] && b.tiles==(b.rows+7)/8);
                ++seen;
                next+=b.rows;
                return Status::ok;
            })==Status::ok);
        CHECK(seen==sizes.size() && next==rows);
    };
    verify(0,{64,36});
    verify(8,{64,8,28});

    // Exact allocation identity and remaining extent must be checked even
    // if the raw arithmetic looks adjacent. Bad mapping cannot consume a batch.
    auto bad_map=[&](const auto& t,auto& m) {
        CHECK(map(t,m)==Status::ok);
        m[2].allocation_bytes=m[2].origin-m[2].allocation+1;
        return Status::ok;
    };
    unsigned callbacks=0;
    CHECK(visit_native_saw_batches(capture,owner,*layout,*reader,*guard,3,0,rows-1,bad_map,
        [&](const auto&){++callbacks;return Status::ok;})==Status::invalid && callbacks==0);

    // Losing this lease inside a consume callback refuses the next batch.
    CHECK(visit_native_saw_batches(capture,owner,*layout,*reader,*guard,3,8,rows-1,map,
        [&](const auto& b){++callbacks; CHECK(b.start==0 && b.rows==64);
            return capture.cancel(true);})==Status::stale && callbacks==1);
    std::cout<<"SAW_BOUNDED_BATCH_HOST_PASS rows=100 groups=2+3\n";
}
