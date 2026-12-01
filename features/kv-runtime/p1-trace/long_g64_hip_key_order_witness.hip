// Optional synthetic witness; not linked into an engine or the first witness.
#include "long_g64_hip_tile.hpp"
#include "long_g64_key_order_fixture.hpp"

#include <hip/hip_runtime.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace g = herd::kv::long_g64;
namespace f = g::key_order_fixture;
namespace k = herd::kv;
using k::Status;

#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while (false)
static void hip_check(hipError_t s) {
    if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s));
}
static void retire(hipError_t s) {
    if (s != hipSuccess) {
        std::cerr << "Unverified HIP lifetime: " << hipGetErrorString(s) << std::endl;
        std::_Exit(1);
    }
}
struct Stream {
    hipStream_t ptr = nullptr;
    Stream() { hip_check(hipStreamCreateWithFlags(&ptr,hipStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { retire(hipStreamSynchronize(ptr)); retire(hipStreamDestroy(ptr)); }
};
struct Buffer {
    hipStream_t stream;
    void* ptr = nullptr;
    Buffer(const Stream& s,std::size_t bytes) : stream(s.ptr) { hip_check(hipMalloc(&ptr,bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { retire(hipStreamSynchronize(stream)); retire(hipFree(ptr)); }
};

template<class T, std::size_t N>
static void upload(const g::Layout& layout, void* arena, std::size_t head,
                   std::size_t row, g::Layout::Plane plane, const std::array<T,N>& src) {
    g::Layout::Slice s{};
    CHECK(layout.slice(f::layer,head,plane,{row,1},s) == Status::ok);
    CHECK(s.row_bytes == N*sizeof(T));
    hip_check(hipMemcpy(static_cast<std::byte*>(arena) + s.offset,src.data(),s.row_bytes,
                        hipMemcpyHostToDevice));
}

static void fill_row(const g::Layout& layout, void* arena, std::size_t head, std::size_t row) {
    using P = g::Layout::Plane;
    std::array<std::uint16_t,g::Layout::g64_scales/2> k_scales{};
    k_scales.fill(0x3c00);
    upload(layout,arena,head,row,P::key_codes,f::packed_key(head,row));
    upload(layout,arena,head,row,P::key_scales,k_scales);
    upload(layout,arena,head,row,P::value_codes,f::packed_value(head,row));
    upload(layout,arena,head,row,P::value_scales,f::packed_value_scales(head,row));
}

int main() try {
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> plan;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout) == Status::ok);
    CHECK(g::TiledRead::make(2,SIZE_MAX,plan) == Status::ok);
    g::HipTileScratch hs{};
    CHECK(g::hip_tile_scratch(2,hs) == Status::ok && hs.bytes == 5128);
    Stream stream;
    Buffer arena(stream,layout->arena_bytes()),scratch(stream,hs.bytes);
    g::HipTileLoader loader(*layout,arena.ptr,layout->arena_bytes(),scratch.ptr,
                            hs.bytes,hs.rows,stream.ptr);
    k::SequenceLedger ledger({1,8,0},1,layout->rows());
    k::Lease first{};
    CHECK(ledger.reserve(ledger.epoch(),2,first) == Status::ok);
    for (std::size_t h=0;h<2;++h)
        for (std::size_t r=0;r<2;++r) fill_row(*layout,arena.ptr,h,r);
    CHECK(ledger.validate(first,2) == Status::ok);
    CHECK(ledger.commit(first,2) == Status::ok);
    k::Lease pending{};
    CHECK(ledger.reserve(ledger.epoch(),1,pending) == Status::ok);
    for (std::size_t h=0;h<2;++h) fill_row(*layout,arena.ptr,h,2);
    CHECK(ledger.validate(pending,1) == Status::ok);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(plan->prepare_view(ledger,pending,view) == Status::ok);

    const auto q=f::query();
    g::TiledVector out{}, sentinel{};
    sentinel.fill(-189.f);
    std::vector<float> ws(plan->workspace_floats());
    std::size_t seen=0, h=0, end=0;
    bool shift_v=false;
    const auto load = [&](g::ReadTile t,float* a,float* b) {
        CHECK(t.kv_head == h && t.layer == f::layer);
        CHECK(t.rows.first == seen && t.rows.count && t.rows.count <= 2);
        seen += t.rows.count;
        CHECK(seen <= end);
        if (shift_v && t.rows.first == 2) {
            // Shift V to a real prior row inside the arena, leaving K as
            // addressed. A width/bounds check alone would not catch this.
            using P = g::Layout::Plane;
            CHECK(layout->slice(f::layer,h,P::value_codes,{1,1},t.planes[2]) == Status::ok);
            CHECK(layout->slice(f::layer,h,P::value_scales,{1,1},t.planes[3]) == Status::ok);
        }
        return loader(t,a,b);
    };
    const auto ordinary = [&](std::size_t qh,std::size_t row) {
        seen=0;
        return plan->attend(*layout,ledger,ledger.seq(),ledger.epoch(),f::layer,qh,row,q,
                            ws.data(),ws.size(),out,load);
    };
    const auto prepared = [&](std::size_t qh) {
        seen=0;
        return plan->attend_prepared(*layout,ledger,*view,f::layer,qh,2,q,
                                     ws.data(),ws.size(),out,load);
    };
    const auto expected = [&] {
        for (std::size_t c=0;c<out.size();++c)
            CHECK(std::fabs(out[c]-f::expected_result(h,end,c)) <= 3.e-6);
    };
    for (const std::size_t qh : {0u,7u,8u,15u}) {
        h=qh/8;
        end=2;
        CHECK(ordinary(qh,1) == Status::ok && seen == end);
        expected();
        end=3;
        CHECK(prepared(qh) == Status::ok && seen == end);
        expected();
        out=sentinel;
        shift_v=true;
        CHECK(prepared(qh) == Status::invalid && out == sentinel && seen == end);
        shift_v=false;
    }
    CHECK(ledger.commit(pending,1) == Status::ok);
    for (const std::size_t qh : {7u,8u}) {
        h=qh/8;
        end=3;
        CHECK(ordinary(qh,2) == Status::ok && seen == end);
        expected();
        out=sentinel;
        CHECK(prepared(qh) == Status::stale && out == sentinel && seen == 0);
    }
    std::cout << "P1_SAW_LONG_NONZERO_K_HIP_WITNESS PASS rows=3 tile=2 kv_heads=2 device_scratch=5128\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "P1_SAW_LONG_NONZERO_K_HIP_WITNESS FAIL " << e.what() << '\n';
    return 1;
}
