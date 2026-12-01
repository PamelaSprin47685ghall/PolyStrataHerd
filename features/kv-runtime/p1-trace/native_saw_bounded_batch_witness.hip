// Distinct no-model simultaneous bounded batching, physical gap and late fault.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // shared helper belongs to launcher TU
#include "native_saw_bounded_batch_hip.hpp"
#pragma clang diagnostic pop
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace p=herd::kv::p1;
namespace g=herd::kv::long_g64;
namespace dm=p::device_merge;
using herd::kv::Status;
constexpr auto d=dm::width;
constexpr unsigned total=100,tail=72,q_count=16;
#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while(false)

void check(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void retire(hipError_t e) noexcept {
    if (e!=hipSuccess) { std::fputs("SAW batch fixture retirement unknown\n",stderr); std::_Exit(1); }
}
struct Stream {
    hipStream_t value=nullptr;
    Stream(){check(hipStreamCreateWithFlags(&value,hipStreamNonBlocking));}
    ~Stream(){retire(hipStreamSynchronize(value));retire(hipStreamDestroy(value));}
};
template<class T>
struct Device final {
    Stream& stream;
    T* ptr=nullptr;
    explicit Device(Stream& s):stream(s){check(hipMalloc(&ptr,sizeof(T)));}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){retire(hipStreamSynchronize(stream.value));retire(hipFree(ptr));}
    void put(const T& host) {check(hipMemcpy(ptr,&host,sizeof(T),hipMemcpyHostToDevice));}
    T get() {
        T host{};
        check(hipMemcpy(&host,ptr,sizeof(T),hipMemcpyDeviceToHost));
        return host;
    }
};

constexpr int key_amp(unsigned h,unsigned r){return static_cast<int>((r+2*h)%7)-3;}
constexpr int value_code(unsigned h,unsigned r,unsigned c){
    return (h?17:-19)+static_cast<int>((5*r)%71)+static_cast<int>(c%11);
}
constexpr double query_amp(unsigned i){return (i%8+1)*0.5;}
double oracle(unsigned i,unsigned c) {
    // Independent direct signed Walsh-row result from the previously
    // verified grouped fixture; only the number of rows differs here.
    double wt=0,sum=0;
    for (unsigned r=0;r<total;++r) {
        const auto w=std::exp(key_amp(i/8,r)*query_amp(i)/4);
        wt+=w;
        sum+=w*value_code(i/8,r,c);
    }
    return sum/wt;
}
template<unsigned rows>
struct Page {
    std::array<std::uint8_t,rows*128> kc{};
    std::array<std::uint16_t,rows*4> ks{};
    // Preserve native interleaved pitch while use is single physical head.
    std::array<std::int8_t,rows*512> vc{};
    std::array<std::uint16_t,rows*16> vs{};
};
template<unsigned rows>
Page<rows> fixture_page(unsigned h,unsigned start) {
    Page<rows> p;
    p.ks.fill(0x3c00);
    p.vs.fill(0x7c00);
    p.vc.fill(-128); // wrong-byte/stride holes must never be consulted
    for (unsigned r=0;r<rows;++r) {
        const auto abs=start+r;
        const auto lo=static_cast<unsigned>(key_amp(h,abs))&15u;
        const auto hi=static_cast<unsigned>(h ? -key_amp(h,abs) : key_amp(h,abs))&15u;
        std::fill_n(p.kc.begin()+128*r,8,static_cast<std::uint8_t>(lo|(hi<<4)));
        for (unsigned c=0;c<d;++c) p.vc[512*r+c]=static_cast<std::int8_t>(value_code(h,abs,c));
        std::fill_n(p.vs.begin()+16*r,8,0x3c00);
    }
    return p;
}
struct PageMap {
    std::uint64_t first,limit;
    std::uintptr_t base;
    std::size_t bytes;
    std::array<std::uintptr_t,4> starts;
};
template<unsigned rows>
PageMap map_page(Device<Page<rows>>& p,unsigned first) {
    using P=Page<rows>;
    void* allocation=nullptr;
    std::size_t bytes=0;
    check(hipMemGetAddressRange(&allocation,&bytes,p.ptr));
    CHECK(allocation==p.ptr && bytes>=sizeof(P));
    const auto b=reinterpret_cast<std::uintptr_t>(allocation);
    return {first,first+rows,b,bytes,{b+offsetof(P,kc),b+offsetof(P,ks),b+offsetof(P,vc),b+offsetof(P,vs)}};
}
struct Mapper {
    PageMap left,high_before,high_after;
    static Status read(void* ctx,const g::ReadTile& t,p::SawMappedTile& dst) noexcept {
        const auto& m=*static_cast<Mapper*>(ctx);
        const auto& page=t.kv_head==0 ? m.left : t.rows.first<tail ? m.high_before : m.high_after;
        if (t.layer!=3 || t.kv_head>=2 || t.rows.first<page.first || t.rows.first>=page.limit ||
            t.rows.count>page.limit-t.rows.first)
            return Status::invalid;
        for (unsigned i=0;i<dst.size();++i)
            dst[i]={page.starts[i]+(t.rows.first-page.first)*t.planes[i].stride,page.base,page.bytes};
        return Status::ok;
    }
};

int main() try {
    using Row=std::array<float,q_count*d>;
    using Stats=std::array<dm::Summary,q_count>;
    static_assert(sizeof(Row)==q_count*d*sizeof(float));
    static_assert(sizeof(Stats)==q_count*sizeof(dm::Summary));
    Stream stream;
    int device=-1,synthetic_owner=0;
    check(hipGetDevice(&device));
    const p::NativeCaptureOwner owner{&synthetic_owner,stream.value,device};
    constexpr herd::kv::SeqKey seq{1,1,0};
    p::NativeSawCapture ledger(owner,seq,1);
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> reader;
    CHECK(g::Layout::make(g::Layout::min_rows,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(8,SIZE_MAX,reader)==Status::ok);
    Device<Page<total>> low(stream);
    Device<Page<tail>> high_a(stream);
    Device<Page<total-tail>> high_b(stream);
    Device<Row> queries(stream),staged(stream),original(stream);
    Device<Stats> summaries(stream);
    Device<p::SawBoundedDecodeScratch> scratch(stream);
    // Do not invoke host std::array member functions on device storage.
    auto* dq=reinterpret_cast<const float*>(queries.ptr);
    auto* drow=reinterpret_cast<float*>(staged.ptr);
    auto* dstate=reinterpret_cast<dm::Summary*>(summaries.ptr);
    low.put(fixture_page<total>(0,0));
    high_a.put(fixture_page<tail>(1,0));
    auto later=fixture_page<total-tail>(1,tail);
    Row q{},sentinel{};
    sentinel.fill(-911.f);
    for (unsigned i=0;i<q_count;++i) q[i*d+i/8]=static_cast<float>(query_amp(i));
    queries.put(q);original.put(sentinel);
    Mapper map{map_page(low,0),map_page(high_a,0),map_page(high_b,tail)};
    CHECK(map.left.base!=map.high_before.base && map.left.base!=map.high_after.base &&
          map.high_before.base!=map.high_after.base);
    // At least one exact physical rail is non-adjacent across the logical
    // page boundary even if a GPU allocator happened to place pages nearby.
    CHECK(map.high_before.starts[0]+tail*128!=map.high_after.starts[0] ||
          map.high_before.starts[2]+tail*512!=map.high_after.starts[2]);
    const auto cells=total*p::NativeSawCapture::width;
    std::vector<float> fake_k(cells),fake_v(cells); // typed synthetic lease evidence only
    for (bool bad:{false,true}) {
        if (bad) later.vc[(total-tail-1)*512+d-1]=-128;
        high_b.put(later);staged.put(sentinel);
        check(hipMemsetAsync(summaries.ptr,0,sizeof(Stats),stream.value));
        retire(hipStreamSynchronize(stream.value));
        CHECK(ledger.begin(0,total)==Status::ok);
        CHECK(ledger.capture({owner,seq,3,{0,total},fake_k.data(),fake_v.data(),
            p::NativeSawCapture::width,cells,cells},[](const auto&) noexcept {
              // This fixture deliberately models post-pack damage; not a
              // statement that a real encoder would attest an invalid row.
              return p::NativeShadowEncodeReceipt{Status::ok,true};
            })==Status::ok);
        std::optional<p::NativeSawCapture::LayerSelfRead> view;
        CHECK(ledger.prepare_layer_self_read(owner,seq,ledger.ledger().epoch(),*layout,3,view)==Status::ok);
        std::size_t batches=0;
        CHECK(p::enqueue_native_saw_batched_layer(ledger,owner,*layout,*reader,*view,3,total-1,
            Mapper::read,&map,dstate,dq,scratch.ptr,batches)==Status::ok);
        CHECK(batches==5);
        check(p::enqueue_native_saw_batched_normalize(dstate,total,drow,stream.value));
        retire(hipStreamSynchronize(stream.value));
        CHECK(ledger.validate_layer_self_read(owner,*layout,*view,3)==Status::ok);
        const auto states=summaries.get();
        const bool ready=std::all_of(states.begin(),states.end(),[](const auto& x) {
            return !x.error && x.next==total && x.mass>0. && std::isfinite(x.mass);
        });
        CHECK(ready==!bad && original.get()==sentinel);
        const auto exposed=ready ? staged.get() : original.get();
        if (!bad) {
            for (unsigned i=0;i<q_count;++i) for (unsigned c=0;c<d;++c) {
                const auto ref=oracle(i,c);
                CHECK(std::fabs(exposed[i*d+c]-ref)<=std::max(2.e-6,2.e-6*std::fabs(ref)));
            }
        } else {
            CHECK(exposed==sentinel);
            for (unsigned i=0;i<8;++i) CHECK(!states[i].error && states[i].next==total);
            for (unsigned i=8;i<16;++i) CHECK(states[i].error && states[i].next==96);
        }
        CHECK(2*batches+q_count==26);
        CHECK(ledger.cancel(true)==Status::ok); // completely retired private attempt
        CHECK(ledger.validate_layer_self_read(owner,*layout,*view,3)==Status::stale);
    }
    std::cout<<"SAW_BOUNDED_BATCH_DEVICE_PASS rows=100 heads=16 kv=2 batches=5 launches_per_arm=26 arms=2\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
