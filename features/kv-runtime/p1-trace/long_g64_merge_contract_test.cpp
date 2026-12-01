#include "long_g64_key_order_fixture.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace g = herd::kv::long_g64;
namespace f = g::key_order_fixture;
namespace k = herd::kv;
using k::Status;
#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while (false)

struct Summary {
    double m = -std::numeric_limits<double>::infinity();
    double mass = 0;
    std::array<double,g::Layout::channels> weighted{};
};
static Summary merge(const Summary& a,const Summary& b) {
    if (!a.mass) return b;
    if (!b.mass) return a;
    Summary out;
    out.m=std::max(a.m,b.m);
    const double x=std::exp(a.m-out.m), y=std::exp(b.m-out.m);
    out.mass=a.mass*x+b.mass*y;
    for (std::size_t c=0;c<out.weighted.size();++c)
        out.weighted[c]=a.weighted[c]*x+b.weighted[c]*y;
    return out;
}

static void partition_and_order() {
    auto rows=std::array<unsigned,3>{0,1,2};
    std::size_t compared=0;
    do {
        for (std::size_t h=0;h<2;++h)
            for (unsigned cut=0;cut<4;++cut) {
                Summary combined{}, tile{};
                for (unsigned i=0;i<3;++i) {
                    Summary singleton{};
                    singleton.m=f::amplitudes[h][rows[i]];
                    singleton.mass=1;
                    for (std::size_t c=0;c<singleton.weighted.size();++c)
                        singleton.weighted[c]=f::expected_value(h,rows[i],c);
                    tile=merge(tile,singleton);
                    if (i==2 || (cut & (1u << i))) {
                        combined=merge(combined,tile);
                        tile={};
                    }
                }
                for (std::size_t c=0;c<combined.weighted.size();++c) {
                    CHECK(std::fabs(combined.weighted[c]/combined.mass -
                                    f::expected_result(h,3,c)) < 1.e-12);
                    ++compared;
                }
            }
    } while (std::next_permutation(rows.begin(),rows.end()));
    CHECK(compared==12288);
    for (std::size_t h=0;h<2;++h)
        CHECK(std::fabs(f::expected_result(h,3,0,true)-f::expected_result(h,3,0)) > 1.);
}

enum class Fault { invalid_k, invalid_v, dispatch, fence, copy, stale };
static void late_fault(bool prepared, Fault fault) {
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> plan;
    CHECK(g::Layout::make(8192,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(2,SIZE_MAX,plan)==Status::ok);
    k::SequenceLedger ledger({1,5,0},3,layout->rows());
    k::Lease initial{};
    const auto committed=prepared ? 2u : 3u;
    CHECK(ledger.reserve(ledger.epoch(),committed,initial)==Status::ok);
    CHECK(ledger.validate(initial,committed)==Status::ok);
    CHECK(ledger.commit(initial,committed)==Status::ok);
    const auto base=ledger.epoch();
    k::Lease pending{};
    CHECK(ledger.reserve(base,1,pending)==Status::ok);
    CHECK(ledger.validate(pending,1)==Status::ok);
    std::optional<g::TiledRead::PreparedView> view;
    CHECK(plan->prepare_view(ledger,pending,view)==Status::ok);

    std::size_t calls=0;
    std::vector<float> ws(plan->workspace_floats());
    g::TiledVector out{}, sentinel{};
    sentinel.fill(-795);
    out=sentinel;
    const auto load=[&](const g::ReadTile& t,float* key,float* value) {
        const auto part=calls++;
        CHECK(t.kv_head==0 && t.layer==f::layer && t.rows.first==2*part);
        CHECK(t.rows.count==(part ? 1u : 2u));
        const auto n=t.rows.count*g::Layout::channels;
        std::fill_n(key,n,0.f);
        std::fill_n(value,n,3.f);
        if (!part) return Status::ok;
        switch (fault) {
        case Fault::invalid_k:
            key[n-1]=std::numeric_limits<float>::quiet_NaN();
            break;
        case Fault::invalid_v:
            value[0]=std::numeric_limits<float>::quiet_NaN();
            break;
        case Fault::dispatch: // Private HIP error is translated before publication.
        case Fault::fence:
            return Status::poisoned;
        case Fault::copy:
            value[0]=-5; // Simulate a copy which touched workspace before failing.
            return Status::poisoned;
        case Fault::stale:
            // Benign discard is still enough to invalidate the exact lease;
            // for a committed-read test change the accepted frontier as well.
            CHECK((prepared ? ledger.discard(pending,false) : ledger.commit(pending,1))==Status::ok);
            break;
        }
        return Status::ok;
    };
    const auto actual=prepared
        ? plan->attend_prepared(*layout,ledger,*view,f::layer,0,2,f::query(),ws.data(),ws.size(),out,load)
        : plan->attend(*layout,ledger,ledger.seq(),base,f::layer,0,2,f::query(),ws.data(),ws.size(),out,load);
    const auto want=fault==Fault::stale ? Status::stale :
        (fault==Fault::invalid_k || fault==Fault::invalid_v ? Status::invalid : Status::poisoned);
    CHECK(calls==2 && actual==want && out==sentinel);
    if (fault!=Fault::stale || prepared) CHECK(ledger.epoch()==base);
    // A test-injected non-ok status is not itself a ledger write.
    CHECK(!ledger.poisoned());
}

int main() try {
    partition_and_order();
    for (const auto fault : {Fault::invalid_k,Fault::invalid_v,Fault::dispatch,
                             Fault::fence,Fault::copy,Fault::stale})
        for (const auto prepared : {false,true}) late_fault(prepared,fault);
    std::cout << "SAW_MERGE_CONTRACT_CPU PASS comparisons=12288 late_fault_cases=12\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SAW_MERGE_CONTRACT_CPU FAIL " << e.what() << '\n';
    return 1;
}
