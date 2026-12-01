#include "native_saw_q51_source_coverage.hpp"
#include <cstdlib>
#include <iostream>

using namespace herd::kv;
using namespace herd::kv::p1;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

namespace {
int engine,stream,other_stream;
const NativeCaptureOwner owner{&engine,&stream,0};
constexpr SeqKey seq{1,2,0};
constexpr auto width=Q51SourceCoverage::channels;
using Rows=std::array<float,19*width>;

Q51SourceCoverage::Span span(std::uint64_t at,std::size_t n,Rows& k,Rows& v) {
    for (std::size_t i=0;i<n*width;++i) {
        k[i]=static_cast<float>(at*width+i);
        v[i]=-k[i];
    }
    return {owner,seq,39,1,{at,n},{k.data(),n*width},{v.data(),n*width}};
}

void complete_then_check() {
    Q51SourceCoverage book(owner,seq,7);
    Rows k{},v{};
    std::uint64_t at=0,rev=0;
    while (at<52) {
        const auto n=at ? 1u : 19u;
        CHECK(!book.ready(owner,seq,{7,rev,at}));
        auto sample=span(at,n,k,v);
        CHECK(book.append(sample,{owner,seq,at+n,true},{7,rev+1,at+n},true)==Status::ok);
        at+=n;
        ++rev;
    }
    CHECK(rev==34);
    const Epoch end{7,rev,52};
    CHECK(!book.ready(owner,seq,{8,rev,52}));
    CHECK(!book.ready(owner,{1,3,0},end));
    CHECK(!book.ready({&engine,&other_stream,0},seq,end));
    auto ready=book.ready(owner,seq,end);
    CHECK(ready && ready->seq==seq && ready->epoch==end);
    for (std::size_t i=0;i<ready->k.size();++i) {
        CHECK(ready->k[i]==static_cast<float>(i));
        CHECK(ready->v[i]==-static_cast<float>(i));
    }
    CHECK(book.append(span(0,19,k,v),{owner,seq,19,true},{7,1,19},true)==Status::limit);
    CHECK(book.ready(owner,seq,end));
}

void completion_cross() {
    for (bool native_ok:{false,true}) for (bool copy_ok:{false,true}) {
        Q51SourceCoverage book(owner,seq,7);
        Rows k{},v{};
        auto first=span(0,19,k,v);
        const auto got=book.append(first,{owner,seq,19,native_ok},{7,1,19},copy_ok);
        CHECK(got==(native_ok && copy_ok ? Status::ok : Status::poisoned));
        if (!(native_ok && copy_ok))
            CHECK(book.append(first,{owner,seq,19,true},{7,1,19},true)==Status::poisoned);
    }
}

void late_faults() {
    for (unsigned fault=0;fault<7;++fault) {
        Q51SourceCoverage book(owner,seq,7);
        Rows k{},v{};
        CHECK(book.append(span(0,19,k,v),{owner,seq,19,true},{7,1,19},true)==Status::ok);
        auto next=span(19,1,k,v);
        auto native=NativeAcceptedEndpoint{owner,seq,20,true};
        Epoch epoch{7,2,20};
        auto expected=Status::stale;
        switch (fault) {
        case 0: next.range.first=18; break;
        case 1: next.range.first=20; break;
        case 2: native.owner.stream=&other_stream; break;
        case 3: epoch.revision=1; break;
        case 4: next.v=next.k; expected=Status::invalid; break;
        case 5: k[width-1]=std::numeric_limits<float>::quiet_NaN(); expected=Status::invalid; break;
        case 6: next.v=next.v.first(width-1); expected=Status::invalid; break;
        }
        CHECK(book.append(next,native,epoch,true)==expected);
        CHECK(book.append(span(19,1,k,v),{owner,seq,20,true},{7,2,20},true)==Status::poisoned);
        CHECK(!book.ready(owner,seq,{7,34,52}));
    }
}
}

int main() {
    complete_then_check();
    completion_cross();
    late_faults();
    std::cout << "SAW_Q51_SOURCE_COVERAGE_PASS cases=12\n";
}
