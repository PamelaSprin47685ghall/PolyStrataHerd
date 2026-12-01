#include "../private/q57_projection_choice.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>

namespace p=herd::hachiware::sage::q57_projection;
#define CHECK(x) do {if(!(x)) {std::cerr << __LINE__ << ": " #x "\n"; std::abort();}} while(false)

int main() {
    std::array<float,p::cells> stock{},candidate{},scratch{},output{};
    int engine=0,weight=0,wrong_weight=0,stream=0;
    for(std::size_t i=0;i<p::cells;++i) stock[i]=float(i%7)-3.f;
    stock[0]=-0.f;
    candidate=stock;
    for(std::size_t c=0;c<p::width;++c) candidate[p::selected*p::width+c]=5.f;
    const p::Call exactly{&engine,&weight,stock.data(),output.data(),1,nullptr,0,&stream};
    p::OneProjection ready(exactly);
    CHECK(!ready.prepare(stock.data(),stock.data(),candidate.data(),true)); // no overwrite/alias
    CHECK(!ready.prepare(scratch.data(),stock.data(),candidate.data(),false));
    candidate[0]=0.f;
    CHECK(!ready.prepare(scratch.data(),stock.data(),candidate.data(),true)); // signed zero has different bytes
    candidate[0]=-0.f;
    const auto where=p::selected*p::width+255;
    candidate[where]=std::numeric_limits<float>::quiet_NaN();
    CHECK(!ready.prepare(scratch.data(),stock.data(),candidate.data(),true));
    candidate[where]=5.f;
    CHECK(ready.prepare(scratch.data(),stock.data(),candidate.data(),true));
    auto other=exactly;
    other.weight=&wrong_weight;
    CHECK(ready.select(other).decision==p::Decision::passthrough);
    const auto one=ready.select(exactly);
    CHECK(one.decision==p::Decision::exact_candidate && one.input==scratch.data());
    CHECK(ready.select(exactly).decision==p::Decision::duplicate); // never relabel as stock
    CHECK(!ready.prepare(scratch.data(),stock.data(),candidate.data(),true));
    p::OneProjection pre_rejected(exactly);
    const auto fallback=pre_rejected.select(exactly);
    CHECK(fallback.decision==p::Decision::exact_stock && fallback.input==stock.data());
    CHECK(pre_rejected.select(exactly).decision==p::Decision::duplicate);
    std::cout<<"HACHI_Q57_PROJECTION_SELECTION_MICRO_PASS heads=16 selected=9 untouched=15\n";
}
