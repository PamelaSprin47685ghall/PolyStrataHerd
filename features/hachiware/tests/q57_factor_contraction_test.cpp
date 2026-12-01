#include "../private/q57_factor_contraction.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>

namespace h=herd::hachiware;
namespace c=h::sage::q57_contract;
#define CHECK(x) do {if(!(x)) {std::cerr << __LINE__ << ": " #x "\n"; std::abort();}} while(false)

c::Output dense(const h::FactorPair& bank,const std::array<h::TokenId,c::rows>& ids,
                const c::FloatHead& query,const c::FloatHead& self_key,
                const c::FloatHead& self_value,bool incorrectly_shared_angle) {
    // Explicit D256 materialization, pair rotation, scores and weighted
    // rows, rather than the candidate's basis-side contraction.
    c::Output out{};
    std::array<long double,c::rows+1> scores{};
    for(unsigned i=0;i<c::rows;++i) {
        std::array<long double,c::width> k{};
        for(unsigned j=0;j<c::width;++j)
            k[j]=bank.keys.a.elements[i]*bank.keys.b.elements[j];
        for(unsigned p=0;p<32;++p) {
            const auto angle=(incorrectly_shared_angle ? ids.front() : ids[i])*std::pow(.5L,p);
            const auto a=k[p], b=k[p+32];
            k[p]=a*std::cos(angle)-b*std::sin(angle);
            k[p+32]=a*std::sin(angle)+b*std::cos(angle);
        }
        for(unsigned j=0;j<c::width;++j) scores[i]+=query[j]*k[j]/16;
    }
    for(unsigned j=0;j<c::width;++j)
        scores[c::rows]+=static_cast<long double>(query[j])*self_key[j]/16;
    long double total=0;
    const auto top=*std::max_element(scores.begin(),scores.end());
    for(auto& z:scores){ z=std::exp(z-top);total+=z; }
    for(unsigned j=0;j<c::width;++j) {
        for(unsigned i=0;i<c::rows;++i)
            out[j]+=scores[i]/total*(bank.values.a.elements[i]*bank.values.b.elements[j]);
        out[j]+=scores[c::rows]/total*self_value[j];
    }
    return out;
}

int main() {
    const std::array<h::TokenId,c::rows> ids{49,50,51,52,53,54,55,56};
    h::FactorPair bank{{{c::rows,1,{}},{1,c::width,{}}},
                       {{c::rows,1,{}},{1,c::width,{}}},c::width};
    for(unsigned i=0;i<c::rows;++i) {
        bank.keys.a.elements.push_back(.25*(int(i)-3));
        bank.values.a.elements.push_back(.5*(i+1));
    }
    c::FloatHead query{},self_key{},self_value{};
    for(unsigned j=0;j<c::width;++j) {
        bank.keys.b.elements.push_back(.125*(int(j%7)-3));
        bank.values.b.elements.push_back(.25*(int(j%11)-5));
        query[j]=.125f*(int(j%9)-4);
        self_key[j]=.125f*(int(j%5)-2);
        self_value[j]=.5f*(int(j%3)-1);
    }
    query[0]=20.f;  // Make the shared-angle counterexample distinguishable.
    bank.keys.b.elements[32]=2.;
    self_value[11]=9.f;
    const auto got=c::contract(bank,ids,64,.5f,query,self_key,self_value);
    CHECK(got);
    const auto want=dense(bank,ids,query,self_key,self_value,false);
    const auto wrong=dense(bank,ids,query,self_key,self_value,true);
    long double wrong_max=0;
    for(unsigned j=0;j<c::width;++j) {
        CHECK(std::abs((*got)[j]-want[j])<2.e-15L);
        wrong_max=std::max(wrong_max,std::abs(wrong[j]-want[j]));
    }
    CHECK(wrong_max>.005L);
    auto malformed=ids; malformed.back()=57; // No pending self in the fit.
    CHECK(!c::contract(bank,malformed,64,.5f,query,self_key,self_value));
    self_key[255]=std::numeric_limits<float>::quiet_NaN();
    CHECK(!c::contract(bank,ids,64,.5f,query,self_key,self_value));
    std::cout<<"HACHI_Q57_DIRECT_FACTOR_CONTRACTION_PASS rank=1 rows=8+1\n";
}
