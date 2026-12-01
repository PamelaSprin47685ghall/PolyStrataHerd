#include "p19_canonical_finish.hpp"
#include <cstdlib>
#include <iostream>

namespace p=herd::leapquant::sage::probe::p19_canonical_finish;
using D=p::Decision;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

int main() {
    constexpr p::Scope scope{1,2,1024,4096,4,0,0,19,1};
    static_assert(!p::Gate::external_access());
    {
        p::Gate gate(scope,true);
        CHECK(gate.choose_stock(scope)==D::stock_once);
        CHECK(gate.stock_returned(scope,true)==D::continue_native);
        CHECK(!gate.private_inspect());
        CHECK(gate.finish(scope,20,true,true)==D::accepted && gate.private_inspect());
    }
    for (unsigned mask=0;mask<8;++mask) {
        p::Gate gate(scope,true);
        CHECK(gate.begin_candidate(scope)==D::enqueue_candidate);
        const auto d=gate.authorize_write({scope,21,22,(mask&1u)!=0,(mask&2u)!=0,(mask&4u)!=0});
        if (mask!=7) {
            CHECK(d==D::fail_stop);
            CHECK(gate.choose_stock(scope)==D::fail_stop);
            CHECK(!gate.private_inspect());
        } else {
            CHECK(d==D::enqueue_canonical);
            CHECK(gate.retire_write({scope,23,true})==D::continue_native);
            CHECK(!gate.private_inspect());
            CHECK(gate.finish(scope,20,true,true)==D::accepted && gate.private_inspect());
        }
    }
    for (unsigned stage=0;stage<3;++stage) {
        p::Gate gate(scope,true);
        CHECK(gate.begin_candidate(scope)==D::enqueue_candidate);
        if (stage>0) CHECK(gate.authorize_write({scope,21,22,true,true,true})==D::enqueue_canonical);
        if (stage==2) CHECK(gate.retire_write({scope,23,true})==D::continue_native);
        CHECK(gate.io_unknown()==D::fail_stop);
        CHECK(gate.choose_stock(scope)==D::fail_stop && !gate.private_inspect());
    }
    {
        p::Gate gate(scope,true);
        CHECK(gate.begin_candidate(scope)==D::enqueue_candidate);
        CHECK(gate.authorize_write({scope,21,22,true,true,true})==D::enqueue_canonical);
        CHECK(gate.retire_write({scope,22,true})==D::fail_stop); // terminal != commit
    }
    {
        p::Gate gate(scope,true);
        CHECK(gate.choose_stock(scope)==D::stock_once);
        CHECK(gate.choose_stock(scope)==D::fail_stop); // no duplicate original
    }
    {
        p::Gate gate(scope,false);
        CHECK(gate.begin_candidate(scope)==D::fail_stop);
    }
    {
        p::Gate gate(scope,true);
        CHECK(gate.choose_stock(scope)==D::stock_once);
        CHECK(gate.stock_returned(scope,true)==D::continue_native);
        CHECK(gate.finish(scope,20,true,false)==D::fail_stop); // external reader breach
    }
    std::cout << "LEAP_P19_CANONICAL_FINISH_PASS candidate_cases=8 failures_after_enqueue=3\n";
}
