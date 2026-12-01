// Closes a drift-budget question, not another Window restore/codec test.
#include "leapquant/window.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace lp=herd::leapquant;
void check(bool ok,const char* reason) {if(!ok) throw std::logic_error(reason);}
double norm(const lp::Vector& a) {
    double r=0;
    for(auto x:a)r=std::hypot(r,x);
    return r;
}
double error(const lp::Vector& a,const lp::Vector& b) {
    check(a.size()==b.size(),"extent");
    double r=0;
    for(std::size_t i=0;i<a.size();++i)r=std::hypot(r,a[i]-b[i]);
    return r;
}

int main() try {
    const lp::Matrix start(5,4,{.1,-.6,.9,3.1, 2.7,.5,-1.2,-3.5, 0,1.4,-.7,2.7,
                               -1.6,2.3,.11,-.23, 2.9,-.8,-3.1,4.2});
    const std::array<lp::StepInput,4> input{{
        {.99,.3,{.3,-.2,.1,.4,-.1},{.5,1,-.4,.6},{.3,.05,.1,-.1,.6}},
        {.92,.7,{.2,.2,.4,-.1,.3},{1.5,0,.25,-.75},{-.2,.4,.1,.6,.2}},
        {1.0,.8,{0,0,0,0,0},{-.1,1.6,.5,2},{.8,-.1,.5,-.2,.1}},
        {.94,.3,{-.4,.2,0,-.2,.4},{.4,.1,-1,1.3},{-.2,.1,-.4,0,.9}},
    }};
    lp::Window compressed(start,{2,2,true},19);
    auto native=start;
    auto previous=compressed.materialize();
    const double initial=error(previous.values(),native.values());
    double budget=initial;
    std::array<double,2> reinject{};
    unsigned boundaries=0;
    constexpr double round=1e-11;
    check(initial>round,"fixture needs nontrivial initial rank-two residual");
    for(std::size_t i=0;i<input.size();++i){
        const auto& t=input[i];
        const auto baseline=lp::dense_step(native,t);
        const auto predicted=lp::dense_step(previous,t);
        const auto observed=compressed.advance(t);
        check(error(observed,predicted.output)<=round,"readout is not the pre-compression value");
        check(error(observed,baseline.output)<=t.alpha*budget*norm(t.query)+round,
            "readout exceeded prior state bound");
        const auto state=compressed.materialize();
        const double old=error(previous.values(),native.values());
        const double actual=error(state.values(),baseline.state.values());
        const double injection=error(state.values(),predicted.state.values());
        const bool boundary=(i+1)%2==0;
        check(compressed.boundary_position()==19+((i+1)/2)*2,"unexpected retained boundary");
        if(boundary){
            check(compressed.journal().empty() && injection>round,"fresh nontrivial boundary residual required");
            reinject[boundaries++]=injection;
        } else check(injection<=round,"no compression injection inside a window");
        budget=t.alpha*budget+(boundary ? injection : 0);
        check(actual<=budget+round,"joint repeated-restoration error exceeded budget");
        if(i==2)check(std::abs(actual-old)<=round && old>round,
            "unit decay/zero key must not imply drift disappears");
        previous=state;
        native=baseline.state;
    }
    check(boundaries==2,"wrong boundary count");
    std::cout<<std::setprecision(10)<<"LEAP_TWO_WINDOW_DRIFT_PASS initial="<<initial
             <<" injection1="<<reinject[0]<<" injection2="<<reinject[1]
             <<" final="<<error(previous.values(),native.values())<<" bound="<<budget<<'\n';
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
