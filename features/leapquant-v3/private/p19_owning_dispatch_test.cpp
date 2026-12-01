#include "p19_owning_dispatch.hpp"
#include <cstdlib>
#include <iostream>
#include <thread>

namespace d=herd::leapquant::sage::probe::p19_owning_dispatch;
using V=std::vector<float>;
#define CHECK(x) do {if (!(x)) {std::cerr << __LINE__ << ": " << #x << '\n'; std::abort();}} while(false)

d::r::ByteView view(const V& v) {
    return {reinterpret_cast<const std::uint8_t*>(v.data()),v.size()*sizeof(float)};
}

int main() {
    d::r::Pin pin{}; pin[9]=1;
    const d::Key key{pin,3,7,5,0,0,19};
    V old_p(d::r::past_bytes/4,1),old_m(d::r::matrix_bytes/4,2),row(d::h::row_bytes/4,9);
    V imported_p=old_p,imported_m=old_m,observed_row=row;
    V next_p(old_p.size(),3),next_m(old_m.size(),4);
    d::Dispatch dispatch(key,old_p,old_m),other(key,old_p,old_m);
    auto old=dispatch.resolve(d::Route::ordinary,key);
    CHECK(old);
    auto a=dispatch.stage(d::Route::ordinary,old,8,next_p,next_m,row);
    auto b=dispatch.stage(d::Route::ordinary,old,9,next_p,next_m,row);
    CHECK(a && b && !dispatch.resolve(d::Route::ordinary,d::key(a.at_first_row())));
    CHECK(!other.stage(d::Route::ordinary,old,8,next_p,next_m,row));
    CHECK(!dispatch.stage(d::Route::ordinary,old,7,next_p,next_m,row));

    const auto commit=[&](d::Route route,const d::Dispatch::Draft& draft,bool accepted,
                          bool wrong_terminal=false,bool alias_terminal=false) {
        const auto p19=draft.at_import(),p20=draft.at_first_row();
        const d::h::Import imported{p19,21,d::r::Completion::complete,view(imported_p),view(imported_m)};
        const d::h::FirstRow observed{p19,p20,21,22,d::r::Completion::complete,view(observed_row)};
        const auto p=alias_terminal
            ? d::r::ByteView{reinterpret_cast<const std::uint8_t*>(p20.past.start),p20.past.bytes}
            : view(next_p);
        const d::TerminalPair terminal{p20,wrong_terminal ? 23u : 22u,p,view(next_m)};
        return dispatch.publish(route,old,draft,{key,d::key(p20),accepted},imported,observed,terminal,
                                view(old_p),view(old_m),view(row));
    };
    for (const auto route:{d::Route::load,d::Route::save,d::Route::snapshot,d::Route::speculative,
                          d::Route::batch,d::Route::captured,static_cast<d::Route>(-1)}) {
        CHECK(!dispatch.resolve(route,key));
        CHECK(!dispatch.stage(route,old,8,next_p,next_m,row));
        CHECK(commit(route,a,true)==d::Decision::unowned);
    }
    auto foreign=other.stage(d::Route::ordinary,other.resolve(d::Route::ordinary,key),8,next_p,next_m,row);
    CHECK(commit(d::Route::ordinary,foreign,true)==d::Decision::unowned);
    CHECK(commit(d::Route::ordinary,a,false)==d::Decision::failed_outer_commit);
    CHECK(commit(d::Route::ordinary,a,true,true)==d::Decision::rejected_handoff);
    CHECK(commit(d::Route::ordinary,a,true,false,true)==d::Decision::rejected_handoff);
    next_p[0]=-1;
    CHECK(commit(d::Route::ordinary,a,true)==d::Decision::rejected_handoff);
    next_p[0]=3;
    CHECK(dispatch.resolve(d::Route::ordinary,key).past()[0]==1);

    auto left=d::Decision::unowned,right=d::Decision::unowned;
    std::thread l([&]{left=commit(d::Route::ordinary,a,true);});
    std::thread r([&]{right=commit(d::Route::ordinary,b,true);});
    l.join(); r.join();
    CHECK((left==d::Decision::published && right==d::Decision::stale) ||
          (right==d::Decision::published && left==d::Decision::stale));
    const auto& winner=left==d::Decision::published ? a : b;
    auto now=dispatch.resolve(d::Route::ordinary,d::key(winner.at_first_row()));
    CHECK(now && now.past()[0]==3 && now.matrix()[0]==4 && now.row()[0]==9);
    CHECK(!dispatch.resolve(d::Route::ordinary,key) && old.past()[0]==1 && old.matrix()[0]==2);
    next_p[0]=0; next_m[0]=0; row[0]=0;
    CHECK(now.past()[0]==3 && now.matrix()[0]==4 && now.row()[0]==9);
    std::cout << "LEAP_P19_OWNING_DISPATCH_PASS routes=7 publication=1 old_loan=preserved\n";
}
