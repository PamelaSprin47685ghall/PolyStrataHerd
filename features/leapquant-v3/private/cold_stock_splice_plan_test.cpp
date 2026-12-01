#include "cold_stock_splice_owner.hpp"
#include <cstdlib>
#include <iostream>
namespace s=herd::leapquant::sage::probe::cold_stock_splice;
using C=s::Choice;
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';std::abort();}}while(false)
int main(){
    s::c::Key key{};key.model[0]=19;key.run=1;key.generation=1;key.position=19;
    const s::Snapshot base{s::Route::explicit_inactive,key,3,5,s::native_state_bytes,0,s::c::dense_bytes,
        true,true,true,true,true,true,true,true};
    s::Manifest p{key,3,5,{},{},{},s::native_state_bytes,s::c::archive_bytes,s::opaque_tail_bytes};
    p.dense[0]=1;p.archive[0]=2;p.opaque_tail[0]=3;
    CHECK(s::choose_capture(base,p)==C::keep_dense);
    CHECK(s::choose_capture(base,p,true)==C::one_layer_cold);
    for(auto route:{s::Route::unknown,s::Route::shared_active,s::Route::resident_pinned,s::Route::kv_rows,
                    s::Route::conversation_file,s::Route::due_inside,s::Route::speculative,s::Route::batch_or_split}){
        auto rejected=base;rejected.route=route;
        CHECK(s::choose_capture(rejected,p,true)==C::keep_dense);
        rejected.dense_present=false;
        CHECK(s::choose_capture(rejected,p,true)==C::refuse);
    }
    auto unowned=base;unowned.aliases_accounted=false;
    CHECK(s::choose_capture(unowned,p,true)==C::keep_dense);
    auto malformed=p;--malformed.tail_bytes;
    CHECK(s::choose_capture(base,malformed,true)==C::keep_dense);
    auto cold=base;cold.dense_present=false;
    auto next=key;++next.generation;
    CHECK(s::choose_restore(cold,p,key,true,true,true)==C::refuse);
    CHECK(s::choose_restore(cold,p,next,true,true)==C::refuse);
    CHECK(s::choose_restore(cold,p,next,false,true,true)==C::refuse);
    CHECK(s::choose_restore(cold,p,next,true,false,true)==C::refuse);
    CHECK(s::choose_restore(base,p,next,false,true,true)==C::keep_dense);
    CHECK(s::choose_restore(cold,p,next,true,true,true)==C::one_layer_cold);
    static_assert(s::native_state_bytes==65863680 && s::opaque_tail_bytes==63668224 &&
                  s::compact_checkpoint_bytes==64455424);
    std::cout<<"LEAP_COLD_STOCK_SPLICE_ADMISSION_PASS native="<<s::native_state_bytes
             <<" compact_plan="<<s::compact_checkpoint_bytes<<" unsupported_routes=8\n";
}
