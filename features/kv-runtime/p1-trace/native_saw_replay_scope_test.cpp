#include "native_saw_replay_scope.hpp"
#include <iostream>
namespace p=herd::kv::p1;
#define CHECK(v) do { if (!(v)) {std::cerr << __LINE__ << ": " #v "\n";return 1;} } while (false)
int main() {
    int a=0,b=0,c=0;
    const void* const owner[]{&a};
    const void* const other[]{&c};
    CHECK(p::exclusive_saw_targets({&a,&b},nullptr,0));
    CHECK(!p::exclusive_saw_targets({&a,&a},nullptr,0));
    CHECK(!p::exclusive_saw_targets({&a,nullptr},nullptr,0));
    CHECK(!p::exclusive_saw_targets({&a,&b},nullptr,1));
    CHECK(!p::exclusive_saw_targets({&a,&b},owner,1));
    CHECK(!p::exclusive_saw_targets({&a,&b},other,1));

    using Phase=p::SawReplayPhase;
    p::SawReplayScope s;
    auto changed=s.prompt;
    ++changed[18];
    CHECK(!s.admit(Phase::prefill,0,changed.data(),19,false));
    CHECK(!s.admit(Phase::prefill,0,s.prompt.data(),19,true));
    CHECK(!s.admit(Phase::prefill,0,s.prompt.data(),20,false));
    CHECK(!s.admit(Phase::prefill,1,s.prompt.data(),19,false));
    CHECK(!s.admit(Phase::forced,0,s.prompt.data(),19,false));
    CHECK(s.admit(Phase::prefill,0,s.prompt.data(),19,false));
    CHECK(!s.accept(18) && s.next()==0);
    CHECK(s.accept(19) && s.next()==19);
    CHECK(!s.admit(Phase::forced,19,&s.prompt[19],1,true));
    CHECK(s.admit(Phase::prompt_last,19,&s.prompt[19],1,true));
    CHECK(s.accept(20));
    for (std::size_t i=0;i<s.forced.size();++i) {
        const auto pos=20+i;
        CHECK(s.admit(Phase::forced,pos,&s.forced[i],1,true));
        CHECK(!s.admit(Phase::forced,pos,&s.forced[i],1,false));
        CHECK(!s.accept(pos+2) && s.next()==pos);
        CHECK(s.accept(pos+1));
    }
    CHECK(!s.admit(Phase::forced,52,&s.forced[0],1,true));
    CHECK(!s.accept(53) && s.next()==52);
    std::cout << "SAW_OBSERVER_SCOPE_CPU PASS endpoint=52\n";
}
