// CPU-only admission test:
// c++ -std=c++17 -Wall -Wextra -Werror -pedantic effective_profile_test.cpp -o /tmp/p1-effective-test
#include "effective_profile.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace herd::kv::p1;

namespace {
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr,"effective profile test failed at line %d\n",line);
        std::abort();
    }
}

template<std::size_t N>
bool rejects(const std::array<const char*,N>& env) {
    try { (void)parse_expert_pin(env.data()); }
    catch (const std::runtime_error&) { return true; }
    return false;
}
}
#define CHECK(x) check((x),__LINE__)

int main() {
    constexpr int pinned=9500;
    EffectiveProfile actual{true,true,0,0,128,128,128,0,1,false,false,false,false,1,
        true,true,0,0,248320,pinned,10240,pinned,true,0,OwnerRoute::g64_native_reader};
    CHECK(effective_mismatch(actual,pinned).empty());
    CHECK(owner_profile(actual.route)=="g64-native-reader");
    CHECK(owner_profile(OwnerRoute::q8_tensor)=="q8-tensor");
    CHECK(owner_profile(OwnerRoute::native_q8)=="none");
    // Same pin and desired plan, different measured option: reject before
    // receipt emission. This covers request-vs-runtime decision, not HIP.
    actual.kv_resident=16;
    CHECK(effective_mismatch(actual,pinned)=="KV layout");
    actual.kv_resident=0;
    actual.kv_grow=false;
    CHECK(effective_mismatch(actual,pinned)=="KV layout");
    actual.kv_grow=true;
    actual.window=2;
    CHECK(effective_mismatch(actual,pinned)=="dispatch");
    actual.window=1;
    actual.draft_active=true;
    CHECK(effective_mismatch(actual,pinned)=="dispatch");
    actual.draft_active=false;
    actual.gpu_experts--;
    CHECK(effective_mismatch(actual,pinned)=="expert placement");
    actual.gpu_experts++;
    actual.experts_frozen=false;
    CHECK(effective_mismatch(actual,pinned)=="expert placement");
    actual.experts_frozen=true;
    actual.max_rows--;
    CHECK(effective_mismatch(actual,pinned)=="context/position/vocab");
    actual.max_rows++;
    actual.active_stream=false;
    CHECK(effective_mismatch(actual,pinned)=="backend/device/stream");
    actual.active_stream=true;
    CHECK(effective_mismatch(actual,pinned).empty());

    const std::array<const char*,5> pair{"PATH=/bin","HERD_MODULES=kv-p1-trace",
        "STRATA_GPU_EXPERTS=9500","HERD_KV_P1_NATIVE_FINE=1",nullptr};
    const std::array<const char*,2> legacy{"STRATA_HIP_PREFILL_FP32=2",nullptr};
    CHECK(parse_expert_pin(pair.data())==pinned);
    CHECK(parse_expert_pin(legacy.data())==0);
    for (const char* bad : {"STRATA_GPU_EXPERTS=", "STRATA_GPU_EXPERTS", "STRATA_GPU_EXPERTS=0",
                            "STRATA_GPU_EXPERTS=09400","STRATA_GPU_EXPERTS=10241",
                            "STRATA_GPU_EXPERTS=+1","STRATA_GPU_EXPERTS=1234567890"}) {
        CHECK(rejects(std::array<const char*,2>{bad,nullptr}));
    }
    CHECK(rejects(std::array<const char*,3>{"STRATA_GPU_EXPERTS=1","STRATA_GPU_EXPERTS=2",nullptr}));
    CHECK(rejects(std::array<const char*,3>{"STRATA_HIP_PREFILL_FP32=2","STRATA_GPU_EXPERTS=1",nullptr}));
    CHECK(rejects(std::array<const char*,3>{"STRATA_GPU_EXPERTS=1","HERD_KV_P1_SHADOW=1",nullptr}));
}
