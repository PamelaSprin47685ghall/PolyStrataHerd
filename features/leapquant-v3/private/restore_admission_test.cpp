#include "restore_admission.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace r = herd::leapquant::sage::probe::restore_admission;
using Vec = std::vector<std::uint8_t>;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while (false)

r::ByteView view(const Vec& v) { return {v.data(),v.size()}; }
void zero_checks(const r::Result& out,r::Status s) {
    REQUIRE(out.status==s && !out.accepted());
    for (auto c : {out.whole_past,out.whole_matrix,out.twin_past,out.twin_matrix})
        REQUIRE(c.compared==0 && c.mismatches==0);
}

int main() try {
    r::Pin pin{}; pin[3]=58;
    const r::Endpoint w{pin,r::Role::whole_unmodified,1,8,5,13,0,0,57};
    const r::Endpoint t{pin,r::Role::restored_twin,2,9,6,14,0,0,57};
    Vec p(r::past_bytes),m(r::matrix_bytes);
    // Finite f32 patterns; not required by the byte-only check.
    p[2]=0x80; p[3]=0x3f; m[3]=0x40;
    Vec wp=p,wm=m,tp=p,tm=m;
    const r::Request ok{w,t,view(p),view(m),
        {w,r::Completion::complete,true,{r::Plane::past,w,view(wp)},{r::Plane::matrix,w,view(wm)}},
        {t,r::Completion::complete,true,{r::Plane::past,t,view(tp)},{r::Plane::matrix,t,view(tm)}}};
    const auto good=r::audit(ok);
    REQUIRE(good.accepted() && good.whole_past.compared==r::past_bytes &&
        good.whole_matrix.compared==r::matrix_bytes && good.twin_past.compared==r::past_bytes &&
        good.twin_matrix.compared==r::matrix_bytes);
    for (auto c : {good.whole_past,good.whole_matrix,good.twin_past,good.twin_matrix})
        REQUIRE(c.mismatches==0);

    for (int bad=0;bad<11;++bad) {
        auto x=ok;
        switch (bad) {
            case 0: x.whole.completion_endpoint.role=r::Role::split; break;
            case 1: ++x.twin_readback.past.endpoint.layer; break;
            case 2: ++x.twin_readback.matrix.endpoint.stream; break;
            case 3: ++x.twin_readback.matrix.endpoint.generation; break;
            case 4: x.twin_readback.past.plane=r::Plane::matrix; break;
            case 5: x.whole.matrix.endpoint.position=19; break;
            case 6: --x.twin_readback.matrix.endpoint.recording; break;
            case 7: ++x.whole.past.endpoint.device; break;
            case 8: x.twin_readback.completion_endpoint.experiment[3]^=1; break;
            case 9: x.expected_twin.run=x.expected_whole.run; break;
            case 10: x.expected_whole.role=r::Role::split; break;
        }
        zero_checks(r::audit(x),r::Status::wrong_identity);
    }
    for (auto s : {r::Completion::unrecorded,r::Completion::pending,r::Completion::failed}) {
        auto x=ok;
        x.twin_readback.completion=s;
        zero_checks(r::audit(x),r::Status::not_completed);
        x=ok;
        x.whole.completion=s;
        zero_checks(r::audit(x),r::Status::not_completed);
    }
    auto x=ok;
    x.twin_readback.authorized_exact_boundary=false;
    zero_checks(r::audit(x),r::Status::not_completed);
    x=ok;
    --x.twin_readback.matrix.bytes.size;
    zero_checks(r::audit(x),r::Status::invalid_span);
    x=ok;
    x.twin_readback.matrix.bytes=ok.whole_matrix_pin;
    zero_checks(r::audit(x),r::Status::invalid_span);
    x=ok;
    x.twin_readback.past.bytes.data=nullptr;
    zero_checks(r::audit(x),r::Status::invalid_span);

    // Same size, role and finite data still do not prove byte identity.
    wm[3]=0x41; tm[3]=0x42; tp[2]=0x40;
    const auto altered=r::audit(ok);
    REQUIRE(altered.status==r::Status::differing_bytes && !altered.accepted());
    REQUIRE(altered.whole_matrix.compared==r::matrix_bytes && altered.whole_matrix.mismatches==1);
    REQUIRE(altered.twin_matrix.compared==r::matrix_bytes && altered.twin_matrix.mismatches==1);
    REQUIRE(altered.twin_past.compared==r::past_bytes && altered.twin_past.mismatches==1);
    REQUIRE(altered.whole_past.mismatches==0);
    std::cout << "PASS Leap p57 audited pair: identity, ordered completion, exact lengths and byte counters\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
