#include "p19_restore_handoff.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>

namespace h=herd::leapquant::sage::probe::p19_restore_handoff;
namespace r=h::r;
using Bytes=std::vector<std::uint8_t>;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " << #x << '\n'; std::abort(); } } while (false)

r::ByteView view(const Bytes& x) {return {x.data(),x.size()};}

int main() {
    r::Pin pin{}; pin[4]=1;
    const h::State old{pin,1,3,7,0,0,19,{0x1000000,r::past_bytes},{0x2000000,r::matrix_bytes}};
    const h::State draft{pin,1,4,7,0,0,19,{0x3000000,r::past_bytes},{0x4000000,r::matrix_bytes}};
    auto next=draft; ++next.frontier;
    Bytes ref_p(r::past_bytes,1),ref_m(r::matrix_bytes,2),ref_row(h::row_bytes,3);
    Bytes copied_p=ref_p,copied_m=ref_m,copied_row=ref_row;
    const h::Import imported{draft,11,r::Completion::complete,view(copied_p),view(copied_m)};
    const h::FirstRow row{draft,next,11,12,r::Completion::complete,view(copied_row)};
    const auto audit=[&](h::State candidate,h::State active,h::Import readback,h::FirstRow output) {
        return h::audit(old,candidate,active,readback,output,view(ref_p),view(ref_m),view(ref_row));
    };
    for (unsigned flags=0;flags<8;++flags) {
        auto a=imported; auto b=row; auto active=old;
        if (flags&1) a.completion=r::Completion::pending;
        if (flags&2) b.completion=r::Completion::failed;
        if (flags&4) ++active.generation;
        const auto expected=flags&4 ? h::Status::wrong_identity :
            flags&3 ? h::Status::not_completed : h::Status::verified;
        CHECK(audit(draft,active,a,b)==expected);
    }
    auto a=imported; auto b=row;
    b.to.frontier=21;
    CHECK(audit(draft,old,a,b)==h::Status::wrong_identity);
    b=row; b.recording=a.recording;
    CHECK(audit(draft,old,a,b)==h::Status::not_completed);
    b=row; --b.waited_import;
    CHECK(audit(draft,old,a,b)==h::Status::not_completed);
    b=row; b.output=view(ref_row);
    CHECK(audit(draft,old,a,b)==h::Status::invalid_region);
    b=row; a.past=view(ref_p);
    CHECK(audit(draft,old,a,b)==h::Status::invalid_region);
    a=imported;
    auto overlap=draft; overlap.past.start=old.matrix.start+4;
    a.at=b.from=b.to=overlap; ++b.to.frontier;
    CHECK(audit(overlap,old,a,b)==h::Status::invalid_region);
    a=imported; b=row;
    copied_p.back()^=1;
    CHECK(audit(draft,old,a,b)==h::Status::import_mismatch);
    copied_p.back()^=1; copied_m.back()^=1;
    CHECK(audit(draft,old,a,b)==h::Status::import_mismatch);
    copied_m.back()^=1; copied_row.back()^=1;
    CHECK(audit(draft,old,a,b)==h::Status::row_mismatch);
    std::cout << "LEAP_P19_HANDOFF_PASS cases=17\n";
}
