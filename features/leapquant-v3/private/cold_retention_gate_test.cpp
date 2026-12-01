#include "cold_retention_gate.hpp"
#include <cstdlib>
#include <iostream>

namespace c=herd::leapquant::sage::probe::cold_retention;
using S=c::Status;
#define CHECK(x) do {if(!(x)){std::cerr<<__LINE__<<": "<<#x<<'\n';std::abort();}} while(false)

int main() {
    c::Pin model{},digest{}; model[0]=42; digest[0]=19;
    c::Key first{model,1,1,0,19};
    const c::Seal good{first,digest,11,2,2,0,true,true,true,true};
    std::vector<std::uint8_t> data(c::archive_bytes,7);
    c::Gate g(first);
    c::Borrow a{},b{};
    CHECK(g.borrow(first,a)==S::ok && g.borrow(first,b)==S::ok && a.serial!=b.serial);
    auto bad=good; bad.journal=1;
    CHECK(g.seal(bad,data)==S::unsupported);
    bad=good; bad.window=4;
    CHECK(g.seal(bad,data)==S::unsupported);
    CHECK(g.seal(good,data)==S::ok && g.retained_archive_bytes()==c::archive_bytes);
    CHECK(g.borrow(first,b)==S::busy && !g.archive() && g.cold_bytes_advertisable()==0);
    CHECK(g.permit_release()==S::busy && g.retire(a,true)==S::ok &&
          g.retire(a,true)==S::stale && g.permit_release()==S::busy);
    CHECK(g.retire(b,true)==S::ok && g.permit_release()==S::ok && !g.archive());
    CHECK(g.release_complete(true)==S::ok && g.cold_bytes_advertisable()==c::archive_bytes);
    auto old=g.archive(); data[0]=99;
    CHECK(old && old->bytes[0]==7);
    auto restored=first; ++restored.generation;
    CHECK(g.start_restore(first)==S::stale && g.start_restore(restored)==S::ok &&
          g.cold_bytes_advertisable()==0 && g.borrow(restored,b)==S::busy);
    CHECK(g.finish_restore({restored,digest,12,true,true,true,true})==S::ok);
    CHECK(g.borrow(first,a)==S::stale && g.retire(a,true)==S::stale);
    auto next=restored; next.position+=2;
    CHECK(g.borrow(restored,b)==S::ok && g.advance_boundary(next,13,true)==S::busy);
    CHECK(g.retire(b,true)==S::ok && g.advance_boundary(next,13,true)==S::ok);
    auto fresh=good; fresh.accepted=next; fresh.digest[0]=21; fresh.recording=14;
    CHECK(g.seal(fresh,data)==S::busy && old->key==first && old->bytes[0]==7);
    old.reset();
    CHECK(g.seal(fresh,data)==S::ok && g.retained_archive_bytes()==c::archive_bytes);

    // An unresolved old reader or a failed dense release cannot be
    // converted into retention credit or a restorable successful artifact.
    for (bool pending_reader:{false,true}) {
        c::Gate fail(first);
        c::Borrow outstanding{};
        if (pending_reader) CHECK(fail.borrow(first,outstanding)==S::ok);
        CHECK(fail.seal(good,data)==S::ok);
        if (pending_reader) CHECK(fail.retire(outstanding,false)==S::poisoned);
        else CHECK(fail.permit_release()==S::ok && fail.release_complete(false)==S::poisoned);
        CHECK(!fail.archive() && !fail.cold_bytes_advertisable() && fail.start_restore(restored)==S::poisoned);
    }
    static_assert(c::archive_bytes==786944 && c::dense_bytes==2195456);
    std::cout<<"LEAP_COLD_RETENTION_PASS bytes="<<c::archive_bytes
             <<" dense="<<c::dense_bytes<<" snapshot_cap=1 window=2\n";
}
