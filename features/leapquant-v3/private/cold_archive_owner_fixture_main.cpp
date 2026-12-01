#include "cold_archive_file_io.hpp"
#include "cold_archive_owner.hpp"

int main(int argc,char** argv) try {
    using S=c::r::Status;
    need(argc==3,"usage: VERIFIED_P19_DENSE VERIFIED_COLD_ARCHIVE");
    const c::Subject subject{{parse("6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"),1,1,0,19},
        parse("adbf882549221eeeb2d3c51658a6306b4a29b31cc9088e6200838f64abf36f92"),
        parse("944b2e16041cf05ef1b6d2decd028cc5cd230de92916d3784b6773aa27c73b11")};
    const auto dense_pin=parse("190645fc89a5e485444697cabad2ff79665784044593ba7cd6b704eaa9450036");
    const auto frame_pin=parse("80f08209d647a5a8c5fe6cc50220a8d897c3e68d76b9f2cb9d0f761bbbce02ee");
    const auto past_pin=parse("1361c98a97d37c378827707594d0a678c911058ed6f990a2eaaeb544d9800b96");
    const auto decode_pin=parse("0e04668c3d0463671de85c8ca13a2ce24e010ca5cb5fd9d8da80222090b27908");
    c::HostOwner owner(subject,read(argv[1],c::r::dense_bytes,dense_pin),past_pin,sha);
    c::HostOwner::Reader old,refused;
    need(owner.borrow(subject.key,old)==S::ok && sha(old.bytes())==dense_pin,"initial dense loan failed");
    {
        const auto frame=read(argv[2],c::r::archive_bytes,frame_pin);
        // This fixed pin already passed the independently preserved full
        // prior serializer/readback + malformed receipt, not a new encode.
        need(owner.seal_verified(frame,frame_pin,11,true)==S::ok,"verified archive seal failed");
    }
    need(owner.evict()==S::busy && owner.dense_bytes_owned()==c::r::dense_bytes &&
        sha(old.bytes())==dense_pin && owner.borrow(subject.key,refused)==S::busy,
        "sealing dropped held dense backing or admitted a new reader");
    need(owner.retire(old)==S::ok && old.bytes().empty() && owner.evict()==S::ok &&
        owner.old_dense_reclaimed() && owner.dense_bytes_owned()==0 &&
        owner.archive_bytes_owned()==c::r::archive_bytes,"old dense backing did not actually disappear");
    const auto archived=owner.archive();
    need(archived&&sha(archived->bytes)==frame_pin,"held cold archive absent");
    need(owner.restore(subject.key,12)==S::stale && owner.dense_bytes_owned()==0,
        "stale generation restored or allocated dense state");
    auto next=subject.key;
    ++next.generation;
    need(owner.restore(next,13)==S::ok,"actual cold decode into fresh backing failed");
    c::HostOwner::Reader fresh;
    need(owner.borrow(subject.key,refused)==S::stale && owner.borrow(next,fresh)==S::ok &&
        fresh.bytes().size()==c::r::dense_bytes && fresh.bytes().data()!=archived->bytes.data() &&
        sha(fresh.bytes().first(c::r::exact_past))==past_pin &&
        sha(fresh.bytes().subspan(c::r::exact_past))==decode_pin &&
        sha(archived->bytes)==frame_pin && archived->key==subject.key,
        "restored generation, native order or old archive ownership mismatch");
    need(owner.retire(fresh)==S::ok,"fresh reader did not retire");
    std::cout<<"LEAP_COLD_OWNER_PASS phase=cold dense_payload_reclaimed="<<c::r::dense_bytes
             <<" retained_payload="<<c::r::archive_bytes<<" restored_payload="<<owner.dense_bytes_owned()
             <<" old_archive=held stale_restore=refused\n";
    return std::cout ? 0:2;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 2;
}
