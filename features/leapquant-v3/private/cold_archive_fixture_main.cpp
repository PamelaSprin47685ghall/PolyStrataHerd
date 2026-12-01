#include "cold_archive_file_io.hpp"

int main(int argc,char** argv) try {
    need(argc==5,"usage: DENSE_P19 EXACT_PAST DECODED_MATRIX FRESH_ARCHIVE");
    const c::Subject s{{parse("6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"),1,1,0,19},
        parse("adbf882549221eeeb2d3c51658a6306b4a29b31cc9088e6200838f64abf36f92"),
        parse("944b2e16041cf05ef1b6d2decd028cc5cd230de92916d3784b6773aa27c73b11")};
    const auto dense=read(argv[1],c::r::dense_bytes,parse("190645fc89a5e485444697cabad2ff79665784044593ba7cd6b704eaa9450036"));
    const auto past=read(argv[2],c::r::exact_past,parse("1361c98a97d37c378827707594d0a678c911058ed6f990a2eaaeb544d9800b96"));
    const auto matrix=read(argv[3],2097152,parse("0e04668c3d0463671de85c8ca13a2ce24e010ca5cb5fd9d8da80222090b27908"));
    const auto frame=c::encode(dense,s,sha);
    const auto pin=sha(frame);
    write(argv[4],frame);
    const auto readback=read(argv[4],c::r::archive_bytes,pin);
    const auto exact=c::decode(readback,s,pin,past,sha);
    need(std::equal(past.begin(),past.end(),exact.begin()) &&
        std::equal(matrix.begin(),matrix.end(),exact.begin()+c::r::exact_past),
        "physical decoded pair differs from independently pinned exact past / prior codec decode");
    auto reject=[&](c::View bytes,const c::Subject& owner,c::View allowed_past,const c::r::Pin& digest) {
        try { (void)c::decode(bytes,owner,digest,allowed_past,sha); }
        catch(const std::invalid_argument&) {return;}
        throw std::runtime_error("malformed archive was accepted");
    };
    for(unsigned fault=0;fault<8;++fault){
        auto bytes=readback;
        auto owner=s;
        auto expected_past=past;
        bool resha=false;
        switch(fault){
        case 0: bytes.pop_back(); break;
        case 1: bytes[0]^=1; break;
        case 2: bytes[224]=1; break;
        case 3: owner.key.generation++; break;
        case 4: expected_past[0]^=1; break;
        case 5: c::put(bytes,c::r::header_bytes+c::r::exact_past,std::uint64_t{0x7ff8000000000000});resha=true;break;
        case 6: bytes[c::r::header_bytes+c::r::exact_past+8*(1+128+512)]=128;resha=true;break;
        case 7: std::swap(bytes[8],bytes[11]); break;
        }
        if(resha)c::pin(bytes,128,sha(c::View(bytes).subspan(c::r::header_bytes)));
        // Deliberately re-pin the malformed input so internal syntax and
        // owner guards, not only the outer digest, reject the cases.
        reject(bytes,owner,expected_past,sha(bytes));
    }
    std::cout<<"LEAP_COLD_ARCHIVE_PASS bytes="<<readback.size()<<" bad_cases=8 sha256="<<hex(pin)
             <<" exact_past=1 old_codec_decoded_matrix_exact=1\n";
    return std::cout ? 0:2;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 2;
}
