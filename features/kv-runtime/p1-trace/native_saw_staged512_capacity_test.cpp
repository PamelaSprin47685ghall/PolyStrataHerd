#include "native_saw_capture.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>
using namespace herd::kv;
using namespace herd::kv::p1;
#define CHECK(x) do { if (!(x)) { std::cerr<<__LINE__<<": "<<#x<<'\n';std::abort(); } } while(false)

int main() {
    int engine{},stream{};
    const NativeCaptureOwner owner{&engine,&stream,0};
    const SeqKey seq{1,2,0};
    NativeSawCapture old(owner,seq,1);
    NativeSawCapture staged(owner,seq,1,NativeSawCapture::Staged512{});
    constexpr auto append=NativeSawCapture::limit;
    constexpr auto width=NativeSawCapture::width;
    std::vector<float> k(append*width),v(append*width);
    const auto accept=[&](NativeSawCapture& c,unsigned at) {
        CHECK(c.begin(at,append)==Status::ok);
        for (int layer=3;layer<=39;layer+=4)
            CHECK(c.capture({owner,seq,layer,{at,append},k.data(),v.data(),width,k.size(),v.size()},
                [](const auto&) noexcept {return NativeShadowEncodeReceipt{Status::ok,true};})
                ==Status::ok);
        CHECK(c.publish({owner,seq,at+append,true})==Status::ok);
    };
    CHECK(staged.begin(0,append+1)==Status::limit);
    accept(old,0);
    CHECK(old.begin(append,1)==Status::limit);
    for (unsigned p=0;p<512;p+=append) accept(staged,p);
    CHECK(staged.ledger().epoch()==(Epoch{1,4,512}));
    CHECK(staged.begin(512,1)==Status::limit);
    std::cout<<"SAW_STAGED512_CAPACITY_PASS resident=512 append=128 old_128_unchanged=true\n";
}
