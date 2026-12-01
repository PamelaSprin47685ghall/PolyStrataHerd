// No model or GDN kernel. Actual allocation/import/retirement fixture only.
#include "cold_archive_file_io.hpp"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstring>

namespace {
using S=c::r::Status;
constexpr auto Dense=c::r::dense_bytes;
void ck(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
[[noreturn]] void fail_stop() noexcept {
    std::fputs("Leap cold allocation retirement unknown\n",stderr);std::_Exit(3);
}
void exact_device(){
    int count=0; std::array<char,64> pci{};
    ck(hipGetDeviceCount(&count)); need(count==1,"expected exact one visible HIP device");
    ck(hipSetDevice(0)); ck(hipDeviceGetPCIBusId(pci.data(),static_cast<int>(pci.size()),0));
    need(pci.back()==0&&std::string_view(pci.data())=="0000:07:00.0","unexpected HIP PCI");
}
struct Work {
    hipStream_t stream=nullptr;
    std::array<hipEvent_t,3> event{};
    std::uint8_t* dev=nullptr;
    std::uint8_t* upload=nullptr;
    std::uint8_t* download=nullptr;
    bool pending=false;
    Work()=default;
    Work(const Work&)=delete;
    ~Work(){
        if(pending && hipStreamSynchronize(stream)!=hipSuccess)fail_stop();
        if(dev && hipFree(dev)!=hipSuccess)fail_stop();
        if(upload)(void)hipHostFree(upload);
        if(download)(void)hipHostFree(download);
        for(auto e:event)if(e)(void)hipEventDestroy(e);
        if(stream)(void)hipStreamDestroy(stream);
    }
    void open(){
        ck(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        for(auto& e:event)ck(hipEventCreateWithFlags(&e,hipEventDisableTiming));
        for(std::size_t i=0;i<event.size();++i){
            need(event[i],"invalid event identity");
            for(std::size_t j=0;j<i;++j)need(event[i]!=event[j],"reused event identity");
        }
    }
    void allocate(){
        need(!dev&&!upload&&!download&&!pending,"attempted dense allocation while old owner lives");
        ck(hipMalloc(&dev,Dense)); ck(hipHostMalloc(&upload,Dense)); ck(hipHostMalloc(&download,Dense));
        hipPointerAttribute_t info{};void* base=nullptr;std::size_t extent=0;
        ck(hipPointerGetAttributes(&info,dev));
        ck(hipMemGetAddressRange(&base,&extent,dev));
        need(base==dev && extent>=Dense && info.device==0 && info.type==hipMemoryTypeDevice &&
            !info.isManaged && upload&&download&&upload!=download,"wrong fresh canonical allocation");
    }
    void release(){
        need(!pending&&dev&&upload&&download,"cannot release dense without retired ownership");
        if(hipFree(dev)!=hipSuccess)fail_stop();
        dev=nullptr;
        if(hipHostFree(upload)!=hipSuccess||hipHostFree(download)!=hipSuccess)fail_stop();
        upload=download=nullptr;
    }
    void import(c::View bytes){
        need(bytes.size()==Dense&&dev&&upload,"private dense import extent");
        std::memcpy(upload,bytes.data(),Dense);
        pending=true;
        ck(hipMemsetAsync(dev,0xff,Dense,stream));
        ck(hipMemcpyAsync(dev,upload,Dense,hipMemcpyHostToDevice,stream));
    }
    void readback(){
        need(dev&&download,"private dense readback without owner");
        std::memset(download,0xff,Dense);
        pending=true;
        ck(hipMemcpyAsync(download,dev,Dense,hipMemcpyDeviceToHost,stream));
    }
    void record(std::size_t n){ck(hipEventRecord(event[n],stream));}
    void wait(std::size_t n){
        ck(hipEventSynchronize(event[n])); ck(hipStreamSynchronize(stream));pending=false;
    }
    std::uint64_t id(std::size_t n) const {return reinterpret_cast<std::uintptr_t>(event[n]);}
};
}

int main(int argc,char** argv) try {
    need(argc==3,"usage: exact dense p19 and sealed cold archive");
    const c::Subject subject{{parse("6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97"),1,1,0,19},
        parse("adbf882549221eeeb2d3c51658a6306b4a29b31cc9088e6200838f64abf36f92"),
        parse("944b2e16041cf05ef1b6d2decd028cc5cd230de92916d3784b6773aa27c73b11")};
    const auto dense_pin=parse("190645fc89a5e485444697cabad2ff79665784044593ba7cd6b704eaa9450036");
    const auto frame_pin=parse("80f08209d647a5a8c5fe6cc50220a8d897c3e68d76b9f2cb9d0f761bbbce02ee");
    const auto past_pin=parse("1361c98a97d37c378827707594d0a678c911058ed6f990a2eaaeb544d9800b96");
    const auto matrix_pin=parse("0e04668c3d0463671de85c8ca13a2ce24e010ca5cb5fd9d8da80222090b27908");
    auto dense=read(argv[1],Dense,dense_pin);
    auto frame=read(argv[2],c::r::archive_bytes,frame_pin);
    const auto past=c::validate_frame(frame,subject,frame_pin,sha);
    need(sha(past)==past_pin && std::equal(past.begin(),past.end(),dense.begin()),
        "sealed B.past differs from original accepted source");
    exact_device();
    Work w;w.open();w.allocate();
    c::r::Gate gate(subject.key);
    w.import(dense);
    w.record(0);w.wait(0);
    c::r::Borrow old{};
    need(gate.borrow(subject.key,old)==S::ok,"native dense reader denied");
    w.readback();w.record(1);
    // The prior signed archive fixture performed the complete parse.
    need(gate.seal({subject.key,frame_pin,w.id(0),2,2,0,true,true,true,true},frame)==S::ok &&
        gate.permit_release()==S::busy,"archive seal or old-reader release protection failed");
    w.wait(1);
    need(sha(c::View(w.download,Dense))==dense_pin && gate.retire(old,true)==S::ok &&
        gate.permit_release()==S::ok,"old dense reader did not prove last use or exact read");
    w.release();
    c::Bytes{}.swap(dense); c::Bytes{}.swap(frame);
    need(!w.dev && gate.release_complete(true)==S::ok &&
        gate.cold_bytes_advertisable()==c::r::archive_bytes,"cold state lacks real allocation-release proof");
    const auto archived=gate.archive();
    need(archived && sha(archived->bytes)==frame_pin &&
        gate.start_restore(subject.key)==S::stale && !w.dev,"stale restore touched allocator");
    auto next=subject.key;++next.generation;
    need(gate.start_restore(next)==S::ok,"new generation restore denied");
    auto canonical=c::decode(archived->bytes,subject,frame_pin,past_pin,sha);
    need(sha(c::View(canonical).subspan(c::r::exact_past))==matrix_pin,"decoder differs from approved codec bytes");
    // Pointer reuse across completed hipFree is permitted; this is a new
    // allocation operation and generation, not a new integer-address proof.
    w.allocate();
    w.import(canonical);w.readback();w.record(2);w.wait(2);
    need(std::equal(canonical.begin(),canonical.end(),w.download) && sha(archived->bytes)==frame_pin &&
        gate.finish_restore({next,frame_pin,w.id(2),true,true,true,true})==S::ok,
        "restore copy/event/old archive failed");
    w.release();
    std::cout<<"LEAP_COLD_DEVICE_DONE scope=allocator_fixture_no_model dense="<<Dense
             <<" retained="<<c::r::archive_bytes<<" generation=2 old_loan=retired archive=immutable"
             <<" imported=readback_exact events=3 vram_claim=none\n";
    return std::cout ? 0:2;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 2;
}
