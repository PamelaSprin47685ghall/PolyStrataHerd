// Private actual-device lifetime diagnostic; no model, serving or attention output.
#include "native_saw_detached_lifetime.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

using Gate=herd::kv::p1::DetachedLifetime;
using Completion=Gate::Completion;

static void check(bool v,const char* what) {
    if (!v) throw std::runtime_error(what);
}
static void hip_ok(hipError_t v,const char* what) {
    if (v!=hipSuccess) {
        std::fprintf(stderr,"%s: %s\n",what,hipGetErrorString(v));
        // Scope is a disposable context. Do not destroy a possibly live
        // allocation after a HIP API failed or retirement became unproven.
        std::_Exit(3);
    }
}
template<class T> static auto id(T p) noexcept {
    return static_cast<Gate::Word>(reinterpret_cast<std::uintptr_t>(p));
}
struct Stream {
    hipStream_t p{};
    Stream() { hip_ok(hipStreamCreateWithFlags(&p,hipStreamNonBlocking),"private stream"); }
    ~Stream() { hip_ok(hipStreamSynchronize(p),"drain stream"); hip_ok(hipStreamDestroy(p),"destroy stream"); }
};
struct Fence {
    hipEvent_t p{};
    bool recorded=false;
    Fence() { hip_ok(hipEventCreateWithFlags(&p,hipEventDisableTiming),"private fence"); }
    ~Fence() { hip_ok(hipEventDestroy(p),"destroy fence"); }
    void after(hipStream_t stream) {
        check(!recorded,"cannot record a pending event again");
        hip_ok(hipEventRecord(p,stream),"record after last use");
        recorded=true;
    }
    bool complete() {
        if (!recorded) return false;
        hip_ok(hipEventSynchronize(p),"retire exact event");
        recorded=false;
        return true;
    }
};
struct Buffer {
    int* p{};
    Buffer() { hip_ok(hipMalloc(reinterpret_cast<void**>(&p),sizeof(int)),"private device scalar"); }
    ~Buffer() { hip_ok(hipFree(p),"free after all streams drained"); }
    Gate::Span span() const noexcept {return {id(p),sizeof(int)};}
};
struct Readbacks {
    int* p{};
    Readbacks() {
        hip_ok(hipHostMalloc(reinterpret_cast<void**>(&p),3*sizeof(int)),"pinned host readbacks");
        p[0]=p[1]=p[2]=-1234;
    }
    ~Readbacks() { hip_ok(hipHostFree(p),"free pinned host after streams drained"); }
};
__global__ void set_value(int* p,int value) { *p=value; }

static void run() {
    int devices=0;
    char pci[32]{};
    hip_ok(hipGetDeviceCount(&devices),"visible device count");
    check(devices==1,"expected one independent admitted HIP device");
    hip_ok(hipSetDevice(0),"select device");
    hip_ok(hipDeviceGetPCIBusId(pci,sizeof(pci),0),"PCI identity");
    check(std::string_view(pci)=="0000:07:00.0","wrong physical device");
    // Stream destructors run before buffers/readbacks/fences on every normal
    // or host-exception path. No operation can survive their retirement.
    Buffer a,b;
    Readbacks result;
    Fence wa,wb,old_reader,new_reader;
    Stream write,read;
    Gate gate(1);
    Gate::Token old,work,guard,fresh;
    Gate::Span view;
    auto publish=[&](unsigned slot,Buffer& d,Fence& e,int value) {
        check(gate.stage(slot,d.span(),1,id(write.p),id(e.p),work),"wrong producer slot");
        check(!e.complete(),"untouched event cannot retire this submission");
        hipLaunchKernelGGL(set_value,dim3(1),dim3(1),0,write.p,d.p,value);
        hip_ok(hipGetLastError(),"producer launch");
        e.after(write.p);
        check(e.complete() && gate.finish(work,Completion::success_retired,1),"publish after real completion");
    };
    auto copy_reader=[&](const Gate::Token& token,Gate::Span src,Fence& e,unsigned ix) {
        check(token.fence==id(e.p) && token.stream==id(read.p) && src.bytes==sizeof(int),"exact reader operation");
        check(!e.complete(),"unrecorded reader cannot retire");
        hip_ok(hipMemcpyAsync(result.p+ix,reinterpret_cast<void*>(src.begin),sizeof(int),
                              hipMemcpyDeviceToHost,read.p),"reader copy");
        e.after(read.p);
        check(e.complete() && gate.retire(token,Completion::success_retired),"retire exact reader");
    };
    publish(0,a,wa,17);
    check(gate.lend(id(read.p),id(old_reader.p),old,view) && view.begin==id(a.p),"reserve old real buffer");
    // The read is intentionally not enqueued yet; publication of B cannot
    // erase the pointer reservation even if GPU work has fully completed.
    publish(1,b,wb,29);
    check(!gate.stage(0,a.span(),1,id(write.p),id(wa.p),guard),"reuse before prior reader retirement");
    check(!gate.lend(id(read.p),id(old_reader.p),guard,view),"cross-slot pending event reuse");
    check(!gate.retire(old,Completion::unknown) && !gate.rebind(2),"unknown read retirement released");
    copy_reader(old,view,old_reader,0);
    check(result.p[0]==17,"old device reader saw overwritten buffer");
    check(gate.lend(id(read.p),id(new_reader.p),fresh,view) && view.begin==id(b.p),"reserve new published buffer");
    copy_reader(fresh,view,new_reader,1);
    check(result.p[1]==29,"new device reader saw old output");
    publish(0,a,wa,99);
    check(!gate.retire(old,Completion::success_retired),"stale receipt accepted");
    check(gate.lend(id(read.p),id(old_reader.p),fresh,view) && view.begin==id(a.p),"reserve legitimately reused buffer");
    copy_reader(fresh,view,old_reader,2);
    check(result.p[2]==99 && gate.rebind(2),"legitimate reuse or final drain incorrect");
}

int main(int argc,char** argv) {
    if (argc!=2 || std::string_view(argv[1])!="--authorized-idle-gpu") return 2;
    try { run(); }
    catch(const std::exception& e) {std::fprintf(stderr,"SAW handoff: %s\n",e.what()); return 1;}
    std::puts("P1_SAW_DEVICE_HANDOFF_WITNESS_PASS pci=0000:07:00.0 old=17 new=29 reused=99 streams=2");
}
