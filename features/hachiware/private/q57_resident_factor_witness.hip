// Two immutable compact DEVICE INPUT slots, no model/no attention rerun.
#include "q57_resident_factor_state.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace s=herd::hachiware::sage::q57_resident;
namespace k=herd::kv;

namespace {
struct Seen {
    std::uint64_t factor,query;
    unsigned last_position,accepted;
};
static_assert(sizeof(Seen)==24);
__host__ __device__ std::uint64_t hash_bytes(const void* p,std::size_t n) {
    const auto* b=static_cast<const unsigned char*>(p);
    std::uint64_t out=14695981039346656037ull;
    for(std::size_t i=0;i<n;++i){out^=b[i];out*=1099511628211ull;}
    return out;
}
__global__ void read_compact(const s::Factors* b,const s::Query* q,unsigned position,Seen* out) {
    unsigned ok=b->rotary_dimensions==64 && b->theta_scale==.5f && position>=s::rows;
    for(unsigned i=0;i<s::rows;++i) ok &= b->positions[i]==position-s::rows+i;
    out->factor=hash_bytes(b,sizeof(*b));
    out->query=hash_bytes(q,sizeof(*q));
    out->last_position=b->positions[s::rows-1];
    out->accepted=ok;
}
void need(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void api(hipError_t status,const char* why){
    if(status==hipSuccess) return;
    std::fprintf(stderr,"%s: %s\n",why,hipGetErrorString(status)); std::_Exit(2);
}
template<class T> std::uintptr_t id(T p){return reinterpret_cast<std::uintptr_t>(p);}
template<class T> struct Dev {
    T* p{};
    Dev(){api(hipMalloc(reinterpret_cast<void**>(&p),sizeof(T)),"private fixed allocation");}
    ~Dev(){api(hipFree(p),"free only after owning streams drain");}
};
template<class T> struct Pin {
    T* p{};
    Pin(){api(hipHostMalloc(reinterpret_cast<void**>(&p),sizeof(T)),"pinned exact copy");}
    ~Pin(){api(hipHostFree(p),"release pin");}
};
struct Stream {
    hipStream_t p{};
    Stream(){api(hipStreamCreateWithFlags(&p,hipStreamNonBlocking),"private stream");}
    ~Stream(){api(hipStreamSynchronize(p),"drain");api(hipStreamDestroy(p),"destroy stream");}
};
struct Event {
    hipEvent_t p{};
    hipStream_t owner{};
    Event(){api(hipEventCreateWithFlags(&p,hipEventDisableTiming),"private system-scope event");}
    ~Event(){api(hipEventDestroy(p),"destroy after stream drain");}
    void complete(hipStream_t stream) {
        need(!owner && stream,"event reused while active");
        api(hipEventRecord(p,stream),"record exact event");
        owner=stream;
        api(hipEventSynchronize(p),"retire exact recorded work");
        owner=nullptr;
    }
};

s::Factors factor(unsigned position,unsigned version) {
    s::Factors out{};
    out.rotary_dimensions=64;out.theta_scale=.5f;
    for(unsigned i=0;i<s::rows;++i){
        out.positions[i]=position-s::rows+i;
        out.key_coefficient[i]=double(int(version+i)-10);
        out.value_coefficient[i]=double(5*version+i);
    }
    for(unsigned i=0;i<s::width;++i){
        out.key_basis[i]=double(11*version+i);
        out.value_basis[i]=double(int(3*version)-int(i));
    }
    return out;
}
s::Query query(unsigned position) {
    s::Query out{};
    for(unsigned i=0;i<s::width;++i){
        out.post_rope_q[i]=float(position+i);
        out.self_k[i]=float(3*position+i);
        out.self_v[i]=float(int(position)-int(i));
    }
    return out;
}

void run() {
    int count=0; char pci[32]{};
    api(hipGetDeviceCount(&count),"visible HIP devices");
    need(count==1,"wrong device count");
    api(hipSetDevice(0),"select device");
    api(hipDeviceGetPCIBusId(pci,sizeof(pci),0),"PCI");
    need(std::string_view(pci)=="0000:07:00.0","wrong physical GPU");
    Dev<s::Factors> slots[2];
    Dev<s::Query> live;
    Dev<Seen> output;
    Pin<s::Factors> stage;
    Pin<s::Query> request;
    Pin<Seen> observed;
    Event writer_events[2],read_done;
    Stream writer,reader;
    const s::Scope base{{1,2,0},{3,0,56},7,0,39,1};
    auto first=base,second=base,next=base;
    ++first.epoch.committed; first.epoch.revision=1;
    second.epoch.committed+=2; second.epoch.revision=2;
    next.epoch.committed+=3; next.epoch.revision=3;
    s::InputSlots live_slots(base);
    const auto begin=[&](unsigned slot,s::Scope next_scope,s::Scope accepted) {
        return live_slots.stage(slot,next_scope,accepted,id(writer.p),id(writer_events[slot].p));
    };
    const auto upload=[&](const s::Token& ticket,s::Scope accepted,unsigned ver,bool publish) {
        need(ticket.stream==id(writer.p) && ticket.event==id(writer_events[ticket.slot].p),
             "wrong producer event");
        *stage.p=factor(unsigned(ticket.scope.epoch.committed),ver);
        api(hipMemcpyAsync(slots[ticket.slot].p,stage.p,sizeof(s::Factors),hipMemcpyHostToDevice,writer.p),
            "one immutable factor upload");
        need(!live_slots.finish(ticket,accepted,false,publish),"unretired writer published");
        writer_events[ticket.slot].complete(writer.p);
        need(live_slots.finish(ticket,accepted,true,publish)==publish,"writer terminal publication mismatch");
    };
    const auto lend=[&](s::Scope scope,unsigned pos){
        return live_slots.lend(scope,pos,id(reader.p),id(read_done.p));
    };
    const auto inspect=[&](const s::Token& reader_token,unsigned ver){
        need(reader_token.stream==id(reader.p) && reader_token.event==id(read_done.p),"wrong reader event");
        const auto pos=unsigned(reader_token.scope.epoch.committed);
        const auto expected=factor(pos,ver);
        *request.p=query(pos);
        api(hipMemcpyAsync(live.p,request.p,sizeof(s::Query),hipMemcpyHostToDevice,reader.p),"fresh query/self only");
        hipLaunchKernelGGL(read_compact,dim3(1),dim3(1),0,reader.p,slots[reader_token.slot].p,live.p,pos,output.p);
        api(hipGetLastError(),"read immutable input");
        api(hipMemcpyAsync(observed.p,output.p,sizeof(Seen),hipMemcpyDeviceToHost,reader.p),"bounded input proof");
        need(!live_slots.retire_event(reader_token,false),"unrecorded event retired");
        read_done.complete(reader.p);
        need(live_slots.retire_event(reader_token,true),"actual reader event rejected");
        need(observed.p->accepted==1 && observed.p->last_position==pos-1 &&
             observed.p->factor==hash_bytes(&expected,sizeof(expected)) &&
             observed.p->query==hash_bytes(request.p,sizeof(s::Query)),"wrong device input or self image");
    };
    const auto a=begin(0,first,first);
    need(bool(a),"first accepted writer unavailable");
    upload(*a,first,13,true);
    const auto old=lend(first,57); // Reserve, deliberately no read enqueued yet.
    need(bool(old) && old->slot==0,"first accepted device input unavailable");
    need(!begin(1,second,first) && !lend(second,58),"pending epoch admitted");
    const auto b=begin(1,second,second);
    need(bool(b),"second accepted writer unavailable");
    upload(*b,second,27,true);
    need(!lend(first,57) && !lend(second,59),"stale or wrong-query binding admitted");
    auto foreign=second; ++foreign.incarnation;
    need(!lend(foreign,58) && !lend(second,58),"foreign owner or occupied reader event admitted");
    need(!begin(0,next,next) && !live_slots.release(*old),"reserved old input could be overwritten");
    inspect(*old,13);
    need(!begin(0,next,next),"completed event alone released a held old loan");
    need(live_slots.release(*old),"retired old loan could not release");
    const auto reuse=begin(0,next,next);
    need(bool(reuse),"eligible retired input slot not reusable");
    upload(*reuse,next,71,false); // Real scratch write, no third publication.
    need(!live_slots.retire_event(*old,true) && !live_slots.release(*old),"stale reader reacquired reused slot");
    const auto fresh=lend(second,58);
    need(bool(fresh) && fresh->slot==1,"second accepted slot not authoritative");
    inspect(*fresh,27);
    need(live_slots.release(*fresh),"second loan not retired");
}
}

int main(int argc,char** argv){
    if(argc!=2 || std::string_view(argv[1])!="--authorized-idle-gpu")return 2;
    try{run();}
    catch(const std::exception& e){std::fprintf(stderr,"Hachi resident factor witness: %s\n",e.what());return 1;}
    std::puts("HACHI_Q57_RESIDENT_COMPACT_INPUT_PASS commits=2 slots=2 streams=2 upload=4264 query=3072 proof=24");
}
