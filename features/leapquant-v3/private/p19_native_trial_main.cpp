// Dedicated opt-in process. No production routes or model discovery.
#include "p19_native_trial.hpp"
#include "native_long_input.hpp"
#include <hip/hip_runtime.h>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

extern char** environ;
namespace {
using namespace herd::kv::p1_native_long;
using namespace herd::leapquant::sage::probe;
using S=Qwen35P19Observation;
using Q=S::Qwen;
constexpr std::string_view Prefix="33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a";
constexpr std::string_view PrefixLE="3b6bb2fb2b8304d1bac077bb057793a79ac8cd5d855b6f981832f479d7163d7d";
constexpr std::array<std::string_view,4> StaticPins{
    "d8b49ea2dd95c622ad564f0f2fdaae90da0cff417fb4529a6a40ed488c0f5bbf",
    "05ce96971e2c42f626cd04d070ad63d6944dccaea534def3a1a412e617da3773",
    "fad447189b6bdaf26501143b6bba4d86cb4176d91260f6d2a7583a604b603733",
    "a9338e9f9768bc66e19b2cb376507421db62a0392370e5f48d0999fd3c7c0470"
};
constexpr std::size_t StaticCount=8192*4+32+32+128;
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
void require(bool ok,const char* why) {if (!ok) throw std::logic_error(why);}
void check(hipError_t e) {if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));}
void fixed_env() {
    bool experts=false,device=false;
    for (const char* const* p=environ;*p;++p) {
        const std::string_view e=*p;
        if (e=="STRATA_GPU_EXPERTS=9500" && !experts) experts=true;
        else if (e=="HIP_VISIBLE_DEVICES=0" && !device) device=true;
        else if (e.starts_with("STRATA_") || e.starts_with("HERD_") ||
                 e.starts_with("LD_PRELOAD=") || e.starts_with("HIP_VISIBLE_DEVICES="))
            throw std::logic_error("unexpected private p19 launch option");
    }
    require(experts && device,"private p19 requires exact experts/device profile");
}
std::vector<float> static_weights(const char* path) {
    const File source(::open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
    struct stat a{},b{};
    require(source.fd>=0 && read_stat(source.fd,a) && S_ISREG(a.st_mode) && a.st_nlink==1 &&
        a.st_size==static_cast<off_t>(StaticCount*sizeof(float)),"wrong pinned static-weights extent");
    std::vector<float> result(StaticCount);
    auto* output=reinterpret_cast<char*>(result.data());
    const auto bytes=StaticCount*sizeof(float);
    for (std::size_t at=0;at<bytes;) {
        const auto n=::read(source.fd,output+at,bytes-at);
        if (n<0 && errno==EINTR) continue;
        require(n>0,"short pinned static-weights read");
        at+=static_cast<std::size_t>(n);
    }
    require(read_stat(source.fd,b) && same_stat(a,b),"static-weight source changed");
    for (std::size_t i=0;i<StaticPins.size();++i) {
        const auto at=i*32768;
        require(sha256({output+at,i+1==StaticPins.size() ? bytes-at : 32768})==StaticPins[i],
            "wrong exact static-weight bytes");
    }
    return result;
}
void write_all(int fd,const std::vector<float>& cells) {
    const auto* data=reinterpret_cast<const char*>(cells.data());
    for (auto n=cells.size()*sizeof(float);n;) {
        const auto written=::write(fd,data,n);
        if (written<0 && errno==EINTR) continue;
        require(written>0,"failed writing private p19 receipt");
        data+=written; n-=static_cast<std::size_t>(written);
    }
}
void run(int argc,char** argv) {
    require(argc==9 && std::string_view(argv[1])=="--model-fd" &&
        std::string_view(argv[3])=="--prefix" && std::string_view(argv[5])=="--static" &&
        std::string_view(argv[7])=="--out","private p19 requires exact ordered arguments");
    fixed_env();
    unsigned descriptor=0;
    require(uint_canonical(argv[2],descriptor) && descriptor>=3 &&
        descriptor<=static_cast<unsigned>(std::numeric_limits<int>::max()),
        "expect a supervisor-pinned inherited model descriptor");
    const File model(static_cast<int>(descriptor));
    struct stat before{},after{};
    require(read_stat(model.fd,before) && S_ISREG(before.st_mode) && before.st_nlink==1 &&
        before.st_size==14841232768LL,"wrong single-file model descriptor or extent");
    const auto tokens=read_tokens(argv[4],57,Prefix);
    require(tokens.ids_le32_sha256==PrefixLE && tokens.ids[18]==5255 && tokens.ids[19]==13,
        "exact private p19 input tokens refused");
    const auto weights=static_weights(argv[6]);
    struct stat existing{};
    require(::lstat(argv[8],&existing)<0 && errno==ENOENT,"private p19 evidence path not fresh");
    int visible=0;
    std::array<char,64> pci{};
    check(hipGetDeviceCount(&visible));
    require(visible==1,"expect exactly one admitted private device");
    check(hipSetDevice(0));
    check(hipDeviceGetPCIBusId(pci.data(),static_cast<int>(pci.size()),0));
    require(pci.back()==0 && std::string_view(pci.data())=="0000:07:00.0","wrong private device PCI");

    using namespace strata::poly;
    Options o;
    o.model="/proc/self/fd/"+std::to_string(model.fd); o.kv_format=KvFmt::kQ8_0;
    o.batch=0; o.max_context=128; o.prompt_batch=128; o.graphs=false; o.window=1;
    o.draft=false; o.kv_grow=true; o.kv_resident=0; o.expert_swaps=0; o.cpu_share=0;
    o.vram_reserve_mib=1024;
    auto engine=Engine::open(o);
    auto* q=dynamic_cast<Q*>(engine.get());
    require(q && q->pos()==0 && q->cached_experts()==9500 && q->expert_cap_==9500 &&
        q->freeze_experts_,"unexpected native private p19 prologue configuration");
    q->eval(tokens.ids.data(),19,false);
    require(q->pos()==19,"stock prefix failed to commit p19");
    restore_admission::Pin experiment{};
    const auto hex=[](char c){return c<='9' ? c-'0' : c-'a'+10;};
    for (std::size_t i=0;i<experiment.size();++i)
        experiment[i]=static_cast<std::uint8_t>((hex(Prefix[2*i])<<4)|hex(Prefix[2*i+1]));
    const auto* w=weights.data();
    const auto report=P19NativeTrial::run_once(*q,1,2,
        {experiment,1,reinterpret_cast<std::uintptr_t>(q),tokens.ids[19]},
        {std::span(w,8192*4),std::span(w+8192*4,32),std::span(w+8192*4+32,32),
         std::span(w+8192*4+64,128)});
    require(read_stat(model.fd,after) && same_stat(before,after),
        "supervised model descriptor changed");
    const File out(::open(argv[8],O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600));
    require(out.fd>=0,"cannot reserve private p19 evidence");
    write_all(out.fd,report.physical->native->packed);
    write_all(out.fd,report.physical->imported);
    write_all(out.fd,report.physical->terminal);
    require(::fsync(out.fd)==0,"cannot seal private p19 evidence bytes");
    require(std::printf("LEAP_P19_SAME_RUN_DONE prefix=0:19 singleton=19:20 model=external-fd "
        "static=4 candidate=exact old_loan=held scope=private-host-dispatch active_engine=stock "
        "counts=%zu,%zu,%zu\n",report.physical->native->packed.size(),report.physical->imported.size(),
        report.physical->terminal.size())>0 && std::fflush(stdout)==0,
        "cannot publish private p19 terminal receipt");
}
}

int main(int argc,char** argv) {
    try {run(argc,argv);return 0;}
    catch (const std::exception& e) {
        std::fprintf(stderr,"Leap private p19: %s\n",e.what());
        return 2;
    }
}
