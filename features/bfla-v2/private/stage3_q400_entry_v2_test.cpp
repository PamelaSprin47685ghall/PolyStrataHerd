#include "stage3_q400_entry_v2.hpp"
#include <fstream>
#include <iostream>
#include <iterator>

namespace q=herd::bfla_v2::stage3::q400_entry_v2;

void check(bool x) { if(!x) throw std::runtime_error("fixture failure"); }
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::runtime_error("unexpected V2 admission");
}
bool side_exists() { return ::access(q::sidecar_name,F_OK)==0; }
FILE* fresh_logits() {
    auto* fp=std::fopen(q::logits_name,"wb");
    check(fp && std::fwrite("original",1,8,fp)==8);
    return fp;
}

int main() try {
    std::array<std::string,11> args={"ignored","--model","model","--prompt","prompt.csv",
        "--forced","forced.csv","--out",q::logits_name,"--heads-out",q::sidecar_name};
    for(unsigned bits=0;bits<16;++bits) {
        auto copy=args;
        if(bits&1) copy[9]="--heads";
        if(bits&2) copy[10]="../other.json";
        if(bits&4) copy[2]="bad\nmodel";
        std::array<char*,11> v{};
        for(std::size_t i=0;i<v.size();++i) v[i]=copy[i].data();
        const auto n=(bits&8) ? 9:11;
        if(bits) rejects([&]{q::require_argv(n,v.data());});
        else q::require_argv(n,v.data());
    }
    {
        q::Sidecar side;
        side.retain("one accepted report");
        rejects([&]{side.retain("second");});
        auto* fp=fresh_logits();
        check(!side_exists());
        const auto fd=::fileno(fp);
        side.close_original_and_publish(fp);
        check(::fcntl(fd,F_GETFD)==-1 && side_exists());
        check(std::ifstream(q::sidecar_name).good());
    }
    rejects([]{q::Sidecar stale;});
    check(::unlink(q::sidecar_name)==0 && ::unlink(q::logits_name)==0);
    {
        q::Sidecar side;
        side.retain("accepted");
        auto* fp=fresh_logits();
        check(::close(::fileno(fp))==0);
        rejects([&]{side.close_original_and_publish(fp);});
        check(!side_exists());
    }
    check(::unlink(q::logits_name)==0);
    {
        q::Sidecar side;
        side.retain("different report");
        auto* fp=fresh_logits();
        {
            std::ofstream late(q::sidecar_name);
            late<<"unrelated";
        }
        rejects([&]{side.close_original_and_publish(fp);});
        std::ifstream late(q::sidecar_name);
        check(std::string(std::istreambuf_iterator<char>(late),{})=="unrelated");
    }
    std::cout<<"BFLA_Q400_ENTRY_V2_CPU_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
