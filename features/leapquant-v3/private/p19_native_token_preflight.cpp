// CPU-only replay of the actual native token parser and anchored argument.
#include "native_long_input.hpp"
#include <cstdio>
#include <exception>

int main(int argc,char** argv) {
    namespace p=herd::kv::p1_native_long;
    try {
        if (argc!=2) return 2;
        const auto in=p::read_tokens(argv[1],57,
            "33e534cc01118457ee0a4fa646e3fffc7514b9ce7b0c3a8746adcde1c6d2581a");
        if (in.ids_le32_sha256!="3b6bb2fb2b8304d1bac077bb057793a79ac8cd5d855b6f981832f479d7163d7d" ||
            in.ids[18]!=5255 || in.ids[19]!=13) return 2;
        if (std::puts("LEAP_P19_HOST_TOKEN_OK prefix=19 singleton=13 parser=native_cpu_only")<0)
            return 2;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 2;
    }
}
