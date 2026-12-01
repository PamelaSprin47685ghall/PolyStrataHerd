// Host-only formatter/consumed-artifact protocol helper. Does not link HIP.
#include "stage1_replay_protocol.hpp"
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) {
    using namespace herd::kv::p1_native_long;
    namespace protocol = herd::bfla_v2::stage1::protocol;
    if (argc!=5) return 2;
    try {
        const auto prompt=read_tokens(argv[1],8160,argv[2]);
        const auto forced=read_tokens(argv[3],32,argv[4]);
        protocol::input(std::cout,prompt,forced,9200);
        protocol::ready(std::cout,{8192,128,0,false,false,1,"q8_0",false,0,248320,9200});
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
