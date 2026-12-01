#include "projected_input_export.hpp"
#include <fstream>
#include <iostream>
#include <iterator>

namespace p=herd::leapquant::sage::probe::projection;
#define REQUIRE(x) do { if (!(x)) throw std::logic_error(#x); } while(false)
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::logic_error("expected rejection");
}
int main(int argc,char** argv) try {
    REQUIRE(argc==2);
    const std::filesystem::path root=argv[1];
    auto image=std::make_shared<p::Image>();
    image->accepted_end=57;
    image->native_gdn_calls=30;
    image->packed.resize(p::packed_floats);
    for (std::size_t i=0;i<p::filenames.size();++i)
        image->packed[p::offset(i)]=static_cast<float>(i+1);
    auto incomplete=std::make_shared<p::Image>(*image);
    incomplete->accepted_end=56;
    rejects([&] { p::publish(root/"partial",incomplete,"partial\n"); });
    REQUIRE(!std::filesystem::exists(root/"partial"));
    p::publish(root/"fresh",image,"completed\n");
    for (std::size_t i=0;i<p::filenames.size();++i) {
        const auto file=root/"fresh"/p::filenames[i];
        REQUIRE(std::filesystem::file_size(file)==p::extents[i]*sizeof(float));
        float first=0;
        REQUIRE(static_cast<bool>(std::ifstream(file,std::ios::binary).read(
            reinterpret_cast<char*>(&first),sizeof(first))));
        REQUIRE(first==static_cast<float>(i+1));
    }
    rejects([&] { p::publish(root/"fresh",image,"would overwrite\n"); });
    std::ifstream receipt(root/"fresh/receipt.json");
    std::string text((std::istreambuf_iterator<char>(receipt)),{});
    REQUIRE(text=="completed\n");
    REQUIRE(std::distance(std::filesystem::directory_iterator(root),std::filesystem::directory_iterator{})==1);
    std::cout << "PASS atomic projected export: complete only, no replacement or stale directory\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
