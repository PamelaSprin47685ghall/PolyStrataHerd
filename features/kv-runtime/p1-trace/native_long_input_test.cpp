// Standalone CPU tests for the exact file transport consumed by the native runner.
#include "native_long_input.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <utility>

namespace {
using namespace herd::kv::p1_native_long;
namespace fs = std::filesystem;

void check(bool ok,std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

struct Temp {
    fs::path path;
    Temp() {
        const auto pattern=(fs::temp_directory_path()/"herd-native-input.XXXXXX").string();
        std::string copy=pattern;
        if (!::mkdtemp(copy.data())) throw std::runtime_error("cannot create private CPU test directory");
        path=copy;
    }
    ~Temp() { std::error_code ignored; fs::remove_all(path,ignored); }
};

void write(const fs::path& path,std::string_view bytes) {
    std::ofstream file(path,std::ios::binary|std::ios::trunc);
    file.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
    file.close();
    check(bool(file),"cannot create CPU test input");
}

void reject(const fs::path& path,std::size_t count,std::string_view expected) {
    try { (void)read_tokens(path.string(),count,expected); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid fixture unexpectedly admitted");
}

void test() {
    // Compared independently with Python hashlib.sha256, at boundaries
    // that exercise zero, one, or two SHA padding blocks.
    constexpr std::array<std::pair<std::size_t,std::string_view>,6> vectors{{
        {0,"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {55,"9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
        {56,"b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
        {63,"7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
        {64,"ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
        {65,"635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"}
    }};
    for (const auto& [n,expected] : vectors)
        check(sha256(std::string(n,'a'))==expected,"SHA-256 boundary vector mismatch");

    const Temp tmp;
    const auto path=tmp.path/"ids.csv";
    constexpr std::string_view short_raw="e5486e4c70e18bd42442f84d5d41cfd1651bd7c1ad92948140fbdcd940ad1eaa";
    constexpr std::string_view short_le="a1d6e48f0979871477f00aa614a1d49676c4a4507825d0716ad90b711f439211";
    write(path,"0,9,99,248319\n");
    const auto small=read_tokens(path.string(),4,short_raw);
    check(small.ids==std::vector<std::int32_t>{0,9,99,248319} &&
          small.raw_sha256==short_raw && small.ids_le32_sha256==short_le,"short artifact mismatch");

    std::string data;
    std::vector<std::int32_t> want;
    for (std::size_t i=0;i<8160;++i) {
        const auto id=static_cast<std::int32_t>((i*131071)%vocab);
        want.push_back(id);
        data+=std::to_string(id);
        data+=i==8159?'\n':',';
    }
    constexpr std::string_view long_raw="fca658a542c1c63ea7bdace1321adc0fc715c6413a72dbd00b9d49db48f6f1bb";
    constexpr std::string_view long_le="a4902d87fd287502958c5c66cb3750c77a61d9a813fa82fdff0427eb43e3953c";
    write(path,data);
    const auto full=read_tokens(path.string(),8160,long_raw);
    check(full.ids==want && full.raw_sha256==long_raw && full.ids_le32_sha256==long_le,
          "8,160-token artifact mismatch");
    reject(path,8160,short_raw);

    for (const auto bad : {"00,1\n","1,01\n","-1,1\n","+1,1\n","1,\n","0,248320\n",
                          "1,2\r\n","0\n1\n","1,2","1,2\n\n","1,2,3\n"}) {
        write(path,bad);
        reject(path,2,sha256(bad));
    }
    write(path,"12,3\n");
    reject(path,1,sha256("12,3\n"));
    reject(path,8193,sha256("12,3\n"));
    fs::create_symlink(path,tmp.path/"link");
    reject(tmp.path/"link",2,sha256("12,3\n"));
    check(::mkfifo((tmp.path/"pipe").c_str(),0600)==0,"cannot create CPU test FIFO");
    reject(tmp.path/"pipe",2,sha256("12,3\n"));
}
}

int main() {
    try { test(); return 0; }
    catch (const std::exception& e) { std::cerr << "p1 native input test: " << e.what() << '\n'; return 1; }
}
