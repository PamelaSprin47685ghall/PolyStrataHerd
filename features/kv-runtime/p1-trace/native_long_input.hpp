#pragma once

// Small CPU-only canonical token transport and SHA-256 (FIPS 180-4).
// No pathname is reopened to feed tokens into the native engine.
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace herd::kv::p1_native_long {

inline constexpr std::size_t max_count = 8192, vocab = 248320, forced_count = 32;

struct File {
    const int fd;
    explicit File(int handle) : fd(handle) {}
    ~File() { if (fd >= 0) (void)::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

inline bool read_stat(int fd, struct stat& value) {
    int code;
    do code = ::fstat(fd, &value); while (code < 0 && errno == EINTR);
    return code == 0;
}

inline bool same_stat(const struct stat& a,const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
        a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
        a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

inline bool sha_hex(std::string_view x) {
    if (x.size() != 64) return false;
    for (const char c : x)
        if (!(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f')) return false;
    return true;
}

inline bool uint_canonical(std::string_view x,unsigned& value) {
    if (x.empty() || (x.size() != 1 && x.front() == '0')) return false;
    const auto end = x.data()+x.size();
    const auto result = std::from_chars(x.data(),end,value);
    return result.ec == std::errc{} && result.ptr == end;
}

inline std::string sha256(std::string_view bytes) {
    constexpr std::array<std::uint32_t,64> k{
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    std::array<std::uint32_t,8> h{0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                                  0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    if (bytes.size() > 7*max_count)
        throw std::runtime_error("SHA-256 input exceeds the native runner bound");
    std::string padded(bytes);
    padded.push_back(static_cast<char>(0x80));
    while (padded.size() % 64 != 56) padded.push_back(0);
    const auto bit_len = static_cast<std::uint64_t>(bytes.size()) << 3;
    for (int i=7; i>=0; --i) padded.push_back(static_cast<char>((bit_len>>(8*i)) & 255u));
    const auto rot = [](std::uint32_t x, int n) { return (x>>n) | (x<<(32-n)); };
    for (std::size_t at=0; at<padded.size(); at+=64) {
        std::array<std::uint32_t,64> w{};
        for (std::size_t i=0; i<16; ++i)
            for (std::size_t j=0; j<4; ++j)
                w[i] = (w[i]<<8) | static_cast<unsigned char>(padded[at+4*i+j]);
        for (std::size_t i=16; i<64; ++i) {
            const auto x=w[i-15], y=w[i-2];
            const auto s0=rot(x,7)^rot(x,18)^(x>>3), s1=rot(y,17)^rot(y,19)^(y>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        auto a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], z=h[7];
        for (std::size_t i=0; i<64; ++i) {
            const auto s1=rot(e,6)^rot(e,11)^rot(e,25), ch=(e&f)^(~e&g);
            const auto s0=rot(a,2)^rot(a,13)^rot(a,22), mj=(a&b)^(a&c)^(b&c);
            const auto t1=z+s1+ch+k[i]+w[i], t2=s0+mj;
            z=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=z;
    }
    constexpr char digits[]="0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const auto word : h)
        for (int shift=28; shift>=0; shift-=4) out.push_back(digits[(word>>shift)&15u]);
    return out;
}

struct Artifact {
    std::vector<int32_t> ids;
    std::string raw_sha256, ids_le32_sha256;
};

inline Artifact read_tokens(const std::string& path,std::size_t count,std::string_view expected_raw) {
    if (count==0 || count>max_count || !sha_hex(expected_raw))
        throw std::runtime_error("invalid token artifact declaration");
    int fd;
    do fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK|O_NOFOLLOW); while (fd<0 && errno==EINTR);
    const File file(fd);
    if (fd<0) throw std::runtime_error("cannot open token artifact");
    struct stat before{}, after{};
    if (!read_stat(fd,before) || !S_ISREG(before.st_mode) || before.st_size<0 ||
        static_cast<std::uint64_t>(before.st_size)<2*count || static_cast<std::uint64_t>(before.st_size)>7*count)
        throw std::runtime_error("token artifact must be a bounded regular file of the declared size");
    std::string raw(static_cast<std::size_t>(before.st_size)+1,0);
    std::size_t at=0;
    for (; at<raw.size();) {
        const auto n=::read(fd,raw.data()+at,raw.size()-at);
        if (n<0 && errno==EINTR) continue;
        if (n<0) throw std::runtime_error("cannot read token artifact bytes");
        if (n==0) break;
        at += static_cast<std::size_t>(n);
    }
    if (!read_stat(fd,after) || !same_stat(before,after) || at!=static_cast<std::size_t>(before.st_size))
        throw std::runtime_error("token artifact changed during read");
    raw.resize(at);
    Artifact result;
    result.raw_sha256=sha256(raw);
    if (result.raw_sha256!=expected_raw) throw std::runtime_error("raw token artifact SHA-256 mismatch");
    if (raw.back()!='\n') throw std::runtime_error("token artifact requires exactly one final LF");
    std::string_view csv(raw.data(),raw.size()-1);
    result.ids.reserve(count);
    std::string le;
    le.reserve(count*4);
    for (;;) {
        const auto delim=csv.find(',');
        const auto field=csv.substr(0,delim);
        unsigned value=0;
        if (result.ids.size()>=count || !uint_canonical(field,value) || value>=vocab)
            throw std::runtime_error("noncanonical token, too many IDs, or ID outside Sage vocabulary");
        result.ids.push_back(static_cast<std::int32_t>(value));
        for (unsigned shift=0;shift!=32;shift+=8) le.push_back(static_cast<char>((value>>shift)&255u));
        if (delim==std::string_view::npos) break;
        csv.remove_prefix(delim+1);
    }
    if (result.ids.size()!=count) throw std::runtime_error("token count differs from declaration");
    result.ids_le32_sha256=sha256(le);
    return result;
}

}  // namespace herd::kv::p1_native_long
