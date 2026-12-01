#pragma once

#include "cold_archive.hpp"
#include <cerrno>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

extern "C" unsigned char* SHA256(const unsigned char*,std::size_t,unsigned char*);
namespace c=herd::leapquant::sage::probe::cold_archive;
using c::need;
using std::filesystem::path;

struct File { int id; ~File(){if(id>=0)(void)::close(id);} };
inline c::r::Pin sha(c::View raw) {
    c::r::Pin out{};
    if(!SHA256(raw.data(),raw.size(),out.data()))throw std::runtime_error("SHA256 failed");
    return out;
}
inline c::r::Pin parse(std::string_view s) {
    need(s.size()==64,"wrong fixture pin size");
    c::r::Pin p{};
    auto v=[](char x){need((x>='0'&&x<='9')||(x>='a'&&x<='f'),"invalid hex");return x<='9'?x-'0':x-'a'+10;};
    for(std::size_t i=0;i<p.size();++i)p[i]=static_cast<std::uint8_t>((v(s[2*i])<<4)|v(s[2*i+1]));
    return p;
}
inline std::string hex(const c::r::Pin& p) {
    std::string result;
    for(auto x:p){result+="0123456789abcdef"[x>>4];result+="0123456789abcdef"[x&15];}
    return result;
}
inline bool stable(const struct stat& a,const struct stat& b) {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_size==b.st_size && a.st_nlink==b.st_nlink &&
        a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec &&
        a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
inline c::Bytes read(const path& p,std::size_t count,const c::r::Pin& pin) {
    const File f{::open(p.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)};
    struct stat a{},b{};
    need(f.id>=0 && ::fstat(f.id,&a)==0 && S_ISREG(a.st_mode) && a.st_nlink==1 &&
        a.st_size==static_cast<off_t>(count),"refusing invalid fixture input");
    c::Bytes raw(count);
    for(std::size_t at=0;at<count;){
        auto n=::read(f.id,raw.data()+at,count-at);
        if(n<0 && errno==EINTR)continue;
        need(n>0,"short fixture input");at+=static_cast<std::size_t>(n);
    }
    need(::fstat(f.id,&b)==0 && stable(a,b) && sha(raw)==pin,"fixture pin or stability failed");
    return raw;
}
inline void write(const path& p,c::View raw) {
    const File f{::open(p.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600)};
    need(f.id>=0,"fresh fixture output required");
    for(std::size_t at=0;at<raw.size();){
        auto n=::write(f.id,raw.data()+at,raw.size()-at);
        if(n<0 && errno==EINTR)continue;
        need(n>0,"short archive write");at+=static_cast<std::size_t>(n);
    }
    need(::fsync(f.id)==0,"archive fsync failed");
}
