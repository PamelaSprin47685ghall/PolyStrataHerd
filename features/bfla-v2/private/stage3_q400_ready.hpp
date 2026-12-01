#pragma once
// Optional single READY pause. It has no model, hook or HIP dependency.
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace herd::bfla_v2::stage3::q400_ready {
inline constexpr const char* ready_env="BFLA_Q400_READY_FD";
inline constexpr const char* continue_env="BFLA_Q400_CONTINUE_FD";
inline constexpr char ready_byte='R', continue_byte='C';

inline int fd(const char* value) {
    if(!value) throw std::invalid_argument("q400 pause needs two designated pipes");
    const std::string_view s(value);
    int out=-1;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),out);
    if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size() || out<3)
        throw std::invalid_argument("invalid q400 pause descriptor");
    return out;
}

inline bool pause_if_requested() {
    const char* rtext=std::getenv(ready_env);
    const char* ctext=std::getenv(continue_env);
    if(!rtext && !ctext) return false;
    struct Pipe {int fd; ~Pipe(){if(fd>=0) (void)::close(fd);} };
    Pipe signal{fd(rtext)},resume{fd(ctext)};
    struct stat a{},b{};
    const auto rflags=::fcntl(signal.fd,F_GETFL), cflags=::fcntl(resume.fd,F_GETFL);
    if(signal.fd==resume.fd || rflags<0 || cflags<0 ||
       (rflags&O_ACCMODE)!=O_WRONLY || (cflags&O_ACCMODE)!=O_RDONLY ||
       (rflags&O_NONBLOCK) || (cflags&O_NONBLOCK) ||
       ::fstat(signal.fd,&a) || ::fstat(resume.fd,&b) ||
       !S_ISFIFO(a.st_mode) || !S_ISFIFO(b.st_mode) ||
       (a.st_dev==b.st_dev && a.st_ino==b.st_ino))
        throw std::invalid_argument("q400 pause requires two disjoint blocking pipes");
    ssize_t n;
    do {n=::write(signal.fd,&ready_byte,1);} while(n<0 && errno==EINTR);
    if(n!=1) throw std::runtime_error("q400 READY could not be delivered");
    const auto sent=signal.fd;
    signal.fd=-1;
    if(::close(sent)) throw std::runtime_error("q400 READY close failed");
    char token{};
    do {n=::read(resume.fd,&token,1);} while(n<0 && errno==EINTR);
    if(n!=1 || token!=continue_byte)
        throw std::runtime_error("q400 continuation withheld or invalid");
    do {n=::read(resume.fd,&token,1);} while(n<0 && errno==EINTR);
    if(n!=0) throw std::runtime_error("q400 continuation must contain exactly one byte");
    return true;
}
} // namespace herd::bfla_v2::stage3::q400_ready
