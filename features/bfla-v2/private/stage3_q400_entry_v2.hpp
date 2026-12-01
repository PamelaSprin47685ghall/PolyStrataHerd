#pragma once
// Private fixed V2 argument/output plan. No model reader or GPU code here.
#include <array>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace herd::bfla_v2::stage3::q400_entry_v2 {
inline constexpr const char* logits_name = "observer.logits.bin";
inline constexpr const char* sidecar_name = "observer.heads.json";

inline void require_argv(int argc,char* const* argv) {
    constexpr std::array<std::string_view,5> keys{"--model","--prompt","--forced","--out","--heads-out"};
    if (argc != 11 || !argv) throw std::invalid_argument("wrong fixed q400 V2 argv");
    for (std::size_t i=0;i<keys.size();++i) {
        if (!argv[2*i+1] || !argv[2*i+2] || std::string_view(argv[2*i+1])!=keys[i])
            throw std::invalid_argument("wrong fixed q400 V2 arguments");
        const std::string_view value(argv[2*i+2]);
        if (value.empty() || value.substr(0,2)=="--" || value.find_first_of("\r\n")!=value.npos)
            throw std::invalid_argument("wrong fixed q400 V2 value");
    }
    if (std::string_view(argv[8])!=logits_name || std::string_view(argv[10])!=sidecar_name)
        throw std::invalid_argument("outputs must have exact private V2 names");
}

class Sidecar final {
public:
    Sidecar() {
        // Supervisor owns private cwd. Hold an explicit descriptor so the
        // sidecar cannot follow a substituted output pathname.
        fd_=::open(".",O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if (fd_<0) throw std::runtime_error("no private V2 output directory");
        struct stat s{};
        if (::fstat(fd_,&s) || s.st_uid!=::getuid() || (s.st_mode&077) ||
            !absent(logits_name) || !absent(sidecar_name)) {
            (void)::close(fd_); fd_=-1;
            throw std::runtime_error("V2 outputs must be fresh in private owned cwd");
        }
    }
    Sidecar(const Sidecar&)=delete;
    Sidecar& operator=(const Sidecar&)=delete;
    ~Sidecar(){ (void)::close(fd_); }

    void retain(std::string exact_report) {
        if (attempted_ || !report_.empty() || exact_report.empty() || exact_report.size()>16384)
            throw std::logic_error("expected one bounded accepted q400 V2 report");
        report_.swap(exact_report);
    }

    void close_original_and_publish(FILE* original) {
        // Takes ownership even on failure; do not publish if close fails.
        const bool first=!attempted_;
        attempted_=true;
        const bool closed=original && ::fclose(original)==0;
        if (!first || !closed || report_.empty())
            throw std::runtime_error("missing successful original close or sole accepted V2 report");
        const int out=::openat(fd_,sidecar_name,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
        if (out<0) throw std::runtime_error("cannot reserve exclusive q400 V2 sidecar");
        struct File { int fd; ~File(){if(fd>=0) (void)::close(fd);} } f{out};
        const char* cursor=report_.data();
        std::size_t remaining=report_.size();
        while (remaining) {
            const auto n=::write(out,cursor,remaining);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::runtime_error("short q400 V2 sidecar write");
            cursor+=n;
            remaining-=static_cast<std::size_t>(n);
        }
        if (::fsync(out)) throw std::runtime_error("cannot sync q400 V2 sidecar");
        f.fd=-1;
        if (::close(out)) throw std::runtime_error("cannot close q400 V2 sidecar");
    }
private:
    bool absent(const char* name) const {
        struct stat s{};
        return ::fstatat(fd_,name,&s,AT_SYMLINK_NOFOLLOW)<0 && errno==ENOENT;
    }
    int fd_=-1;
    std::string report_;
    bool attempted_=false;
};
} // namespace herd::bfla_v2::stage3::q400_entry_v2
