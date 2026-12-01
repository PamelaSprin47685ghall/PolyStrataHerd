// Harmless fixed CPU fixture: no engine, model, HIP, or input argv.
#include "stage3_q400_ready.hpp"
#include <sys/mman.h>
#include <string>

int main(int argc,char**) try {
    if(argc!=1) return 2;
    const char* source=std::getenv("BFLA_SYNTHETIC_SOURCE_FD");
    const auto path=source ? "/proc/self/fd/"+std::to_string(herd::bfla_v2::stage3::q400_ready::fd(source))
                           : "synthetic-bytes";
    const int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|(source ? 0:O_NOFOLLOW));
    if(fd<0) return 3;
    void* map=::mmap(nullptr,4,PROT_READ,MAP_PRIVATE,fd,0);
    if(map==MAP_FAILED) return 4;
    const bool resumed=herd::bfla_v2::stage3::q400_ready::pause_if_requested();
    const bool ok=resumed && static_cast<const char*>(map)[0]=='t';
    (void)::munmap(map,4); (void)::close(fd);
    return ok ? 0:5;
} catch(const std::exception&) { return 6; }
