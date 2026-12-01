#pragma once
#include "projected_input_capture.hpp"
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <linux/fs.h>
#include <string>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>

namespace herd::leapquant::sage::probe::projection {
inline constexpr std::array<const char*,8> filenames{
    "proj.f32","z.f32","alpha.f32","beta.f32","conv.f32","dt.f32","a.f32","o_norm.f32"
};

inline void write_regular(const std::filesystem::path& p,const void* data,std::size_t bytes) {
    const int fd=::open(p.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if (fd<0) throw std::runtime_error("cannot create fresh projection output");
    auto* src=static_cast<const char*>(data);
    while (bytes) {
        const auto n=::write(fd,src,bytes);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) { (void)::close(fd); throw std::runtime_error("short projection write"); }
        const auto taken=static_cast<std::size_t>(n);
        src+=taken;
        bytes-=taken;
    }
    if (::close(fd)!=0) throw std::runtime_error("cannot close projection output");
}

// Called only after successful eval/fence. Staging and destination share a
// parent filesystem; Linux renameat2 commits the complete collection at once.
inline void publish(const std::filesystem::path& path,const View& image,std::string_view receipt) {
    static_assert(std::endian::native==std::endian::little);
    if (!image || image->packed.size()!=packed_floats || image->accepted_end!=rows ||
        image->native_gdn_calls!=30 || receipt.empty())
        throw std::invalid_argument("cannot publish incomplete projected input");
    auto tmpl=path.string()+".stage.XXXXXX";
    if (!::mkdtemp(tmpl.data())) throw std::runtime_error("cannot stage private projected input");
    std::filesystem::path staging(tmpl);
    try {
        for (std::size_t i=0;i<filenames.size();++i)
            write_regular(staging/filenames[i],image->packed.data()+offset(i),extents[i]*sizeof(float));
        write_regular(staging/"receipt.json",receipt.data(),receipt.size());
        if (::syscall(SYS_renameat2,AT_FDCWD,staging.c_str(),AT_FDCWD,path.c_str(),RENAME_NOREPLACE)!=0)
            throw std::runtime_error("cannot commit fresh projection directory");
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove_all(staging,ec);
        throw;
    }
}
}
