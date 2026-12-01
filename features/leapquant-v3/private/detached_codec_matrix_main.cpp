#include "detached_codec_matrix.hpp"
#include <array>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>

namespace lp=herd::leapquant;
namespace c=lp::private_codec;
struct Fd { int fd; ~Fd(){ if(fd>=0) (void)::close(fd); } };
constexpr std::size_t heads=32,dim=128,cells=heads*dim*dim,rank=2;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);

static void io_full(int fd,void* mem,std::size_t bytes,bool output) {
    auto p=static_cast<char*>(mem);
    while(bytes) {
        const auto n=output ? ::write(fd,p,bytes) : ::read(fd,p,bytes);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) throw std::runtime_error(output ? "short output" : "short input");
        p+=n;
        bytes-=static_cast<std::size_t>(n);
    }
}

int main(int argc,char** argv) try {
    const unsigned endian=1;
    if(argc!=3 || *reinterpret_cast<const unsigned char*>(&endian)!=1)
        throw std::invalid_argument("usage on LE host: B_S_INPUT_F32 FRESH_B_S_OUTPUT_F32");
    const Fd in{::open(argv[1],O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK)};
    struct stat before{},after{},fresh{};
    if(in.fd<0 || ::fstat(in.fd,&before) || !S_ISREG(before.st_mode) ||
       before.st_size!=static_cast<off_t>(cells*sizeof(float)))
        throw std::invalid_argument("wrong native B.s byte extent");
    if(::lstat(argv[2],&fresh)==0 || errno!=ENOENT)
        throw std::invalid_argument("output is not fresh");
    std::vector<float> input(cells),output(cells);
    io_full(in.fd,input.data(),cells*sizeof(float),false);
    if(::fstat(in.fd,&after) || before.st_dev!=after.st_dev || before.st_ino!=after.st_ino ||
       before.st_size!=after.st_size || before.st_mtim.tv_sec!=after.st_mtim.tv_sec ||
       before.st_mtim.tv_nsec!=after.st_mtim.tv_nsec || before.st_ctim.tv_sec!=after.st_ctim.tv_sec ||
       before.st_ctim.tv_nsec!=after.st_ctim.tv_nsec)
        throw std::runtime_error("native input changed during read");
    std::array<double,heads> max_abs{},l2{};
    std::array<std::size_t,heads> ranks{};
    for(std::size_t h=0;h<heads;++h) {
        const auto off=h*dim*dim;
        const auto r=c::pair_matrix_head(input.data()+off,dim*dim,dim,rank,true);
        std::copy(r.native.begin(),r.native.end(),output.begin()+off);
        max_abs[h]=r.max_abs; l2[h]=r.l2; ranks[h]=r.factor_rank;
    }
    const Fd out{::open(argv[2],O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600)};
    if(out.fd<0) throw std::runtime_error("fresh output refused");
    io_full(out.fd,output.data(),cells*sizeof(float),true);
    if(::fsync(out.fd)) throw std::runtime_error("output not synced");
    std::cout<<std::setprecision(17);
    for(std::size_t h=0;h<heads;++h)
        std::cout<<"LEAP_P19_CODEC_HEAD h="<<h<<" factors="<<ranks[h]
                 <<" max_abs="<<max_abs[h]<<" l2="<<l2[h]<<'\n';
    std::cout<<"LEAP_P19_CODEC_CPU_DONE rank=2 smooth_rows=1 cells=524288\n"<<std::flush;
    return std::cout ? 0:1;
} catch(const std::exception& e) {
    std::cerr<<"Leap detached B.s codec: "<<e.what()<<'\n'; return 2;
}
