"""Stage a new private q51 TU from the exact archived observer source."""
import argparse
import hashlib
from pathlib import Path

ORIGINAL_SHA = "3c83c61d7af48d99bba31d59ad6df5e8ba9f3ab7028afc94f8c7e55036b64e13"
HELPER = """void write_q51_lineage(const char* output,const NativeSawQ51Bridge& observer) {
    const auto& geometry=observer.receipt();
    const auto source=observer.source_receipt();
    const auto& packed=observer.packed_receipt();
    const auto& detached=observer.detached_receipt();
    if (!geometry || !source || !packed || !detached ||
        !(source->epoch==geometry->epoch) || !(source->seq==geometry->seq))
        fatal("SAW incomplete q51 lineage and detached result\\n");
    const std::string path=std::string(output)+".q51.bin";
    if (!safe_path(path)) fatal("SAW refused q51 sidecar path\\n");
    const int fd=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if (fd<0) fatal("SAW requires a fresh exclusive q51 sidecar\\n");
    std::size_t total=0;
    const auto bytes=[&](const void* p,std::size_t count) {
        const auto* src=static_cast<const unsigned char*>(p);
        while (count) {
            const auto n=::write(fd,src,count);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) fatal("SAW incomplete q51 sidecar write\\n");
            const auto used=static_cast<std::size_t>(n);
            src+=used; count-=used; total+=used;
        }
    };
    const auto f32=[&](const auto& floats) {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        // One contiguous write batch per plane, independent of host endian.
        std::array<unsigned char,4*std::tuple_size_v<std::decay_t<decltype(floats)>>> le{};
        std::size_t i=0;
        for (const float x:floats) {
            if (!std::isfinite(x)) fatal("SAW nonfinite q51 sidecar plane\\n");
            const auto word=std::bit_cast<std::uint32_t>(x);
            for (unsigned b=0;b<4;++b) le[i++]=static_cast<unsigned char>(word>>(8*b));
        }
        bytes(le.data(),le.size());
    };
    const auto raw=[&](const auto& plane){ bytes(plane.data(),plane.size()); };
    f32(geometry->q); f32(source->k); f32(source->v);
    raw(packed->k_codes); raw(packed->k_scales); raw(packed->v_codes); raw(packed->v_scales);
    f32(detached->prefix48); f32(detached->prefix52);
    const int synced=::fsync(fd);
    const int closed=::close(fd);
    if (total!=130784 || synced || closed) fatal("SAW incomplete q51 sidecar close\\n");
    std::cout << "SAW_Q51_LINEAGE_V1 bytes=130784\\n";
    if (!std::cout.good()) fatal("SAW q51 sidecar stdout failure\\n");
}

"""


def replace_one(txt, old, new):
    if txt.count(old) != 1:
        raise ValueError("q51 archived source anchor mismatch")
    return txt.replace(old, new)


def stage(original, output):
    data = original.read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGINAL_SHA:
        raise ValueError("q51 archived original driver source SHA mismatch")
    txt = data.decode("ascii")
    txt = replace_one(txt, "#include <bit>\n",
                      "#include <bit>\n#include <cerrno>\n#include <string>\n#include <tuple>\n#include <type_traits>\n")
    txt = replace_one(txt, "void replay(const char* output,bool shadow) {",
                      HELPER + "void replay(const char* output,bool shadow) {")
    txt = replace_one(txt, "static_cast<herd::saw::gpu::Status*>(flags->ptr),NativeSawCapture::limit});",
                      "static_cast<herd::saw::gpu::Status*>(flags->ptr),NativeSawCapture::limit},true);")
    txt = replace_one(txt, '            if (!std::cout.good()) fatal("SAW q51 witness stdout failure\\n");',
                      '            if (!std::cout.good()) fatal("SAW q51 witness stdout failure\\n");\n'
                      '            write_q51_lineage(output,*observer);')
    with output.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(txt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_original",type=Path)
    parser.add_argument("fresh_output",type=Path)
    args = parser.parse_args()
    try:
        stage(args.archived_original,args.fresh_output)
    except (OSError, ValueError) as error:
        parser.exit(1,f"SAW q51 lineage stage refused: {error}\n")


if __name__=="__main__":
    main()
