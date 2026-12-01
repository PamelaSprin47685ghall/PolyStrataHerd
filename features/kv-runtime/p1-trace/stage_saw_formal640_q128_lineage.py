#!/usr/bin/env python3
"""Extend the immutable v1 staging recipe with independent Q/arena reads."""
import pathlib
import sys
import tempfile

import stage_saw_formal640_q128 as v1

cut = v1.cut


def main():
    archive, out = map(pathlib.Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        original = sys.argv
        try:
            sys.argv = [original[0], str(archive), tmp]
            v1.main()
        finally:
            sys.argv = original
        temp = pathlib.Path(tmp)
        names = ("native_saw_formal640_glue.hpp", "glue.cpp", "main.cpp")
        h,c,d = ((temp / n).read_text() for n in names)
    h = cut(h, "        unsigned mask=0;", """        unsigned mask=0;
        struct PackedGroup {
            std::array<std::byte,129*128> kc;
            std::array<std::byte,129*8> ks;
            std::array<std::byte,129*256> vc;
            std::array<std::byte,129*16> vs;
        };
        std::array<std::array<PackedGroup,2>,10> packed{};
        std::array<std::array<float,16*256>,10> query{};""")
    # Move receipts instead of copying >1.7MB on the stack twice.
    h = cut(h, "    Accepted eval(", "    std::unique_ptr<Accepted> eval(")
    c = cut(c, "NativeSawFormal640::Accepted NativeSawFormal640::eval(", "std::unique_ptr<NativeSawFormal640::Accepted> NativeSawFormal640::eval(")
    c = cut(c, "    const auto before=", "    staged_=std::make_unique<Accepted>();\n    const auto before=")
    c = cut(c, "        return *staged_;", "        return std::move(staged_);")
    c = cut(c, "     staged_(std::make_unique<Accepted>()),candidate_(candidate)", "     candidate_(candidate)")
    c = cut(c, """            if (ec==hipSuccess) ec=hipMemcpyAsync(candidate_""", """            if (ec==hipSuccess) ec=hipMemcpyAsync(staged_->query[index].data(),q_.q_,row_bytes,
                hipMemcpyDeviceToHost,stream);
            // Independently derive absolute producer offsets, not from
            // the consumer's tiles, bounded batches, or mapped addresses.
            constexpr std::size_t rows=129, storage=long_g64::Layout::min_rows;
            static_assert(storage==8192);
            const auto layer_base=index*storage*816;
            const auto* arena=static_cast<const std::byte*>(backing_.arena);
            const auto plane=[&](auto& host,std::size_t offset,std::size_t stride,std::size_t width) {
                if (ec!=hipSuccess) return;
                if (offset>backing_.arena_bytes || (rows-1)*stride+width>backing_.arena_bytes-offset ||
                    host.size()!=rows*width) {
                    ec=hipErrorInvalidValue;
                    return;
                }
                ec=hipMemcpy2DAsync(host.data(),width,arena+offset,stride,width,rows,
                    hipMemcpyDeviceToHost,stream);
            };
            for (std::size_t h=0;h<2;++h) {
                auto& pack=staged_->packed[index][h];
                plane(pack.kc,layer_base+136*storage*h,128,128);
                plane(pack.ks,layer_base+136*storage*h+128*storage,8,8);
                plane(pack.vc,layer_base+272*storage+256*h,512,256);
                plane(pack.vs,layer_base+784*storage+16*h,32,16);
            }
            if (ec==hipSuccess) ec=hipMemcpyAsync(candidate_""")
    c = cut(c, "finite(staged_->gated[index]) && finite(staged_->gates[index]);",
            "finite(staged_->gated[index]) && finite(staged_->gates[index]) && finite(staged_->query[index]);")
    d = cut(d, "std::optional<NativeSawFormal640::Accepted> singleton;", "std::unique_ptr<NativeSawFormal640::Accepted> singleton;")
    d = cut(d, "const auto observed=observer", "auto observed=observer")
    for field in ("first","end","singleton_probed"):
        d = cut(d, f"observed.{field}", f"observed->{field}")
    d = cut(d, "if (logits) singleton=observed;", "if (logits) singleton=std::move(observed);")
    d = cut(d, '+".gate"', '+".lineage"')
    d = cut(d, 'header[]={1,128', 'header[]={2,128')
    d = cut(d, '"SAW640G1"', '"SAW640L2"')
    a = d.index("            for (std::size_t i=0;i<10;++i)")
    z = d.index("            if (::fflush(side)",a)
    d = d[:a] + '''            const auto write=[&](const auto& a) {
                if (std::fwrite(a.data(),sizeof(a),1,side)!=1)
                    fatal("SAW formal640 lineage row refused\\n");
            };
            for (std::size_t i=0;i<10;++i) {
                write(singleton->pre[i]); write(singleton->gates[i]);
                write(singleton->gated[i]); write(singleton->query[i]);
                for (const auto& p:singleton->packed[i]) {
                    write(p.kc); write(p.ks); write(p.vc); write(p.vs);
                }
            }
''' + d[z:]
    for n,value in zip(names,(h,c,d)):
        with (out / n).open("x") as f:
            f.write(value)


if __name__ == "__main__":
    main()
