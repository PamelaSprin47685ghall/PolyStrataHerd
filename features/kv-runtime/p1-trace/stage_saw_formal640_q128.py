#!/usr/bin/env python3
"""Stage a fresh quarantined q128-only pair from immutable staged512 inputs."""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
MAIN_PIN = "062e8136264fcfd46de77d171ee3fb48edff990561df1193a66fdead02db6d40"
CPP_PIN = "7ee77c81e74eb6c7acb4150751931f11f78ecc8fefc40515d172b18a7c97adba"
HPP_PIN = "9b7454cae2643eaf05b26779c1cad7d84f85aea94bb342c0e75dad4d3af5f0ae"


def checked(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"source pin mismatch: {path}")
    return (raw.decode().replace("Staged512", "Formal640").replace("staged512", "formal640")
            .replace("STAGED512", "FORMAL640")
            .replace("formal640_reader", "staged512_reader")
            .replace("saw_formal640_workspace_bytes", "saw_staged512_workspace_bytes")
            .replace("SawFormal640Read", "SawStaged512Read"))


def cut(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"anchor mismatch: {old}")
    return s.replace(old, new)


def main():
    archive, dest = map(pathlib.Path, sys.argv[1:])
    h = checked(HERE / "native_saw_staged512_glue.hpp", HPP_PIN)
    h = cut(h, '#include "native_saw_staged512_reader.hpp"', '''#include "native_saw_staged512_reader.hpp"
#include "native_saw_formal640_eval.hpp"''')
    h = cut(h, "bool singleton_probed=false;", '''bool singleton_probed=false;
        unsigned mask=0;
        std::array<std::array<float,16*256>,10> gates{}, pre{}, gated{};''')
    h = cut(h, "std::size_t workspace_bytes);", "std::size_t workspace_bytes,float* candidate);")
    h = cut(h, "    void observe_projection(", '''    using Project=void (*)(strata::poly::Engine*,const strata::poly::Dev&,const float*,float*,int,const void*,int);
    bool observe_projection(''')
    h = cut(h, "float*,int,const void*,int);\n\nprivate:", "float*,int,const void*,int,Project);\n\nprivate:")
    h = cut(h, "    Accepted staged_{};", '''    std::unique_ptr<Accepted> staged_;
    std::optional<NativeSawFormal640Eval> selection_;
    float* candidate_;''')

    c = checked(HERE / "native_saw_staged512_glue.cpp", CPP_PIN)
    c = cut(c, "#include <bit>", "#include <bit>\n#include <cmath>\n#include <strata/poly/kernels.hpp>")
    c = cut(c, "NativeSawCapture::staged_resident_limit", "NativeSawCapture::formal_single_resident_limit")
    c = cut(c, "std::size_t bytes)", "std::size_t bytes,float* candidate)")
    c = cut(c, "NativeSawCapture::Formal640{}) {", '''NativeSawCapture::FormalSingle640{}),
     staged_(std::make_unique<Accepted>()),candidate_(candidate) {''')
    c = cut(c, "backing_.flag_count==append && workspace_", "backing_.flag_count==append && candidate_ && workspace_")
    c = cut(c, "    require(!active_ &&", '''    const auto before=capture_.ledger().epoch();
    require((q_.pos()==0 && n==128 && !logits) || (q_.pos()==128 && n==1 && logits),
        "SAW formal640 exact two spans only");
    if (n==1) selection_.emplace(capture_,backing_.layout,owner_,seq_,before);
    require(!active_ &&''')
    c = cut(c, "staged_={}; n_", "n_")
    c = c.replace("staged_.", "staged_->")
    c = cut(c, "require(mask==(n_==1 ? full_layer_mask : 0u)", "require(mask==(n_==1 ? full_layer_mask : 0u)")
    c = cut(c, "        return staged_;", '''        if (selection_) {
            const auto summary=selection_->finish(native);
            require(summary.outcome!=NativeSawAllLayerSelection::Outcome::terminal,
                    "SAW formal640 accepted route missing");
            staged_->mask=summary.candidate_mask;
        }
        return *staged_;''')
    c = cut(c, "void NativeSawFormal640::observe_projection", "bool NativeSawFormal640::observe_projection")
    c = cut(c, "int stride) {\n    if (engine", "int stride,Project project) {\n    if (engine")
    c = cut(c, "&w!=&block_->wo) return;", "&w!=&block_->wo) return false;")
    a = c.index("    SawStaged512Read detached{};")
    b = c.index("\n// Kept", a)
    c = c[:a] + '''    using Gate=NativeSawAllLayerSelection;
    using Eval=NativeSawFormal640Eval;
    constexpr auto row_bytes=Gate::q_cells*sizeof(float);
    constexpr auto head_bytes=256*sizeof(float);
    auto stream=static_cast<hipStream_t>(q_.st_);
    const auto* gate=q_.qg_+256;
    const auto finite=[](const auto& xs) {
        for (float f:xs) if (!std::isfinite(f)) return false;
        return true;
    };
    require(selection_.has_value(),"SAW formal640 projection without selector");
    const auto executed=selection_->layer(layer_,{block_,&w,{input,row_bytes},
        {candidate_,row_bytes},{output,static_cast<std::size_t>(q_.n_embd())*sizeof(float)}},
        [&](const auto& op,const auto&) noexcept {
            SawStaged512Read detached{};
            const auto result=read_staged512_layer(capture_,owner_,seq_,op.before,backing_.layout,
                backing_.arena,backing_.arena_bytes,q_.q_,layer_,static_cast<std::uint64_t>(first_),
                workspace_,bytes_,detached);
            if (result==Status::poisoned) return Eval::GateReceipt{op,Gate::Work::unknown,false};
            if (result!=Status::ok) {
                require_retired(owner_);
                // The current bounded checker requires all ten successful rows;
                // a genuine stock skip is logged but no success sidecar is fabricated.
                staged_->per_layer_batches[index]=1;
                return Eval::GateReceipt{op,Gate::Work::rejected_retired,false};
            }
            staged_->pre[index]=detached.pre_gate;
            auto ec=hipMemcpy2DAsync(staged_->gates[index].data(),head_bytes,gate,
                2*head_bytes,head_bytes,16,hipMemcpyDeviceToHost,stream);
            if (ec==hipSuccess) ec=hipMemcpyAsync(candidate_,staged_->pre[index].data(),row_bytes,
                hipMemcpyHostToDevice,stream);
            if (ec==hipSuccess) {
                strata::poly::mul_sigmoid(candidate_,gate,256,16,512,false,stream);
                ec=hipGetLastError();
            }
            if (ec==hipSuccess) ec=hipMemcpyAsync(staged_->gated[index].data(),candidate_,row_bytes,
                hipMemcpyDeviceToHost,stream);
            require_retired(owner_);
            staged_->per_layer_batches[index]=detached.physical_batches;
            staged_->last_layer=detached;
            const bool ready=ec==hipSuccess && finite(staged_->pre[index]) &&
                finite(staged_->gated[index]) && finite(staged_->gates[index]);
            return Eval::GateReceipt{op,ready?Gate::Work::ready_retired:Gate::Work::rejected_retired,ready};
        },
        [&](const auto& op,auto selected) noexcept {
            project(engine,w,selected.input,output,n,xq,stride);
            const auto launched=hipGetLastError();
            // This is the separate fence recorded AFTER original Engine::lin.
            require_retired(owner_);
            return Eval::ProjectionReceipt{op,launched==hipSuccess};
        });
    require(executed==Status::ok,"SAW formal640 projection terminal");
    return true;
}
''' + c[b:]
    a = c.index("void formal640_dispatch(")
    b = c.index("} // namespace", a)
    c = c[:a] + '''bool formal640_dispatch(strata::poly::Engine* e,const strata::poly::Dev& w,const float* x,
        float* y,int n,const void* xq,int stride,NativeSawFormal640::Project real) {
    return active_projection && active_projection->observe_projection(e,w,x,y,n,xq,stride,real);
}
''' + c[b:]
    c = cut(c, "    herd::kv::p1::formal640_dispatch(e,w,x,y,n,xq,stride);\n    formal640_real(e,w,x,y,n,xq,stride);", '''    if (!herd::kv::p1::formal640_dispatch(e,w,x,y,n,xq,stride,formal640_real))
        formal640_real(e,w,x,y,n,xq,stride);''')

    d = checked(archive, MAIN_PIN)
    d = cut(d, "o.max_context=512;", "o.max_context=640;")
    d = cut(d, "arena,stage,flags,workspace;", "arena,stage,flags,workspace,candidate;")
    d = cut(d, "workspace=std::make_unique<DeviceBuffer>(saw_staged512_workspace_bytes());", '''workspace=std::make_unique<DeviceBuffer>(saw_staged512_workspace_bytes());
        candidate=std::make_unique<DeviceBuffer>(16*256*sizeof(float));''')
    d = cut(d, "workspace->ptr,saw_staged512_workspace_bytes());",
            "workspace->ptr,saw_staged512_workspace_bytes(),static_cast<float*>(candidate->ptr));")
    d = cut(d, '            for (std::size_t i=0;i<singleton->per_layer_batches.size();++i) {',
            '''            std::cout << "SAW_FORMAL640_ROUTE mask=" << singleton->mask << " kind="
                      << (singleton->mask==1023 ? "all_candidate" :
                          singleton->mask ? "mixed" : "all_stock") << '\u005cn' << std::flush;
            if (singleton->mask!=1023) fatal("SAW formal640 incomplete candidate diagnostic\u005cn");
            const auto side_path=std::string(output)+".gate";
            const int fd=::open(side_path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
            auto* side=fd<0 ? nullptr : ::fdopen(fd,"wb");
            if (!side) fatal("SAW formal640 exclusive gate sidecar refused\u005cn");
            static_assert(std::endian::native==std::endian::little);
            const std::uint64_t header[]={1,128,129,640,10,16,256,singleton->mask};
            if (std::fwrite("SAW640G1",1,8,side)!=8 ||
                std::fwrite(header,sizeof(header),1,side)!=1)
                fatal("SAW formal640 gate header refused\u005cn");
            for (std::size_t i=0;i<10;++i)
                for (const auto* row:{&singleton->pre[i],&singleton->gates[i],&singleton->gated[i]})
                    if (std::fwrite(row->data(),sizeof(*row),1,side)!=1)
                        fatal("SAW formal640 gate row refused\u005cn");
            if (::fflush(side) || ::fsync(::fileno(side)) || std::fclose(side))
                fatal("SAW formal640 gate close refused\u005cn");
            for (std::size_t i=0;i<singleton->per_layer_batches.size();++i) {''')
    d = cut(d, '#include "native_saw_formal640_glue.hpp"', '#include "native_saw_formal640_glue.hpp"\n#include <bit>')
    d = cut(d, ' projected=stock"', ' projected=candidate"')
    d = cut(d, '<< " detached_f32le_fnv64=" << singleton->per_layer_f32le_fnv64[i]', '<< " projection_retired=1"')
    for name, value in (("native_saw_formal640_glue.hpp", h), ("glue.cpp", c), ("main.cpp", d)):
        with (dest / name).open("x") as f:
            f.write(value)


if __name__ == "__main__":
    main()
