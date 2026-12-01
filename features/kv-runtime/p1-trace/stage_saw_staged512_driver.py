"""Build the fixed cap512/prefill128/singleton129 private SAW TU."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from stage_q51_lineage import ORIGINAL_SHA, replace_one

# Exposed diagnostic tokens only, not a production text or hidden corpus.
BASE=(814,20139,1204,264,42835,4757,10926,8978,73220,18959,
      13,20052,264,6237,3010,440,4590,5255,13,271)
PREFILL=(BASE*7)[:128]
SINGLETON=248068
FIXTURE_SHA=hashlib.sha256(struct.pack("<129i",*PREFILL,SINGLETON)).hexdigest()

BODY=r'''
        std::size_t samples=0;
        std::optional<NativeSawStaged512::Accepted> singleton;
        const auto eval=[&](const std::int32_t* ids,int n,bool logits,
                            std::uint64_t first,std::uint64_t end) {
            verify_native_saw_staged512_qwen(*q);
            if (q->pos()!=static_cast<std::int64_t>(first) ||
                !((first==0 && n==128 && !logits && end==128) ||
                  (first==128 && n==1 && logits && end==129)))
                throw std::logic_error("SAW staged512 exact two-span fixture refused");
            if (shadow) {
                const auto observed=observer->eval(ids,n,logits);
                if (observed.first!=first || observed.end!=end || observed.singleton_probed!=logits)
                    fatal("SAW staged512 accepted span mismatch\n");
                if (logits) singleton=observed;
            } else {
                q->eval(ids,n,logits);
                NativeAcceptedEndpoint terminal{};
                if (qwen35_capture_endpoint_staged512(*q,{1,1,0},terminal)!=herd::kv::Status::ok ||
                    terminal.accepted!=end)
                    fatal("SAW staged512 original control endpoint refusal\n");
            }
            std::cout << "SAW_STAGED512_SPAN role=" << role << " first=" << first
                      << " accepted=" << end << " logits=" << logits << '\n';
            if (!logits) return;
            const auto* line=q->logits();
            if (!line || !std::all_of(line,line+vocab,[](float x){return std::isfinite(x);}) ||
                std::fwrite(line,sizeof(float),vocab,rows.get())!=vocab)
                fatal("SAW staged512 requires one complete finite original logit row\n");
            ++samples;
        };
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        eval(fixed_prefill.data(),static_cast<int>(fixed_prefill.size()),false,0,128);
        eval(&fixed_singleton,1,true,128,129);
        struct stat end_model{}, end_exe{};
        if (samples!=1 || q->pos()!=129 ||
            ::fstat(model.fd,&end_model) || !same_file(sb,end_model) ||
            ::stat("/proc/self/exe",&end_exe) || !same_file(exe,end_exe) ||
            hipStreamSynchronize(static_cast<hipStream_t>(q->st_))!=hipSuccess ||
            ::fflush(rows.get()) || ::fsync(::fileno(rows.get())) || std::fclose(rows.release()))
            fatal("SAW staged512 final fence, extent or original output refused\n");
        if (shadow) {
            if (!singleton || singleton->first!=128 || singleton->end!=129 ||
                !singleton->singleton_probed || singleton->last_layer.physical_batches!=6)
                fatal("SAW staged512 missing post-128 singleton receipt\n");
            for (std::size_t i=0;i<singleton->per_layer_batches.size();++i) {
                if (singleton->per_layer_batches[i]!=6)
                    fatal("SAW staged512 missing exact layer batch verdict\n");
                std::cout << "SAW_STAGED512_LAYER layer=" << 3+4*i
                          << " first=128 end=129 q=16 kv=2 batches=6 projected=stock"
                          << " detached_f32le_fnv64=" << singleton->per_layer_f32le_fnv64[i] << '\n';
            }
        }
'''


def stage(original, output, fixture):
    src=original.read_bytes()
    if hashlib.sha256(src).hexdigest()!=ORIGINAL_SHA:
        raise ValueError("archived q51 source must match its pinned SHA")
    text=src.decode("ascii")
    text=replace_one(text,'#include "native_saw_q51_bridge.hpp"','#include "native_saw_staged512_glue.hpp"')
    if text.count("NativeSawQ51Bridge")!=8:
        raise ValueError("unexpected exact staged type use count")
    text=text.replace("NativeSawQ51Bridge","NativeSawStaged512")
    text=replace_one(text,'constexpr const char* fixture_sha="3dd080ef92f9c8a2964943e525e0e3614b8992a1c3102faed522805908358ba2";',
        f'constexpr const char* fixture_sha="{FIXTURE_SHA}";\n'
        'constexpr std::array<std::int32_t,128> fixed_prefill{'+','.join(map(str,PREFILL))+'};\n'
        f'constexpr std::int32_t fixed_singleton={SINGLETON};')
    text=replace_one(text,"o.max_context=128; o.prompt_batch=128;","o.max_context=512; o.prompt_batch=128;")
    text=replace_one(text,"    verify_native_saw_observer_qwen(*q,experts);\n    std::optional<g::Layout>",
        "    verify_native_saw_staged512_qwen(*q);\n    std::optional<g::Layout>")
    text=replace_one(text,"std::unique_ptr<DeviceBuffer> arena,stage,flags;",
        "std::unique_ptr<DeviceBuffer> arena,stage,flags,workspace;")
    text=replace_one(text,"        flags=std::make_unique<DeviceBuffer>(NativeSawCapture::limit*sizeof(herd::saw::gpu::Status));",
        "        flags=std::make_unique<DeviceBuffer>(NativeSawCapture::limit*sizeof(herd::saw::gpu::Status));\n"
        "        workspace=std::make_unique<DeviceBuffer>(saw_staged512_workspace_bytes());")
    text=replace_one(text,"observer.emplace(*q,herd::kv::SeqKey{1,1,0},1,experts,original.attention,original.store,",
        "observer.emplace(*q,herd::kv::SeqKey{1,1,0},1,original.attention,original.store,")
    text=replace_one(text,"static_cast<herd::saw::gpu::Status*>(flags->ptr),NativeSawCapture::limit});",
        "static_cast<herd::saw::gpu::Status*>(flags->ptr),NativeSawCapture::limit},"
        "workspace->ptr,saw_staged512_workspace_bytes());")
    first,last="        SawReplayScope native_scope;","        // Native-only arm proves its exact windows remained pristine."
    if text.count(first)!=1 or text.count(last)!=1:
        raise ValueError("unexpected original qualification body anchors")
    text=text[:text.index(first)]+BODY+text[text.index(last):]
    text=replace_one(text,"pos=52 samples=33 bytes=","pos=129 samples=1 bytes=")
    text=replace_one(text,"prompt=20 forced=32 expected_rows=33 cap=128 experts=9500",
        "prompt=128 singleton=1 expected_rows=1 resident_cap=512 max_append=128 experts=9500")
    text=text.replace("SAW_PAIR_","SAW_STAGED512_")
    with output.open("x",encoding="ascii",newline="\n") as f:
        f.write(text)
    with fixture.open("x",encoding="ascii") as f:
        json.dump({"fixture_sha256_le32":FIXTURE_SHA,"prefill":PREFILL,"singleton":SINGLETON,
                   "resident_capacity":512,"physical_append_cap":128,"observed_positions":[128],
                   "generated_or_forced_singletons":1,"returned_logits_rows":1,"accepted":129,
                   "documented_scope":"private stock-observer proof, not formal 512-token acceptance"},
                  f,sort_keys=True)
        f.write("\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("archived_original","fresh_tu","fresh_input_manifest"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    try:
        stage(a.archived_original,a.fresh_tu,a.fresh_input_manifest)
    except (OSError,ValueError) as e:
        p.exit(2,f"staged512 driver refused: {e}\n")


if __name__=="__main__":
    main()
