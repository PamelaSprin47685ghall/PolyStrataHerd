#include "q8_sparse_device.hpp"
#include "bfla_v2/sparse_stage3_diagnostic.hpp"
#include <array>
#include <chrono>
#include <iostream>
#include <vector>

namespace s=herd::bfla_v2::stage3;
namespace hr=s::hip_sparse_witness;
using Span=herd::bfla_v2::stage2::Occupancy;
void check(bool ok,const char* reason) { if (!ok) throw std::runtime_error(reason); }
void ok(hipError_t r) { if (r!=hipSuccess) throw std::runtime_error(hipGetErrorString(r)); }

struct Stream {
    hipStream_t s=nullptr;
    Stream() { ok(hipStreamCreateWithFlags(&s,hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(s); }
    Stream(const Stream&)=delete;
    Stream& operator=(const Stream&)=delete;
};
template<class T> struct Device {
    T* p=nullptr;
    std::size_t count;
    explicit Device(std::size_t n):count(n) { ok(hipMalloc(&p,n*sizeof(T))); }
    ~Device() { (void)hipFree(p); }
    template<class Sequence> void upload(const Sequence& src) {
        check(src.size()==count,"bad witness input extent");
        ok(hipMemcpy(p,src.data(),count*sizeof(T),hipMemcpyHostToDevice));
    }
    template<class Sequence> void download(Sequence& dst) const {
        check(dst.size()==count,"bad witness output extent");
        ok(hipMemcpy(dst.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));
    }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
template<class F> void expect_host_reject(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid range not rejected by host");
}

namespace bf=herd::bfla_v2;
namespace diag=bf::sparse_diagnostic;

int tile_witness(bool cpu_only, bool grouped=false) {
    constexpr auto rows=hr::tile_end, tile=hr::tile_rows;
    constexpr std::size_t cells=tile*s::q_heads*s::width;
    constexpr auto full=hr::exact_tile_footprint(false), kept=hr::exact_tile_footprint(true);
    static_assert(full.query_row_pairs==57408 && kept.query_row_pairs==41024 &&
          full.unique_physical_rows==512 && kept.unique_physical_rows==384 &&
          full.physical_kv_bytes==557056 && kept.physical_kv_bytes==417792,
          "not exact staged two-KV footprint");
    if (cpu_only) {
        std::cout<<"BFLA_STAGED_TILE_FOOTPRINT_PASS full_pairs="<<full.query_row_pairs
                 <<" kept_pairs="<<kept.query_row_pairs<<" unique_row_bytes_saved="
                 <<full.physical_kv_bytes-kept.physical_kv_bytes
                 <<" code_and_scale_loads_saved_each="<<full.logical_code_loads-kept.logical_code_loads<<'\n';
        return 0;
    }
    int devices=0;
    const auto available=hipGetDeviceCount(&devices);
    if (available==hipErrorNoDevice || (available==hipSuccess && devices==0)) return 77;
    ok(available);
    std::vector<std::int8_t> k(rows*s::code_stride),v(k.size());
    std::vector<std::uint16_t> scales(rows*s::scale_stride,0x3c00);
    std::vector<float> query(cells), observed(cells);
    const auto code=[](s::Index r,unsigned g,unsigned j) { return int(r%17)+29*int(g)+int(j%7); };
    for (s::Index r=0;r<rows;++r) for (unsigned g=0;g<s::kv_heads;++g) for (unsigned j=0;j<s::width;++j) {
        const auto i=r*s::code_stride+g*s::width+j;
        k[i]=static_cast<std::int8_t>(g?3:-2); // per-head nonzero but equal scores across rows
        v[i]=static_cast<std::int8_t>(code(r,g,j));
    }
    for (std::size_t i=0;i<query.size();++i) query[i]=float(int(i%19)-9)/32;
    Stream stream;
    Device<std::int8_t> dk(k.size()),dv(v.size());
    Device<std::uint16_t> dks(scales.size()),dvs(scales.size());
    Device<float> dq(cells),tentative(cells),out(cells);
    Device<int> status(1);
    Device<Span> ds(tile*4);
    Device<std::uint64_t> counter(tile*s::q_heads);
    std::vector<std::uint64_t> counts(counter.count);
    dk.upload(k); dv.upload(v); dks.upload(scales); dvs.upload(scales); dq.upload(query);
    const s::Backing backing{{dk.p,dks.p,k.size(),scales.size()},{dv.p,dvs.p,v.size(),scales.size()},rows};
    const hr::Workspace workspace{tentative.p,status.p};
    const auto run=[&](bool omit,bool witnessed,hr::Status want=hr::Status::pass) {
        const auto start=std::chrono::steady_clock::now();
        const auto membership=hr::fixed_tile_membership(omit);
        // Include exact membership construction/transfer and all existing
        // checked fences, status and publication in the wall-clock sample.
        ok(hipMemcpyAsync(ds.p,membership.data(),sizeof(membership),hipMemcpyHostToDevice,stream.s));
        const auto got=grouped?hr::evaluate_tile_grouped(backing,dq.p,ds.p,omit,workspace,out.p,stream.s)
                              :hr::evaluate_tile(backing,dq.p,ds.p,omit,workspace,out.p,witnessed?counter.p:nullptr,stream.s);
        check(got==want,
                               "fixed staged support refused");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    };
    for (bool omit:{false,true}) {
        (void)run(omit,true);
        out.download(observed); if (!grouped) counter.download(counts);
        std::uint64_t total=0;
        // Independent analytic dense/kept means, as logits are constant
        // over rows per head; exclude the physical block by row, not spans.
        for (s::Index t=0;t<tile;++t) {
            int row_sum=0;
            unsigned n=0;
            for (s::Index r=0;r<=hr::tile_begin+t;++r) if (!omit || r<128 || r>=256) {
                row_sum+=int(r%17); ++n;
            }
            for (unsigned head=0;head<s::q_heads;++head) {
                const auto qh=t*s::q_heads+head;
                if (!grouped) {
                    check(counts[qh]==n,"device K/V visit counter disagrees with exact support");
                    total+=counts[qh];
                }
                for (unsigned j=0;j<s::width;++j) {
                    const auto expected=static_cast<float>(double(row_sum+(29*(head/8)+j%7)*n)/n);
                    check(observed[qh*s::width+j]==expected,"full/kept staged analytic output mismatch");
                }
            }
        }
        if (!grouped) {
            check(total==(omit?kept:full).query_row_pairs*s::q_heads,"wrong actual CTA visit total");
            std::cout<<"BFLA_STAGED_TILE_DEVICE_READS omit="<<omit<<" actual_kv_head_row_pairs="<<total<<'\n';
        }
    }
    if (grouped) {
        // Nonconstant-score independent oracle: one signed key channel
        // suffices to give different scores (and across-group signs).
        const auto key_code=[](s::Index r,unsigned g) { return (g?-1:1)*(int(r%13)-6); };
        for (s::Index r=0;r<rows;++r) for (unsigned g=0;g<s::kv_heads;++g)
            for (unsigned j=0;j<s::width;++j)
                k[r*s::code_stride+g*s::width+j]=static_cast<std::int8_t>(j?0:key_code(r,g));
        dk.upload(k);
        const auto measured_full=run(false,false); out.download(observed);
        const auto check_weighted=[&](bool omit) {
            for (s::Index t=0;t<tile;++t) for (unsigned head=0;head<s::q_heads;++head) {
                const auto qh=t*s::q_heads+head;
                const auto g=head/8;
                double mass=0, moment=0;
                for (s::Index r=0;r<=hr::tile_begin+t;++r) if (!omit || r<128 || r>=256) {
                    const auto w=std::exp(double(query[qh*s::width])*key_code(r,g)/16.);
                    mass+=w; moment+=w*double(r%17);
                }
                for (unsigned j=0;j<s::width;++j) {
                    const auto expected=static_cast<float>(moment/mass+29*g+j%7);
                    const auto got=observed[qh*s::width+j];
                    // Small native f32 representation budget only for
                    // this synthetic fixture, not a model-quality rule.
                    check(std::isfinite(got) && std::abs(got-expected)<=
                          4*std::numeric_limits<float>::epsilon()*std::max(1.f,std::abs(expected)),
                          "grouped nonconstant-score reference mismatch");
                }
            }
        };
        check_weighted(false);
        const auto measured_kept=run(true,false); out.download(observed);
        check_weighted(true);
        // Poison a physical row that is causal but omitted only in the
        // fixed missing-block arm. Missing must preserve every output;
        // full must reject without publishing into the sentinel tile.
        k[128*s::code_stride]=-128; dk.upload(k);
        (void)run(true,false); out.download(observed); check_weighted(true);
        const std::vector<float> sentinel(cells,-119.f);
        out.upload(sentinel);
        (void)run(false,false,hr::Status::rejected); out.download(observed);
        check(observed==sentinel,"grouped rejected row reached published tile");
        std::cout<<"BFLA_STAGED_TILE_GROUPED_PASS exact_cells_per_route="<<cells
                 <<" weighted_cells_per_route="<<cells<<" poison_isolation=pass"
                 <<" full_ns="<<measured_full<<" kept_ns="<<measured_kept<<'\n';
        return 0;
    }
    // The structural pass must be obtained before any timing. Counter code
    // is compiled out of both timed calls; these samples are diagnostic only.
    std::cout<<"BFLA_STAGED_TILE_MICRO full_ns="<<run(false,false)
             <<" kept_ns="<<run(true,false)<<'\n';
    return 0;
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    const std::string mode=argv[1];
    if (mode=="--tile-grouped-device") return tile_witness(false,true);
    if (mode=="--tile-cpu-only" || mode=="--tile-synthetic-device") return tile_witness(mode=="--tile-cpu-only");
    if (mode!="--cpu-only" && mode!="--synthetic-device") return 2;
    constexpr s::Index pos=514, rows=516, block=diag::block_rows;
    const bf::stage2::Policy policy{block,8,256,2,64,1,block,2,{4,5},1,{}};
    s::Query q{};
    for (std::size_t i=0;i<q.size();++i) q[i]=float(int((i*7+i/s::width)%43)-21)/64;
    std::vector<double> q64(q.begin(),q.end());
    const auto compact=bf::index_reference::feature(q64,s::q_heads,s::width,bf::stage1::Shadow::feature_width,1.e-6);
    std::vector<bf::index_reference::BlockFeature> history;
    for (unsigned i=0;i<4;++i)
        history.push_back(bf::index_reference::pool(compact,compact.size()));
    const auto selection=bf::stage2::select(policy,{bf::stage1::Phase::prompt,1024,pos,1,pos},
                                           {history,4*block},compact);
    const auto& spans=selection.read;
    check(selection.route==bf::stage2::Route::sparse && spans.size()==4 && spans.back().exclusive==515,
          "fixture needs a real sparse selection and partial current span");
    const auto support=diag::check_support(policy,pos,rows,spans);
    const auto omitted=spans[1].block==1?2u:1u;
    const Span spare{omitted,omitted*block,(omitted+1)*block};
    check(std::find(support.keep.begin(),support.keep.end(),spare.first)==support.keep.end(),"omitted row became selected");
    const auto missing=[&](unsigned i) {
        auto v=spans; v[i]=spare;
        std::sort(v.begin(),v.end(),[](Span a,Span b){return a.block<b.block;});return v;
    };
    auto duplicate=spans; duplicate[1]=duplicate[0];
    auto reordered=spans; std::swap(reordered[0],reordered[1]);
    auto future=spans; ++future.back().exclusive;
    const std::vector<std::vector<Span>> bad{missing(0),missing(2),missing(3),duplicate,reordered,future};
    for (const auto& x:bad) expect_host_reject([&] { (void)diag::check_support(policy,pos,rows,x); });

    std::vector<std::int8_t> k(rows*s::code_stride),v(k.size());
    std::vector<std::uint16_t> ks(rows*s::scale_stride,0x3400),vs(ks.size(),0x3800);
    for (s::Index r=0;r<rows;++r) for (std::size_t h=0;h<s::kv_heads;++h)
        for (std::size_t j=0;j<s::width;++j) {
            const auto i=r*s::code_stride+h*s::width+j;
            k[i]=static_cast<std::int8_t>(int((13*r+7*h+j)%23)-11);
            v[i]=static_cast<std::int8_t>((h?-1:1)*int(1+(17*r+5*j)%31+(r/block==omitted?60:0)));
        }
    const s::Backing hb{{k.data(),ks.data(),k.size(),ks.size()},{v.data(),vs.data(),v.size(),vs.size()},rows};
    s::PreGate expected{};
    for (std::size_t h=0;h<s::q_heads;++h) {
        const auto g=h/(s::q_heads/s::kv_heads);
        std::vector<double> scores(rows,std::numeric_limits<double>::quiet_NaN());
        // Independent CPU reduction covers all causal rows, even omitted ones.
        for (s::Index r=0;r<=pos;++r) {
            double sum=0;
            for (std::size_t j=0;j<s::width;++j) sum+=q[h*s::width+j]*s::sample(hb.key,r,g,j);
            scores[r]=sum/16.;
        }
        const auto d=bf::approx::diagnose(hb,{pos,h,g,scores,support.keep,support.mandatory});
        check(d.omitted_mass>0 && d.omitted_mass<1 && std::abs(d.full[0]-d.retained[0])>1,
              "visible omitted rows must affect full but not kept attention");
        for (std::size_t j=0;j<s::width;++j) expected[h*s::width+j]=static_cast<float>(d.retained[j]);
    }
    check(expected[0]>0 && expected[7*s::width]>0 && expected[8*s::width]<0 &&
          expected[15*s::width]<0 && expected[0]!=expected[s::width],"GQA fixture not discriminative");
    if (mode=="--cpu-only") { std::cout<<"BFLA_STAGE3_SPARSE_CPU_FIXTURE_PASS\n"; return 0; }
    int devices=0;
    const auto available=hipGetDeviceCount(&devices);
    if (available==hipErrorNoDevice || (available==hipSuccess&&devices==0)) return 77;
    ok(available);
    Stream stream;
    Device<std::int8_t> dk(k.size()),dv(v.size());
    Device<std::uint16_t> dks(ks.size()),dvs(vs.size());
    Device<float> dq(q.size()),out(q.size()),tentative(q.size());
    Device<int> status(1);
    Device<Span> ds(spans.size());
    dk.upload(k); dv.upload(v); dks.upload(ks); dvs.upload(vs); dq.upload(q);
    const s::Backing backing{{dk.p,dks.p,k.size(),ks.size()},{dv.p,dvs.p,v.size(),vs.size()},rows};
    const hr::Workspace w{tentative.p,status.p};
    const auto sentinel=[] {s::PreGate t{}; t.fill(-119.f); return t;}();
    const auto run=[&](s::Index p,const std::vector<Span>& x,hr::Status want) {
        out.upload(sentinel);
        ds.upload(x);
        check(hr::evaluate(backing,dq.p,p,policy,ds.p,x.size(),w,out.p,stream.s)==want,"wrong device status");
        s::PreGate observed{};
        out.download(observed);
        if (want==hr::Status::rejected) {check(observed==sentinel,"invalid status published output"); return;}
        const auto diff=s::compare_pre_gate(observed,expected);
        check(diff.max_abs<1.e-5 && diff.rms<1.e-6,"same-backing retained tensor mismatch");
    };
    run(pos,spans,hr::Status::pass);
    // Omitted row stays causally visible; future row does not. Neither is
    // a legal operand of the retained run, even with poisonous payloads.
    k[spare.first*s::code_stride]=-128;
    vs[(pos+1)*s::scale_stride+8]=0x7e00;
    dk.upload(k); dvs.upload(vs);
    run(pos,spans,hr::Status::pass);
    run(pos+1,future,hr::Status::rejected); // last row is now actually selected
    auto choose_poison=missing(1); // swaps which dispensable block is retained
    run(pos,choose_poison,hr::Status::rejected);
    for (const auto& x:bad) run(pos,x,hr::Status::rejected);
    q.back()=std::numeric_limits<float>::quiet_NaN();
    dq.upload(q);
    run(pos,spans,hr::Status::rejected);
    std::cout<<"BFLA_STAGE3_SPARSE_SYNTHETIC_PASS\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
