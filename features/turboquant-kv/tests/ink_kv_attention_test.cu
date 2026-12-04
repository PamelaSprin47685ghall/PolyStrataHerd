#include "ink_kv_attention.hpp"
#include "hachi_ink_gpu.hpp"
#include "vmm_kv_plane.hpp"
#include <cuda_runtime.h>
#include <saw4_gpu.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cstring>
#include <vector>

static void check(bool ok, const char* message) { if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); } }
struct Device {
    float* p = nullptr;
    explicit Device(const std::vector<float>& src) { check(cudaMalloc(&p, src.size() * sizeof(float)) == cudaSuccess, "allocate"); check(cudaMemcpy(p, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "upload"); }
    ~Device() { cudaFree(p); }
};
int main() {
    constexpr int heads = 6, kv = 2, dim = 128, nr = 16, extent = 5, cap = 267, rows = 17, first = cap - rows;
    auto make = [](int n, float phase) { std::vector<float> x(n); for (int i = 0; i < n; ++i) x[i] = std::sin(i * 0.073f + phase); return x; };
    auto q = make(rows * heads * dim, .2f), r = make(rows * heads * nr, .8f);
    auto bias = make(extent * nr, .4f), sink = make(rows * heads, .1f), gate = make(rows * heads * dim, .7f);
    auto k = make(cap * kv * dim, .5f), v = make(cap * kv * dim, 1.5f);
    std::vector<float> output(q.size());
    Device dq(q), dr(r), db(bias), ds(sink), dg(gate), dk(k), dv(v), dout(output);
    herd::ink_kv::Attention a{dq.p, dr.p, db.p, ds.p, dg.p, dk.p, dv.p, dout.p,
                               first, rows, heads, kv, dim, nr, extent, cap, 4, 0};
    auto oracle = [&](const std::vector<float>& keys,const std::vector<float>& values,int start,int window) {
        std::vector<double> result(output.size());
        for (int t = 0; t < rows; ++t) for (int h = 0; h < heads; ++h) {
            const int pos = start + t, kh = h / (heads / kv), lo = window ? std::max(0,pos-window+1) : 0;
            std::vector<double> scores(pos - lo + 1);
            double peak = sink[t * heads + h];
            for (int j = lo; j <= pos; ++j) {
                double s = 0.;
                for (int d = 0; d < dim; ++d)
                    s += double(q[(t*heads+h)*dim+d])*keys[(j*kv+kh)*dim+d]/std::sqrt(double(dim));
                const int dist = pos-j;
                if (dist < extent) for (int d = 0; d < nr; ++d)
                    s += double(r[(t*heads+h)*nr+d])*bias[dist*nr+d];
                scores[j-lo]=s; peak=std::max(peak,s);
            }
            double denom=std::exp(double(sink[t*heads+h])-peak);
            for (double& s : scores) { s=std::exp(s-peak); denom+=s; }
            for (int d = 0; d < dim; ++d) {
                double sum=0.;
                for (int j = lo; j <= pos; ++j) sum+=scores[j-lo]*values[(j*kv+kh)*dim+d];
                const auto idx=(t*heads+h)*dim+d;
                result[idx]=sum/denom/(1.+std::exp(-double(gate[idx])));
            }
        }
        return result;
    };
    auto compare = [&](const auto& reference,const char* why,double tolerance=2e-5) {
        check(cudaMemcpy(output.data(),dout.p,output.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"download");
        for (size_t i=0;i<output.size();++i) if (!(std::abs(output[i]-reference[i])<tolerance)) {
            std::fprintf(stderr,"%s at %zu: got %.9g, expected %.9g (tolerance %.3g)\n",why,i,output[i],double(reference[i]),tolerance);
            check(false,why);
        }
    };
    check(herd::ink_kv::attend_decoded(a, nullptr), "launch");
    compare(oracle(k,v,first,a.window),"Inkling bias/sink/gate mismatch");
    // Compare each compressed format with the same stored keys and values
    // reconstructed by its codec, including the recorded device positions.
    std::vector<float> expected(output.size());
    Device rk(k), rv(v), ckbuf(k), cvbuf(v), scratch(k), pos(std::vector<float>(4*rows));
    constexpr size_t split_cells = rows*heads*3*(dim+2);
    Device parts{std::vector<float>(split_cells)};
    Device decoded_k(k), decoded_v(v);
    auto set_positions = [&](int start) {
        long long positions[2*rows];
        for (int i=0;i<rows;++i) { positions[2*i]=start+i; positions[2*i+1]=2000-i; }
        check(cudaMemcpy(pos.p,positions,sizeof(positions),cudaMemcpyHostToDevice)==cudaSuccess,"recorded positions");
    };
    a.keys=rk.p; a.values=rv.p; a.window=0;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream)==cudaSuccess,"create graph stream");
    const herd::bfla_ink::Visit visit{{1,1,0},0,{1,1,cap},{}};
    Device logits(std::vector<float>(rows*heads*cap));
    for (int layout=1;layout<=3;++layout) {
        constexpr int width=kv*dim;
        if (layout==3) {
            auto* p=reinterpret_cast<unsigned char*>(scratch.p);
            auto* ks=reinterpret_cast<uint16_t*>(p+cap*width);
            auto* vs=ks+cap*kv;
            herd::saw4::store_key(dk.p,p,ks,width,0,cap,nullptr,nullptr);
            herd::saw4::store_value(dv.p,p+cap*width/2,vs,width,0,cap,nullptr,nullptr);
            herd::ink_kv::scatter_saw(p,ks,p+cap*width/2,vs,ckbuf.p,cvbuf.p,width,0,cap,nullptr,nullptr);
            herd::saw4::gather_key(p,ks,rk.p,width,0,cap,nullptr);
            herd::saw4::gather_value(p+cap*width/2,vs,rv.p,width,0,cap,nullptr);
        } else {
            herd::turbo3::store(dv.p,cvbuf.p,width,0,cap,nullptr,0,nullptr);
            herd::turbo3::gather(cvbuf.p,rv.p,width,0,cap,nullptr);
            if (layout==2) {
                herd::turbo4::store_key(dk.p,ckbuf.p,width,0,cap,nullptr,nullptr);
                herd::turbo4::gather(ckbuf.p,rk.p,width,0,cap,nullptr);
            } else {
                herd::turbo3::store_key(dk.p,ckbuf.p,width,0,cap,nullptr,0,nullptr);
                std::vector<unsigned char> packed(cap*(width+width/16));
                check(cudaMemcpy(packed.data(),ckbuf.p,packed.size(),cudaMemcpyDeviceToHost)==cudaSuccess,"read Q8 keys");
                std::vector<float> decoded(k.size());
                for (int j=0;j<cap;++j) for (int i=0;i<width;++i) {
                    const auto* row=packed.data()+j*(width+width/16);
                    __half scale;
                    std::memcpy(&scale,row+width+2*(i/32),2);
                    decoded[j*width+i]=int8_t(row[i])*__half2float(scale);
                }
                check(cudaMemcpy(rk.p,decoded.data(),decoded.size()*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"upload Q8 reference");
            }
        }
        std::vector<float> unpacked_k(k.size()), unpacked_v(v.size());
        check(cudaMemcpy(unpacked_k.data(),rk.p,k.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess &&
              cudaMemcpy(unpacked_v.data(),rv.p,v.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"gather codec reference");
        const auto reference=oracle(unpacked_k,unpacked_v,first,0);
        expected.assign(reference.begin(),reference.end());
        check(herd::ink_kv::attend_compressed(a,ckbuf.p,cvbuf.p,layout,nullptr,nullptr,0,nullptr),"tiled compressed prefill");
        compare(reference,"tensor-core tiled prefill differs from FP64",6e-4);
        set_positions(first);
        auto decoded=a;
        decoded.keys=decoded_k.p; decoded.values=decoded_v.p;
        check(herd::ink_kv::decode_fp32(ckbuf.p,cvbuf.p,decoded_k.p,decoded_v.p,kv,0,first,layout,nullptr),
              "decode committed prefix");
        check(herd::ink_kv::decode_fp32(ckbuf.p,cvbuf.p,decoded_k.p,decoded_v.p,kv,first,rows,layout,nullptr),
              "decode suffix into absolute rows");
        check(herd::ink_kv::attend_decoded(decoded,nullptr),"attend through explicit FP32 view");
        check(cudaMemcpy(output.data(),dout.p,output.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"read FP32 view");
        for (size_t i=0;i<output.size();++i)
            check(std::abs(output[i]-expected[i])<2e-5,"explicit FP32 view changed decoded math");
        auto recorded=a; recorded.first_position=0;
        check(herd::ink_kv::attend_compressed(recorded,ckbuf.p,cvbuf.p,layout,
              reinterpret_cast<const long long*>(pos.p),parts.p,split_cells,nullptr),"launch compressed Split-K");
        check(cudaMemcpy(output.data(),dout.p,output.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"read compressed");
        for (size_t i=0;i<output.size();++i)
            check(std::abs(output[i]-expected[i])<2e-5,"compressed attention changed decoded math");
        namespace bi=herd::bfla_ink;
        bi::Attention args{dq.p,dr.p,db.p,ds.p,dg.p,ckbuf.p,cvbuf.p,dout.p,nullptr,
                           0,first,rows,heads,kv,dim,nr,extent,cap,layout};
        bi::Index index;
        check(index.on_commit(visit)==bi::Result::ok,"BFLA commit");
        check(index.attend(visit,args,{cap,0,0},{logits.p,nullptr},stream)==bi::Result::ok,"packed BFLA");
        check(cudaStreamSynchronize(stream)==cudaSuccess,"finish BFLA");
        compare(reference,"BFLA packed all-retained math",6e-4);
        herd::hachi_ink::Bank bank(stream);
        auto prefix=visit;
        prefix.commit_epoch.committed=first;
        // Force exact sealed keys; the suffix still exercises online unpack.
        check(bank.on_commit(prefix,args,false,{2,0,first})==bi::Result::ok,"packed GPU seal");
        auto next=visit;
        ++next.commit_epoch.revision;
        check(bank.advance(next)==bi::Result::ok,"advance exact tail");
        args.device_positions=reinterpret_cast<const long long*>(pos.p);
        args.decode_work=parts.p;
        args.decode_work_floats=split_cells;
        check(bank.acquire_graph(1)==bi::Result::ok,"lease graph epoch");
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess,"start graph capture");
        check(bank.attend(next,args,false,1)==bi::Result::ok,"capture packed Hachi");
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamEndCapture(stream,&graph)==cudaSuccess,"end graph capture");
        check(cudaGraphInstantiate(&exec,graph,0)==cudaSuccess,"instantiate Hachi graph");
        check(cudaGraphLaunch(exec,stream)==cudaSuccess && cudaStreamSynchronize(stream)==cudaSuccess,"replay Hachi graph");
        compare(reference,"Hachi split sealed and live tail differ from FP64");
        constexpr int earlier=120;
        set_positions(earlier);
        check(cudaGraphLaunch(exec,stream)==cudaSuccess,"replay Hachi graph with fewer active splits");
        check(cudaGraphExecDestroy(exec)==cudaSuccess && cudaGraphDestroy(graph)==cudaSuccess,"destroy graph");
        check(bank.retire_graph(1)==bi::Result::ok,"retire graph epoch");
        compare(oracle(unpacked_k,unpacked_v,earlier,0),"Hachi replay must ignore stale splits");
    }
    // Uniform logits tie the shortlist deterministically. Compare exact
    // selected support with two distant images and a partial causal tile.
    {
        namespace bi=herd::bfla_ink;
        constexpr int tiles=(cap+31)/32, qr=16/(heads/kv);
        const std::vector<herd::kv::Range> images{{100,2},{164,3}};
        herd::kv::Range* gpu_images=nullptr;
        check(cudaMalloc(&gpu_images,images.size()*sizeof(images[0]))==cudaSuccess &&
              cudaMemcpy(gpu_images,images.data(),images.size()*sizeof(images[0]),cudaMemcpyHostToDevice)==cudaSuccess,"image spans");
        Device zero_q{std::vector<float>(q.size())}, zero_r{std::vector<float>(r.size())};
        constexpr size_t cells=tiles*kv*dim+(tiles*kv*((rows+qr-1)/qr)+3)/4;
        Device summaries{std::vector<float>(cells)};
        bi::Attention args{zero_q.p,zero_r.p,db.p,ds.p,dg.p,dk.p,dv.p,dout.p,gpu_images,
                           int(images.size()),first,rows,heads,kv,dim,nr,extent,cap};
        bi::Index index;
        check(index.on_commit(visit)==bi::Result::ok,"summary commit");
        check(index.attend(visit,args,{1,0,0,1},{summaries.p,nullptr,cells},stream)==bi::Result::ok &&
              cudaStreamSynchronize(stream)==cudaSuccess,"summary prefill");
        std::vector<double> reference(output.size());
        for (int row=0;row<rows;++row) for (int head=0;head<heads;++head) {
            const int pos=first+row, kh=head/(heads/kv), low=first+row/qr*qr;
            const auto idx=(row*heads+head)*dim;
            double den=std::exp(sink[row*heads+head]);
            for (int key=0;key<=pos;++key) {
                const int tile=key/32;
                if (tile!=0 && tile!=1 && tile!=3 && tile!=5 && (tile+1)*32<=low-1) continue;
                ++den;
                for (int d=0;d<dim;++d) reference[idx+d]+=v[(key*kv+kh)*dim+d];
            }
            for (int d=0;d<dim;++d) reference[idx+d]/=den*(1.+std::exp(-double(gate[idx+d])));
        }
        compare(reference,"summary must retain sink, local, image and causal support",2e-4);
        check(cudaFree(gpu_images)==cudaSuccess,"release image spans");
    }
    // Rank-one seal: only dimension 0 varies, so the exact basis is e0
    // (up to sign). Simulate the half coefficient, not ideal FP32 K.
    std::vector<float> rank_k(k.size()), reconstructed(k.size());
    constexpr int seal = 257;
    for (int j=0;j<cap;++j) for (int h=0;h<kv;++h) {
        const size_t index=(size_t(j)*kv+h)*dim;
        rank_k[index]=float(j%17)*0.43f+float(h);
        reconstructed[index]=rank_k[index];
    }
    for (int h=0;h<kv;++h) {
        double mean=0.;
        for (int j=0;j<seal;++j) mean+=rank_k[(j*kv+h)*dim];
        mean/=seal;
        for (int j=1;j<seal;++j) {
            const size_t index=(size_t(j)*kv+h)*dim;
            reconstructed[index]=float(mean)+__half2float(__float2half(float(rank_k[index]-mean)));
        }
    }
    Device rank_gpu(rank_k);
    {
        namespace bi=herd::bfla_ink;
        bi::Attention args{dq.p,dr.p,db.p,ds.p,dg.p,rank_gpu.p,dv.p,dout.p,nullptr,
                           0,first,rows,heads,kv,dim,nr,extent,cap};
        herd::hachi_ink::Bank bank(stream);
        auto prefix=visit;
        prefix.commit_epoch.committed=seal;
        check(bank.on_commit(prefix,args,false,{1,0,0})==bi::Result::ok,"seal FP16 SCB");
        auto next=visit;
        ++next.commit_epoch.revision;
        check(bank.advance(next)==bi::Result::ok,"publish live tail after SCB");
        set_positions(first);
        args.device_positions=reinterpret_cast<const long long*>(pos.p);
        args.decode_work=parts.p;
        args.decode_work_floats=split_cells;
        check(bank.attend(next,args,false)==bi::Result::ok && cudaStreamSynchronize(stream)==cudaSuccess,
              "Hachi split with SCB, exact exception and live rows");
        compare(oracle(reconstructed,v,first,0),"Hachi must read FP16 SCB with the centered basis",3e-6);
    }
    herd::vmm::VmmKvPlane plane;
    size_t grain;
    check(herd::vmm::query_vmm_support(0,&grain),"query CUDA VMM");
    check(plane.reserve(3,grain,0,stream) && plane.ensure_mapped(0,3,stream),"map cold and live pages");
    auto* bytes=static_cast<unsigned char*>(plane.data());
    check(cudaMemsetAsync(bytes,0x68,grain,stream)==cudaSuccess &&
          cudaMemsetAsync(bytes+2*grain,0x23,grain,stream)==cudaSuccess,"write cold and live pages");
    check(plane.punch_hole(0,1,stream)==grain && plane.mapped_bytes()==2*grain,"release one physical page");
    check(plane.ensure_mapped(0,1,stream) && cudaStreamSynchronize(stream)==cudaSuccess,"remap cold page");
    unsigned char cold,live;
    check(cudaMemcpy(&cold,bytes,1,cudaMemcpyDeviceToHost)==cudaSuccess &&
          cudaMemcpy(&live,bytes+2*grain,1,cudaMemcpyDeviceToHost)==cudaSuccess && cold==0 && live==0x23,
          "remapping clears cold bytes without touching survivor");
    plane.release();
    check(cudaStreamDestroy(stream)==cudaSuccess,"destroy graph stream");
    a.window=4;
    a.dim = 64;
    check(!herd::ink_kv::attend_decoded(a, nullptr), "unsupported dimension must fail closed");
    a.dim = dim; a.ring = cap;
    check(!herd::ink_kv::attend_decoded(a, nullptr), "multirow ring must fail closed");
    std::puts("PASS: Inkling decoded and compressed attention, GPU sealing, CUDA Graph and VMM");
}
