#include <dflash2/selector_gpu.hpp>
#include <dflash2/selector.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace herd::dflash2;
int main(int argc, char** argv) {
    constexpr int vocab=257, rank=7, width=31;
    std::vector<float> logits(vocab), weights(rank*width), hidden(width);
    for(int i=0;i<vocab;++i) logits[i]=float((i*73)%19);
    for(int i=0;i<rank*width;++i) weights[i]=float((i*17)%31-15)/32;
    for(int i=0;i<width;++i) hidden[i]=float((i*11)%17-8)/16;
    for(int k : {1,2,8,16,257}) {
        auto got=selector_gpu_prepare(logits.data(),vocab,k,weights.data(),rank,width,hidden.data());
        std::vector<int32_t> expected(vocab); std::iota(expected.begin(),expected.end(),0);
        std::sort(expected.begin(),expected.end(),[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});
        expected.resize(k);
        if(got.candidates!=expected) throw std::runtime_error("GPU top-k mismatch");
        for(int r=0;r<rank;++r) { double s=0; for(int i=0;i<width;++i) s+=double(weights[r*width+i])*hidden[i]; if(got.projection[r]!=float(s)) throw std::runtime_error("GPU projection mismatch"); }
    }
    {
        constexpr int n=4097, k=16;
        std::vector<float> scores(n);
        for (int i=0;i<n;++i) scores[i]=float((i*13)%23);
        auto got=selector_gpu_prepare(scores.data(),n,k,weights.data(),rank,width,hidden.data());
        std::vector<int32_t> expected(n); std::iota(expected.begin(),expected.end(),0);
        std::sort(expected.begin(),expected.end(),[&](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];});
        expected.resize(k);
        if(got.candidates!=expected) throw std::runtime_error("GPU multi-block top-k mismatch");
    }
    {
        auto view=[](std::vector<float>& v,int w,int rows) {
            return TensorView{"test",reinterpret_cast<const uint8_t*>(v.data()),v.size()*sizeof(float),0,{uint64_t(w),uint64_t(rows)}};
        };
        std::vector<float> before(rank*vocab), after(rank*vocab);
        for (size_t i=0;i<before.size();++i) { before[i]=float(int(i%11)-5)/16; after[i]=float(int(i%13)-6)/16; }
        Selector cpu(view(weights,width,rank),view(before,rank,vocab),view(after,rank,vocab),16);
        Selector gpu(view(weights,width,rank),view(before,rank,vocab),view(after,rank,vocab),16);
        SelectorGpuContext context(weights.data(),rank,width,vocab,16);
        gpu.set_prepare([&](const float* l,const float* h,std::vector<int32_t>& ids,std::vector<float>& p) {
            auto result=context.prepare(l,h); ids=std::move(result.candidates); p=std::move(result.projection);
        });
        for(int i=0;i<3;++i) {
            hidden[i] += 0.125f;
            const auto a=cpu.select(hidden.data(),logits.data(),1,i,0);
            const auto b=gpu.select(hidden.data(),logits.data(),1,i,0);
            if(a[0].candidates!=b[0].candidates || a[0].scores!=b[0].scores || a[0].token!=b[0].token)
                throw std::runtime_error("complete selector mismatch");
        }
    }
    if (argc > 1) {
        Loader loader(argv[1]);
        Selector cpu(loader.tensor("selector_hidden.weight"), loader.tensor("selector_predecessor.weight"), loader.tensor("selector_successor.weight"), 16);
        Selector gpu(loader.tensor("selector_hidden.weight"), loader.tensor("selector_predecessor.weight"), loader.tensor("selector_successor.weight"), 16);
        SelectorGpuContext context(gpu.projection_weights().data(),gpu.rank(),gpu.hidden_size(),gpu.vocab(),16);
        gpu.set_prepare([&](const float* l,const float* h,std::vector<int32_t>& ids,std::vector<float>& p) {
            auto r=context.prepare(l,h); ids=std::move(r.candidates); p=std::move(r.projection);
        });
        std::vector<float> h(2048), scores(248320);
        for (int sample=0; sample<3; ++sample) {
            for(int i=0;i<2048;++i) h[i]=float((i*73+sample*31)%1001-500)/113.0f;
            for(int i=0;i<248320;++i) scores[i]=float((i*17+sample*13)%10007-5003)/719.0f;
            const auto a=cpu.select(h.data(),scores.data(),1,248044,0);
            const auto b=gpu.select(h.data(),scores.data(),1,248044,0);
            if(a[0].candidates!=b[0].candidates || a[0].scores!=b[0].scores || a[0].token!=b[0].token)
                throw std::runtime_error("real weight selector mismatch");
        }
        puts("real checkpoint: 3 synthetic hidden inputs, full selector CPU/GPU bitwise equal");
    }
    puts("selector GPU primitives and complete selector passed: ties, multiple chunks, k=1,2,8,16,257");
}
